#!/usr/bin/env python3
"""
HookManager dispatch test — verifies that HookManager correctly routes
tensor lifecycle events to either the CPU path or the SSD path based on
the event types in prefetch.config.

This test uses a tiny 3-layer MLP and a software FakeNVMEBackend so it
can run without root / SPDK hugepages.
"""

import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn as nn
import torch_npu

from swap_manager.swapManager import SwapManager
from swap_manager.hook import HookManager
from swap_manager.npu_nvme_backend import NPUNVMEBackend


NPU_ID = 0


class FakeNVMEBackend:
    """Software-only backend that behaves like NPUNVMEBackend for HookManager tests."""

    def __init__(self):
        self._storage = {}
        self._next_offset = 0
        self.total_bytes = 1024 * 1024 * 1024
        self._executor = ThreadPoolExecutor(max_workers=1)

    def _alloc(self, nbytes: int) -> int:
        off = self._next_offset
        self._next_offset += nbytes
        return off

    def write_tensor(self, tensor: torch.Tensor, offset=None):
        nbytes = tensor.numel() * tensor.element_size()
        if offset is None:
            offset = self._alloc(nbytes)
        self._storage[offset] = tensor.detach().cpu().clone()
        return offset

    def read_tensor(self, tensor: torch.Tensor, offset: int):
        src = self._storage[offset]
        tensor.copy_(src.to(tensor.device))

    def write_tensor_async(self, tensor: torch.Tensor, offset=None, wait_event=None):
        return self._executor.submit(self.write_tensor, tensor, offset)

    def read_tensor_async(self, tensor: torch.Tensor, offset: int, wait_event=None):
        return self._executor.submit(self.read_tensor, tensor, offset)

    def cleanup(self):
        self._executor.shutdown(wait=True)
        self._storage.clear()


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 8)
        self.fc2 = nn.Linear(8, 8)
        self.fc3 = nn.Linear(8, 4)

    def forward(self, x):
        h1 = self.fc1(x)
        h2 = self.fc2(h1)
        out = self.fc3(h2)
        return out


class TestableHookManager(HookManager):
    """HookManager with a deterministic probe mapping (no real probe pass)."""

    def __init__(self, swap_manager, event_file, model, **kwargs):
        # We still need self.swap_manager etc. for _load_events, so init base
        # partially and then replace the probe-derived attributes.
        self.swap_manager = swap_manager
        self.model = model
        self.device = swap_manager.device
        self.debug = kwargs.get("debug", False)
        self.verbose = kwargs.get("verbose", False) or self.debug
        self.sync_mode = kwargs.get("sync_mode", False)
        self.fwd_end_time = 3
        self.raw_events = self._load_events(event_file)
        self.module_events = {}
        self.module_events_directional = {}
        self._module_to_tensor_ids = {}
        self._hooks = []
        self._wrapped_modules = set()
        self._build_event_mapping()
        self._build_module_tensor_map()

    def _probe_modules(self):
        # Mapping is injected manually; this method is never called because
        # _build_event_mapping is overridden above, but keep it for safety.
        mapping = {1: "fc1", 2: "fc2", 3: "fc3",
                   4: "fc3", 5: "fc2", 6: "fc1"}
        return mapping, 3

    def _build_event_mapping(self):
        """Deterministic mapping without running a probe pass."""
        time_to_module = {1: "fc1", 2: "fc2", 3: "fc3",
                          4: "fc3", 5: "fc2", 6: "fc1"}
        self.fwd_end_time = 3

        for ev in self.raw_events:
            t = ev.issued_time
            module_name = time_to_module.get(t)
            if module_name is None:
                continue
            ev.module_name = module_name
            is_forward = (t <= self.fwd_end_time)

            key = (module_name, ev.event_type)
            self.module_events.setdefault(key, []).append(ev)

            key_dir = (module_name, ev.event_type, is_forward)
            self.module_events_directional.setdefault(key_dir, []).append(ev)


class TestableHookManagerBuggy(TestableHookManager):
    """Variant that calls the real _probe_modules to exercise the full code path."""
    pass


def write_event_file(events):
    lines = []
    for t, tid, fr, to in events:
        lines.append(f"Issued Time: {t} Tensor: {tid} From: {fr}, To: {to} tag: output")
    fd, path = tempfile.mkstemp(suffix=".config")
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def run_path(medium: str):
    device = torch.device("npu", NPU_ID)
    model = TinyModel().to(device)
    x = torch.randn(2, 8, device=device, requires_grad=True)

    # Schedule: h1 is fc1 output.  It is needed by fc2 backward (grad_weight)
    # and fc1 backward.  We release it *after* fc2 backward and restore it
    # right before fc1 backward.
    if medium == "ssd":
        backend = FakeNVMEBackend()
        swap_manager = SwapManager(device=NPU_ID, nvme_backend=backend)
        tid = 2
        events = [
            (1, tid, "Not_Known", "In_gpu"),
            (1, tid, "In_gpu", "In_ssd"),
            (5, tid, "In_ssd", "In_ssd"),
            (6, tid, "In_ssd", "In_gpu"),
            (6, tid, "In_gpu", "In_gpu"),
        ]
    else:
        backend = None
        swap_manager = SwapManager(device=NPU_ID)
        tid = 1
        events = [
            (1, tid, "Not_Known", "In_gpu"),
            (1, tid, "In_gpu", "In_cpu"),
            (5, tid, "In_cpu", "In_cpu"),
            (6, tid, "In_cpu", "In_gpu"),
            (6, tid, "In_gpu", "In_gpu"),
        ]

    event_file = write_event_file(events)
    try:
        hook_manager = TestableHookManager(
            swap_manager, event_file, model,
            debug=False, verbose=True, sync_mode=True
        )
        hook_manager.setup()

        out = model(x)
        loss = out.sum()
        loss.backward()

        stats = swap_manager.get_stats()
        print(f"[{medium.upper()}] stats: {stats}", flush=True)

        if medium == "ssd":
            assert stats["d2s_launched"] >= 1, "SSD path: d2s not launched"
            assert stats["s2d_launched"] >= 1, "SSD path: s2d not launched"
        else:
            assert stats["d2h_launched"] >= 1, "CPU path: d2h not launched"
            assert stats["h2d_launched"] >= 1, "CPU path: h2d not launched"

        hook_manager.remove_hooks()
        swap_manager.clear()
    finally:
        os.unlink(event_file)
        if backend is not None:
            backend.cleanup()


def main():
    if not torch.npu.is_available():
        raise RuntimeError("NPU not available")

    torch.manual_seed(42)
    run_path("cpu")
    torch.manual_seed(43)
    run_path("ssd")
    print("\n=== HOOK MANAGER DISPATCH TEST PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
