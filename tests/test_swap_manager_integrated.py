#!/usr/bin/env python3
"""
Integrated SwapManager test — exercises both CPU and SSD swap paths
through the public SwapManager / SwapTensor / SwapTensorSSD APIs.

The SSD path is first validated with a software FakeNVMEBackend so the test
can run without root / SPDK hugepages.  If the script is executed as root, it
also attempts a real NVMe backend smoke test.

Run via:
    ./run_swap_manager_test.sh          # real NVMe path (needs sudo)
    python tests/test_swap_manager_integrated.py   # CPU + fake SSD only
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
import torch
import torch_npu

from swap_manager.swapManager import SwapManager, SwapTensor, SwapTensorSSD
from swap_manager.npu_nvme_backend import NPUNVMEBackend


PCI_ADDR = "0000:83:00.0"
NPU_ID = 0
LIB_PATH = "/home/user8/npu-nvme/install/lib/libnpu_nvme.so"


class FakeNVMEBackend:
    """Software-only NVMe backend for testing SwapTensorSSD lifecycle."""

    def __init__(self):
        self._storage = {}
        self._next_offset = 0
        self.total_bytes = 1024 * 1024 * 1024  # 1 GiB virtual capacity
        self._executor = ThreadPoolExecutor(max_workers=1)

    def _alloc(self, nbytes: int) -> int:
        off = self._next_offset
        self._next_offset += nbytes
        return off

    def write_tensor(self, tensor: torch.Tensor, offset=None):
        nbytes = tensor.numel() * tensor.element_size()
        if offset is None:
            offset = self._alloc(nbytes)
        # Move to CPU for software storage; use clone to own the memory.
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


def check_npu():
    if not torch.npu.is_available():
        raise RuntimeError("NPU not available")


def assert_close(a, b, msg):
    if not torch.allclose(a, b):
        raise AssertionError(f"{msg}: max diff {(a - b).abs().max().item()}")


def _run_swap_cycle(mgr, st, tensor, expected_cpu, path_name: str):
    """Run a full D2X + wait/release + X2D + wait cycle and verify data/autograd."""
    is_ssd = isinstance(st, SwapTensorSSD)
    if is_ssd:
        st.launch_d2s(mgr.prefetch_stream, mgr.event_pool)
        st.wait_d2s_and_release(mgr.prefetch_stream, mgr.event_pool,
                                need_wait=True, do_resize=True)
        assert st.stat == "ssd", f"{path_name}: expected ssd, got {st.stat}"
        st.launch_s2d(mgr.prefetch_stream, mgr.event_pool, flag=True)
        st.wait_s2d_finished(mgr.event_pool, need_wait=True)
    else:
        st.launch_d2h(mgr.prefetch_stream, mgr.event_pool)
        st.wait_d2h_and_release(mgr.prefetch_stream, mgr.event_pool,
                                need_wait=True, do_resize=True)
        assert st.stat == "host", f"{path_name}: expected host, got {st.stat}"
        st.launch_h2d(mgr.prefetch_stream, mgr.event_pool, flag=True)
        st.wait_h2d_finished(mgr.event_pool, need_wait=True)

    assert st.stat == "device", f"{path_name}: expected device, got {st.stat}"
    assert not st._released
    assert_close(tensor.cpu(), expected_cpu, f"{path_name}: data mismatch after restore")

    loss = tensor.sum()
    loss.backward()


def test_cpu_path():
    print("\n[TEST] CPU swap path", flush=True)
    device = torch.device("npu", NPU_ID)
    mgr = SwapManager(device=NPU_ID, enable_logging=False)

    torch.manual_seed(42)
    x = torch.randn(4, 16, device="cpu")
    tensor = x.to(device).requires_grad_(True)
    y = tensor * 2.0

    st = mgr.create_swap_tensor(y, tensor_id=1, module_name="mul", tag="output")
    assert isinstance(st, SwapTensor)

    _run_swap_cycle(mgr, st, y, x * 2.0, "CPU")

    assert tensor.grad is not None
    assert_close(tensor.grad.cpu(), torch.ones_like(x) * 2.0, "CPU: grad mismatch")

    mgr.clear()
    print("[TEST] CPU swap path PASSED", flush=True)


def test_ssd_path_with_fake_backend():
    print("\n[TEST] SSD (fake backend, async mode) swap path", flush=True)
    device = torch.device("npu", NPU_ID)
    fake_backend = FakeNVMEBackend()
    mgr = SwapManager(device=NPU_ID, enable_logging=False, nvme_backend=fake_backend)

    torch.manual_seed(123)
    x = torch.randn(4, 16, device="cpu")
    tensor = x.to(device).requires_grad_(True)
    y = tensor * 3.0

    st = mgr.create_swap_tensor_ssd(y, tensor_id=2, module_name="mul", tag="output")
    assert isinstance(st, SwapTensorSSD)
    assert st.async_mode is True

    _run_swap_cycle(mgr, st, y, x * 3.0, "SSD-fake-async")

    assert tensor.grad is not None
    assert_close(tensor.grad.cpu(), torch.ones_like(x) * 3.0, "SSD-fake-async: grad mismatch")

    mgr.clear()
    fake_backend.cleanup()
    print("[TEST] SSD (fake backend, async mode) swap path PASSED", flush=True)


def test_ssd_sync_path_with_fake_backend():
    print("\n[TEST] SSD (fake backend, sync mode) swap path", flush=True)
    device = torch.device("npu", NPU_ID)
    fake_backend = FakeNVMEBackend()
    mgr = SwapManager(device=NPU_ID, enable_logging=False, nvme_backend=fake_backend,
                      ssd_async_mode=False)

    torch.manual_seed(124)
    x = torch.randn(4, 16, device="cpu")
    tensor = x.to(device).requires_grad_(True)
    y = tensor * 3.5

    st = mgr.create_swap_tensor_ssd(y, tensor_id=2, module_name="mul", tag="output")
    assert isinstance(st, SwapTensorSSD)
    assert st.async_mode is False

    _run_swap_cycle(mgr, st, y, x * 3.5, "SSD-fake-sync")

    assert tensor.grad is not None
    assert_close(tensor.grad.cpu(), torch.ones_like(x) * 3.5, "SSD-fake-sync: grad mismatch")

    mgr.clear()
    fake_backend.cleanup()
    print("[TEST] SSD (fake backend, sync mode) swap path PASSED", flush=True)


def test_ssd_path_with_real_backend():
    print("\n[TEST] SSD (real NVMe) swap path", flush=True)
    device = torch.device("npu", NPU_ID)
    backend = NPUNVMEBackend(
        pci_addr=PCI_ADDR,
        npu_id=NPU_ID,
        lib_path=LIB_PATH,
    )
    try:
        mgr = SwapManager(device=NPU_ID, enable_logging=False, nvme_backend=backend)

        torch.manual_seed(456)
        x = torch.randn(4, 16, device="cpu")
        tensor = x.to(device).requires_grad_(True)
        y = tensor * 4.0

        st = mgr.create_swap_tensor_ssd(y, tensor_id=3, module_name="mul", tag="output")
        assert isinstance(st, SwapTensorSSD)

        _run_swap_cycle(mgr, st, y, x * 4.0, "SSD-real")

        assert tensor.grad is not None
        assert_close(tensor.grad.cpu(), torch.ones_like(x) * 4.0, "SSD-real: grad mismatch")

        mgr.clear()
    finally:
        backend.cleanup()

    print("[TEST] SSD (real NVMe) swap path PASSED", flush=True)


def main():
    check_npu()
    test_cpu_path()
    test_ssd_path_with_fake_backend()
    test_ssd_sync_path_with_fake_backend()

    if os.geteuid() == 0:
        test_ssd_path_with_real_backend()
    else:
        print("\n[INFO] Not running as root; skipping real NVMe backend test.", flush=True)

    print("\n=== ALL SWAP MANAGER INTEGRATED TESTS PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
