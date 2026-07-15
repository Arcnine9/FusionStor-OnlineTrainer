#!/usr/bin/env python3
"""
真实 NVMe 上的 SSD 异步迁移测试（带步骤计时诊断）。
"""

import os
import sys
import time
import torch
import torch_npu

from swap_manager.swapManager import SwapManager, SwapTensorSSD
from swap_manager.npu_nvme_backend import NPUNVMEBackend


PCI_ADDR = "0000:83:00.0"
NPU_ID = 0
LIB_PATH = "/home/user8/npu-nvme/install/lib/libnpu_nvme.so"
TENSOR_MBYTES = 256
FUTURE_TIMEOUT = 60.0


def _tic(label: str):
    print(f"[TEST] >>> {label} ...", flush=True)
    return time.perf_counter()


def _toc(t0, label: str):
    print(f"[TEST] <<< {label} done in {(time.perf_counter() - t0) * 1000.0:.2f} ms", flush=True)


def assert_close(a, b, msg):
    if not torch.allclose(a, b):
        raise AssertionError(f"{msg}: max diff {(a - b).abs().max().item()}")


def _busy_npu_work(device, niter: int = 5):
    side = torch.randn(1024, 1024, device=device)
    for _ in range(niter):
        side = side * 1.01
    return side.sum().item()


def _wait_future_with_diag(future, timeout: float, label: str):
    t0 = time.perf_counter()
    deadline = t0 + timeout
    poll_interval = 0.05
    printed = False
    while time.perf_counter() < deadline:
        done = future.done()
        if done:
            elapsed = time.perf_counter() - t0
            print(f"[TEST] {label} future became done after {elapsed:.2f} s", flush=True)
            return future.result()
        if not printed:
            print(f"[TEST] {label} future still running ({time.perf_counter() - t0:.2f} s)...", flush=True)
            printed = True
        time.sleep(poll_interval)
    elapsed = time.perf_counter() - t0
    raise TimeoutError(f"{label} future did not complete within {timeout} s (waited {elapsed:.2f} s)")


def main():
    if not torch.npu.is_available():
        raise RuntimeError("NPU not available")
    if os.geteuid() != 0:
        print("[WARN] This test must be run as root (sudo) for SPDK hugepages.", flush=True)

    device = torch.device("npu", NPU_ID)
    backend = NPUNVMEBackend(
        pci_addr=PCI_ADDR,
        npu_id=NPU_ID,
        lib_path=LIB_PATH,
    )
    try:
        numel = (TENSOR_MBYTES * 1024 * 1024) // 4
        print(f"\n[TEST] Tensor size: {TENSOR_MBYTES} MiB ({numel} float32)", flush=True)

        # Warm up: absorb one-time Ascend init / kernel compilation costs so
        # they don't pollute the measured baseline or async path.
        t = _tic("Warmup: small NPU ops")
        _warm = torch.randn(1024, 1024, device=device)
        _warm = _warm * 2.0
        torch.npu.synchronize()
        _warm_ref = _warm.detach().cpu().clone()
        del _warm, _warm_ref
        torch.npu.empty_cache()
        _toc(t, "Warmup")

        # Sync baseline
        t = _tic("Sync baseline: create sync_t on NPU")
        sync_t = torch.randn(numel, device=device)
        _toc(t, "create sync_t")

        t = _tic("Sync baseline: copy sync_t to CPU")
        sync_ref = sync_t.detach().cpu().clone()
        _toc(t, "copy sync_t to CPU")

        t = _tic("Sync baseline: write_tensor")
        sync_off = backend.write_tensor(sync_t)
        _toc(t, "sync write")
        print(f"[TEST] sync offset={sync_off}", flush=True)

        t = _tic("Sync baseline: zero_ + read_tensor")
        sync_t.zero_()
        backend.read_tensor(sync_t, sync_off)
        _toc(t, "sync read")

        assert_close(sync_t.cpu(), sync_ref, "Sync baseline: data mismatch")
        print("[TEST] Sync baseline PASSED", flush=True)

        # Explicitly free sync baseline memory before async test
        del sync_t, sync_ref
        t = _tic("NPU empty_cache after sync baseline")
        torch.npu.empty_cache()
        _toc(t, "NPU empty_cache")

        # Async test setup with step timing
        t = _tic("Create SwapManager")
        mgr = SwapManager(
            device=NPU_ID,
            nvme_backend=backend,
            ssd_async_mode=True,
            enable_logging=False,
        )
        _toc(t, "Create SwapManager")

        # Build the async tensor directly on NPU.  In this environment
        # CPU-side torch.randn has been observed to take 10+ s for 256 MiB,
        # which would mask the SSD swap timings we actually want to measure.
        t = _tic("Generate NPU tensor x")
        torch.manual_seed(42)
        tensor = torch.randn(numel, device=device, requires_grad=True)
        x_ref = tensor.detach().cpu().clone()
        _toc(t, "Generate NPU tensor x")

        t = _tic("Compute y = tensor * 2.0")
        y = tensor * 2.0
        _toc(t, "Compute y")

        t = _tic("Create SwapTensorSSD")
        st = mgr.create_swap_tensor_ssd(y, tensor_id=1, module_name="scale", tag="output")
        _toc(t, "Create SwapTensorSSD")

        assert isinstance(st, SwapTensorSSD)
        assert st.async_mode is True

        # D2S
        print("\n[TEST] Starting async D2S...", flush=True)
        t0 = time.perf_counter()
        st.launch_d2s(mgr.prefetch_stream, mgr.event_pool)
        launch_d2s_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[TEST] launch_d2s returned in {launch_d2s_ms:.2f} ms", flush=True)
        print(f"[TEST] _d2s_future.done() right after launch: {st._d2s_future.done()}", flush=True)

        _busy_npu_work(device, niter=10)

        print("[TEST] Waiting for D2S future...", flush=True)
        t0 = time.perf_counter()
        st.ssd_offset = _wait_future_with_diag(st._d2s_future, FUTURE_TIMEOUT, "D2S")
        st._d2s_future = None
        wait_d2s_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[TEST] D2S future finished after {wait_d2s_ms:.2f} ms, offset={st.ssd_offset}", flush=True)

        assert st.stat == "d2s"
        assert st.ssd_offset is not None

        if st.tensor.data.untyped_storage().size() > 0:
            st.tensor.data.untyped_storage().resize_(0)
            st._released = True
        st.stat = "ssd"

        # S2D
        print("\n[TEST] Starting async S2D...", flush=True)
        t0 = time.perf_counter()
        st.launch_s2d(mgr.prefetch_stream, mgr.event_pool, flag=True)
        launch_s2d_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[TEST] launch_s2d returned in {launch_s2d_ms:.2f} ms", flush=True)
        print(f"[TEST] _s2d_future.done() right after launch: {st._s2d_future.done()}", flush=True)

        _busy_npu_work(device, niter=10)

        print("[TEST] Waiting for S2D future...", flush=True)
        t0 = time.perf_counter()
        _wait_future_with_diag(st._s2d_future, FUTURE_TIMEOUT, "S2D")
        st._s2d_future = None
        wait_s2d_ms = (time.perf_counter() - t0) * 1000.0
        print(f"[TEST] S2D future finished after {wait_s2d_ms:.2f} ms", flush=True)
        st.stat = "device"

        # Correctness
        assert_close(y.cpu(), x_ref * 2.0, "Real NVMe async: data mismatch after restore")
        loss = y.sum()
        loss.backward()
        assert tensor.grad is not None
        assert_close(tensor.grad.cpu(), torch.ones_like(x_ref) * 2.0,
                     "Real NVMe async: grad mismatch")

        mgr.clear()
        print("\n=== REAL NVMe SSD ASYNC TEST PASSED ===", flush=True)
        return 0
    finally:
        backend.cleanup()


if __name__ == "__main__":
    sys.exit(main())
