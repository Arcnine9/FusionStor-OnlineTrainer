#!/usr/bin/env python3
"""
SSD 异步迁移语义测试。

验证点：
1. ssd_async_mode=True 时，launch_d2s / launch_s2d 立即返回，不阻塞前台 NPU 计算；
2. wait_d2s_and_release / wait_s2d_finished 是实际的同步点；
3. 迁移前后数据保持一致；
4. ssd_async_mode=False 时，launch_d2s / launch_s2d 内部同步完成。
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import torch
import torch_npu

from swap_manager.swapManager import SwapManager, SwapTensorSSD
from swap_manager.npu_nvme_backend import NPUNVMEBackend


NPU_ID = 0


class SlowFakeNVMEBackend:
    """
    模拟有一定耗时的 NVMe backend，方便观察异步效果。
    写/读操作在独立线程中执行，并 sleep 固定毫秒数。
    """

    def __init__(self, delay_ms: float = 50.0):
        self._storage = {}
        self._next_offset = 0
        self.total_bytes = 1024 * 1024 * 1024
        self.delay_ms = delay_ms
        self._executor = ThreadPoolExecutor(max_workers=1)

    def _alloc(self, nbytes: int) -> int:
        off = self._next_offset
        self._next_offset += nbytes
        return off

    def _write(self, tensor: torch.Tensor, offset):
        time.sleep(self.delay_ms / 1000.0)
        nbytes = tensor.numel() * tensor.element_size()
        if offset is None:
            offset = self._alloc(nbytes)
        self._storage[offset] = tensor.detach().cpu().clone()
        return offset

    def _read(self, tensor: torch.Tensor, offset: int):
        time.sleep(self.delay_ms / 1000.0)
        src = self._storage[offset]
        tensor.copy_(src.to(tensor.device))

    def write_tensor(self, tensor: torch.Tensor, offset=None):
        return self._write(tensor, offset)

    def read_tensor(self, tensor: torch.Tensor, offset: int):
        self._read(tensor, offset)

    def write_tensor_async(self, tensor: torch.Tensor, offset=None, wait_event=None):
        return self._executor.submit(self._write, tensor, offset)

    def read_tensor_async(self, tensor: torch.Tensor, offset: int, wait_event=None):
        return self._executor.submit(self._read, tensor, offset)

    def cleanup(self):
        self._executor.shutdown(wait=True)
        self._storage.clear()


def assert_close(a, b, msg):
    if not torch.allclose(a, b):
        raise AssertionError(f"{msg}: max diff {(a - b).abs().max().item()}")


def test_async_launch_non_blocking():
    """验证 async 模式下 launch_d2s / launch_s2d 不阻塞前台。"""
    print("\n[TEST] async launch non-blocking", flush=True)
    device = torch.device("npu", NPU_ID)
    backend = SlowFakeNVMEBackend(delay_ms=200.0)
    mgr = SwapManager(device=NPU_ID, nvme_backend=backend, ssd_async_mode=True)

    torch.manual_seed(2026)
    x = torch.randn(256, 256, device="cpu")
    tensor = x.to(device).requires_grad_(True)
    y = tensor * 2.0

    st = mgr.create_swap_tensor_ssd(y, tensor_id=10, module_name="mul", tag="output")
    assert st.async_mode is True

    # launch_d2s 应该立即返回（< 50 ms 视为不阻塞）
    t0 = time.perf_counter()
    st.launch_d2s(mgr.prefetch_stream, mgr.event_pool)
    launch_d2s_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[TEST] launch_d2s returned in {launch_d2s_elapsed_ms:.2f} ms", flush=True)
    assert launch_d2s_elapsed_ms < 50.0, "launch_d2s blocked too long"
    assert st.stat == "d2s"
    assert st._d2s_future is not None

    # 前台执行一段与 y 无关的 NPU 计算，验证 launch_d2s 没有阻塞 NPU 提交
    side = torch.randn(256, 256, device=device)
    for _ in range(5):
        side = side * 1.01
    _ = side.sum().item()  # 强制同步，确保 NPU 计算确实执行了

    # wait 是真正的同步点，应该耗时 ~200 ms
    t0 = time.perf_counter()
    st.wait_d2s_and_release(mgr.prefetch_stream, mgr.event_pool, need_wait=True, do_resize=True)
    wait_d2s_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[TEST] wait_d2s_and_release took {wait_d2s_elapsed_ms:.2f} ms", flush=True)
    assert wait_d2s_elapsed_ms >= 150.0, "wait_d2s did not actually wait"
    assert st.stat == "ssd"
    assert st.ssd_offset is not None

    # 恢复并验证数据
    t0 = time.perf_counter()
    st.launch_s2d(mgr.prefetch_stream, mgr.event_pool, flag=True)
    launch_s2d_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[TEST] launch_s2d returned in {launch_s2d_elapsed_ms:.2f} ms", flush=True)
    assert launch_s2d_elapsed_ms < 50.0, "launch_s2d blocked too long"
    assert st.stat == "s2d"
    assert st._s2d_future is not None

    t0 = time.perf_counter()
    st.wait_s2d_finished(mgr.event_pool, need_wait=True)
    wait_s2d_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[TEST] wait_s2d_finished took {wait_s2d_elapsed_ms:.2f} ms", flush=True)
    assert wait_s2d_elapsed_ms >= 150.0, "wait_s2d did not actually wait"
    assert st.stat == "device"

    assert_close(y.cpu(), x * 2.0, "SSD async: data mismatch after restore")

    loss = y.sum()
    loss.backward()
    assert tensor.grad is not None
    assert_close(tensor.grad.cpu(), torch.ones_like(x) * 2.0, "SSD async: grad mismatch")

    mgr.clear()
    backend.cleanup()
    print("[TEST] async launch non-blocking PASSED", flush=True)


def test_sync_launch_blocking():
    """验证 sync 模式下 launch_d2s / launch_s2d 内部完成，是阻塞的。"""
    print("\n[TEST] sync launch blocking", flush=True)
    device = torch.device("npu", NPU_ID)
    backend = SlowFakeNVMEBackend(delay_ms=100.0)
    mgr = SwapManager(device=NPU_ID, nvme_backend=backend, ssd_async_mode=False)

    torch.manual_seed(2027)
    x = torch.randn(256, 256, device="cpu")
    tensor = x.to(device).requires_grad_(True)
    y = tensor * 3.0

    st = mgr.create_swap_tensor_ssd(y, tensor_id=11, module_name="mul", tag="output")
    assert st.async_mode is False

    t0 = time.perf_counter()
    st.launch_d2s(mgr.prefetch_stream, mgr.event_pool)
    launch_d2s_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[TEST] sync launch_d2s took {launch_d2s_elapsed_ms:.2f} ms", flush=True)
    assert launch_d2s_elapsed_ms >= 80.0, "sync launch_d2s should block until write done"
    assert st.stat == "d2s"
    assert st.ssd_offset is not None

    # sync 模式下 wait 几乎不耗时，因为 launch 已经完成
    t0 = time.perf_counter()
    st.wait_d2s_and_release(mgr.prefetch_stream, mgr.event_pool, need_wait=True, do_resize=True)
    wait_d2s_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[TEST] sync wait_d2s took {wait_d2s_elapsed_ms:.2f} ms", flush=True)
    assert wait_d2s_elapsed_ms < 20.0, "sync wait_d2s should be fast"
    assert st.stat == "ssd"

    st.launch_s2d(mgr.prefetch_stream, mgr.event_pool, flag=True)
    assert st.stat == "s2d"
    st.wait_s2d_finished(mgr.event_pool, need_wait=True)
    assert st.stat == "device"

    assert_close(y.cpu(), x * 3.0, "SSD sync: data mismatch after restore")

    loss = y.sum()
    loss.backward()
    assert_close(tensor.grad.cpu(), torch.ones_like(x) * 3.0, "SSD sync: grad mismatch")

    mgr.clear()
    backend.cleanup()
    print("[TEST] sync launch blocking PASSED", flush=True)


def main():
    if not torch.npu.is_available():
        raise RuntimeError("NPU not available")

    test_async_launch_non_blocking()
    test_sync_launch_blocking()
    print("\n=== SSD ASYNC/SYNC SEMANTIC TESTS PASSED ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
