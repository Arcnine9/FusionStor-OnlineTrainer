#!/usr/bin/env python3
"""Optimized CPU swap runtime tests: streams, manager API and buffer reuse."""

import torch
import torch_npu

from swap_manager.hook import HookManager
from swap_manager.swapManager import SwapManager


def run_cycle(mgr, tensor, tensor_id):
    st = mgr.create_swap_tensor(tensor, tensor_id, "test", "output")
    assert mgr.launch_d2h(tensor_id)
    assert st.stat == "d2h"
    assert mgr.wait_d2h_and_release(tensor_id, need_wait=True, do_resize=True)
    mgr._finish_release(st)
    assert st.stat == "host" and st._released
    assert mgr.launch_h2d(tensor_id)
    mgr.wait_h2d_finished(tensor_id, need_wait=True)
    torch.npu.synchronize()
    assert st.stat == "device"
    return st


def main():
    torch.npu.set_device(0)
    mgr = SwapManager(device=0, parallel_streams=True, cache_host_buffers=True)
    assert mgr.d2h_stream is not mgr.h2d_stream

    torch.manual_seed(7)
    x = torch.randn(512, 512, device="npu:0", requires_grad=True)
    expected = (x.detach() * 3).cpu()
    y = x * 3
    st = run_cycle(mgr, y, 11)
    buffer_ptr = st.cpu_buffer.data_ptr()
    assert torch.allclose(y.cpu(), expected)
    y.sum().backward()
    assert torch.allclose(x.grad.cpu(), torch.full_like(x.cpu(), 3.0))

    # Offline tensor_id 与 Python id 不同，输入归属必须通过当前对象判断。
    input_ids = {id(y)}
    assert mgr._swap_tensors[11].tensor is y
    hm = HookManager.__new__(HookManager)
    hm.swap_manager = mgr
    assert hm._is_module_input(11, input_ids)
    assert not hm._is_module_input(12, input_ids)

    mgr.clear()
    assert st.cpu_buffer is None
    assert mgr.get_stats()["host_buffer_pool"]["cached_buffers"] == 1

    # 下一 batch 同 shape 应命中原 pinned buffer，而不是重新分配。
    x2 = torch.randn(512, 512, device="npu:0", requires_grad=True)
    expected2 = (x2.detach() * 2).cpu()
    y2 = x2 * 2
    st2 = run_cycle(mgr, y2, 12)
    assert st2.cpu_buffer.data_ptr() == buffer_ptr
    assert torch.allclose(y2.cpu(), expected2)
    stats = mgr.get_stats()["host_buffer_pool"]
    assert stats["hits"] == 1 and stats["misses"] == 1
    mgr.clear()

    # 可配置回退到单流，保持旧行为用于 A/B 测试。
    single = SwapManager(device=0, parallel_streams=False, cache_host_buffers=False)
    assert single.d2h_stream is single.h2d_stream
    single.clear()
    print("=== OPTIMIZED SWAP MANAGER TESTS PASSED ===")


if __name__ == "__main__":
    main()
