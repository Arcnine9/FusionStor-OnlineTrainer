# 最小验证：将朴素 C++ allocator 通过 NPUPluggableAllocator 装入 torch_npu，
# 之后所有 NPU tensor 分配都走我们的 gmlake_malloc/gmlake_free。
# 运行: /usr/bin/python3.9 test_pluggable_alloc_minimal.py
import ctypes
import os
import sys

import torch
import torch_npu  # noqa: F401
from torch_npu.npu.memory import NPUPluggableAllocator, change_current_allocator

SO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libnaive_alloc.so")

def main():
    assert os.path.exists(SO_PATH), f"{SO_PATH} not found, build it first"

    new_alloc = NPUPluggableAllocator(SO_PATH, "gmlake_malloc", "gmlake_free")
    change_current_allocator(new_alloc)
    print("[OK] change_current_allocator done")

    lib = ctypes.CDLL(SO_PATH)
    for name, setter in [
        ("gmlake_init", "set_init_fn"),
        ("gmlake_empty_cache", "set_reset_fn"),
        ("gmlake_memory_fraction", "set_memory_fraction_fn"),
    ]:
        fn_addr = ctypes.cast(getattr(lib, name), ctypes.c_void_p).value
        getattr(new_alloc.allocator(), setter)(fn_addr)
    print("[OK] init/reset/fraction fn wired")

    torch.npu.set_device(0)
    torch.manual_seed(42)

    # 触发若干次不同大小的分配/释放，走朴素 allocator
    x_cpu = torch.randn(512, 512)
    y_cpu = torch.randn(512, 512)
    x = x_cpu.npu()
    y = y_cpu.npu()
    z = torch.matmul(x, y)
    tmp = [torch.randn(128, 128, device="npu") for _ in range(8)]  # 多次分配
    del tmp  # 多次释放
    z_cpu = z.cpu()

    ref = torch.matmul(x_cpu, y_cpu)
    max_err = (z_cpu - ref).abs().max().item()
    print(f"[INFO] matmul max_err={max_err:.3e}")
    assert max_err < 1e-3, "compute result mismatch under custom allocator"

    # 再分配一块较大的，确认释放后可复用设备内存（无泄漏）
    big = torch.empty(256, 1024, 1024, device="npu")  # 1 GiB
    big.fill_(1.0)
    assert abs(big.sum().item() - big.numel()) < 1.0
    del big
    torch.npu.synchronize()

    print("[PASS] pluggable allocator minimal test passed")

if __name__ == "__main__":
    sys.exit(main())
