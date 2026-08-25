# Smoke test: 将 MindSpeed SmartSwap 移植来的 VMM C++ allocator
# 通过 NPUPluggableAllocator 装入 torch_npu，验证分配/释放/计算/stats 路径。
# 运行: /usr/bin/python3.9 test_vmm_allocator_smoke.py
import ctypes
import os
import sys

import torch
import torch_npu  # noqa: F401
from torch_npu.npu.memory import NPUPluggableAllocator, change_current_allocator

SO_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "csrc", "npu_vmm_alloc", "libnpu_vmm_alloc.so",
)


def main():
    assert os.path.exists(SO_PATH), f"{SO_PATH} not found, run build.sh first"

    # 1. 装入 pluggable allocator
    new_alloc = NPUPluggableAllocator(SO_PATH, "gmlake_malloc", "gmlake_free")
    change_current_allocator(new_alloc)
    print("[OK] change_current_allocator done")

    # 2. wire 七个 fn 指针
    lib = ctypes.CDLL(SO_PATH)
    for name, setter in [
        ("gmlake_init", "set_init_fn"),
        ("gmlake_empty_cache", "set_reset_fn"),
        ("gmlake_memory_fraction", "set_memory_fraction_fn"),
        ("gmlake_get_device_stats", "set_get_device_stats_fn"),
        ("gmlake_reset_peak_stats", "set_reset_peak_status_fn"),
        ("gmlake_record_stream", "set_record_stream_fn"),
        ("gmlake_erase_stream", "set_erase_stream_fn"),
    ]:
        fn_addr = ctypes.cast(getattr(lib, name), ctypes.c_void_p).value
        getattr(new_alloc.allocator(), setter)(fn_addr)
    print("[OK] init/empty_cache/fraction/stats/reset_peak/record_stream/erase_stream wired")

    torch.npu.set_device(0)
    torch.manual_seed(42)

    # 3. 不同大小的分配/释放：<1MB、>2MB、>20MB
    small = [torch.randn(64, 64, device="npu") for _ in range(16)]          # 16 KiB < 1 MB
    mid = [torch.randn(1024, 1024, device="npu") for _ in range(4)]         # 4 MB > 2 MB
    large = [torch.empty(8, 1024, 1024, device="npu") for _ in range(2)]    # 32 MB > 20 MB
    del small, mid, large
    print("[OK] mixed-size alloc/free done")

    # 4. 512x512 matmul 与 CPU 对比
    x_cpu = torch.randn(512, 512)
    y_cpu = torch.randn(512, 512)
    z = torch.matmul(x_cpu.npu(), y_cpu.npu()).cpu()
    ref = torch.matmul(x_cpu, y_cpu)
    max_err = (z - ref).abs().max().item()
    print(f"[INFO] matmul max_err={max_err:.3e}")
    assert max_err < 1e-3, "compute result mismatch under VMM allocator"

    # 5. 1 GiB tensor 填值求和校验
    big = torch.empty(256, 1024, 1024, device="npu")  # 1 GiB
    big.fill_(1.0)
    assert abs(big.sum().item() - big.numel()) < 1.0
    del big
    torch.npu.synchronize()
    print("[OK] 1GiB fill/sum verified")

    # 6. stats 路径（get_device_stats 已 wire）
    stats = torch_npu.npu.memory_stats(0)
    print(f"[INFO] memory_stats: allocated={stats['allocated_bytes.all.current']}, "
          f"reserved={stats['reserved_bytes.all.current']}")

    print("[PASS] VMM allocator smoke test passed")


if __name__ == "__main__":
    sys.exit(main())
