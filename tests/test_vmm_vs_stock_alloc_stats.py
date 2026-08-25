# 对照实验：stock NPUCachingAllocator vs VMM allocator 的
# memory_allocated / memory_reserved 统计差异。
# 用法:
#   /usr/bin/python3.9 test_vmm_vs_stock_alloc_stats.py          # stock
#   /usr/bin/python3.9 test_vmm_vs_stock_alloc_stats.py --vmm    # VMM
import argparse
import os
import sys

import torch
import torch_npu  # noqa: F401

parser = argparse.ArgumentParser()
parser.add_argument("--vmm", action="store_true")
args = parser.parse_args()

if args.vmm:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from swap_manager.vmm_allocator import install_vmm_allocator
    install_vmm_allocator()

torch.npu.set_device(0)

MB = 1024 * 1024

def stats(tag):
    alloc = torch.npu.memory_allocated() / MB
    reserv = torch.npu.memory_reserved() / MB
    print(f"  [{tag}] allocated={alloc:8.1f} MB  reserved={reserv:8.1f} MB")
    return alloc, reserv

def make(mb):
    t = torch.empty(int(mb * MB // 4), dtype=torch.float32, device="npu")
    t.fill_(1.0)
    return t

print(f"=== allocator: {'VMM' if args.vmm else 'stock'} ===")
torch.npu.reset_peak_memory_stats()
stats("init")

# 模拟训练激活的尺寸分布（Inception bs=128 的典型量级）
sizes = [675, 348, 194, 472, 90, 45, 12, 5, 2, 0.5]
tensors = []
for rnd in range(3):
    for s in sizes:
        tensors.append(make(s))
stats("phase1: 3x10 块分配后")

# 释放其中约一半（隔一个释放，制造空洞）
victims = tensors[::2]
tensors = tensors[1::2]
del victims
torch.npu.synchronize()
stats("phase2: 隔块释放后")

# 再申请一批中等块（考验空闲块复用策略）
extra = [make(s) for s in [200, 120, 60, 30, 8, 3]]
stats("phase3: 再分配 6 块后")

del tensors, extra
torch.npu.synchronize()
stats("phase4: 全部释放后（未 empty_cache）")

torch.npu.empty_cache()
stats("phase5: empty_cache 后")

peak_alloc = torch.npu.max_memory_allocated() / MB
peak_reserv = torch.npu.max_memory_reserved() / MB
print(f"  [PEAK] allocated={peak_alloc:.1f} MB  reserved={peak_reserv:.1f} MB")
