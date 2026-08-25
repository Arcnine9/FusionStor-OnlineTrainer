# 机制验证：大块不拆分效应
# 申请 675MB -> 释放 -> 申请 300MB。
# stock: 675MB 段被拆成 300(active) + 376(inactive split)
# VMM:   675MB 块整塊激活（不拆分），active_bytes = 675MB
import os
import sys

import torch
import torch_npu  # noqa: F401

if "--vmm" in sys.argv:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from swap_manager.vmm_allocator import install_vmm_allocator
    install_vmm_allocator()

torch.npu.set_device(0)
MB = 1024 * 1024

def make(mb):
    t = torch.empty(int(mb * MB // 4), dtype=torch.float32, device="npu")
    t.fill_(1.0)
    return t

def show(tag):
    st = torch.npu.memory_stats()
    alloc = st["allocated_bytes.all.current"] / MB
    active = st["active_bytes.all.current"] / MB
    reserv = st["reserved_bytes.all.current"] / MB
    inact = st["inactive_split_bytes.all.current"] / MB
    print(f"  [{tag}] allocated={alloc:7.1f}  active={active:7.1f}  "
          f"reserved={reserv:7.1f}  inactive_split={inact:7.1f} (MB)")

print(f"=== allocator: {'VMM' if '--vmm' in sys.argv else 'stock'} ===")
a = make(675)
show("675MB 分配后")
del a
torch.npu.synchronize()
show("675MB 释放后")
b = make(300)
show("再申请 300MB 后")
c = make(300)
show("再申请第二个 300MB 后")
