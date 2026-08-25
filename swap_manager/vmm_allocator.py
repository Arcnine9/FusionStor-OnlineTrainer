# VMM allocator 安装器
#
# 将 csrc/npu_vmm_alloc/libnpu_vmm_alloc.so（移植自 MindSpeed SmartSwap 的
# VMM pluggable allocator）通过 torch_npu 的 NPUPluggableAllocator 机制
# 装入，替换默认 NPUCachingAllocator。
#
# 核心收益：allocator 内部以 2MB 物理 chunk 为单位管理显存，大额分配
# 找不到连续块时可通过 VMM 重映射把零散物理 chunk 拼成连续虚拟地址
# （stitch/fuse），从根上消除 first_fit 碎片导致的 OOM。
#
# 注意：必须在任何 NPU tensor 分配之前调用（进程启动早期）。
import ctypes
import os

import torch_npu
from torch_npu.npu.memory import NPUPluggableAllocator, change_current_allocator

_DEFAULT_SO = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "csrc", "npu_vmm_alloc", "libnpu_vmm_alloc.so",
)

_installed = False


def install_vmm_allocator(so_path=None):
    """装入 VMM allocator。重复调用是安全的（幂等）。"""
    global _installed
    if _installed:
        print("[VMM-ALLOC] already installed, skip")
        return

    so_path = so_path or _DEFAULT_SO
    if not os.path.exists(so_path):
        raise FileNotFoundError(
            f"[VMM-ALLOC] {so_path} 不存在，请先在 csrc/npu_vmm_alloc 下执行 bash build.sh"
        )

    new_alloc = NPUPluggableAllocator(so_path, "gmlake_malloc", "gmlake_free")
    change_current_allocator(new_alloc)

    lib = ctypes.CDLL(so_path)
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

    _installed = True
    print(f"[VMM-ALLOC] VMM allocator installed from {so_path}")


def vmm_allocator_installed():
    return _installed
