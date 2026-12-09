# swap_manager: FusionStore tensor swapping implementation
# 支持两种 Hook 方案：
# 1. Module Hook（推荐）：通过 register_forward_hook/backward_hook
# 2. Saved Tensors Hook：通过 torch.autograd.graph.saved_tensors_hooks

from .swapManager import SwapManager, SwapTensor, EventPool, PinnedBufferPool
from .hook import HookManager
from .hook_debug import HookManagerDebug  # 调试版本（同步等待）
from .npu_nvme_backend import NPUNVMEBackend  # NPU-NVMe SPDK 直通后端

__all__ = [
    'SwapManager',
    'SwapTensor',
    'EventPool',
    'PinnedBufferPool',
    'HookManager',
    'HookManagerDebug',
]
