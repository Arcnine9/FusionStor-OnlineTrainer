# swapManager.py: 基于 MindSpeed 机制的显存交换管理器
# 核心设计（完全对齐 MindSpeed）:
# 1. pack_hook 返回 SwapTensor 对象（不是 Handle，不是 view）
# 2. pre_forward_hook 中等待 D2H 完成并释放显存（storage().resize_(0)）
# 3. post_backward_hook 中启动 H2D 预取
# 4. unpack_hook 中等待 H2D 完成并返回原始 tensor

import torch
import torch_npu
from typing import Dict, Optional, List, Set
import threading


class EventPool:
    """事件池，用于复用 NPU Event"""
    def __init__(self, num_events=64, device=None):
        if device is None:
            device = torch_npu.npu.current_device()
        self.device = device
        self.pool = []
        with torch.npu.device(device):
            for _ in range(num_events):
                self.pool.append(torch_npu.npu.Event(enable_timing=False))
        self.idx = 0

    def acquire(self):
        evt = self.pool[self.idx]
        self.idx = (self.idx + 1) % len(self.pool)
        return evt

    def release(self, evt):
        pass


class SwapTensor:
    """
    管理单个 tensor 的 swap 生命周期
    会被 pack_hook 返回，由 Autograd 保存
    """
    def __init__(self, tensor: torch.Tensor, tensor_id: int, module_name: str, tag: str):
        self.tensor_id = tensor_id
        self.module_name = module_name
        self.tag = tag
        
        # 保存原始 tensor 的引用（Autograd 不会直接访问这个）
        self.tensor = tensor
        
        # 保存元数据
        self.shape = list(tensor.shape)
        self.stride = list(tensor.stride())
        self.dtype = tensor.dtype
        self.device = tensor.device
        self.storage_size = tensor.storage().size()
        self.is_slice_tensor = tensor.storage().size() != tensor.numel()
        
        # CPU 缓冲区（pinned memory）
        if self.is_slice_tensor:
            self.tensor_cpu = torch.empty(
                tensor.shape, dtype=tensor.dtype, 
                device="cpu", pin_memory=True
            )
        else:
            self.tensor_cpu = torch.empty(
                self.storage_size, dtype=tensor.dtype, 
                device="cpu", pin_memory=True
            ).view(tensor.shape)
        
        # 状态管理: device -> d2h -> host -> h2d -> device
        self.stat = "device"
        self.d2h_event: Optional[torch_npu.npu.Event] = None
        self.h2d_event: Optional[torch_npu.npu.Event] = None
        self.stream: Optional[torch_npu.npu.Stream] = None
        
        # 标记
        self.first_tensor = False
        self.last_tensor = False
    
    def launch_d2h(self, stream: torch_npu.npu.Stream, event_pool: EventPool):
        """
        启动 D2H：将 tensor 数据异步复制到 CPU
        此时不释放显存，只启动拷贝
        """
        if self.stat != "device":
            return
        
        # 记录当前 compute stream 的事件
        forward_event = torch_npu.npu.Event()
        forward_event.record(torch.npu.current_stream())
        
        with torch.no_grad():
            with torch_npu.npu.stream(stream):
                stream.wait_event(forward_event)
                
                if self.is_slice_tensor:
                    self.tensor_cpu.copy_(self.tensor, non_blocking=True)
                else:
                    self.tensor_cpu.storage().copy_(
                        self.tensor.storage(), non_blocking=True
                    )
                
                # 记录 D2H 完成事件
                self.d2h_event = event_pool.acquire()
                self.d2h_event.record(stream)
        
        self.stream = stream
        self.stat = "d2h"
    
    def wait_d2h_and_release(self, need_wait: bool = True):
        """
        等待 D2H 完成并释放显存
        在 pre_forward_hook 中调用
        
        使用 storage().resize_(0) 只释放显存，不改变 tensor 的 view 元数据
        """
        if self.stat != "d2h":
            return
        
        if need_wait and self.d2h_event is not None:
            torch.npu.current_stream().wait_event(self.d2h_event)
        
        # 只 resize storage，不改变 tensor 的 shape/stride
        with torch.no_grad():
            self.tensor.storage().resize_(0)
        
        self.stat = "host"
    
    def launch_h2d(self, stream: torch_npu.npu.Stream, event_pool: EventPool, flag: bool = True):
        """
        启动 H2D：恢复显存并从 CPU 复制数据
        在 post_backward_hook 中调用
        
        flag: 是否执行 resize（MindSpeed 的 slice tensor 优化）
        """
        if self.stat != "host":
            return
        
        with torch.no_grad():
            if flag:
                self.tensor.storage().resize_(self.storage_size)
            
            # 记录当前 compute stream 的事件
            backward_event = torch_npu.npu.Event()
            backward_event.record(torch.npu.current_stream())
            
            with torch_npu.npu.stream(stream):
                stream.wait_event(backward_event)
                
                if self.is_slice_tensor:
                    self.tensor.copy_(self.tensor_cpu, non_blocking=True)
                else:
                    self.tensor.storage().copy_(self.tensor_cpu.storage(), non_blocking=True)
                
                self.h2d_event = event_pool.acquire()
                self.h2d_event.record(stream)
        
        self.stream = stream
        self.stat = "h2d"
    
    def wait_h2d_finished(self, need_wait: bool = True):
        """
        等待 H2D 完成
        在 unpack_hook 中调用
        """
        if self.stat != "h2d":
            return
        
        if need_wait and self.h2d_event is not None:
            torch.npu.current_stream().wait_event(self.h2d_event)
        
        self.stat = "device"
    
    def get_tensor(self) -> torch.Tensor:
        """返回原始 tensor"""
        return self.tensor
    
    def cleanup(self):
        """清理资源"""
        self.tensor_cpu = None
        self.d2h_event = None
        self.h2d_event = None


class SwapManager:
    """
    管理所有 tensor 的 swap 操作
    """
    def __init__(self, device=None, num_events: int = 64, verbose: bool = False):
        if device is None:
            self.device = torch_npu.npu.current_device()
        else:
            self.device = device if isinstance(device, int) else device.index
        
        self.verbose = verbose
        self.swap_tensors: Dict[int, SwapTensor] = {}
        
        with torch.npu.device(self.device):
            self.event_pool = EventPool(num_events=num_events, device=self.device)
            self.prefetch_stream = torch_npu.npu.Stream(device=self.device)
        
        # 统计信息
        self._stats = {
            "total_swapped": 0,
            "d2h_launched": 0,
            "d2h_released": 0,
            "h2d_launched": 0,
            "h2d_waited": 0,
        }
        self._lock = threading.Lock()
        
        # 用于跟踪当前 batch 中需要 sync 的 tensor
        self._pending_sync: Set[int] = set()
    
    def create_swap_tensor(self, tensor: torch.Tensor, tensor_id: int, 
                          module_name: str, tag: str) -> SwapTensor:
        """创建新的 SwapTensor"""
        st = SwapTensor(tensor, tensor_id, module_name, tag)
        with self._lock:
            self.swap_tensors[tensor_id] = st
            self._stats["total_swapped"] += 1
        return st
    
    def get_swap_tensor(self, tensor_id: int) -> Optional[SwapTensor]:
        """获取 SwapTensor"""
        return self.swap_tensors.get(tensor_id)
    
    def launch_d2h(self, tensor_id: int):
        """启动指定 tensor 的 D2H"""
        st = self.swap_tensors.get(tensor_id)
        if st is None:
            return
        st.launch_d2h(self.prefetch_stream, self.event_pool)
        with self._lock:
            self._stats["d2h_launched"] += 1
            self._pending_sync.add(tensor_id)
    
    def sync_d2h_for_module(self, module_name: str, need_wait: bool = True):
        """
        等待指定模块的所有 tensor 的 D2H 完成并释放显存
        在 pre_forward_hook 中调用
        """
        tensors_to_sync = []
        with self._lock:
            for tid in list(self._pending_sync):
                st = self.swap_tensors.get(tid)
                if st and st.module_name == module_name:
                    tensors_to_sync.append(tid)
        
        for tid in tensors_to_sync:
            st = self.swap_tensors.get(tid)
            if st:
                st.wait_d2h_and_release(need_wait)
                with self._lock:
                    self._stats["d2h_released"] += 1
                    if tid in self._pending_sync:
                        self._pending_sync.remove(tid)
    
    def launch_h2d_for_module(self, module_name: str):
        """
        启动指定模块的所有 tensor 的 H2D
        在 post_backward_hook 中调用
        """
        for tid, st in self.swap_tensors.items():
            if st.module_name == module_name and st.stat == "host":
                st.launch_h2d(self.prefetch_stream, self.event_pool, flag=True)
                with self._lock:
                    self._stats["h2d_launched"] += 1
    
    def wait_h2d_finished(self, tensor_id: int, need_wait: bool = True):
        """等待指定 tensor 的 H2D 完成"""
        st = self.swap_tensors.get(tensor_id)
        if st is None:
            return
        st.wait_h2d_finished(need_wait)
        with self._lock:
            self._stats["h2d_waited"] += 1
    
    def clear(self):
        """清理所有 swap tensor（每个 batch 结束后调用）"""
        for st in self.swap_tensors.values():
            # 确保所有异步操作完成
            if st.stat == "d2h" and st.d2h_event:
                st.d2h_event.synchronize()
            if st.stat == "h2d" and st.h2d_event:
                st.h2d_event.synchronize()
            st.cleanup()
        
        with self._lock:
            self.swap_tensors.clear()
            self._pending_sync.clear()
            
            if self.verbose:
                print(f"[SWAP-SUMMARY] Total:{self._stats['total_swapped']} "
                      f"D2H:{self._stats['d2h_launched']} "
                      f"Released:{self._stats['d2h_released']} "
                      f"H2D:{self._stats['h2d_launched']} "
                      f"Waited:{self._stats['h2d_waited']}")
            
            # 重置统计
            self._stats = {
                "total_swapped": 0,
                "d2h_launched": 0,
                "d2h_released": 0,
                "h2d_launched": 0,
                "h2d_waited": 0,
            }


# 全局单例（可选）
_swap_manager_instance = None

def get_swap_manager(device=None, num_events=64, verbose=False):
    """获取 SwapManager 单例"""
    global _swap_manager_instance
    if _swap_manager_instance is None:
        _swap_manager_instance = SwapManager(device, num_events, verbose)
    return _swap_manager_instance