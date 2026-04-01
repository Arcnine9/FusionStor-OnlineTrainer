import torch
import torch.nn as nn
import threading
from collections import defaultdict
from typing import Dict, Optional, List, Set
from dataclasses import dataclass, field


def get_swap_shape(t: torch.Tensor) -> tuple:
    """获取 tensor 的 shape，如果是 view 则获取 storage 的 size"""
    return tuple(t.shape)


def get_storage_size(t: torch.Tensor) -> int:
    """获取 tensor storage 的 size（元素个数）"""
    return t.storage().size()


@dataclass
class SwapTensor:
    """
    管理单个 tensor 的 swap 生命周期
    
    状态机：
    - init: 初始状态
    - d2h: D2H 迁移中
    - host: 已在 CPU
    - h2d: H2D 迁移中
    - device: 已回到 NPU
    """
    tensor: torch.Tensor  # 原始 tensor 引用
    tensor_id: int
    module_name: str
    tag: str
    cpu_buffer: torch.Tensor  # CPU 上的 pinned 内存
    
    # 原始 tensor 信息
    tensor_shape: tuple = field(default_factory=tuple)
    storage_size: int = 0
    dtype: Optional[torch.dtype] = None
    device: Optional[torch.device] = None
    
    # 状态
    stat: str = "init"  # init, d2h, host, h2d, device
    
    # 事件（用于同步）
    d2h_event: Optional[torch.npu.Event] = None
    h2d_event: Optional[torch.npu.Event] = None
    
    def __post_init__(self):
        if not self.tensor_shape:
            self.tensor_shape = get_swap_shape(self.tensor)
        if self.storage_size == 0:
            self.storage_size = get_storage_size(self.tensor)
        if self.dtype is None:
            self.dtype = self.tensor.dtype
        if self.device is None:
            self.device = self.tensor.device
    
    def launch_d2h(self, prefetch_stream: torch.npu.Stream, event_pool):
        """
        启动异步 D2H 迁移
        
        注意：这里只启动迁移，不等待完成
        调用方需要负责后续调用 wait_d2h_and_release
        """
        if self.stat != "init":
            return
        
        self.stat = "d2h"
        
        # 申请事件
        self.d2h_event = event_pool.alloc()
        
        # 在 prefetch stream 上执行 D2H
        with torch.npu.stream(prefetch_stream):
            self.cpu_buffer.copy_(self.tensor, non_blocking=True)
            self.d2h_event.record(prefetch_stream)
    
    def wait_d2h_and_release(self, need_wait: bool = True):
        """
        等待 D2H 完成并释放显存
        
        【关键】在 resize_(0) 前必须确保 D2H 已完成
        """
        if self.stat != "d2h":
            return
        
        if need_wait and self.d2h_event is not None:
            torch.npu.current_stream().wait_event(self.d2h_event)
        
        # 释放显存
        with torch.no_grad():
            self.tensor.storage().resize_(0)
        
        self.stat = "host"
    
    def launch_h2d(self, prefetch_stream: torch.npu.Stream, event_pool, flag: bool = True):
        """
        启动异步 H2D 迁移
        
        参数:
            flag: 是否需要先 resize storage（在 pre_forward hook 中已 resize 则设为 False）
        """
        if self.stat != "host":
            return
        
        self.stat = "h2d"
        
        # 申请事件
        self.h2d_event = event_pool.alloc()
        
        if flag:
            # 恢复显存
            with torch.no_grad():
                self.tensor.storage().resize_(self.storage_size)
        
        # 在 prefetch stream 上执行 H2D
        with torch.npu.stream(prefetch_stream):
            self.tensor.copy_(self.cpu_buffer, non_blocking=True)
            self.h2d_event.record(prefetch_stream)
    
    def wait_h2d_finished(self, need_wait: bool = True):
        """等待 H2D 完成"""
        if self.stat != "h2d":
            return
        
        if need_wait and self.h2d_event is not None:
            torch.npu.current_stream().wait_event(self.h2d_event)
        
        self.stat = "device"


class EventPool:
    """事件池，用于管理 NPU 事件的复用"""
    def __init__(self, device: int, capacity: int = 128):
        self.device = device
        self.capacity = capacity
        self._pool: List[torch.npu.Event] = []
        self._lock = threading.Lock()
        self._init_pool()
    
    def _init_pool(self):
        """初始化事件池"""
        with torch.npu.device(self.device):
            for _ in range(self.capacity):
                self._pool.append(torch.npu.Event(enable_timing=False))
    
    def alloc(self) -> torch.npu.Event:
        """分配一个事件"""
        with self._lock:
            if self._pool:
                return self._pool.pop()
            # 如果池空了，创建新事件
            with torch.npu.device(self.device):
                return torch.npu.Event(enable_timing=False)
    
    def free(self, event: torch.npu.Event):
        """释放事件回池中"""
        with self._lock:
            if len(self._pool) < self.capacity:
                self._pool.append(event)


class SwapManager:
    """
    管理所有 tensor 的 swap 操作
    """
    def __init__(self, device: int, buffer_count: int = 64, 
                 enable_logging: bool = False):
        self.device = device
        self.buffer_count = buffer_count
        self.enable_logging = enable_logging
        
        # prefetch stream（用于异步 D2H/H2D）
        with torch.npu.device(device):
            self.prefetch_stream = torch.npu.Stream(device=device)
        
        # 事件池
        self.event_pool = EventPool(device, capacity=buffer_count * 2)
        
        # tensor_id -> SwapTensor 映射
        self._swap_tensors: Dict[int, SwapTensor] = {}
        self._lock = threading.Lock()
        
        # 统计信息
        self._stats = {
            "d2h_launched": 0,
            "d2h_released": 0,
            "h2d_launched": 0,
            "h2d_waited": 0,
        }
        
        if self.enable_logging:
            print(f"[SWAP] Initialized on device {device}, buffer_count={buffer_count}")
    
    def create_swap_tensor(self, tensor: torch.Tensor, tensor_id: int,
                           module_name: str, tag: str) -> Optional[SwapTensor]:
        """
        创建 SwapTensor 对象
        """
        with self._lock:
            if tensor_id in self._swap_tensors:
                return self._swap_tensors[tensor_id]
        
        # 创建 CPU buffer（pinned memory）
        cpu_buffer = torch.empty_like(tensor, device='cpu', pin_memory=True)
        
        swap_tensor = SwapTensor(
            tensor=tensor,
            tensor_id=tensor_id,
            module_name=module_name,
            tag=tag,
            cpu_buffer=cpu_buffer,
        )
        
        with self._lock:
            self._swap_tensors[tensor_id] = swap_tensor
        
        if self.enable_logging:
            print(f"[SWAP] Created SwapTensor {tensor_id} for {module_name}, shape={tensor.shape}")
        
        return swap_tensor
    
    def get_swap_tensor(self, tensor_id: int) -> Optional[SwapTensor]:
        """获取 SwapTensor"""
        with self._lock:
            return self._swap_tensors.get(tensor_id)
    
    def wait_h2d_finished(self, tensor_id: int, need_wait: bool = True):
        """等待 H2D 完成"""
        swap_tensor = self.get_swap_tensor(tensor_id)
        if swap_tensor:
            swap_tensor.wait_h2d_finished(need_wait)
    
    def clear(self):
        """清理所有 SwapTensor（每个 batch 后调用）"""
        with self._lock:
            # 释放事件
            for swap_tensor in self._swap_tensors.values():
                if swap_tensor.d2h_event:
                    self.event_pool.free(swap_tensor.d2h_event)
                if swap_tensor.h2d_event:
                    self.event_pool.free(swap_tensor.h2d_event)
            
            self._swap_tensors.clear()
        
        if self.enable_logging:
            stats = self.get_stats()
            print(f"[SWAP] Batch complete. Stats: {stats}")
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        with self._lock:
            return dict(self._stats)
    
    def get_tensors_in_state(self, state: str) -> List[SwapTensor]:
        """获取特定状态的 SwapTensor 列表"""
        with self._lock:
            return [st for st in self._swap_tensors.values() if st.stat == state]
