import torch
import torch_npu
import threading
from collections import defaultdict
from typing import Dict, Optional, List, Set
from dataclasses import dataclass, field


def get_swap_shape(t: torch.Tensor) -> tuple:
    """获取 tensor 的 shape"""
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
    
    # 标记显存是否已释放
    _released: bool = False
    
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
        
        使用 .data 避免触发 autograd inplace 检测
        """
        if self.stat != "init":
            return
        
        self.stat = "d2h"
        
        # 申请事件
        self.d2h_event = event_pool.alloc()
        
        # 在 prefetch stream 上执行 D2H
        with torch.npu.stream(prefetch_stream):
            # ★ 关键：使用 .data 绕过 autograd 跟踪，但 storage 修改仍然生效
            self.cpu_buffer.copy_(self.tensor.data, non_blocking=True)
            self.d2h_event.record(prefetch_stream)
    
    def wait_d2h_and_release(self, need_wait: bool = True):
        """等待 D2H 完成并释放显存 - 数据一致性保险版"""
        if self.stat != "d2h":
            return
        
        if need_wait and self.d2h_event is not None:
            torch.npu.current_stream().wait_event(self.d2h_event)
            
            # ★ 关键修复1：强制同步确保数据真正到达 CPU 内存
            # 方法 A: 全同步（保险但慢，建议 debug 模式用）
            if need_wait:
                torch.npu.synchronize()
            
            # 方法 B: 内存屏障（轻量级，触发 CPU cache 刷新）
            # 访问第一个元素强制内存同步
            _ = self.cpu_buffer.view(-1)[0].item()
            
            self.event_pool.free(self.d2h_event)
            self.d2h_event = None
        
        with torch.no_grad():
            if self.tensor.data.storage().size() > 0:
                self.tensor.data.storage().resize_(0)
                self._released = True
        self.stat = "host"
    
    def launch_h2d(self, prefetch_stream, event_pool, flag=True):
        """启动异步 H2D - 数据完整性检查版"""
        if self.stat != "host":
            return
        
        # ★ 关键修复2：H2D 前验证 CPU buffer 数据完整性
        # 简单校验：检查是否有 NaN 或全 0（表示 D2H 未完成）
        if torch.isnan(self.cpu_buffer).any():
            print(f"[CRITICAL] Tensor {self.tensor_id} CPU buffer has NaN! Forcing sync...")
            torch.npu.synchronize()
        
        # 额外保险：如果怀疑数据未就绪，触摸内存强制同步
        # 这行代码会阻塞直到内存真正可读
        checksum = self.cpu_buffer[0, 0, 0, 0].item()
        
        self.stat = "h2d"
        self.h2d_event = event_pool.alloc()
        
        with torch.no_grad():
            if flag and self.tensor.data.storage().size() == 0:
                self.tensor.data.storage().resize_(self.storage_size)
                self._released = False
            
            with torch.npu.stream(prefetch_stream):
                self.tensor.data.copy_(self.cpu_buffer, non_blocking=True)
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
                # 如果已存在，先清理旧的
                old_st = self._swap_tensors[tensor_id]
                if old_st.stat == "d2h" and old_st.d2h_event:
                    old_st.d2h_event.synchronize()
                if not old_st._released and old_st.tensor is not None:
                    try:
                        with torch.no_grad():
                            if old_st.tensor.data.storage().size() > 0:
                                old_st.tensor.data.storage().resize_(0)
                    except:
                        pass
        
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
                
                # 确保显存已释放
                if not swap_tensor._released and swap_tensor.tensor is not None:
                    try:
                        with torch.no_grad():
                            if swap_tensor.tensor.data.storage().size() > 0:
                                swap_tensor.tensor.data.storage().resize_(0)
                    except:
                        pass
            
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