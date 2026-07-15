import os
import time
import threading

import torch
import torch_npu

from .npu_nvme_backend import NPUNVMEBackend


def get_swap_shape(t: torch.Tensor) -> tuple:
    """获取 tensor 的 shape"""
    return tuple(t.shape)


def get_storage_size(t: torch.Tensor) -> int:
    """获取 tensor storage 的 size（元素个数）"""
    return t.untyped_storage().size()


class SwapTensor:
    """
    管理单个 tensor 的 NPU <-> CPU swap 生命周期
    
    状态机：
    - init: 初始状态
    - d2h: D2H 迁移中
    - host: 已在 CPU
    - h2d: H2D 迁移中
    - device: 已回到 NPU
    """
    def __init__(self, tensor: torch.Tensor, tensor_id: int,
                 module_name: str, tag: str):
        self.tensor = tensor
        self.tensor_id = tensor_id
        self.module_name = module_name
        self.tag = tag
        self.cpu_buffer = torch.empty_like(tensor, device='cpu', pin_memory=True)
        
        self.tensor_shape = get_swap_shape(tensor)
        self.storage_size = get_storage_size(tensor)
        self.dtype = tensor.dtype
        self.device = tensor.device
        
        self.stat = "init"
        
        self.d2h_event = None
        self.h2d_event = None
        
        self._released = False
    
    def launch_d2h(self, prefetch_stream: torch.npu.Stream, event_pool):
        """启动异步 D2H 迁移"""
        if self.stat != "init":
            return
        
        self.stat = "d2h"
        self.d2h_event = event_pool.alloc()
        
        with torch.npu.stream(prefetch_stream):
            self.cpu_buffer.copy_(self.tensor.data, non_blocking=True)
            self.d2h_event.record(prefetch_stream)
    
    def wait_d2h_and_release(self, prefetch_stream, event_pool,
                             need_wait: bool = True, do_resize: bool = True):
        """等待 D2H 完成并释放显存"""
        if self.stat != "d2h":
            return
        
        if need_wait and self.d2h_event is not None:
            torch.npu.current_stream().wait_event(self.d2h_event)
            event_pool.free(self.d2h_event)
            self.d2h_event = None
        
        if do_resize:
            with torch.no_grad():
                try:
                    if self.tensor.data.untyped_storage().size() > 0:
                        self.tensor.data.untyped_storage().resize_(0)
                        self._released = True
                except RuntimeError:
                    pass
        self.stat = "host"
    
    def launch_h2d(self, prefetch_stream, event_pool, flag=True):
        """启动异步 H2D"""
        if self.stat != "host":
            return
        
        self.stat = "h2d"
        self.h2d_event = event_pool.alloc()
        
        with torch.no_grad():
            if flag and self.tensor.data.untyped_storage().size() == 0:
                self.tensor.data.untyped_storage().resize_(self.storage_size)
                self._released = False
            
            backward_event = torch.npu.Event()
            backward_event.record()
            
            with torch.npu.stream(prefetch_stream):
                prefetch_stream.wait_event(backward_event)
                self.tensor.data.copy_(self.cpu_buffer, non_blocking=True)
                self.h2d_event.record(prefetch_stream)
    
    def wait_h2d_finished(self, event_pool, need_wait: bool = True):
        """等待 H2D 完成"""
        if self.stat != "h2d":
            return
        
        if need_wait and self.h2d_event is not None:
            torch.npu.current_stream().wait_event(self.h2d_event)
            event_pool.free(self.h2d_event)
            self.h2d_event = None
        
        self.stat = "device"


class SwapTensorSSD:
    """
    管理单个 tensor 的 NPU <-> SSD (NVMe) swap 生命周期
    
    状态机：
    - init: 初始状态
    - d2s: NPU -> SSD 迁移中
    - ssd: 已在 SSD
    - s2d: SSD -> NPU 迁移中
    - device: 已回到 NPU
    """
    def __init__(self, tensor: torch.Tensor, tensor_id: int,
                 module_name: str, tag: str, backend: NPUNVMEBackend):
        self.tensor = tensor
        self.tensor_id = tensor_id
        self.module_name = module_name
        self.tag = tag
        self.backend = backend
        self.ssd_offset = None
        
        self.tensor_shape = get_swap_shape(tensor)
        self.storage_size = get_storage_size(tensor)
        self.dtype = tensor.dtype
        self.device = tensor.device
        
        self.stat = "init"
        
        self.d2s_event = None
        self.s2d_event = None
        
        self._released = False
    
    def launch_d2s(self, prefetch_stream: torch.npu.Stream, event_pool):
        """启动异步 D2S (NPU -> SSD) 迁移"""
        if self.stat != "init":
            return
        
        self.stat = "d2s"
        self.d2s_event = event_pool.alloc()
        
        with torch.npu.stream(prefetch_stream):
            # 当前 npu_nvme backend 的 write_tensor 是阻塞调用；
            # 未来可替换为真正的异步接口，再用 event 同步
            self.ssd_offset = self.backend.write_tensor(self.tensor.data)
            self.d2s_event.record(prefetch_stream)
    
    def wait_d2s_and_release(self, prefetch_stream, event_pool,
                             need_wait: bool = True, do_resize: bool = True):
        """等待 D2S 完成并释放显存"""
        if self.stat != "d2s":
            return
        
        if need_wait and self.d2s_event is not None:
            torch.npu.current_stream().wait_event(self.d2s_event)
            event_pool.free(self.d2s_event)
            self.d2s_event = None
        
        if do_resize:
            with torch.no_grad():
                try:
                    if self.tensor.data.untyped_storage().size() > 0:
                        self.tensor.data.untyped_storage().resize_(0)
                        self._released = True
                except RuntimeError:
                    pass
        self.stat = "ssd"
    
    def launch_s2d(self, prefetch_stream, event_pool, flag=True):
        """启动异步 S2D (SSD -> NPU)"""
        if self.stat != "ssd":
            return
        
        self.stat = "s2d"
        self.s2d_event = event_pool.alloc()
        
        with torch.no_grad():
            if flag and self.tensor.data.untyped_storage().size() == 0:
                self.tensor.data.untyped_storage().resize_(self.storage_size)
                self._released = False
            
            backward_event = torch.npu.Event()
            backward_event.record()
            
            with torch.npu.stream(prefetch_stream):
                prefetch_stream.wait_event(backward_event)
                # 当前 npu_nvme backend 的 read_tensor 是阻塞调用
                self.backend.read_tensor(self.tensor.data, self.ssd_offset)
                self.s2d_event.record(prefetch_stream)
    
    def wait_s2d_finished(self, event_pool, need_wait: bool = True):
        """等待 S2D 完成"""
        if self.stat != "s2d":
            return
        
        if need_wait and self.s2d_event is not None:
            torch.npu.current_stream().wait_event(self.s2d_event)
            event_pool.free(self.s2d_event)
            self.s2d_event = None
        
        self.stat = "device"


class EventPool:
    """事件池，用于管理 NPU 事件的复用"""
    def __init__(self, device: int, capacity: int = 128):
        self.device = device
        self.capacity = capacity
        self._pool = []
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
            with torch.npu.device(self.device):
                return torch.npu.Event(enable_timing=False)
    
    def free(self, event: torch.npu.Event):
        """释放事件回池中"""
        with self._lock:
            if len(self._pool) < self.capacity:
                self._pool.append(event)


class SwapManager:
    """
    管理所有 tensor 的 swap 操作，同时支持 NPU<->CPU 和 NPU<->SSD 两条路径。
    """
    def __init__(self, device: int = 0, buffer_count: int = 64,
                 enable_logging: bool = False,
                 nvme_backend: NPUNVMEBackend = None,
                 num_events: int = None,
                 verbose: bool = None):
        # Backward compatibility with older callers that used num_events / verbose.
        if num_events is not None:
            buffer_count = num_events
        if verbose is not None:
            enable_logging = verbose
        self.device = device
        self.buffer_count = buffer_count
        self.enable_logging = enable_logging
        self.nvme_backend = nvme_backend
        
        with torch.npu.device(device):
            self.prefetch_stream = torch.npu.Stream(device=device)
        
        self.event_pool = EventPool(device, capacity=buffer_count * 2)
        
        self._swap_tensors = {}
        self._swap_tensors_ssd = {}
        self._lock = threading.Lock()
        
        self._stats = {
            "d2h_launched": 0,
            "d2h_released": 0,
            "h2d_launched": 0,
            "h2d_waited": 0,
            "d2s_launched": 0,
            "d2s_released": 0,
            "s2d_launched": 0,
            "s2d_waited": 0,
        }
        
        if self.enable_logging:
            backend_info = "with NVMe" if nvme_backend else "CPU only"
            print(f"[SWAP] Initialized on device {device}, buffer_count={buffer_count}, {backend_info}")
    
    def create_swap_tensor(self, tensor: torch.Tensor, tensor_id: int,
                           module_name: str, tag: str):
        """创建 NPU<->CPU 的 SwapTensor"""
        with self._lock:
            if tensor_id in self._swap_tensors:
                old_st = self._swap_tensors[tensor_id]
                if old_st.stat == "d2h" and old_st.d2h_event:
                    old_st.d2h_event.synchronize()
                if not old_st._released and old_st.tensor is not None:
                    try:
                        with torch.no_grad():
                            if old_st.tensor.data.untyped_storage().size() > 0:
                                old_st.tensor.data.untyped_storage().resize_(0)
                    except:
                        pass
        
        swap_tensor = SwapTensor(tensor, tensor_id, module_name, tag)
        
        with self._lock:
            self._swap_tensors[tensor_id] = swap_tensor
        
        if self.enable_logging:
            print(f"[SWAP] Created SwapTensor {tensor_id} for {module_name}, shape={tensor.shape}")
        
        return swap_tensor
    
    def create_swap_tensor_ssd(self, tensor: torch.Tensor, tensor_id: int,
                               module_name: str, tag: str):
        """创建 NPU<->SSD 的 SwapTensorSSD"""
        if self.nvme_backend is None:
            raise RuntimeError("NVMe backend is not configured")
        
        with self._lock:
            if tensor_id in self._swap_tensors_ssd:
                old_st = self._swap_tensors_ssd[tensor_id]
                if old_st.stat == "d2s" and old_st.d2s_event:
                    old_st.d2s_event.synchronize()
                if not old_st._released and old_st.tensor is not None:
                    try:
                        with torch.no_grad():
                            if old_st.tensor.data.untyped_storage().size() > 0:
                                old_st.tensor.data.untyped_storage().resize_(0)
                    except:
                        pass
        
        swap_tensor = SwapTensorSSD(tensor, tensor_id, module_name, tag, self.nvme_backend)
        
        with self._lock:
            self._swap_tensors_ssd[tensor_id] = swap_tensor
        
        if self.enable_logging:
            print(f"[SWAP] Created SwapTensorSSD {tensor_id} for {module_name}, shape={tensor.shape}")
        
        return swap_tensor
    
    def get_swap_tensor(self, tensor_id: int):
        """获取 SwapTensor（CPU 路径）"""
        with self._lock:
            return self._swap_tensors.get(tensor_id)
    
    def get_swap_tensor_ssd(self, tensor_id: int):
        """获取 SwapTensorSSD（SSD 路径）"""
        with self._lock:
            return self._swap_tensors_ssd.get(tensor_id)
    
    def wait_h2d_finished(self, tensor_id: int, need_wait: bool = True):
        """等待 H2D 完成"""
        swap_tensor = self.get_swap_tensor(tensor_id)
        if swap_tensor and swap_tensor.stat == "h2d":
            swap_tensor.wait_h2d_finished(self.event_pool, need_wait)
            with self._lock:
                self._stats["h2d_waited"] += 1
    
    def wait_s2d_finished(self, tensor_id: int, need_wait: bool = True):
        """等待 S2D 完成"""
        swap_tensor = self.get_swap_tensor_ssd(tensor_id)
        if swap_tensor and swap_tensor.stat == "s2d":
            swap_tensor.wait_s2d_finished(self.event_pool, need_wait)
            with self._lock:
                self._stats["s2d_waited"] += 1
    
    def clear(self):
        """清理所有 SwapTensor（每个 batch 后调用）"""
        with self._lock:
            for swap_tensor in self._swap_tensors.values():
                if swap_tensor.d2h_event:
                    self.event_pool.free(swap_tensor.d2h_event)
                if swap_tensor.h2d_event:
                    self.event_pool.free(swap_tensor.h2d_event)
                
                if not swap_tensor._released and swap_tensor.tensor is not None:
                    try:
                        with torch.no_grad():
                            if swap_tensor.tensor.data.untyped_storage().size() > 0:
                                swap_tensor.tensor.data.untyped_storage().resize_(0)
                    except:
                        pass
            
            for swap_tensor in self._swap_tensors_ssd.values():
                if swap_tensor.d2s_event:
                    self.event_pool.free(swap_tensor.d2s_event)
                if swap_tensor.s2d_event:
                    self.event_pool.free(swap_tensor.s2d_event)
                
                if not swap_tensor._released and swap_tensor.tensor is not None:
                    try:
                        with torch.no_grad():
                            if swap_tensor.tensor.data.untyped_storage().size() > 0:
                                swap_tensor.tensor.data.untyped_storage().resize_(0)
                    except:
                        pass
            
            self._swap_tensors.clear()
            self._swap_tensors_ssd.clear()
        
        if self.enable_logging:
            stats = self.get_stats()
            print(f"[SWAP] Batch complete. Stats: {stats}")
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        with self._lock:
            return dict(self._stats)
    
    def get_tensors_in_state(self, state: str):
        """获取特定状态的 SwapTensor 列表"""
        with self._lock:
            return [st for st in self._swap_tensors.values() if st.stat == state]
    
    def get_tensors_ssd_in_state(self, state: str):
        """获取特定状态的 SwapTensorSSD 列表"""
        with self._lock:
            return [st for st in self._swap_tensors_ssd.values() if st.stat == state]
