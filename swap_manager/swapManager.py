import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor

import torch
import torch_npu

from .npu_nvme_backend import NPUNVMEBackend
from .migration_state import InMigrationInfo


def get_swap_shape(t: torch.Tensor) -> tuple:
    """获取 tensor 的 shape"""
    return tuple(t.shape)


def get_storage_size(t: torch.Tensor) -> int:
    """获取 tensor storage 的字节数。"""
    return t.untyped_storage().size()


class PinnedBufferPool:
    """按 shape/dtype 复用 pinned buffer，避免每个 batch 重复 cudaHostAlloc。

    只有 SwapManager.clear() 在传输流同步后才回收 buffer，因此同一时刻不会
    有两个 SwapTensor 共享一块可写 CPU 内存。
    """
    def __init__(self, max_cached_bytes: int = 8 * 1024**3, max_per_key: int = 8):
        self.max_cached_bytes = max_cached_bytes
        self.max_per_key = max_per_key
        self._free = {}
        self._cached_bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(tensor: torch.Tensor):
        return (tuple(tensor.shape), tensor.dtype)

    def acquire(self, tensor: torch.Tensor) -> torch.Tensor:
        key = self._key(tensor)
        with self._lock:
            buffers = self._free.get(key)
            if buffers:
                buffer = buffers.pop()
                self._cached_bytes -= buffer.untyped_storage().size()
                self.hits += 1
                return buffer
            self.misses += 1
        # 不在池锁内执行可能阻塞的 pinned memory 分配。
        return torch.empty_like(tensor, device="cpu", pin_memory=True)

    def release(self, buffer: torch.Tensor):
        if buffer is None:
            return
        key = self._key(buffer)
        size = buffer.untyped_storage().size()
        with self._lock:
            buffers = self._free.setdefault(key, [])
            if (len(buffers) < self.max_per_key and
                    self._cached_bytes + size <= self.max_cached_bytes):
                buffers.append(buffer)
                self._cached_bytes += size

    def stats(self):
        with self._lock:
            return {
                "cached_buffers": sum(len(v) for v in self._free.values()),
                "cached_bytes": self._cached_bytes,
                "hits": self.hits,
                "misses": self.misses,
            }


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
                 module_name: str, tag: str, manager_lock=None,
                 cpu_buffer: torch.Tensor = None):
        self.tensor = tensor
        self.tensor_id = tensor_id
        self.module_name = module_name
        self.tag = tag
        self.cpu_buffer = cpu_buffer if cpu_buffer is not None else torch.empty_like(
            tensor, device='cpu', pin_memory=True)

        self.tensor_shape = get_swap_shape(tensor)
        self.storage_size = get_storage_size(tensor)
        self.dtype = tensor.dtype
        self.device = tensor.device

        self.stat = "init"

        self.d2h_event = None
        self.h2d_event = None
        self._release_future = None

        self._released = False
        # SwapManager 的锁，用于在 lazy release 场景下原子地判断/占用 NPU storage
        self._manager_lock = manager_lock

    def launch_d2h(self, prefetch_stream: torch.npu.Stream, event_pool):
        """启动异步 D2H，并显式等待产生该 tensor 的计算流。"""
        if self.stat != "init":
            return

        self.stat = "d2h"
        self.d2h_event = event_pool.alloc()
        producer_event = event_pool.alloc()
        producer_event.record()
        prefetch_stream.wait_event(producer_event)
        event_pool.free(producer_event)

        with torch.npu.stream(prefetch_stream):
            self.cpu_buffer.copy_(self.tensor.data, non_blocking=True)
            self.d2h_event.record(prefetch_stream)

    def wait_d2h_and_release(self, prefetch_stream, event_pool,
                             need_wait: bool = True, do_resize: bool = True):
        """等待 D2H；真正 resize 前在 host 侧确认拷贝完成。"""
        if self.stat != "d2h":
            return

        if self.d2h_event is not None:
            if need_wait:
                if do_resize:
                    # current_stream.wait_event 只约束后续 kernel，并不能保证
                    # host 立即 resize 后 allocator 不提前复用该 storage。
                    # 已完成的事件走 query 快速路径，避免 ACL synchronize 调用开销。
                    if not self.d2h_event.query():
                        self.d2h_event.synchronize()
                else:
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
        """启动异步 H2D。"""
        if self.stat != "host":
            return

        # 延迟释放场景：原 NPU 向量还没被释放，直接跳过预取。
        if flag:
            if self._manager_lock is not None:
                with self._manager_lock:
                    if self.tensor.data.untyped_storage().size() > 0:
                        self._released = False
                        self.stat = "device"
                        return
            elif self.tensor.data.untyped_storage().size() > 0:
                self._released = False
                self.stat = "device"
                return

        self.stat = "h2d"
        self.h2d_event = event_pool.alloc()

        with torch.no_grad():
            if flag:
                if self._manager_lock is not None:
                    with self._manager_lock:
                        if self.tensor.data.untyped_storage().size() == 0:
                            self.tensor.data.untyped_storage().resize_(self.storage_size)
                            self._released = False
                elif self.tensor.data.untyped_storage().size() == 0:
                    self.tensor.data.untyped_storage().resize_(self.storage_size)
                    self._released = False

            backward_event = event_pool.alloc()
            backward_event.record()
            prefetch_stream.wait_event(backward_event)
            event_pool.free(backward_event)

            with torch.npu.stream(prefetch_stream):
                self.tensor.data.copy_(self.cpu_buffer, non_blocking=True)
                self.h2d_event.record(prefetch_stream)

    def wait_h2d_finished(self, event_pool, need_wait: bool = True):
        """等待 H2D 完成。"""
        if self.stat != "h2d":
            return

        if self.h2d_event is not None:
            if need_wait:
                torch.npu.current_stream().wait_event(self.h2d_event)
            event_pool.free(self.h2d_event)
            self.h2d_event = None

        self.stat = "device"

    def release_cpu_buffer(self):
        """clear() 时由 manager 在流同步后调用。"""
        self.cpu_buffer = None


class SwapTensorSSD:
    """
    管理单个 tensor 的 NPU <-> SSD (NVMe) swap 生命周期。
    
    支持 ``async_mode`` 开关：
    - ``async_mode=True``（默认）：``launch_d2s`` / ``launch_s2d`` 立即返回，
      后台线程执行实际 I/O，同步点仅在 ``wait_d2s_and_release`` /
      ``wait_s2d_finished``。
    - ``async_mode=False``：``launch_d2s`` / ``launch_s2d`` 内部直接调用同步
      ``write_tensor`` / ``read_tensor`` 并等待完成返回。
    
    状态机：
    - init: 初始状态
    - d2s: NPU -> SSD 迁移中
    - ssd: 已在 SSD
    - s2d: SSD -> NPU 迁移中
    - device: 已回到 NPU
    """
    def __init__(self, tensor: torch.Tensor, tensor_id: int,
                 module_name: str, tag: str, backend: NPUNVMEBackend,
                 async_mode: bool = True, manager_lock=None):
        self.tensor = tensor
        self.tensor_id = tensor_id
        self.module_name = module_name
        self.tag = tag
        self.backend = backend
        self.async_mode = async_mode
        self.ssd_offset = None
        
        self.tensor_shape = get_swap_shape(tensor)
        self.storage_size = get_storage_size(tensor)
        self.dtype = tensor.dtype
        self.device = tensor.device
        
        self.stat = "init"
        
        self._d2s_future = None
        self._s2d_future = None
        
        self._released = False
        self._manager_lock = manager_lock
    
    def launch_d2s(self, prefetch_stream: torch.npu.Stream, event_pool):
        """启动 D2S (NPU -> SSD) 迁移。async 模式下立即返回。"""
        if self.stat != "init":
            return
        
        self.stat = "d2s"
        if self.async_mode:
            # 记录 producer event，确保后台线程开始读 NPU tensor 前，产生它的 NPU kernel 已经完成。
            producer_event = torch.npu.Event()
            producer_event.record()
            self._d2s_future = self.backend.write_tensor_async(
                self.tensor.data, wait_event=producer_event
            )
        else:
            self.ssd_offset = self.backend.write_tensor(self.tensor.data)
    
    def wait_d2s_and_release(self, prefetch_stream, event_pool,
                             need_wait: bool = True, do_resize: bool = True):
        """等待 D2S 完成并释放显存。async 模式下这是第一个同步点。"""
        if self.stat != "d2s":
            return
        
        if need_wait and self.async_mode and self._d2s_future is not None:
            self.ssd_offset = self._d2s_future.result()
            self._d2s_future = None
        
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
        """启动 S2D (SSD -> NPU)。async 模式下立即返回。"""
        if self.stat != "ssd":
            return
        
        # 延迟释放场景：原 NPU 向量还没被释放，直接跳过预取。
        # 与 launch_h2d 一致，加锁防止 emergency_release 在判断和状态更新之间释放 storage。
        if flag:
            if self._manager_lock is not None:
                with self._manager_lock:
                    if self.tensor.data.untyped_storage().size() > 0:
                        self._released = False
                        self.stat = "device"
                        return
            elif self.tensor.data.untyped_storage().size() > 0:
                self._released = False
                self.stat = "device"
                return
        
        self.stat = "s2d"
        
        with torch.no_grad():
            if flag:
                if self._manager_lock is not None:
                    with self._manager_lock:
                        if self.tensor.data.untyped_storage().size() == 0:
                            self.tensor.data.untyped_storage().resize_(self.storage_size)
                            self._released = False
                elif self.tensor.data.untyped_storage().size() == 0:
                    self.tensor.data.untyped_storage().resize_(self.storage_size)
                    self._released = False
            
            if self.async_mode:
                # resize_ 在当前计算流执行；用 event 保证后台线程读 SSD 前 storage 已分配好。
                producer_event = torch.npu.Event()
                producer_event.record()
                self._s2d_future = self.backend.read_tensor_async(
                    self.tensor.data, self.ssd_offset, wait_event=producer_event
                )
            else:
                self.backend.read_tensor(self.tensor.data, self.ssd_offset)
    
    def wait_s2d_finished(self, event_pool, need_wait: bool = True):
        """等待 S2D 完成。async 模式下这是同步点。"""
        if self.stat != "s2d":
            return
        
        if need_wait and self.async_mode and self._s2d_future is not None:
            self._s2d_future.result()
            self._s2d_future = None
        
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

    【已停用】lazy release 机制（2026-08-25，见 AGENTS.md §5.5）：
    实验证明在 memory_fraction 硬帽下，延迟释放池占住设备内存不放是 OOM 主因。
    train.py 已硬编码 lazy_release=False，hook.py 中 lazy 分支已注释。
    以下 _lazy_release_pool / defer_release / emergency_release /
    flush_lazy_release_pool 等方法成为死代码，仅保留供后续参考。
    """
    def __init__(self, device: int = 0, buffer_count: int = 64,
                 enable_logging: bool = False,
                 nvme_backend: NPUNVMEBackend = None,
                 num_events: int = None,
                 verbose: bool = None,
                 ssd_async_mode: bool = True,
                 lazy_release: bool = False,
                 parallel_streams: bool = False,
                 cache_host_buffers: bool = True,
                 host_cache_gb: float = 8.0,
                 async_release: bool = True,
                 empty_cache_on_clear: bool = False,
                 drain_d2h_before_h2d: bool = False,
                 max_h2d_inflight: int = None):
        # Backward compatibility with older callers that used num_events / verbose.
        if num_events is not None:
            buffer_count = num_events
        if verbose is not None:
            enable_logging = verbose
        self.device = device
        self.buffer_count = buffer_count
        self.enable_logging = enable_logging
        self.nvme_backend = nvme_backend
        self.ssd_async_mode = ssd_async_mode
        self.lazy_release = lazy_release
        self.parallel_streams = parallel_streams
        self.cache_host_buffers = cache_host_buffers
        self.async_release = async_release
        self.empty_cache_on_clear = empty_cache_on_clear
        self.drain_d2h_before_h2d = drain_d2h_before_h2d
        self.max_h2d_inflight = max_h2d_inflight
        self._h2d_inflight = set()
        self._h2d_batch_started = False
        self._release_executor = ThreadPoolExecutor(max_workers=1) if async_release else None
        self.host_buffer_pool = (PinnedBufferPool(int(host_cache_gb * 1024**3))
                                 if cache_host_buffers else None)

        with torch.npu.device(device):
            self.d2h_stream = torch.npu.Stream(device=device)
            self.h2d_stream = (torch.npu.Stream(device=device)
                               if parallel_streams else self.d2h_stream)
            # 兼容 SSD 路径和旧版直接 SwapTensor API。
            self.prefetch_stream = self.h2d_stream

        self.event_pool = EventPool(device, capacity=buffer_count * 2)

        self._swap_tensors = {}
        self._swap_tensors_ssd = {}
        self._lock = threading.Lock()
        self.migration_info = InMigrationInfo()

        # 延迟释放池：每个元素是 dict，包含 tensor 引用、字节数、id、状态标记
        self._lazy_release_pool = []
        self._lazy_released_bytes = 0

        self._stats = {
            "d2h_launched": 0,
            "d2h_released": 0,
            "d2h_bytes": 0,
            "h2d_launched": 0,
            "h2d_waited": 0,
            "h2d_bytes": 0,
            "device_released": 0,
            "device_release_bytes": 0,
            "d2s_launched": 0,
            "d2s_released": 0,
            "s2d_launched": 0,
            "s2d_waited": 0,
            "lazy_deferred": 0,
            "lazy_emergency_released": 0,
            "d2h_drain_count": 0,
            "d2h_drain_ms": 0.0,
            "h2d_throttled": 0,
        }

        if self.enable_logging:
            backend_info = "with NVMe" if nvme_backend else "CPU only"
            print(f"[SWAP] Initialized on device {device}, buffer_count={buffer_count}, {backend_info}, "
                  f"lazy_release={lazy_release}, parallel_streams={parallel_streams}, "
                  f"cache_host_buffers={cache_host_buffers}")
    
    def create_swap_tensor(self, tensor: torch.Tensor, tensor_id: int,
                           module_name: str, tag: str):
        """创建 NPU<->CPU 的 SwapTensor"""
        with self._lock:
            old_st = self._swap_tensors.get(tensor_id)
        if old_st is not None:
            self._finish_release(old_st)

        with self._lock:
            if old_st is not None:
                if old_st.stat == "d2h" and old_st.d2h_event:
                    old_st.d2h_event.synchronize()
                if old_st.stat == "h2d" and old_st.h2d_event:
                    old_st.h2d_event.synchronize()
                if not old_st._released and old_st.tensor is not None:
                    try:
                        with torch.no_grad():
                            if old_st.tensor.data.untyped_storage().size() > 0:
                                old_st.tensor.data.untyped_storage().resize_(0)
                    except:
                        pass
                if self.host_buffer_pool is not None:
                    self.host_buffer_pool.release(old_st.cpu_buffer)
                    old_st.release_cpu_buffer()

        cpu_buffer = (self.host_buffer_pool.acquire(tensor)
                      if self.host_buffer_pool is not None else None)
        swap_tensor = SwapTensor(tensor, tensor_id, module_name, tag,
                                 manager_lock=self._lock, cpu_buffer=cpu_buffer)
        
        with self._lock:
            self._swap_tensors[tensor_id] = swap_tensor
        self.migration_info.reserve([tensor_id])
        
        if self.enable_logging:
            print(f"[SWAP] Created SwapTensor {tensor_id} for {module_name}, shape={tensor.shape}")
        
        return swap_tensor
    
    def create_swap_tensor_ssd(self, tensor: torch.Tensor, tensor_id: int,
                               module_name: str, tag: str,
                               async_mode: bool = None):
        """创建 NPU<->SSD 的 SwapTensorSSD"""
        if self.nvme_backend is None:
            raise RuntimeError("NVMe backend is not configured")
        
        if async_mode is None:
            async_mode = self.ssd_async_mode
        
        with self._lock:
            if tensor_id in self._swap_tensors_ssd:
                old_st = self._swap_tensors_ssd[tensor_id]
                if old_st.stat == "d2s":
                    if old_st.async_mode and old_st._d2s_future is not None:
                        old_st._d2s_future.result()
                    elif not old_st.async_mode:
                        # 同步模式下 launch_d2s 已经完成，无需额外等待
                        pass
                if not old_st._released and old_st.tensor is not None:
                    try:
                        with torch.no_grad():
                            if old_st.tensor.data.untyped_storage().size() > 0:
                                old_st.tensor.data.untyped_storage().resize_(0)
                    except:
                        pass
        
        swap_tensor = SwapTensorSSD(
            tensor, tensor_id, module_name, tag, self.nvme_backend,
            async_mode=async_mode, manager_lock=self._lock
        )
        
        with self._lock:
            self._swap_tensors_ssd[tensor_id] = swap_tensor
        
        if self.enable_logging:
            print(f"[SWAP] Created SwapTensorSSD {tensor_id} for {module_name}, shape={tensor.shape}, async={async_mode}")
        
        return swap_tensor
    
    def get_swap_tensor(self, tensor_id: int):
        """获取 SwapTensor（CPU 路径）"""
        with self._lock:
            return self._swap_tensors.get(tensor_id)
    
    def get_swap_tensor_ssd(self, tensor_id: int):
        """获取 SwapTensorSSD（SSD 路径）"""
        with self._lock:
            return self._swap_tensors_ssd.get(tensor_id)
    
    def launch_d2h(self, tensor_id: int, deadline: int = -1) -> bool:
        """在专用 D2H 流上启动卸载；重复请求由状态机合并。"""
        swap_tensor = self.get_swap_tensor(tensor_id)
        if swap_tensor is None or swap_tensor.stat != "init":
            return False
        if not self.migration_info.begin(tensor_id, "host", deadline):
            return False
        try:
            swap_tensor.launch_d2h(self.d2h_stream, self.event_pool)
            self.migration_info.attach_completion(tensor_id, event=swap_tensor.d2h_event)
        except Exception:
            self.migration_info.complete(tensor_id)
            raise
        with self._lock:
            self._stats["d2h_launched"] += 1
            self._stats["d2h_bytes"] += swap_tensor.storage_size
        return True

    def _release_one(self, swap_tensor, need_wait, do_resize):
        try:
            with torch.npu.device(self.device):
                swap_tensor.wait_d2h_and_release(
                    self.d2h_stream, self.event_pool, need_wait, do_resize)
            if do_resize and swap_tensor._released:
                with self._lock:
                    self._stats["d2h_released"] += 1
        finally:
            self.migration_info.complete(swap_tensor.tensor_id)

    @staticmethod
    def _finish_release(swap_tensor):
        future = swap_tensor._release_future
        if future is not None:
            future.result()
            swap_tensor._release_future = None

    def wait_d2h_and_release(self, tensor_id: int, need_wait: bool = True,
                             do_resize: bool = True) -> bool:
        """提交 D2H 释放；H2D 或 clear 前会等待对应任务完成。"""
        swap_tensor = self.get_swap_tensor(tensor_id)
        if swap_tensor is None:
            return False
        if swap_tensor._release_future is not None:
            return True
        if swap_tensor.stat != "d2h":
            return False

        if self._release_executor is not None and do_resize:
            # Event synchronize 和 storage resize 在专用 worker 中执行，避免
            # 阻塞训练线程；restore 时 _finish_release 提供逐 tensor 同步点。
            # 同一 hook 的后续 tensor 也必须确认自己的 event，不能继承第一次 wait。
            swap_tensor._release_future = self._release_executor.submit(
                self._release_one, swap_tensor, True, do_resize)
        else:
            self._release_one(swap_tensor, need_wait, do_resize)
        return True

    def _drain_d2h_before_first_h2d(self):
        """Prevent D2H release and H2D restore from overlapping across tensors."""
        if not self.drain_d2h_before_h2d or self._h2d_batch_started:
            return
        started = time.perf_counter()
        with self._lock:
            tensors = list(self._swap_tensors.values())
        for swap_tensor in tensors:
            if swap_tensor.stat == "d2h":
                self.wait_d2h_and_release(swap_tensor.tensor_id, need_wait=True, do_resize=True)
            self._finish_release(swap_tensor)
        self._h2d_batch_started = True
        with self._lock:
            self._stats["d2h_drain_count"] += 1
            self._stats["d2h_drain_ms"] += (time.perf_counter() - started) * 1000.0

    def launch_h2d(self, tensor_id: int, deadline: int = -1, force: bool = False) -> bool:
        """恢复 storage 并在独立 H2D 流上预取，必要时先完成 D2H。"""
        swap_tensor = self.get_swap_tensor(tensor_id)
        if swap_tensor is None:
            return False
        self._drain_d2h_before_first_h2d()
        self._finish_release(swap_tensor)
        if swap_tensor.stat == "d2h":
            self.wait_d2h_and_release(tensor_id, need_wait=True, do_resize=True)
            self._finish_release(swap_tensor)
        if swap_tensor.stat != "host":
            return False
        if (not force and self.max_h2d_inflight is not None and
                len(self._h2d_inflight) >= self.max_h2d_inflight):
            with self._lock:
                self._stats["h2d_throttled"] += 1
            return False
        if not self.migration_info.begin(tensor_id, "device", deadline):
            return False

        try:
            with torch.no_grad():
                if swap_tensor.tensor.data.untyped_storage().size() == 0:
                    swap_tensor.tensor.data.untyped_storage().resize_(swap_tensor.storage_size)
                    swap_tensor._released = False
            swap_tensor.launch_h2d(self.h2d_stream, self.event_pool, flag=False)
            self.migration_info.attach_completion(tensor_id, event=swap_tensor.h2d_event)
        except Exception:
            self.migration_info.complete(tensor_id)
            raise
        with self._lock:
            self._h2d_inflight.add(tensor_id)
            self._stats["h2d_launched"] += 1
            self._stats["h2d_bytes"] += swap_tensor.storage_size
        return True

    def _release_device_one(self, swap_tensor, producer_event):
        """Resize only after all already-enqueued consumers have completed."""
        try:
            with torch.npu.device(self.device):
                if producer_event is not None:
                    if not producer_event.query():
                        producer_event.synchronize()
                with torch.no_grad():
                    storage = swap_tensor.tensor.data.untyped_storage()
                    if storage.size() > 0:
                        storage.resize_(0)
            with self._lock:
                self._stats["device_released"] += 1
                self._stats["device_release_bytes"] += swap_tensor.storage_size
        finally:
            if producer_event is not None:
                self.event_pool.free(producer_event)

    def release_device(self, tensor_id: int) -> bool:
        """末次消费后释放 storage；host resize 等待消费者事件完成。"""
        swap_tensor = self.get_swap_tensor(tensor_id)
        if swap_tensor is None:
            swap_tensor = self.get_swap_tensor_ssd(tensor_id)
        if swap_tensor is None:
            return False
        if swap_tensor.stat == "h2d":
            self.wait_h2d_finished(tensor_id, need_wait=True)
        if swap_tensor.stat == "s2d":
            self.wait_s2d_finished(tensor_id, need_wait=True)
        if swap_tensor.stat != "device":
            return False

        producer_event = self.event_pool.alloc()
        producer_event.record()
        swap_tensor._released = True
        swap_tensor.stat = "released"
        if self._release_executor is not None and isinstance(swap_tensor, SwapTensor):
            swap_tensor._release_future = self._release_executor.submit(
                self._release_device_one, swap_tensor, producer_event)
        else:
            self._release_device_one(swap_tensor, producer_event)
        return True

    def wait_h2d_finished(self, tensor_id: int, need_wait: bool = True):
        """等待 H2D 完成，并关闭对应 migration entry。"""
        swap_tensor = self.get_swap_tensor(tensor_id)
        if swap_tensor and swap_tensor.stat == "h2d":
            swap_tensor.wait_h2d_finished(self.event_pool, need_wait)
            if need_wait:
                self.migration_info.complete(tensor_id)
            with self._lock:
                self._h2d_inflight.discard(tensor_id)
                self._stats["h2d_waited"] += 1

    def ensure_on_device(self, tensor_id: int) -> bool:
        """Consumer-side fallback for a missing launch/wait plan entry."""
        swap_tensor = self.get_swap_tensor(tensor_id)
        if swap_tensor is not None:
            if swap_tensor.stat == "device":
                return True
            if swap_tensor.stat == "h2d":
                self.wait_h2d_finished(tensor_id, need_wait=True)
                return swap_tensor.stat == "device"
            if swap_tensor.stat == "released":
                swap_tensor.stat = "host"
            if swap_tensor.stat in ("d2h", "host"):
                with self._lock:
                    self._stats["on_demand_restore"] = self._stats.get("on_demand_restore", 0) + 1
                self.launch_h2d(tensor_id, force=True)
                self.wait_h2d_finished(tensor_id, need_wait=True)
                return swap_tensor.stat == "device"
            return False

        swap_tensor = self.get_swap_tensor_ssd(tensor_id)
        if swap_tensor is None:
            return False
        if swap_tensor.stat == "device":
            return True
        if swap_tensor.stat == "s2d":
            self.wait_s2d_finished(tensor_id, need_wait=True)
            return swap_tensor.stat == "device"
        if swap_tensor.stat == "released":
            swap_tensor.stat = "ssd"
        if swap_tensor.stat not in ("d2s", "ssd"):
            return False
        if swap_tensor.stat == "d2s":
            swap_tensor.wait_d2s_and_release(self.prefetch_stream, self.event_pool, True, True)
        with torch.no_grad():
            if swap_tensor.tensor.data.untyped_storage().size() == 0:
                swap_tensor.tensor.data.untyped_storage().resize_(swap_tensor.storage_size)
                swap_tensor._released = False
        swap_tensor.launch_s2d(self.prefetch_stream, self.event_pool, flag=False)
        self.wait_s2d_finished(tensor_id, need_wait=True)
        with self._lock:
            self._stats["on_demand_restore"] = self._stats.get("on_demand_restore", 0) + 1
            self._stats["s2d_launched"] += 1
        return swap_tensor.stat == "device"
    
    def wait_s2d_finished(self, tensor_id: int, need_wait: bool = True):
        """等待 S2D 完成"""
        swap_tensor = self.get_swap_tensor_ssd(tensor_id)
        if swap_tensor and swap_tensor.stat == "s2d":
            swap_tensor.wait_s2d_finished(self.event_pool, need_wait)
            with self._lock:
                self._stats["s2d_waited"] += 1
    
    def clear(self):
        """同步传输流后清理本 batch 状态，并安全复用 pinned buffer。"""
        # buffer 只有在所有读写完成后才能回到池；否则下一 batch 可能覆盖
        # 仍在 D2H/H2D 中使用的主机内存。
        with self._lock:
            tensors = list(self._swap_tensors.values())
        for swap_tensor in tensors:
            self._finish_release(swap_tensor)
        self.d2h_stream.synchronize()
        if self.h2d_stream is not self.d2h_stream:
            self.h2d_stream.synchronize()
        for swap_tensor in tensors:
            if self.migration_info.is_in_migration(swap_tensor.tensor_id):
                self.migration_info.complete(swap_tensor.tensor_id)

        with self._lock:
            for swap_tensor in self._swap_tensors.values():
                if swap_tensor.d2h_event:
                    self.event_pool.free(swap_tensor.d2h_event)
                    swap_tensor.d2h_event = None
                if swap_tensor.h2d_event:
                    self.event_pool.free(swap_tensor.h2d_event)
                    swap_tensor.h2d_event = None

                if not swap_tensor._released and swap_tensor.tensor is not None:
                    try:
                        with torch.no_grad():
                            if swap_tensor.tensor.data.untyped_storage().size() > 0:
                                swap_tensor.tensor.data.untyped_storage().resize_(0)
                    except:
                        pass
                if self.host_buffer_pool is not None:
                    self.host_buffer_pool.release(swap_tensor.cpu_buffer)
                    swap_tensor.release_cpu_buffer()
            
            # SSD 路径使用 Future 做同步；清理前先等待未完成的异步 I/O，避免后台线程
            # 在 tensor storage 被释放后仍访问该 tensor。
            for swap_tensor in self._swap_tensors_ssd.values():
                if swap_tensor._d2s_future is not None:
                    try:
                        swap_tensor._d2s_future.result(timeout=30)
                    except Exception:
                        pass
                    swap_tensor._d2s_future = None
                if swap_tensor._s2d_future is not None:
                    try:
                        swap_tensor._s2d_future.result(timeout=30)
                    except Exception:
                        pass
                    swap_tensor._s2d_future = None
                
                if not swap_tensor._released and swap_tensor.tensor is not None:
                    try:
                        with torch.no_grad():
                            if swap_tensor.tensor.data.untyped_storage().size() > 0:
                                swap_tensor.tensor.data.untyped_storage().resize_(0)
                    except:
                        pass
            
            self._swap_tensors.clear()
            self._swap_tensors_ssd.clear()
            self.migration_info.clear()
            self._h2d_inflight.clear()
            self._h2d_batch_started = False
            # batch 结束清空延迟释放池（避免跨 batch 持续占用显存）
            self._lazy_release_pool.clear()
            self._lazy_released_bytes = 0

        # VMM 默认常驻物理 chunk；按需在每个 batch 边界归还完全空闲的
        # segment，避免 Reserved 随 batch 累积并触发硬帽 OOM。
        if self.empty_cache_on_clear:
            torch_npu.npu.empty_cache()

        if self.enable_logging:
            stats = self.get_stats()
            print(f"[SWAP] Batch complete. Stats: {stats}")
    
    def get_stats(self) -> dict:
        """获取累计传输统计和跨 batch pinned buffer 命中率。"""
        with self._lock:
            stats = dict(self._stats)
        if self.host_buffer_pool is not None:
            stats["host_buffer_pool"] = self.host_buffer_pool.stats()
        return stats
    
    def get_tensors_in_state(self, state: str):
        """获取特定状态的 SwapTensor 列表"""
        with self._lock:
            return [st for st in self._swap_tensors.values() if st.stat == state]
    
    def get_tensors_ssd_in_state(self, state: str):
        """获取特定状态的 SwapTensorSSD 列表"""
        with self._lock:
            return [st for st in self._swap_tensors_ssd.values() if st.stat == state]
    
    # ------------------------------------------------------------------
    # 延迟释放（Lazy Release）相关方法
    # ------------------------------------------------------------------
    def defer_release(self, swap_tensor):
        """
        把已经 offload 到 host/ssd 的 tensor 加入延迟释放池，不立即 resize(0)。
        调用前必须保证 wait_d2h / wait_d2s 已完成且 storage 仍持有 NPU 显存。
        """
        if swap_tensor is None or swap_tensor._released:
            return
        if swap_tensor.stat not in ("host", "ssd"):
            return
        
        # swap_tensor.storage_size 已经是 untyped_storage().size()，单位是字节
        storage_size = swap_tensor.storage_size
        entry = {
            "tensor": swap_tensor.tensor,
            "swap_tensor": swap_tensor,
            "bytes": storage_size,
            "tensor_id": swap_tensor.tensor_id,
            "state": swap_tensor.stat,
        }
        
        with self._lock:
            self._lazy_release_pool.append(entry)
            self._lazy_released_bytes += storage_size
            self._stats["lazy_deferred"] += 1
        
        if self.enable_logging:
            print(f"[LAZY] Deferred tensor {swap_tensor.tensor_id}, "
                  f"size={storage_size/1024**2:.2f} MB, stat={swap_tensor.stat}")
    
    def _do_resize_zero(self, entry):
        """真正执行 resize_(0) 释放一个延迟释放池中的条目"""
        tensor = entry["tensor"]
        swap_tensor = entry["swap_tensor"]
        try:
            with torch.no_grad():
                storage = tensor.data.untyped_storage()
                if storage.size() > 0:
                    storage.resize_(0)
                    swap_tensor._released = True
                    return entry["bytes"]
        except Exception as e:
            if self.enable_logging:
                print(f"[LAZY-WARN] Failed to release tensor {entry['tensor_id']}: {e}")
        return 0
    
    def emergency_release(self, required_size: int = None) -> int:
        """
        OOM 应急释放：从延迟释放池中挑选最佳候选并 resize_(0)。
        
        - 如果给出 required_size（字节），优先挑选 bytes 最接近的条目（绝对差最小）。
        - 未给出 required_size 时，优先释放最大的条目，成功率最高。
        - 返回实际释放的字节数。
        """
        with self._lock:
            pool = self._lazy_release_pool
            if not pool:
                return 0
            
            # 过滤掉已经释放或状态异常的条目
            valid = [e for e in pool
                     if not e["swap_tensor"]._released
                     and e["swap_tensor"].stat in ("host", "ssd")
                     and e["tensor"].data.untyped_storage().size() > 0]
            
            if not valid:
                self._lazy_release_pool = []
                return 0
            
            if required_size is not None and required_size > 0:
                # 只释放比申请量大的连续空间；否则释放小块只会制造更多碎片。
                # 在足够大的条目中选最小的一个，尽量减少浪费。
                fitting = [e for e in valid if e["bytes"] > required_size]
                if fitting:
                    candidate = min(fitting, key=lambda e: e["bytes"])
                else:
                    return 0
            else:
                candidate = max(valid, key=lambda e: e["bytes"])
            
            # 必须通过 identity/index 删除，不能 list.remove(dict)：
            # dict 里含有 torch.Tensor，== 比较会触发 tensor 逐元素比较，
            # 形状不同会报 "The size of tensor a ... must match ..." 错误。
            removed = False
            for idx, entry in enumerate(pool):
                if entry is candidate:
                    pool.pop(idx)
                    removed = True
                    break
            if not removed:
                # 防御：理论上一定能找到
                return 0
            self._lazy_released_bytes -= candidate["bytes"]
        
        freed = self._do_resize_zero(candidate)
        self._stats["lazy_emergency_released"] += 1
        
        # 应急释放对诊断 OOM/碎片至关重要，始终打印（到 stderr）
        print(
            f"[LAZY-OOM] Released tensor_id={candidate['tensor_id']} "
            f"module={candidate['swap_tensor'].module_name} "
            f"state={candidate['state']} "
            f"pool_size={candidate['bytes']/1024**2:.2f}MB "
            f"freed={freed/1024**2:.2f}MB "
            f"required={required_size/1024**2 if required_size else 'N/A'}MB "
            f"remaining_pool={len(self._lazy_release_pool)}",
            file=sys.stderr, flush=True,
        )
        
        return freed
    
    def emergency_release_until(self, required_size: int) -> int:
        """持续释放直到累计释放量 >= required_size 或池子为空"""
        total_freed = 0
        while total_freed < required_size and self._lazy_release_pool:
            freed = self.emergency_release(required_size - total_freed)
            if freed == 0:
                break
            total_freed += freed
        return total_freed
    
    def flush_lazy_release_pool(self, count_stats: bool = False):
        """清空延迟释放池（例如 batch 结束时调用，避免跨 batch 持有显存）"""
        total = 0
        with self._lock:
            pool = self._lazy_release_pool
            self._lazy_release_pool = []
        
        for entry in pool:
            freed = self._do_resize_zero(entry)
            if freed > 0:
                total += freed
                if count_stats:
                    self._stats["lazy_emergency_released"] += 1
        
        self._lazy_released_bytes = 0
        if self.enable_logging and total > 0:
            print(f"[LAZY] Flush pool, total freed={total/1024**2:.2f} MB")
        return total
    
    def get_lazy_release_stats(self) -> dict:
        """获取延迟释放池统计"""
        with self._lock:
            return {
                "pool_size": len(self._lazy_release_pool),
                "deferred_bytes": self._lazy_released_bytes,
                "deferred_mb": round(self._lazy_released_bytes / 1024**2, 2),
                "lazy_deferred": self._stats["lazy_deferred"],
                "lazy_emergency_released": self._stats["lazy_emergency_released"],
            }
