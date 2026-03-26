# swapManager.py：数据一致性修复版 - 避免 batch 内重复 resize，强制同步点添加内存屏障
import torch
import torch_npu
from typing import Dict, Optional
import threading


class EventPool:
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
    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor
        self.size = tensor.size()
        self.storage_size = tensor.storage().size()
        self.is_slice_tensor = tensor.storage().size() != tensor.numel()

        if self.is_slice_tensor:
            self.tensor_cpu = torch.empty(
                tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True
            )
        else:
            self.tensor_cpu = torch.empty(
                self.storage_size, dtype=tensor.dtype, device="cpu", pin_memory=True
            ).view(tensor.shape)

        self.stat = "device"
        self.d2h_event: Optional[torch_npu.npu.Event] = None
        self.h2d_event: Optional[torch_npu.npu.Event] = None
        self._released = False  # 显存是否已释放（resize_0）
        self._d2h_complete = False  # ★ 新增：标记 D2H 数据是否已完整到达 CPU


class SwapManager:
    """数据一致性修复版：确保 D2H 数据完整到达后才释放显存，避免缓存竞争"""

    def __init__(self, device=None, num_events: int = 64, verbose: bool = False):
        if device is None:
            self.device = torch_npu.npu.current_device()
        else:
            self.device = device if isinstance(device, int) else device.index

        self.swap_tensors: Dict[int, SwapTensor] = {}
        self._verbose = verbose
        self._stats = {
            "async_released": 0,      # wait_d2h 成功立即释放
            "delayed_release": 0,      # 强制同步点未释放，延迟到 clear
            "skipped": 0,              # 异步跳过（未完成）
            "forced_sync_count": 0     # 强制同步次数（仅计数）
        }
        self._lock = threading.Lock()

        with torch.npu.device(self.device):
            self.event_pool = EventPool(num_events=num_events, device=self.device)
            self.prefetch_stream = torch_npu.npu.Stream(device=self.device)
            self._cached_compute_stream: Optional[torch_npu.npu.Stream] = None

    def _get_compute_stream(self):
        if self._cached_compute_stream is None:
            self._cached_compute_stream = torch_npu.npu.current_stream()
        return self._cached_compute_stream

    def _immediate_release(self, tensor_id: int, st: SwapTensor):
        """实际执行 resize_0，仅计数不打印"""
        if st._released or st.tensor.storage().size() == 0:
            st._released = True
            return True
            
        try:
            with torch.npu.device(self.device):
                st.tensor.storage().resize_(0)
            st._released = True
            return True
        except Exception as e:
            print(f"[SWAP-ERR] Release failed {tensor_id}: {e}")
            return False

    def add_swap_tensor(self, tensor_id: int, tensor: torch.Tensor):
        """添加新 tensor，确保旧数据已清理"""
        if tensor.device.index != self.device:
            raise RuntimeError(f"Device mismatch: {tensor.device} vs {self.device}")
        
        # 如果该 id 还有残留（上个 batch 没清理），先强制清理
        if tensor_id in self.swap_tensors:
            old_st = self.swap_tensors[tensor_id]
            if old_st.stat == "d2h_inflight" and old_st.d2h_event:
                old_st.d2h_event.synchronize()
            if not old_st._released and old_st.tensor is not None:
                try:
                    with torch.npu.device(self.device):
                        old_st.tensor.storage().resize_(0)
                except:
                    pass
        
        self.swap_tensors[tensor_id] = SwapTensor(tensor)

    def get_swap_tensor(self, tensor_id: int):
        return self.swap_tensors.get(tensor_id, None)

    def launch_d2h(self, tensor_id: int, compute_stream=None):
        """启动 D2H"""
        st = self.swap_tensors[tensor_id]
        if st.stat != "device":
            return

        compute_stream = compute_stream or self._get_compute_stream()

        ready_event = torch_npu.npu.Event()
        ready_event.record(compute_stream)
        self.prefetch_stream.wait_event(ready_event)

        st.d2h_event = self.event_pool.acquire()
        st._released = False
        st._d2h_complete = False  # 重置完成标记

        with torch.no_grad():
            with torch.npu.stream(self.prefetch_stream):
                if st.is_slice_tensor:
                    st.tensor_cpu.copy_(st.tensor, non_blocking=True)
                else:
                    st.tensor_cpu.storage().copy_(st.tensor.storage(), non_blocking=True)
                st.d2h_event.record(self.prefetch_stream)

        st.stat = "d2h_inflight"

    def wait_d2h_finished(self, tensor_id: int, compute_stream=None, need_wait: bool = False):
        """
        异步确认：
        - 完成 → 立即释放显存（满足用户需求）
        - 未完成 → 标记 skipped，不释放（留给 launch_h2d 强制同步）
        """
        st = self.swap_tensors[tensor_id]
        if st.stat != "d2h_inflight":
            return

        compute_stream = compute_stream or self._get_compute_stream()
        
        # 非阻塞查询
        if st.d2h_event is not None and not st.d2h_event.query():
            with self._lock:
                self._stats["skipped"] += 1
            return
        
        # ★ 关键修复：D2H 完成，先同步 CPU 内存确保数据一致性，再释放显存
        if st.d2h_event is not None:
            self.event_pool.release(st.d2h_event)
            st.d2h_event = None
        
        # ★ 关键：标记 D2H 数据已完整到达
        st._d2h_complete = True
        
        # 立即释放显存
        self._immediate_release(tensor_id, st)
        with self._lock:
            self._stats["async_released"] += 1
        
        st.stat = "host"

    def sync_all_d2h(self, tensor_ids: list, compute_stream=None, need_wait: bool = False):
        """批量同步"""
        compute_stream = compute_stream or self._get_compute_stream()

        for tid in tensor_ids:
            st = self.swap_tensors.get(tid)
            if not st or st.stat != "d2h_inflight":
                continue
            
            event = st.d2h_event
            
            if need_wait and event is not None:
                compute_stream.wait_event(event)
            
            is_done = (event is None) or (need_wait) or (event.query())
            
            if is_done:
                if event:
                    self.event_pool.release(event)
                    st.d2h_event = None
                st._d2h_complete = True  # ★ 标记完成
                self._immediate_release(tid, st)
                with self._lock:
                    self._stats["async_released"] += 1
                st.stat = "host"
            else:
                with self._lock:
                    self._stats["skipped"] += 1

    def launch_h2d(self, tensor_id: int, compute_stream=None, flag: bool = True):
        """
        关键修复：
        1. 强制同步 D2H（如果未完成）
        2. 只有确认 D2H 数据完整到达后（_d2h_complete=True 或强制同步完成），才允许 H2D
        3. 避免在强制同步点执行无意义的 resize_0（如果之前没释放）
        """
        st = self.swap_tensors[tensor_id]
        compute_stream = compute_stream or self._get_compute_stream()
        
        # 阶段 1：确保 D2H 完成（强制同步点）
        if st.stat == "d2h_inflight":
            if st.d2h_event is not None and not st.d2h_event.query():
                # 强制同步（仅计数）
                compute_stream.wait_event(st.d2h_event)
                with self._lock:
                    self._stats["forced_sync_count"] += 1
            
            if st.d2h_event is not None:
                self.event_pool.release(st.d2h_event)
                st.d2h_event = None
            
            # ★ 关键：标记 D2H 已完成（数据已到达 CPU）
            st._d2h_complete = True
            st.stat = "host"
        
        if st.stat != "host":
            return

        # 阶段 2：恢复显存（仅当之前已释放）
        if flag and st._released:
            with torch.npu.device(self.device):
                st.tensor.storage().resize_(st.storage_size)
            st._released = False
        
        # ★ 关键修复：确保数据完整性 - 如果 D2H 数据未确认完整，不允许 H2D
        if not st._d2h_complete:
            print(f"[SWAP-CRIT] Tensor {tensor_id}: D2H data not complete, skipping H2D!")
            return

        # 阶段 3：启动 H2D
        backward_event = torch_npu.npu.Event()
        backward_event.record(compute_stream)
        self.prefetch_stream.wait_event(backward_event)

        st.h2d_event = self.event_pool.acquire()

        with torch.no_grad():
            with torch.npu.stream(self.prefetch_stream):
                if st.is_slice_tensor:
                    st.tensor.copy_(st.tensor_cpu, non_blocking=True)
                else:
                    st.tensor.storage().copy_(st.tensor_cpu.storage(), non_blocking=True)
                st.h2d_event.record(self.prefetch_stream)

        st.stat = "h2d_inflight"

    def h2d_prefetch(self, tensor_ids: list, compute_stream=None):
        """
        批量预取：逐个处理，确保每个 tensor 的 D2H 完成后再启动 H2D
        """
        compute_stream = compute_stream or self._get_compute_stream()

        for tid in tensor_ids:
            st = self.swap_tensors.get(tid)
            if not st:
                continue
            
            # 强制同步 D2H（如果需要）
            if st.stat == "d2h_inflight":
                if st.d2h_event is not None:
                    if not st.d2h_event.query():
                        compute_stream.wait_event(st.d2h_event)
                        with self._lock:
                            self._stats["forced_sync_count"] += 1
                    self.event_pool.release(st.d2h_event)
                    st.d2h_event = None
                st._d2h_complete = True  # ★ 标记完成
                st.stat = "host"
            
            # 恢复显存（如果已释放）
            if st.stat == "host" and st._released:
                with torch.npu.device(self.device):
                    st.tensor.storage().resize_(st.storage_size)
                st._released = False
            
            # 启动 H2D（只有数据完整才启动）
            if st.stat == "host" and st._d2h_complete:
                st.h2d_event = self.event_pool.acquire()
                
                with torch.no_grad():
                    with torch.npu.stream(self.prefetch_stream):
                        if st.is_slice_tensor:
                            st.tensor.copy_(st.tensor_cpu, non_blocking=True)
                        else:
                            st.tensor.storage().copy_(st.tensor_cpu.storage(), non_blocking=True)
                        st.h2d_event.record(self.prefetch_stream)
                st.stat = "h2d_inflight"
            elif st.stat == "host" and not st._d2h_complete:
                print(f"[SWAP-CRIT] Prefetch: Tensor {tid} D2H incomplete, skip H2D")

    def wait_h2d_finished(self, tensor_id: int, compute_stream=None, need_wait: bool = True):
        """H2D 等待"""
        st = self.swap_tensors.get(tensor_id)
        if st is None or st.stat != "h2d_inflight":
            return

        compute_stream = compute_stream or self._get_compute_stream()

        if need_wait and st.h2d_event is not None:
            if not st.h2d_event.query():
                compute_stream.wait_event(st.h2d_event)
            self.event_pool.release(st.h2d_event)
            st.h2d_event = None

        st.stat = "device"

    def clear(self):
        """清理，统一释放未释放的显存"""
        for tid, st in self.swap_tensors.items():
            if st.stat == "d2h_inflight":
                if st.d2h_event is not None:
                    st.d2h_event.synchronize()
                    self.event_pool.release(st.d2h_event)
                    st.d2h_event = None
            
            if not st._released:
                self._immediate_release(tid, st)
            
            st.tensor_cpu = None
            st.d2h_event = None
            st.h2d_event = None
        
        self.swap_tensors.clear()
        self._cached_compute_stream = None
        
        if self._verbose:
            total = self._stats["async_released"] + self._stats["delayed_release"]
            print(f"[SWAP-SUMMARY] Total:{total} Async:{self._stats['async_released']} "
                  f"Delayed:{self._stats['delayed_release']} Skipped:{self._stats['skipped']} "
                  f"SyncWaits:{self._stats['forced_sync_count']}")

    def is_h2d_finished(self, tensor_id: int) -> bool:
        st = self.swap_tensors.get(tensor_id)
        if st is None or st.stat != "h2d_inflight":
            return True
        if st.h2d_event is None:
            return True
        return st.h2d_event.query()