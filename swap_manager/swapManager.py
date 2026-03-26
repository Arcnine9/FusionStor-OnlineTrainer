# swapManager.py：激进优化版 - 立即释放显存，异步确认 + 强制同步点
import torch
import torch_npu  # 这会注册 npu 设备到 torch 模块
from typing import Dict, Optional
import threading


class EventPool:
    """Event 复用池"""
    def __init__(self, num_events=64, device=None):
        if device is None:
            device = torch_npu.npu.current_device()
        self.device = device
        self.pool = []
        # ★ 修复：使用 torch.npu.device 作为上下文管理器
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
    """使用 pin_memory 加速传输"""
    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor
        self.size = tensor.size()
        self.storage_size = tensor.storage().size()
        self.is_slice_tensor = tensor.storage().size() != tensor.numel()

        # pin_memory 加速 H2D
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


class SwapManager:
    """激进优化：立即释放，异步确认，强制同步点"""

    def __init__(self, device=None, num_events: int = 64, verbose: bool = True):
        if device is None:
            self.device = torch_npu.npu.current_device()
        else:
            self.device = device if isinstance(device, int) else device.index

        self.swap_tensors: Dict[int, SwapTensor] = {}
        self._verbose = verbose
        self._stats = {
            "total_released_mb": 0.0,
            "immediate_releases": 0,
            "forced_sync_count": 0,  # 强制同步次数（性能警告）
            "async_skip_count": 0      # 异步跳过的tensor数
        }
        self._lock = threading.Lock()

        # ★ 修复：使用 torch.npu.device 作为上下文管理器
        with torch.npu.device(self.device):
            self.event_pool = EventPool(num_events=num_events, device=self.device)
            self.prefetch_stream = torch_npu.npu.Stream(device=self.device)
            self._cached_compute_stream: Optional[torch_npu.npu.Stream] = None

    def _get_compute_stream(self):
        if self._cached_compute_stream is None:
            self._cached_compute_stream = torch_npu.npu.current_stream()
        return self._cached_compute_stream

    def _get_memory_info(self) -> dict:
        """获取当前显存信息"""
        allocated = torch_npu.npu.memory_allocated(self.device) / 1024 / 1024
        reserved = torch_npu.npu.memory_reserved(self.device) / 1024 / 1024
        return {"allocated_mb": allocated, "reserved_mb": reserved}

    def _immediate_release(self, tensor_id: int, st: SwapTensor, context: str = "async"):
        """
        立即执行 resize_(0) 释放显存并记录详细日志
        context: "async" (wait_d2h异步发现完成), "forced" (launch_h2d强制同步后)
        """
        try:
            # 计算释放大小
            storage_size = st.tensor.storage().size()
            dtype_size = st.tensor.element_size()
            bytes_released = storage_size * dtype_size
            mb_released = bytes_released / 1024 / 1024
            
            # 执行释放
            # ★ 修复：使用 torch.npu.device 作为上下文管理器
            with torch.npu.device(self.device):
                st.tensor.storage().resize_(0)
            
            # 更新统计
            with self._lock:
                self._stats["total_released_mb"] += mb_released
                if context == "async":
                    self._stats["immediate_releases"] += 1
                else:
                    self._stats["forced_sync_count"] += 1
            
            # 详细日志
            if self._verbose:
                mem_info = self._get_memory_info()
                print(f"[SWAP-MEMORY] [{context.upper()}] Tensor {tensor_id}: "
                      f"Released {mb_released:.2f} MB (storage: {storage_size}) | "
                      f"Total released: {self._stats['total_released_mb']:.2f} MB | "
                      f"NPU allocated: {mem_info['allocated_mb']:.2f} MB")
            
            return True
            
        except Exception as e:
            if self._verbose:
                print(f"[SWAP-WARN] Failed to release tensor {tensor_id}: {e}")
            return False

    def add_swap_tensor(self, tensor_id: int, tensor: torch.Tensor):
        if tensor.device.index != self.device:
            raise RuntimeError(f"Device mismatch: {tensor.device} vs {self.device}")
        self.swap_tensors[tensor_id] = SwapTensor(tensor)

    def get_swap_tensor(self, tensor_id: int):
        return self.swap_tensors.get(tensor_id, None)

    def launch_d2h(self, tensor_id: int, compute_stream=None):
        """立即在后台启动 D2H，不阻塞"""
        st = self.swap_tensors[tensor_id]
        if st.stat != "device":
            return

        if compute_stream is None:
            compute_stream = self._get_compute_stream()

        # 让 prefetch_stream 等待计算就绪，然后启动传输
        ready_event = torch_npu.npu.Event()
        ready_event.record(compute_stream)
        self.prefetch_stream.wait_event(ready_event)

        st.d2h_event = self.event_pool.acquire()

        with torch.no_grad():
            # ★ 修复：使用 torch.npu.stream 替代 torch_npu.npu.stream（如果存在兼容性问题）
            # 注意：stream 上下文管理器通常也是通过 torch.npu.stream 访问
            with torch.npu.stream(self.prefetch_stream):
                if st.is_slice_tensor:
                    st.tensor_cpu.copy_(st.tensor, non_blocking=True)
                else:
                    st.tensor_cpu.storage().copy_(st.tensor.storage(), non_blocking=True)
                st.d2h_event.record(self.prefetch_stream)

        st.stat = "d2h_inflight"

    def wait_d2h_finished(self, tensor_id: int, compute_stream=None, need_wait: bool = False):
        """
        ★ 关键改进：异步确认，不阻塞。
        - 如果 D2H 已完成（event.query()=True）：立即释放显存，记录日志
        - 如果 D2H 未完成：输出警告日志（理想情况不应发生），不阻塞，不释放（留给 launch_h2d 强制处理）
        """
        st = self.swap_tensors[tensor_id]
        if st.stat != "d2h_inflight":
            return

        compute_stream = compute_stream or self._get_compute_stream()
        
        # 检查是否已完成（非阻塞查询）
        if st.d2h_event is not None and not st.d2h_event.query():
            # ★ 关键：未完成，输出警告（理想调度下不应发生）
            if self._verbose:
                print(f"[SWAP-WARN] wait_d2h: Tensor {tensor_id} D2H NOT completed yet! "
                      f"(expected completed before wait_d2h call, async mode continues)")
            with self._lock:
                self._stats["async_skip_count"] += 1
            # 不阻塞，不释放，保持 d2h_inflight 状态
            return
        
        # 已完成，释放 event
        if st.d2h_event is not None:
            self.event_pool.release(st.d2h_event)
            st.d2h_event = None
        
        # ★ 关键：立即释放显存（resize 0）
        self._immediate_release(tensor_id, st, context="async")
        st.stat = "host"

    def sync_all_d2h(self, tensor_ids: list, compute_stream=None, need_wait: bool = False):
        """
        批量同步 D2H。
        need_wait=False（异步批量）：对每个 tensor，若完成立即释放，若未完成警告并跳过（不阻塞）
        need_wait=True（同步批量）：强制等待所有完成并释放（用于清理）
        """
        compute_stream = compute_stream or self._get_compute_stream()
        
        completed_count = 0
        skipped_count = 0

        for tid in tensor_ids:
            st = self.swap_tensors.get(tid)
            if not st or st.stat != "d2h_inflight":
                continue
            
            event = st.d2h_event
            
            if need_wait and event is not None:
                # 同步模式：强制等待
                compute_stream.wait_event(event)
            
            # 检查是否可释放
            can_release = False
            if event is None:
                can_release = True  # 无 event 认为已完成
            elif need_wait:
                can_release = True  # 已强制等待
                self.event_pool.release(event)
                st.d2h_event = None
            else:
                # 异步模式：查询状态
                if event.query():
                    can_release = True
                    self.event_pool.release(event)
                    st.d2h_event = None
                else:
                    can_release = False
            
            if can_release:
                self._immediate_release(tid, st, context="async")
                st.stat = "host"
                completed_count += 1
            else:
                # 异步模式且未完成
                if self._verbose:
                    print(f"[SWAP-WARN] sync_all_d2h: Tensor {tid} D2H not completed, "
                          f"skipping release (async mode)")
                skipped_count += 1
        
        if self._verbose and (completed_count > 0 or skipped_count > 0):
            print(f"[SWAP-MEMORY] Batch async check: {completed_count} released, "
                  f"{skipped_count} skipped (in flight)")

    def launch_h2d(self, tensor_id: int, compute_stream=None, flag: bool = True):
        """
        在后台启动 H2D。
        ★ 关键改进：如果 D2H 还未完成（之前异步跳过了），强制同步等待并警告，
        然后立即释放显存（resize 0），再 resize 回来恢复。
        """
        st = self.swap_tensors[tensor_id]
        
        # ★ 关键检查：如果 D2H 还在传输中，必须强制同步（数据完整性要求）
        if st.stat == "d2h_inflight":
            if st.d2h_event is not None and not st.d2h_event.query():
                # 强制同步等待
                compute_stream = compute_stream or self._get_compute_stream()
                if self._verbose:
                    print(f"[SWAP-WARN] launch_h2d: Tensor {tensor_id} D2H still in flight! "
                          f"Forcing synchronization before H2D (performance warning)")
                compute_stream.wait_event(st.d2h_event)
            
            # 现在已完成，释放 event
            if st.d2h_event is not None:
                self.event_pool.release(st.d2h_event)
                st.d2h_event = None
            
            # 立即释放显存（尽管马上又要分配，但为了状态正确性）
            self._immediate_release(tensor_id, st, context="forced")
            st.stat = "host"
        
        if st.stat != "host":
            return

        if compute_stream is None:
            compute_stream = self._get_compute_stream()

        # 恢复 storage（重新分配显存）
        if flag:
            # ★ 修复：使用 torch.npu.device
            with torch.npu.device(self.device):
                st.tensor.storage().resize_(st.storage_size)

        backward_event = torch_npu.npu.Event()
        backward_event.record(compute_stream)
        self.prefetch_stream.wait_event(backward_event)

        st.h2d_event = self.event_pool.acquire()

        with torch.no_grad():
            # ★ 修复：使用 torch.npu.stream
            with torch.npu.stream(self.prefetch_stream):
                if st.is_slice_tensor:
                    st.tensor.copy_(st.tensor_cpu, non_blocking=True)
                else:
                    st.tensor.storage().copy_(st.tensor_cpu.storage(), non_blocking=True)
                st.h2d_event.record(self.prefetch_stream)

        st.stat = "h2d_inflight"

    def wait_h2d_finished(self, tensor_id: int, compute_stream=None, need_wait: bool = True):
        """H2D 等待（通常需要阻塞等待数据就绪）"""
        st = self.swap_tensors.get(tensor_id)
        if st is None or st.stat != "h2d_inflight":
            return

        compute_stream = compute_stream or self._get_compute_stream()

        if need_wait and st.h2d_event is not None:
            # 先查询，已完成则跳过 wait
            if not st.h2d_event.query():
                compute_stream.wait_event(st.h2d_event)
            self.event_pool.release(st.h2d_event)
            st.h2d_event = None

        st.stat = "device"

    def h2d_prefetch(self, tensor_ids: list, compute_stream=None):
        """
        批量预取 H2D。
        对每个 tensor，若发现 D2H 未完成，强制同步并警告。
        """
        compute_stream = compute_stream or self._get_compute_stream()

        for tid in tensor_ids:
            st = self.swap_tensors.get(tid)
            if not st or st.stat != "host":
                # 检查是否还在 d2h_inflight（未完成）
                if st and st.stat == "d2h_inflight":
                    # 强制同步
                    if st.d2h_event is not None:
                        if self._verbose:
                            print(f"[SWAP-WARN] h2d_prefetch: Tensor {tid} D2H not ready, forcing sync")
                        compute_stream.wait_event(st.d2h_event)
                        self.event_pool.release(st.d2h_event)
                        st.d2h_event = None
                    # 释放显存
                    self._immediate_release(tid, st, context="forced")
                    st.stat = "host"
                else:
                    continue
            
            # 现在 stat 应该是 host，恢复 storage
            # ★ 修复：使用 torch.npu.device
            with torch.npu.device(self.device):
                st.tensor.storage().resize_(st.storage_size)

            with torch.no_grad():
                # ★ 修复：使用 torch.npu.stream
                with torch.npu.stream(self.prefetch_stream):
                    if st.is_slice_tensor:
                        st.tensor.copy_(st.tensor_cpu, non_blocking=True)
                    else:
                        st.tensor.storage().copy_(st.tensor_cpu.storage(), non_blocking=True)

            st.stat = "h2d_inflight"

    def clear(self):
        """清理所有资源，强制同步并释放所有剩余显存"""
        if self._verbose and self.swap_tensors:
            print(f"[SWAP-MEMORY] Cleaning up {len(self.swap_tensors)} tensors, "
                  f"forcing sync for any remaining async transfers...")
        
        # 强制处理所有剩余的 d2h_inflight
        for tid, st in self.swap_tensors.items():
            if st.stat == "d2h_inflight":
                if st.d2h_event is not None:
                    st.d2h_event.synchronize()  # 强制完成
                    self.event_pool.release(st.d2h_event)
                    st.d2h_event = None
                # 强制释放
                self._immediate_release(tid, st, context="forced")
            st.tensor_cpu = None
            st.d2h_event = None
            st.h2d_event = None
        
        self.swap_tensors.clear()
        self._cached_compute_stream = None
        
        # 输出最终统计
        if self._verbose:
            print(f"[SWAP-MEMORY-SUMMARY] Total released: {self._stats['total_released_mb']:.2f} MB "
                  f"({self._stats['immediate_releases']} immediate, "
                  f"{self._stats['forced_sync_count']} forced sync, "
                  f"{self._stats['async_skip_count']} async skips)")

    def is_h2d_finished(self, tensor_id: int) -> bool:
        st = self.swap_tensors.get(tensor_id)
        if st is None or st.stat != "h2d_inflight":
            return True
        if st.h2d_event is None:
            return True
        return st.h2d_event.query()

    def debug_status(self):
        for tid, st in self.swap_tensors.items():
            d2h_done = st.d2h_event.query() if st.d2h_event else True
            h2d_done = st.h2d_event.query() if st.h2d_event else True
            print(f"[DEBUG] Tensor {tid}: stat={st.stat}, d2h_done={d2h_done}, h2d_done={h2d_done}")