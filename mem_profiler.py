#!/usr/bin/env python3
"""
Batch 内部显存变化分析工具
用于捕获迁移导致的显存波动
"""

import torch
import torch_npu
import json
import time
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
import threading


@dataclass
class MemSnapshot:
    """显存快照"""
    timestamp: float          # 相对 batch 开始的时间（ms）
    phase: str                # 阶段标记
    allocated: float          # 当前已分配（MB）
    reserved: float           # 当前预留（MB）
    inactive: float           # 碎片/不活跃（MB）
    tensor_count: int = 0     # swap 中的 tensor 数量
    swap_stats: Dict = None   # swap 统计信息


class BatchMemProfiler:
    """
    Batch 级别显存分析器
    
    采样点：
    1. batch_start: batch 开始（zero_grad 后）
    2. fwd_peak: forward 完成（理论显存峰值）
    3. fwd_post: forward 后（启动 D2H 后）
    4. bwd_start: backward 开始
    5. bwd_peak: backward 中（H2D 恢复后）
    6. batch_end: batch 结束（clear 后）
    """
    
    def __init__(self, device: int, log_file: str = "mem_trace.jsonl"):
        self.device = device
        self.log_file = log_file
        self.snapshots: List[MemSnapshot] = []
        self.batch_start_time: float = 0
        self.enabled: bool = False
        self._lock = threading.Lock()
        
        # 清空旧日志
        with open(log_file, 'w') as f:
            pass
    
    def enable(self):
        self.enabled = True
    
    def disable(self):
        self.enabled = False
    
    def _get_mem_stats(self) -> tuple:
        """获取当前显存详情（MB）"""
        stats = torch.npu.memory_stats(self.device)
        allocated = stats['allocated_bytes.all.current'] / 1024**2
        reserved = stats['reserved_bytes.all.current'] / 1024**2
        inactive = stats.get('inactive_split_bytes.all', 0) / 1024**2
        return allocated, reserved, inactive
    
    def record(self, phase: str, swap_manager=None):
        """记录显存快照"""
        if not self.enabled:
            return
        
        with self._lock:
            timestamp = (time.time() - self.batch_start_time) * 1000  # ms
            allocated, reserved, inactive = self._get_mem_stats()
            
            tensor_count = 0
            swap_stats = None
            if swap_manager is not None:
                tensor_count = len(swap_manager._swap_tensors)
                swap_stats = swap_manager.get_stats()
            
            snapshot = MemSnapshot(
                timestamp=round(timestamp, 2),
                phase=phase,
                allocated=round(allocated, 2),
                reserved=round(reserved, 2),
                inactive=round(inactive, 2),
                tensor_count=tensor_count,
                swap_stats=swap_stats
            )
            
            self.snapshots.append(snapshot)
            
            # 实时写入文件（便于中断后分析）
            with open(self.log_file, 'a') as f:
                f.write(json.dumps(asdict(snapshot)) + '\n')
    
    def start_batch(self):
        """标记 batch 开始"""
        if not self.enabled:
            return
        self.batch_start_time = time.time()
        self.snapshots = []  # 清空上一轮
        self.record("batch_start")
    
    def end_batch(self, swap_manager=None):
        """标记 batch 结束"""
        if not self.enabled:
            return
        self.record("batch_end", swap_manager)
    
    def get_summary(self) -> Dict:
        """获取 batch 显存摘要"""
        if len(self.snapshots) < 2:
            return {}
        
        mem_values = [s.allocated for s in self.snapshots]
        return {
            "peak_mb": max(mem_values),
            "valley_mb": min(mem_values),
            "delta_mb": max(mem_values) - min(mem_values),
            "start_mb": mem_values[0],
            "end_mb": mem_values[-1],
            "phases": len(self.snapshots)
        }
    
    def print_summary(self):
        """打印摘要"""
        summary = self.get_summary()
        if summary:
            print(f"\n[MEM-PROF] Batch Peak: {summary['peak_mb']:.1f}MB, "
                  f"Delta: {summary['delta_mb']:.1f}MB, "
                  f"Phases: {summary['phases']}")


class GlobalMemTracker:
    """
    全局显存跟踪器（每 N 个 batch 打印一次统计）
    """
    def __init__(self, device: int, print_interval: int = 50):
        self.device = device
        self.print_interval = print_interval
        self.batch_mem_peaks: List[float] = []
        self.last_peak: float = 0
    
    def record_batch_peak(self, peak_mb: float):
        """记录每个 batch 的峰值"""
        self.batch_mem_peaks.append(peak_mb)
        self.last_peak = peak_mb
    
    def print_stats(self, batch_idx: int):
        """定期打印统计"""
        if batch_idx % self.print_interval == 0 and self.batch_mem_peaks:
            recent = self.batch_mem_peaks[-self.print_interval:]
            avg_peak = sum(recent) / len(recent)
            max_peak = max(recent)
            min_peak = min(recent)
            print(f"\n[MEM-STAT] Last {len(recent)} batches: "
                  f"Avg={avg_peak:.1f}MB, Max={max_peak:.1f}MB, Min={min_peak:.1f}MB, "
                  f"Var={max_peak-min_peak:.1f}MB")
