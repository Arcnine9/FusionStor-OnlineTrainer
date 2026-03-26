#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
SwapManager 带宽测试工具
测试 D2H 和 H2D 传输带宽，验证当前实现的传输性能
"""

import torch
import torch_npu
import time
import numpy as np
from typing import List, Tuple
import sys
import os

# 添加路径以导入 SwapManager
sys.path.insert(0, '/home/user8/FusionStore/OnlineTrainer')
from swap_manager.swapManager import SwapManager


class SwapBandwidthTester:
    def __init__(self, device_id: int = 7, warmup_iters: int = 5, test_iters: int = 20):
        self.device_id = device_id
        self.warmup_iters = warmup_iters
        self.test_iters = test_iters
        
        # 设置设备
        torch.npu.set_device(device_id)
        self.device = torch.device(f"npu:{device_id}")
        
        # 初始化 SwapManager（关闭 verbose 避免日志干扰）
        with torch.npu.device(device_id):
            self.swap_manager = SwapManager(device=device_id, num_events=128, verbose=False)
        
        # 创建计时事件
        self.start_event = torch_npu.npu.Event(enable_timing=True)
        self.end_event = torch_npu.npu.Event(enable_timing=True)
        
        # 测试数据大小（匹配你之前看到的 300MB-700MB 范围，以及更小的测试点）
        self.test_sizes_mb = [50, 100, 200, 346, 472, 675, 1024]  # MB
        
        print(f"[INIT] 使用 NPU 设备: {device_id}")
        print(f"[INIT] 测试迭代次数: {warmup_iters} (warmup) + {test_iters} (test)")
        print("-" * 80)

    def _create_tensor(self, size_mb: int) -> torch.Tensor:
        """创建指定大小的测试 tensor（float32，4 bytes/elem）"""
        num_elements = (size_mb * 1024 * 1024) // 4  # float32 = 4 bytes
        # 创建方形 tensor 接近目标大小
        dim = int(np.sqrt(num_elements))
        tensor = torch.randn(dim, dim, dtype=torch.float32, device=self.device)
        
        actual_size_mb = tensor.numel() * 4 / 1024 / 1024
        return tensor, actual_size_mb

    def test_d2h_bandwidth(self) -> List[Tuple[float, float]]:
        """
        测试 D2H（Device to Host）带宽
        测量方式：同步等待 D2H 完成，计算纯传输时间
        """
        results = []
        print("\n[TEST 1] D2H 带宽测试（同步模式）")
        print("-" * 80)
        
        for target_mb in self.test_sizes_mb:
            tensor, actual_mb = self._create_tensor(target_mb)
            tensor_id = 0  # 复用一个 ID
            
            # Warmup
            for _ in range(self.warmup_iters):
                self.swap_manager.add_swap_tensor(tensor_id, tensor)
                self.swap_manager.launch_d2h(tensor_id)
                # 强制同步等待（测量纯传输时间）
                if self.swap_manager.swap_tensors[tensor_id].d2h_event:
                    self.swap_manager.swap_tensors[tensor_id].d2h_event.synchronize()
                self.swap_manager.swap_tensors.clear()
            
            # 正式测试
            times = []
            for _ in range(self.test_iters):
                self.swap_manager.add_swap_tensor(tensor_id, tensor)
                
                # 记录开始时间
                self.start_event.record()
                self.swap_manager.launch_d2h(tensor_id)
                
                # 强制等待完成（测量纯传输时间）
                st = self.swap_manager.swap_tensors[tensor_id]
                if st.d2h_event:
                    st.d2h_event.synchronize()
                self.end_event.record()
                
                # 计算时间
                torch_npu.npu.synchronize()
                elapsed_ms = self.start_event.elapsed_time(self.end_event)
                times.append(elapsed_ms / 1000.0)  # 转换为秒
                
                # 清理
                self.swap_manager.swap_tensors.clear()
            
            avg_time = np.mean(times)
            std_time = np.std(times)
            bandwidth_gbps = (actual_mb / 1024) / avg_time  # GB/s
            
            results.append((actual_mb, bandwidth_gbps))
            print(f"Size: {actual_mb:6.1f} MB | Time: {avg_time*1000:6.2f} ± {std_time*1000:5.2f} ms | "
                  f"Bandwidth: {bandwidth_gbps:5.2f} GB/s")
        
        return results

    def test_h2d_bandwidth(self) -> List[Tuple[float, float]]:
        """
        测试 H2D（Host to Device）带宽
        先执行 D2H，再测量 H2D 时间
        """
        results = []
        print("\n[TEST 2] H2D 带宽测试（同步模式）")
        print("-" * 80)
        
        for target_mb in self.test_sizes_mb:
            tensor, actual_mb = self._create_tensor(target_mb)
            tensor_id = 0
            
            # 准备数据：先 D2H
            self.swap_manager.add_swap_tensor(tensor_id, tensor)
            self.swap_manager.launch_d2h(tensor_id)
            if self.swap_manager.swap_tensors[tensor_id].d2h_event:
                self.swap_manager.swap_tensors[tensor_id].d2h_event.synchronize()
            self.swap_manager.swap_tensors[tensor_id].stat = "host"  # 手动设置状态
            
            # Warmup H2D
            for _ in range(self.warmup_iters):
                self.swap_manager.launch_h2d(tensor_id)
                if self.swap_manager.swap_tensors[tensor_id].h2d_event:
                    self.swap_manager.swap_tensors[tensor_id].h2d_event.synchronize()
                self.swap_manager.swap_tensors[tensor_id].stat = "host"
            
            # 正式测试 H2D
            times = []
            for _ in range(self.test_iters):
                self.start_event.record()
                self.swap_manager.launch_h2d(tensor_id)
                
                # 强制等待完成
                st = self.swap_manager.swap_tensors[tensor_id]
                if st.h2d_event:
                    st.h2d_event.synchronize()
                self.end_event.record()
                
                torch_npu.npu.synchronize()
                elapsed_ms = self.start_event.elapsed_time(self.end_event)
                times.append(elapsed_ms / 1000.0)
                
                # 重置状态为 host 以便下次测试
                st.stat = "host"
            
            avg_time = np.mean(times)
            std_time = np.std(times)
            bandwidth_gbps = (actual_mb / 1024) / avg_time
            
            results.append((actual_mb, bandwidth_gbps))
            print(f"Size: {actual_mb:6.1f} MB | Time: {avg_time*1000:6.2f} ± {std_time*1000:5.2f} ms | "
                  f"Bandwidth: {bandwidth_gbps:5.2f} GB/s")
            
            # 清理
            self.swap_manager.swap_tensors.clear()
        
        return results

    def test_async_overlap(self):
        """
        测试异步传输与计算的重叠能力
        测量当计算和传输并行时的有效带宽
        """
        print("\n[TEST 3] 异步重叠测试（计算 + D2H 并行）")
        print("-" * 80)
        
        # 创建一个中等计算负载（矩阵乘法）和 D2H 传输并行
        size_mb = 400  # 使用中等大小
        tensor, actual_mb = self._create_tensor(size_mb)
        compute_tensor = torch.randn(2000, 2000, device=self.device)  # 计算负载
        
        tensor_id = 0
        
        # 预热
        torch_npu.npu.synchronize()
        for _ in range(5):
            _ = torch.mm(compute_tensor, compute_tensor)
        torch_npu.npu.synchronize()
        
        # 测试 1：纯计算时间
        start = torch_npu.npu.Event(enable_timing=True)
        end = torch_npu.npu.Event(enable_timing=True)
        
        start.record()
        for _ in range(10):
            _ = torch.mm(compute_tensor, compute_tensor)
        end.record()
        torch_npu.npu.synchronize()
        pure_compute_ms = start.elapsed_time(end) / 10
        
        # 测试 2：纯 D2H 时间
        self.swap_manager.add_swap_tensor(tensor_id, tensor)
        start.record()
        self.swap_manager.launch_d2h(tensor_id)
        if self.swap_manager.swap_tensors[tensor_id].d2h_event:
            self.swap_manager.swap_tensors[tensor_id].d2h_event.synchronize()
        end.record()
        torch_npu.npu.synchronize()
        pure_d2h_ms = start.elapsed_time(end)
        
        # 测试 3：计算和 D2H 并行（理想情况下应该接近 max(compute, d2h)）
        self.swap_manager.swap_tensors.clear()
        self.swap_manager.add_swap_tensor(tensor_id, tensor)
        
        times_parallel = []
        for _ in range(10):
            torch_npu.npu.synchronize()
            
            start.record()
            # 启动 D2H（异步）
            self.swap_manager.launch_d2h(tensor_id)
            # 立即启动计算（应该与 D2H 并行）
            _ = torch.mm(compute_tensor, compute_tensor)
            _ = torch.mm(compute_tensor, compute_tensor)
            
            # 等待两者完成
            torch_npu.npu.synchronize()
            end.record()
            torch_npu.npu.synchronize()
            
            times_parallel.append(start.elapsed_time(end))
            
            # 重置
            if self.swap_manager.swap_tensors[tensor_id].d2h_event:
                self.swap_manager.swap_tensors[tensor_id].d2h_event.synchronize()
            self.swap_manager.swap_tensors.clear()
            self.swap_manager.add_swap_tensor(tensor_id, tensor)
        
        avg_parallel_ms = np.mean(times_parallel)
        
        # 计算重叠效率
        theoretical_min = max(pure_compute_ms, pure_d2h_ms)
        overlap_efficiency = theoretical_min / avg_parallel_ms * 100
        
        print(f"Tensor Size: {actual_mb:.1f} MB")
        print(f"Pure Compute: {pure_compute_ms:.2f} ms")
        print(f"Pure D2H:     {pure_d2h_ms:.2f} ms (Bandwidth: {(actual_mb/1024)/(pure_d2h_ms/1000):.2f} GB/s)")
        print(f"Parallel:     {avg_parallel_ms:.2f} ms")
        print(f"Theoretical:  {theoretical_min:.2f} ms")
        print(f"Overlap Efficiency: {overlap_efficiency:.1f}%")
        print(f"Status: {'GOOD' if overlap_efficiency > 80 else 'POOR'} (target > 80%)")
        
        self.swap_manager.swap_tensors.clear()
        return overlap_efficiency

    def test_pipeline_simulation(self):
        """
        模拟实际训练中的流水线：D2H -> 等待 -> H2D
        测量整个过程的延迟，验证为什么会出现强制同步
        """
        print("\n[TEST 4] 流水线模拟（D2H -> delay -> H2D）")
        print("-" * 80)
        
        size_mb = 472  # 模拟你日志中的 472MB tensor
        tensor, actual_mb = self._create_tensor(size_mb)
        tensor_id = 0
        
        delays_ms = [0, 10, 20, 50, 100]  # 模拟不同计算延迟
        
        print(f"Tensor Size: {actual_mb:.1f} MB")
        print("Delay(ms) | D2H Time | H2D Time | Total | D2H Complete?")
        print("-" * 60)
        
        for delay_ms in delays_ms:
            times = []
            d2h_completed = []
            
            for _ in range(10):
                self.swap_manager.add_swap_tensor(tensor_id, tensor)
                
                # 开始 D2H
                start = torch_npu.npu.Event(enable_timing=True)
                mid = torch_npu.npu.Event(enable_timing=True)
                end = torch_npu.npu.Event(enable_timing=True)
                
                start.record()
                self.swap_manager.launch_d2h(tensor_id)
                st = self.swap_manager.swap_tensors[tensor_id]
                
                # 模拟计算延迟（使用 sleep 或轻量计算）
                if delay_ms > 0:
                    # 使用 busy wait 模拟计算
                    tmp = torch.randn(1000, 1000, device=self.device)
                    for _ in range(int(delay_ms)):  # 粗略模拟
                        tmp = tmp + 1.0
                
                mid.record()
                
                # 检查 D2H 是否完成（模拟 wait_d2h 逻辑）
                if st.d2h_event and st.d2h_event.query():
                    completed = True
                else:
                    completed = False
                
                # 模拟 launch_h2d 的强制同步
                if st.stat == "d2h_inflight" and st.d2h_event and not st.d2h_event.query():
                    st.d2h_event.synchronize()
                    completed = True  # 强制完成后变为完成
                
                # 执行 H2D
                self.swap_manager.launch_h2d(tensor_id)
                if self.swap_manager.swap_tensors[tensor_id].h2d_event:
                    self.swap_manager.swap_tensors[tensor_id].h2d_event.synchronize()
                
                end.record()
                torch_npu.npu.synchronize()
                
                d2h_time = start.elapsed_time(mid)
                total_time = start.elapsed_time(end)
                times.append(total_time)
                d2h_completed.append(completed)
                
                self.swap_manager.swap_tensors.clear()
            
            avg_time = np.mean(times)
            completion_rate = np.mean(d2h_completed) * 100
            print(f"{delay_ms:9.1f} | {d2h_time:8.2f} | {avg_time-d2h_time:8.2f} | {avg_time:5.1f} | "
                  f"{'YES' if completion_rate > 50 else 'NO '} ({completion_rate:.0f}%)")
        
        self.swap_manager.swap_tensors.clear()

    def run_all_tests(self):
        """运行所有测试"""
        print("=" * 80)
        print("SwapManager 带宽测试报告")
        print("=" * 80)
        
        # 测试 1: D2H 带宽
        d2h_results = self.test_d2h_bandwidth()
        avg_d2h_bw = np.mean([bw for _, bw in d2h_results])
        
        # 测试 2: H2D 带宽  
        h2d_results = self.test_h2d_bandwidth()
        avg_h2d_bw = np.mean([bw for _, bw in h2d_results])
        
        # 测试 3: 异步重叠
        overlap_eff = self.test_async_overlap()
        
        # 测试 4: 流水线模拟
        self.test_pipeline_simulation()
        
        # 总结
        print("\n" + "=" * 80)
        print("测试结果总结")
        print("=" * 80)
        print(f"平均 D2H 带宽: {avg_d2h_bw:.2f} GB/s")
        print(f"平均 H2D 带宽: {avg_h2d_bw:.2f} GB/s")
        print(f"异步重叠效率: {overlap_eff:.1f}%")
        print(f"")
        print("性能瓶颈分析：")
        if avg_d2h_bw < 8.0:  # 昇腾典型带宽约 10-16GB/s
            print(f"  ⚠️  D2H 带宽较低 ({avg_d2h_bw:.2f} GB/s)，可能影响 offload 效率")
        else:
            print(f"  ✓  D2H 带宽正常 ({avg_d2h_bw:.2f} GB/s)")
            
        if overlap_eff < 80:
            print(f"  ⚠️  计算/传输重叠率低 ({overlap_eff:.1f}%)，建议增加层间计算量")
        else:
            print(f"  ✓  重叠率正常 ({overlap_eff:.1f}%)")
        
        print("=" * 80)


if __name__ == "__main__":
    # 运行测试
    tester = SwapBandwidthTester(device_id=7, warmup_iters=3, test_iters=10)
    tester.run_all_tests()