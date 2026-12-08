"""
pre_profiling.py
分离正反向测量，输出Hook粒度时间供离线分析使用
"""

import os
import re
import signal
import sys
import warnings
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json

import torch
import torch.nn as nn
import torch_npu

try:
    from .layer_config_parser import LayerConfigParser, LayerInfo
except ImportError:
    from layer_config_parser import LayerConfigParser, LayerInfo


# =========================
# 信号处理
# =========================
def signal_handler(signum, frame):
    print(f"\n[Signal] 捕获信号 {signum}，正在清理...")
    try:
        torch_npu.npu.synchronize()
        torch_npu.npu.empty_cache()
    except:
        pass
    sys.exit(1)

# 仅在作为主程序运行时注册信号处理，避免作为模块导入时覆盖调用方的 handler
if __name__ == '__main__':
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


@dataclass  
class ProfilingResult:
    hook_id: int
    module_name: str
    layer_type: str
    forward_time_mean: float = 0  # 单位：微秒(us)
    forward_time_std: float = 0
    forward_times: List[float] = None
    backward_time_mean: float = 0  # 单位：微秒(us)
    backward_time_std: float = 0
    backward_times: List[float] = None
    input_shape: Optional[Tuple[int, ...]] = None
    output_shape: Optional[Tuple[int, ...]] = None
    param_count: int = 0
    device: str = "npu:7"
    num_runs: int = 5
    
    def __post_init__(self):
        if self.forward_times is None:
            self.forward_times = []
        if self.backward_times is None:
            self.backward_times = []
    
    def to_line(self) -> str:
        """详细格式（用于调试）"""
        return (f"Hook:{self.hook_id} | {self.module_name} | Type:{self.layer_type} | "
                f"FWD:{self.forward_time_mean:.2f}±{self.forward_time_std:.2f}us | "
                f"BWD:{self.backward_time_mean:.2f}±{self.backward_time_std:.2f}us | "
                f"In:{self.input_shape} | Out:{self.output_shape} | Params:{self.param_count}")
    
    def to_hook_format(self) -> str:
        """精简格式（供C++离线分析使用）：hook_id|fwd_us|bwd_us|module|type"""
        # 转义分隔符，确保解析安全
        module_clean = self.module_name.replace('|', '_').replace(' ', '_')
        return (f"{self.hook_id}|{self.forward_time_mean:.2f}|{self.backward_time_mean:.2f}|"
                f"{module_clean}|{self.layer_type}")
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'hook_id': self.hook_id, 'module_name': self.module_name, 'layer_type': self.layer_type,
            'forward_time_mean_us': self.forward_time_mean, 'forward_time_std_us': self.forward_time_std,
            'forward_times_us': self.forward_times,
            'backward_time_mean_us': self.backward_time_mean, 'backward_time_std_us': self.backward_time_std,
            'backward_times_us': self.backward_times,
            'input_shape': self.input_shape, 'output_shape': self.output_shape, 'param_count': self.param_count,
        }


class PreProfiler:
    def __init__(self, model: nn.Module, layer_config_path: str, device_id: int = 7):
        self.model = model
        self.device_id = device_id
        torch.npu.set_device(device_id)
        self.device = torch.device(f"npu:{device_id}")
        
        print(f"[PreProfiler] Using device: {self.device}")
        
        if not os.path.exists(layer_config_path):
            raise FileNotFoundError(f"Layer config not found: {layer_config_path}")
            
        self.layer_info_dict = LayerConfigParser.parse(layer_config_path)
        print(f"[PreProfiler] Loaded {len(self.layer_info_dict)} layers from config")
        
        self.module_to_layer_info: Dict[str, LayerInfo] = {}
        self.results: Dict[int, ProfilingResult] = {}  # hook_id -> ProfilingResult
        self.time_to_module: Dict[int, Tuple[str, bool]] = {}
        self._probe_finished = False
        
    def _synchronize(self):
        torch_npu.npu.synchronize()
    
    def probe_module_mapping(self, verbose: bool = False) -> Dict[int, Tuple[str, bool]]:
        """基于时间顺序探测，建立hook_id与模块的映射（仅正向，避免inplace ReLU与backward hook冲突）"""
        if self._probe_finished:
            return self.time_to_module
        
        print(f"[Probe] 开始时间顺序探测...")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # 收集叶子模块
        leaf_modules = []
        for name, module in self.model.named_modules():
            is_leaf = len(list(module.children())) == 0
            if is_leaf or isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d, 
                                              nn.ReLU, nn.MaxPool2d, nn.AdaptiveAvgPool2d)):
                leaf_modules.append((name, module))
        
        hooks = []
        probe_time = 0
        time_to_module = {}
        
        def make_forward_probe(name):
            nonlocal probe_time
            def hook_fn(m, inp, out):
                nonlocal probe_time
                probe_time += 1
                time_to_module[probe_time] = (name, True)  # (module_name, is_forward)
            return hook_fn
        
        for name, module in leaf_modules:
            h1 = module.register_forward_hook(make_forward_probe(name))
            hooks.append(h1)
        
        try:
            # 使用第一个layer的配置创建探测输入
            first_hook_id = min(self.layer_info_dict.keys())
            first_layer = self.layer_info_dict[first_hook_id]
            probe_input = self._create_probe_input(first_layer, batch_size=1)
            
            if probe_input is None:
                raise RuntimeError("无法创建探测输入")
            
            print(f"[Probe] 输入: {tuple(probe_input.shape)}，开始探测...")
            
            # 仅前向传播（反向传播不需要用于建立映射，且会与inplace ReLU冲突）
            with torch.no_grad():
                output = self.model(probe_input)
                if isinstance(output, tuple):
                    output = output[0]
            
            torch_npu.npu.synchronize()
            
            fwd_count = sum(1 for _, is_fwd in time_to_module.values() if is_fwd)
            
            print(f"[Probe] 完成: {len(time_to_module)}事件 (FWD:{fwd_count})")
            
            self.time_to_module = time_to_module
            self._probe_finished = True
            
        finally:
            for h in hooks:
                h.remove()
            self.model.zero_grad(set_to_none=True)
            torch_npu.npu.empty_cache()
        
        return self.time_to_module
    
    def _create_probe_input(self, layer_info: LayerInfo, batch_size: int = 1) -> Optional[torch.Tensor]:
        """创建探测用的输入tensor"""
        shape = layer_info.get_input_shape()
        if not shape:
            shape = (batch_size, 3, 299, 299)
        else:
            shape = (batch_size,) + shape[1:]
        return torch.randn(*shape).to(self.device)
    
    def _match_modules_by_time(self) -> Dict[int, Tuple[str, nn.Module, LayerInfo]]:
        """按时间顺序建立hook_id到模块的映射"""
        if not self._probe_finished:
            self.probe_module_mapping()
        
        # 提取前向事件的时间戳（按时间顺序）
        fwd_times = sorted([t for t, (_, is_fwd) in self.time_to_module.items() if is_fwd])
        sorted_hook_ids = sorted(self.layer_info_dict.keys())
        
        print(f"[Match] 映射 {len(sorted_hook_ids)} 个hook_id到 {len(fwd_times)} 个前向事件...")
        
        module_cache = dict(self.model.named_modules())
        mapping = {}
        
        for i, hook_id in enumerate(sorted_hook_ids):
            if i < len(fwd_times):
                time_stamp = fwd_times[i]
                module_name, _ = self.time_to_module[time_stamp]
                
                if module_name in module_cache:
                    module = module_cache[module_name]
                    layer_info = self.layer_info_dict[hook_id]
                    mapping[hook_id] = (module_name, module, layer_info)
                    self.module_to_layer_info[module_name] = layer_info
                else:
                    print(f"[WARN] Hook {hook_id}: {module_name} 未找到")
            else:
                print(f"[WARN] Hook {hook_id}: 无对应时间戳")
        
        print(f"[Match] 成功: {len(mapping)}/{len(sorted_hook_ids)}")
        return mapping
    
    def _create_dummy_input(self, layer_info: LayerInfo) -> Optional[torch.Tensor]:
        """根据layer_info创建虚拟输入"""
        shape = layer_info.get_input_shape()
        if not shape:
            return None
        return torch.randn(*shape).to(self.device)
    
    def _validate_and_fix_input(self, module: nn.Module, dummy_input: torch.Tensor) -> torch.Tensor:
        """验证并修正输入形状以匹配模块"""
        if dummy_input.device != self.device:
            dummy_input = dummy_input.to(self.device)
            
        try:
            if isinstance(module, nn.Conv2d):
                if dummy_input.shape[1] != module.in_channels:
                    new_shape = list(dummy_input.shape)
                    new_shape[1] = module.in_channels
                    return torch.randn(*new_shape).to(self.device)
            elif isinstance(module, nn.BatchNorm2d):
                if dummy_input.shape[1] != module.num_features:
                    new_shape = list(dummy_input.shape)
                    new_shape[1] = module.num_features
                    return torch.randn(*new_shape).to(self.device)
            elif isinstance(module, nn.Linear):
                if dummy_input.shape[-1] != module.in_features:
                    batch = dummy_input.shape[0]
                    return torch.randn(batch, module.in_features).to(self.device)
        except Exception as e:
            warnings.warn(f"Shape fix failed: {e}")
        return dummy_input
    
    def _measure_forward_single(self, module: nn.Module, dummy_input,
                               num_runs: int, warmup: int) -> Tuple[float, float, List[float]]:
        """用 NPU Event 测量纯前向时间（微秒），避免 host synchronize 开销进入样本。"""
        try:
            is_multi = isinstance(dummy_input, (tuple, list))
            for _ in range(warmup):
                _ = module(*dummy_input) if is_multi else module(dummy_input)
            self._synchronize()

            times = []
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            for _ in range(num_runs):
                self._synchronize()
                start.record()
                _ = module(*dummy_input) if is_multi else module(dummy_input)
                end.record()
                self._synchronize()
                times.append(start.elapsed_time(end) * 1000.0)

            mean = sum(times) / len(times)
            std = (sum((t - mean) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
            return mean, std, times
        except Exception as e:
            raise RuntimeError(f"Forward measurement failed: {e}")
    
    def _measure_backward_single(self, module: nn.Module, dummy_input,
                                  num_runs: int, warmup: int) -> Tuple[float, float, List[float]]:
        """测量纯反向时间；无参数层的 ReLU/Pool/Add 反向同样计入。"""
        is_multi = isinstance(dummy_input, (tuple, list))

        def make_inputs():
            if is_multi:
                return tuple(t.clone().requires_grad_(True) for t in dummy_input)
            return dummy_input.clone().requires_grad_(True)

        def forward(inputs):
            return module(*inputs) if is_multi else module(inputs)

        try:
            for _ in range(warmup):
                output = forward(make_inputs())
                if output.requires_grad:
                    output.backward(torch.randn_like(output))
            self._synchronize()

            times = []
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            for _ in range(num_runs):
                # 前向只用于建立本次 autograd 图，在计时区间外完成；
                # grad_output 也提前生成，避免把 RNG 和 host 开销计入反向。
                output = forward(make_inputs())
                if not output.requires_grad:
                    return 0, 0, [0] * num_runs
                grad_output = torch.randn_like(output)
                self._synchronize()
                start.record()
                output.backward(grad_output)
                end.record()
                self._synchronize()
                times.append(start.elapsed_time(end) * 1000.0)

            mean = sum(times) / len(times)
            std = (sum((t - mean) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
            return mean, std, times
        except Exception as e:
            warnings.warn(f"Backward measurement failed, keeping zero samples: {e}")
            return 0, 0, [0] * num_runs
    
    def run(self, num_runs: int = 5, warmup: int = 2, verbose: bool = False) -> Dict[int, ProfilingResult]:
        """
        分离正反向测量：
        1. 按HookID 1->313顺序测所有模块正向
        2. 按HookID 313->1顺序测所有模块反向（对应时间轴314-626）
        3. 合并输出
        """
        print(f"[PreProfiler] Starting profiling on NPU:{self.device_id}")
        print(f"[PreProfiler] Configuration: {warmup} warmup + {num_runs} runs")
        
        # 建立映射
        mapping = self._match_modules_by_time()
        if not mapping:
            print("[ERROR] 未匹配到任何模块")
            return {}
        
        # 准备模型
        self.model = self.model.to(self.device)
        self.model.train()
        
        # 获取排序后的hook_id
        sorted_hook_ids_asc = sorted(mapping.keys())  # 1->313（正向顺序）
        sorted_hook_ids_desc = sorted(mapping.keys(), reverse=True)  # 313->1（反向顺序）
        
        # 初始化结果字典（包含所有layer_info_dict中的hook_id）
        all_hook_ids = sorted(self.layer_info_dict.keys())
        for hook_id in all_hook_ids:
            layer_info = self.layer_info_dict[hook_id]
            if hook_id in mapping:
                module_name, _, _ = mapping[hook_id]
            else:
                module_name = layer_info.name or f"unmatched_hook_{hook_id}"
            self.results[hook_id] = ProfilingResult(
                hook_id=hook_id,
                module_name=module_name,
                layer_type=layer_info.layer_type
            )
        
        # ========== 阶段1: 正向测量 (HookID 1 -> N) ==========
        print(f"\n{'='*60}")
        print(f"[Phase 1/2] 正向测量: HookID {all_hook_ids[0]} -> {all_hook_ids[-1]}")
        print(f"{'='*60}")
        
        fwd_success = 0
        for hook_id in all_hook_ids:
            if hook_id not in mapping:
                # 未匹配的层（如Add），时间设为0
                self.results[hook_id].forward_time_mean = 0
                self.results[hook_id].forward_time_std = 0
                self.results[hook_id].forward_times = [0] * num_runs
                continue
            
            module_name, module, layer_info = mapping[hook_id]
            module = module.to(self.device)
            
            dummy_input = self._create_dummy_input(layer_info)
            if dummy_input is None:
                print(f"[FWD] Hook {hook_id}: 无输入形状，跳过")
                continue
            
            dummy_input = self._validate_and_fix_input(module, dummy_input)
            
            # Add/Cat 等多输入模块需要构造多个输入
            is_multi_input = False
            if module.__class__.__name__ == 'Add' or layer_info.layer_type == 'Add':
                dummy_input = (dummy_input, dummy_input.clone())
                is_multi_input = True
            elif module.__class__.__name__ == 'Cat' or layer_info.layer_type == 'Concat':
                dummy_input = (dummy_input, dummy_input.clone())
                is_multi_input = True
            
            print(f"[FWD] Hook {hook_id:3d}: {module_name[:40]:40s} ... ", end='', flush=True)
            
            try:
                fwd_mean, fwd_std, fwd_times = self._measure_forward_single(
                    module, dummy_input, num_runs, warmup
                )
                
                # 保存正向结果
                self.results[hook_id].forward_time_mean = fwd_mean
                self.results[hook_id].forward_time_std = fwd_std
                self.results[hook_id].forward_times = fwd_times
                if is_multi_input:
                    self.results[hook_id].input_shape = tuple(t.shape for t in dummy_input)
                else:
                    self.results[hook_id].input_shape = tuple(dummy_input.shape)
                
                # 获取输出shape
                try:
                    with torch.no_grad():
                        if is_multi_input:
                            out = module(*dummy_input)
                        else:
                            out = module(dummy_input)
                        if isinstance(out, torch.Tensor):
                            self.results[hook_id].output_shape = tuple(out.shape)
                except:
                    pass
                
                # 获取参数数
                self.results[hook_id].param_count = sum(p.numel() for p in module.parameters())
                
                fwd_success += 1
                print(f"✓ {fwd_mean:.2f}±{fwd_std:.2f}us")
                
            except Exception as e:
                print(f"✗ FAILED: {str(e)[:50]}")
        
        # 清理缓存，准备反向
        torch_npu.npu.empty_cache()
        
        # ========== 阶段2: 反向测量 (HookID N -> 1) ==========
        print(f"\n{'='*60}")
        print(f"[Phase 2/2] 反向测量: HookID {all_hook_ids[-1]} -> {all_hook_ids[0]}")
        print(f"{'='*60}")
        
        bwd_success = 0
        for hook_id in reversed(all_hook_ids):
            if hook_id not in mapping:
                # 未匹配的层，反向时间设为0
                self.results[hook_id].backward_time_mean = 0
                self.results[hook_id].backward_time_std = 0
                self.results[hook_id].backward_times = [0] * num_runs
                continue
            
            module_name, module, layer_info = mapping[hook_id]
            module = module.to(self.device)

            # 重新创建输入；多输入层与前向测量保持同一语义。
            dummy_input = self._create_dummy_input(layer_info)
            if dummy_input is None:
                continue
            dummy_input = self._validate_and_fix_input(module, dummy_input)
            if module.__class__.__name__ == 'Add' or layer_info.layer_type == 'Add':
                dummy_input = (dummy_input, dummy_input.clone())
            elif module.__class__.__name__ == 'Cat' or layer_info.layer_type == 'Concat':
                dummy_input = (dummy_input, dummy_input.clone())
            
            print(f"[BWD] Hook {hook_id:3d}: {module_name[:40]:40s} ... ", end='', flush=True)
            
            try:
                bwd_mean, bwd_std, bwd_times = self._measure_backward_single(
                    module, dummy_input, num_runs, warmup
                )
                
                # 保存反向结果
                self.results[hook_id].backward_time_mean = bwd_mean
                self.results[hook_id].backward_time_std = bwd_std
                self.results[hook_id].backward_times = bwd_times
                
                bwd_success += 1
                print(f"✓ {bwd_mean:.2f}±{bwd_std:.2f}us")
                
            except Exception as e:
                print(f"✗ FAILED: {str(e)[:50]}")
        
        # 统计
        total_mapped = len(mapping)
        total_all = len(all_hook_ids)
        print(f"\n{'='*60}")
        print(f"[Summary] 总层数: {total_all}, 匹配层数: {total_mapped}")
        print(f"[Summary] 正向成功: {fwd_success}/{total_mapped}, 反向成功: {bwd_success}/{total_mapped}")
        print(f"{'='*60}")
        
        return self.results
    
    def save_results(self, output_path: str = 'module_profiling.txt',
                    hook_output_path: str = 'hook_profiling.txt'):
        """
        保存两种格式：
        1. 详细格式（module_profiling.txt）- 用于调试
        2. 精简格式（hook_profiling.txt）- 供C++离线分析使用
        """
        self._save_text(output_path)
        self._save_hook_format(hook_output_path)
    
    def _save_text(self, output_path: str):
        """详细格式（人眼可读）"""
        with open(output_path, 'w') as f:
            f.write(f"# Module Profiling Results (NPU:{self.device_id})\n")
            f.write("# Timing semantics: backward_only_event_v2\n")
            f.write(f"# Total modules: {len(self.results)}\n")
            f.write(f"# Format: HookID | ModuleName | Type | FWD(us) | BWD(us) | Input | Output | Params\n")
            f.write("=" * 100 + "\n\n")
            
            # 按HookID排序输出
            for hook_id in sorted(self.results.keys()):
                result = self.results[hook_id]
                f.write(result.to_line() + "\n")
                f.write(f"# RAW_FWD: {result.forward_times}\n")
                f.write(f"# RAW_BWD: {result.backward_times}\n")
                f.write("\n")
        
        print(f"[PreProfiler] Detailed results saved to {output_path}")
    
    def _save_hook_format(self, output_path: str):
        """精简格式（供C++解析）：hook_id|fwd_us|bwd_us|module|type"""
        with open(output_path, 'w') as f:
            f.write(f"# Hook Profiling Results (NPU:{self.device_id})\n")
            f.write("# Timing semantics: backward_only_event_v2\n")
            f.write(f"# Format: hook_id|fwd_time_us|bwd_time_us|module_name|layer_type\n")
            f.write(f"# Total hooks: {len(self.results)}\n")
            f.write(f"# Note: Hook 1-{max(self.results.keys())} correspond to forward pass\n")
            f.write(f"#       Reverse order corresponds to backward pass (hook_num+1 to 2*hook_num)\n")
            
            # 按hook_id升序输出（1-313），包含fwd和bwd时间
            # C++端将构建时间轴：0(起点), 1-313(正向累加), 314(转折点), 315-626(反向累加)
            for hook_id in sorted(self.results.keys()):
                f.write(self.results[hook_id].to_hook_format() + "\n")
        
        print(f"[PreProfiler] Hook format saved to {output_path}")
    
    def get_results_summary(self) -> Dict[str, Any]:
        """获取统计摘要"""
        if not self.results:
            return {}
        total_fwd = sum(r.forward_time_mean for r in self.results.values())
        total_bwd = sum(r.backward_time_mean for r in self.results.values())
        
        slowest_hook = max(self.results.items(), 
                          key=lambda x: x[1].forward_time_mean + x[1].backward_time_mean)
        
        return {
            'num_modules': len(self.results),
            'total_forward_time_us': total_fwd,
            'total_backward_time_us': total_bwd,
            'total_time_us': total_fwd + total_bwd,
            'slowest_hook_id': slowest_hook[0],
            'slowest_module': slowest_hook[1].module_name,
            'slowest_time_us': slowest_hook[1].forward_time_mean + slowest_hook[1].backward_time_mean,
        }


def run_pre_profiling(model: nn.Module, 
                     layer_config_path: str,
                     output_path: str = 'module_profiling.txt',
                     hook_output_path: str = 'hook_profiling.txt',
                     device_id: int = 7,
                     num_runs: int = 5,
                     warmup: int = 2,
                     verbose: bool = False) -> Dict[int, ProfilingResult]:
    """便捷函数：运行预采样并保存结果"""
    
    profiler = PreProfiler(model, layer_config_path, device_id=device_id)
    results = profiler.run(num_runs=num_runs, warmup=warmup, verbose=verbose)
    profiler.save_results(output_path, hook_output_path)
    
    summary = profiler.get_results_summary()
    if summary:
        print(f"\n{'='*60}")
        print(f"[Summary]")
        print(f"Modules: {summary['num_modules']}")
        print(f"Total FWD: {summary['total_forward_time_us']/1000:.2f}ms")
        print(f"Total BWD: {summary['total_backward_time_us']/1000:.2f}ms")
        print(f"Total: {summary['total_time_us']/1000:.2f}ms")
        print(f"Slowest: Hook {summary['slowest_hook_id']} ({summary['slowest_module']})")
        print(f"{'='*60}")
    
    torch_npu.npu.empty_cache()
    return results


if __name__ == '__main__':
    import argparse
    from torchvision.models import inception_v3, resnet18, resnet34, resnet50, resnet101, resnet152
    
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str, help='Layer config file path')
    parser.add_argument('--device', type=int, default=7, help='NPU device ID')
    parser.add_argument('--runs', type=int, default=5, help='Number of measurement runs')
    parser.add_argument('--warmup', type=int, default=2, help='Number of warmup runs')
    parser.add_argument('--model', type=str, default='inception_v3', 
                       choices=['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152', 'inception_v3'], help='Model type')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    parser.add_argument('--output', type=str, default='module_profiling.txt',
                       help='Detailed output file')
    parser.add_argument('--hook-output', type=str, default='hook_profiling.txt',
                       help='Hook format output file for C++ analysis')
    
    args = parser.parse_args()
    
    if not torch.npu.is_available():
        print("[ERROR] NPU unavailable")
        sys.exit(1)
    
    if args.model == 'resnet18':
        model = resnet18(weights=None)
    elif args.model == 'resnet34':
        model = resnet34(weights=None)
    elif args.model == 'resnet50':
        model = resnet50(weights=None)
    elif args.model == 'resnet101':
        model = resnet101(weights=None)
    elif args.model == 'resnet152':
        model = resnet152(weights=None)
    else:
        model = inception_v3(weights=None, aux_logits=False)
    
    try:
        import os
        parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)
        from swap_manager.module_transfer import replace_functional
        model = replace_functional(model, verbose=args.verbose)
        print("[INFO] FX conversion applied")
    except ImportError as e:
        print(f"[INFO] FX conversion not available: {e}")
    
    run_pre_profiling(
        model=model,
        layer_config_path=args.config,
        output_path=args.output,
        hook_output_path=args.hook_output,
        device_id=args.device,
        num_runs=args.runs,
        warmup=args.warmup,
        verbose=args.verbose
    )