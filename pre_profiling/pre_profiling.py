"""
pre_profiling.py
分离正反向测量：先按HookID 1~313顺序测正向，再按313~1顺序测反向
"""

import os
import re
import time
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

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


@dataclass  
class ProfilingResult:
    hook_id: int
    module_name: str
    layer_type: str
    forward_time_mean: float = 0
    forward_time_std: float = 0
    forward_times: List[float] = None
    backward_time_mean: float = 0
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
        return (f"Hook:{self.hook_id} | {self.module_name} | Type:{self.layer_type} | "
                f"FWD:{self.forward_time_mean:.2f}±{self.forward_time_std:.2f}us | "
                f"BWD:{self.backward_time_mean:.2f}±{self.backward_time_std:.2f}us | "
                f"In:{self.input_shape} | Out:{self.output_shape} | Params:{self.param_count}")
    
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
        self.results: Dict[int, ProfilingResult] = {}  # 改为hook_id作为key
        self.time_to_module: Dict[int, Tuple[str, bool]] = {}
        self._probe_finished = False
        
    def _synchronize(self):
        torch_npu.npu.synchronize()
    
    def probe_module_mapping(self, verbose: bool = False) -> Dict[int, Tuple[str, bool]]:
        """基于时间顺序探测"""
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
                time_to_module[probe_time] = (name, True)
            return hook_fn
        
        def make_backward_probe(name):
            nonlocal probe_time
            def hook_fn(m, grad_in, grad_out):
                nonlocal probe_time
                probe_time += 1
                time_to_module[probe_time] = (name, False)
            return hook_fn
        
        for name, module in leaf_modules:
            h1 = module.register_forward_hook(make_forward_probe(name))
            h2 = module.register_full_backward_hook(make_backward_probe(name))
            hooks.extend([h1, h2])
        
        try:
            first_hook_id = min(self.layer_info_dict.keys())
            first_layer = self.layer_info_dict[first_hook_id]
            probe_input = self._create_probe_input(first_layer, batch_size=1)
            
            if probe_input is None:
                raise RuntimeError("无法创建探测输入")
            
            print(f"[Probe] 输入: {tuple(probe_input.shape)}，开始探测...")
            
            # 前向
            output = self.model(probe_input)
            if isinstance(output, tuple):
                output = output[0]
            
            # 反向
            if output.dim() >= 2:
                batch = output.size(0)
                num_classes = output.size(-1) if output.dim() == 2 else 1000
                target = torch.randint(0, num_classes, (batch,)).to(self.device)
                loss = nn.functional.cross_entropy(
                    output.view(batch, -1) if output.dim() > 2 else output, target
                )
            else:
                loss = output.sum()
            
            loss.backward()
            torch_npu.npu.synchronize()
            
            fwd_count = sum(1 for _, is_fwd in time_to_module.values() if is_fwd)
            bwd_count = sum(1 for _, is_fwd in time_to_module.values() if not is_fwd)
            
            print(f"[Probe] 完成: {len(time_to_module)}事件 (FWD:{fwd_count}, BWD:{bwd_count})")
            
            self.time_to_module = time_to_module
            self._probe_finished = True
            
        finally:
            for h in hooks:
                h.remove()
            self.model.zero_grad(set_to_none=True)
            torch_npu.npu.empty_cache()
        
        return self.time_to_module
    
    def _create_probe_input(self, layer_info: LayerInfo, batch_size: int = 1) -> Optional[torch.Tensor]:
        shape = layer_info.get_input_shape()
        if not shape:
            shape = (batch_size, 3, 299, 299)
        else:
            shape = (batch_size,) + shape[1:]
        return torch.randn(*shape).to(self.device)
    
    def _match_modules_by_time(self) -> Dict[int, Tuple[str, nn.Module, LayerInfo]]:
        """按时间顺序建立映射"""
        if not self._probe_finished:
            self.probe_module_mapping()
        
        fwd_times = [t for t, (_, is_fwd) in self.time_to_module.items() if is_fwd]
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
        shape = layer_info.get_input_shape()
        if not shape:
            return None
        return torch.randn(*shape).to(self.device)
    
    def _validate_and_fix_input(self, module: nn.Module, dummy_input: torch.Tensor) -> torch.Tensor:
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
    
    def _measure_forward_single(self, module: nn.Module, dummy_input: torch.Tensor, 
                               num_runs: int, warmup: int) -> Tuple[float, float, List[float]]:
        """测量单个模块的正向"""
        try:
            # Warmup
            for _ in range(warmup):
                _ = module(dummy_input)
            self._synchronize()
            
            times = []
            for _ in range(num_runs):
                self._synchronize()
                start = time.perf_counter()
                _ = module(dummy_input)
                self._synchronize()
                end = time.perf_counter()
                times.append((end - start) * 1e6)
            
            mean = sum(times) / len(times)
            std = (sum((t - mean) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
            return mean, std, times
        except Exception as e:
            raise RuntimeError(f"Forward measurement failed: {e}")
    
    def _measure_backward_single(self, module: nn.Module, dummy_input: torch.Tensor,
                                  num_runs: int, warmup: int) -> Tuple[float, float, List[float]]:
        """测量单个模块的反向"""
        has_params = any(p.requires_grad for p in module.parameters())
        if not has_params:
            return 0, 0, [0] * num_runs
        
        try:
            # Warmup
            input_var = dummy_input.clone().requires_grad_(True)
            output = module(input_var)
            if output.requires_grad:
                grad_output = torch.randn_like(output).to(self.device)
                output.backward(grad_output)
            self._synchronize()
            
            times = []
            for _ in range(num_runs):
                input_var = dummy_input.clone().requires_grad_(True)
                self._synchronize()
                start = time.perf_counter()
                output = module(input_var)
                grad_output = torch.randn_like(output).to(self.device)
                output.backward(grad_output)
                self._synchronize()
                end = time.perf_counter()
                times.append((end - start) * 1e6)
            
            mean = sum(times) / len(times)
            std = (sum((t - mean) ** 2 for t in times) / len(times)) ** 0.5 if len(times) > 1 else 0
            return mean, std, times
        except Exception as e:
            return 0, 0, [0] * num_runs
    
    def run(self, num_runs: int = 5, warmup: int = 2, verbose: bool = False) -> Dict[int, ProfilingResult]:
        """
        分离正反向测量：
        1. 先按HookID 1->313顺序测所有模块的正向
        2. 再按HookID 313->1顺序测所有模块的反向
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
        sorted_hook_ids_asc = sorted(mapping.keys())  # 1->313
        sorted_hook_ids_desc = sorted(mapping.keys(), reverse=True)  # 313->1
        
        # 初始化结果字典
        for hook_id in mapping.keys():
            module_name, _, layer_info = mapping[hook_id]
            self.results[hook_id] = ProfilingResult(
                hook_id=hook_id,
                module_name=module_name,
                layer_type=layer_info.layer_type
            )
        
        # ========== 阶段1: 正向测量 (HookID 1 -> 313) ==========
        print(f"\n{'='*60}")
        print(f"[Phase 1/2] 正向测量: HookID {sorted_hook_ids_asc[0]} -> {sorted_hook_ids_asc[-1]}")
        print(f"{'='*60}")
        
        fwd_success = 0
        for hook_id in sorted_hook_ids_asc:
            module_name, module, layer_info = mapping[hook_id]
            module = module.to(self.device)
            
            dummy_input = self._create_dummy_input(layer_info)
            if dummy_input is None:
                print(f"[FWD] Hook {hook_id}: 无输入形状，跳过")
                continue
            
            dummy_input = self._validate_and_fix_input(module, dummy_input)
            
            print(f"[FWD] Hook {hook_id:3d}: {module_name[:40]:40s} ... ", end='', flush=True)
            
            try:
                fwd_mean, fwd_std, fwd_times = self._measure_forward_single(
                    module, dummy_input, num_runs, warmup
                )
                
                # 保存正向结果
                self.results[hook_id].forward_time_mean = fwd_mean
                self.results[hook_id].forward_time_std = fwd_std
                self.results[hook_id].forward_times = fwd_times
                self.results[hook_id].input_shape = tuple(dummy_input.shape)
                
                # 获取输出shape
                try:
                    with torch.no_grad():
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
        
        # ========== 阶段2: 反向测量 (HookID 313 -> 1) ==========
        print(f"\n{'='*60}")
        print(f"[Phase 2/2] 反向测量: HookID {sorted_hook_ids_desc[0]} -> {sorted_hook_ids_desc[-1]}")
        print(f"{'='*60}")
        
        bwd_success = 0
        for hook_id in sorted_hook_ids_desc:
            # 只测有参数的模块
            module_name, module, layer_info = mapping[hook_id]
            
            if not any(p.requires_grad for p in module.parameters()):
                # 无参数模块，反向时间为0
                self.results[hook_id].backward_time_mean = 0
                self.results[hook_id].backward_time_std = 0
                self.results[hook_id].backward_times = [0] * num_runs
                continue
            
            module = module.to(self.device)
            
            # 重新创建输入（之前的可能已释放）
            dummy_input = self._create_dummy_input(layer_info)
            if dummy_input is None:
                continue
            dummy_input = self._validate_and_fix_input(module, dummy_input)
            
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
        
        # ========== 阶段3: 合并输出 ==========
        print(f"\n{'='*60}")
        print(f"[Phase 3/3] 测量完成，汇总结果")
        print(f"{'='*60}")
        
        total_success = sum(1 for r in self.results.values() 
                           if r.forward_time_mean > 0 or r.backward_time_mean > 0)
        
        print(f"正向成功: {fwd_success}/{len(mapping)}")
        print(f"反向成功: {bwd_success}/{len(mapping)}")
        print(f"总模块数: {total_success}/{len(mapping)}")
        
        # 按hook_id顺序打印结果摘要（1->313）
        if verbose:
            print(f"\n详细结果（按HookID顺序）：")
            print(f"{'HookID':<6} {'Module':<40} {'FWD(us)':<15} {'BWD(us)':<15} {'Total(us)'}")
            print("-" * 100)
            for hook_id in sorted(self.results.keys())[:10]:  # 只显示前10个
                r = self.results[hook_id]
                total = r.forward_time_mean + r.backward_time_mean
                fwd_str = f"{r.forward_time_mean:.2f}±{r.forward_time_std:.2f}"
                bwd_str = f"{r.backward_time_mean:.2f}±{r.backward_time_std:.2f}"
                print(f"{hook_id:<6} {r.module_name[:38]:<40} {fwd_str:<15} {bwd_str:<15} {total:.2f}")
            if len(self.results) > 10:
                print(f"... 还有 {len(self.results)-10} 个模块 ...")
        
        return self.results
    
    def save_results(self, output_path: str = 'module_profiling.txt', format: str = 'text'):
        if format == 'json':
            self._save_json(output_path)
        else:
            self._save_text(output_path)
    
    def _save_text(self, output_path: str):
        with open(output_path, 'w') as f:
            f.write(f"# Module Profiling Results (NPU:{self.device_id})\n")
            f.write(f"# Total modules: {len(self.results)}\n")
            f.write(f"# Format: HookID | ModuleName | Type | FWD | BWD | Input | Output | Params\n")
            f.write("=" * 100 + "\n\n")
            
            # 按HookID排序输出
            for hook_id in sorted(self.results.keys()):
                result = self.results[hook_id]
                f.write(result.to_line() + "\n")
                f.write(f"# RAW_FWD: {result.forward_times}\n")
                f.write(f"# RAW_BWD: {result.backward_times}\n")
                f.write("\n")
        
        print(f"[PreProfiler] Results saved to {output_path}")
    
    def _save_json(self, output_path: str):
        data = {
            'device': str(self.device),
            'num_modules': len(self.results),
            'modules': {str(hook_id): r.to_dict() for hook_id, r in sorted(self.results.items())}
        }
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[PreProfiler] Results saved to {output_path}")
    
    def get_results_summary(self) -> Dict[str, Any]:
        if not self.results:
            return {}
        total_fwd = sum(r.forward_time_mean for r in self.results.values())
        total_bwd = sum(r.backward_time_mean for r in self.results.values())
        
        # 找出最慢的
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
                     device_id: int = 7,
                     num_runs: int = 5,
                     warmup: int = 2,
                     output_format: str = 'text',
                     verbose: bool = False) -> Dict[int, ProfilingResult]:
    
    profiler = PreProfiler(model, layer_config_path, device_id=device_id)
    results = profiler.run(num_runs=num_runs, warmup=warmup, verbose=verbose)
    profiler.save_results(output_path, format=output_format)
    
    summary = profiler.get_results_summary()
    if summary:
        print(f"\n{'='*60}")
        print(f"[Summary]")
        print(f"{'='*60}")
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
    from torchvision.models import inception_v3, resnet50
    
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str)
    parser.add_argument('--device', type=int, default=7)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--model', type=str, default='inception_v3', choices=['resnet50', 'inception_v3'])
    parser.add_argument('--verbose', '-v', action='store_true')
    parser.add_argument('--output', type=str, default='module_profiling.txt')
    
    args = parser.parse_args()
    
    if not torch.npu.is_available():
        print("[ERROR] NPU unavailable")
        sys.exit(1)
    
    if args.model == 'resnet50':
        model = resnet50(weights=None)
    else:
        model = inception_v3(weights=None, aux_logits=False)
    
    try:
        from swap_manager.module_transfer import replace_functional
        model = replace_functional(model, verbose=args.verbose)
        print("[INFO] 已应用FX转换")
    except ImportError:
        print("[INFO] 未找到swap_manager.module_transfer，跳过FX转换")
    
    run_pre_profiling(
        model=model,
        layer_config_path=args.config,
        output_path=args.output,
        device_id=args.device,
        num_runs=args.runs,
        warmup=args.warmup,
        verbose=args.verbose
    )