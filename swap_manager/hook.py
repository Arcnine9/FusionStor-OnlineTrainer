# hook.py: Module Hook 方案实现，支持调试模式
# 关键特性：
# 1. 通过 module hook 捕获 output tensor
# 2. 支持多个 tensor 同时处理（一个模块多个输出）
# 3. 支持调试模式（同步等待，详细日志）
# 4. 支持生产模式（异步迁移，高性能）

import re
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Set, Callable, Any, Tuple
from dataclasses import dataclass

from .swapManager import SwapManager, SwapTensor


# 需要 hook 的模块类型
OP_MAP = (
    nn.Conv2d,
    nn.ReLU, nn.ReLU6, nn.LeakyReLU,
    nn.MaxPool2d, nn.AdaptiveAvgPool2d,
    nn.Linear,
    nn.Dropout, nn.Dropout2d,
    nn.BatchNorm2d,
)


@dataclass
class TensorEvent:
    """单个 tensor 迁移事件"""
    tensor_id: int
    event_type: str
    tag: str = ""
    from_loc: str = ""
    to_loc: str = ""
    issued_time: int = 0
    module_name: str = ""


class HookManager:
    """
    Module Hook 实现的 tensor 迁移管理器
    
    两种模式：
    - debug=True: 同步等待，详细日志，用于调试
    - debug=False: 异步迁移，最佳性能，用于生产
    
    关键改进：
    - 支持一个模块多个 tensor（如 maxpool1 有 4 个 tensors）
    - 严格的事件顺序：d2h -> wait_d2h -> h2d
    - 正确的 tensor 释放时机
    """
    def __init__(self, swap_manager: SwapManager, event_file: str, 
                 model: nn.Module, debug: bool = False, verbose: bool = False):
        self.swap_manager = swap_manager
        self.model = model
        self.device = swap_manager.device
        self.debug = debug
        self.verbose = verbose or debug
        
        # 解析事件文件
        self.raw_events = self._load_events(event_file)
        
        # 按 (module_name, event_type) 组织事件列表
        self.module_events: Dict[Tuple[str, str], List[TensorEvent]] = {}
        self._build_event_mapping()
        
        # module_name -> [tensor_id] 映射（支持多个 tensor）
        self._module_to_tensor_ids: Dict[str, List[int]] = {}
        self._build_module_tensor_map()
        
        # 已注册的 hooks
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._wrapped_modules: Set[str] = set()
        
        if self.verbose:
            print(f"[HOOK] Initialized (debug={debug})")
            print(f"[HOOK] Loaded {len(self.raw_events)} raw events")
    
    def _load_events(self, file_path: str) -> List[TensorEvent]:
        """加载 prefetch.config"""
        pattern = re.compile(
            r"Issued Time: (\d+) Tensor: (\d+) From: (\w+), To: (\w+) tag: (\w+)"
        )
        events = []
        with open(file_path, "r") as f:
            for line in f:
                m = pattern.match(line.strip())
                if m:
                    events.append(TensorEvent(
                        issued_time=int(m.group(1)),
                        tensor_id=int(m.group(2)),
                        from_loc=m.group(3),
                        to_loc=m.group(4),
                        tag=m.group(5),
                        event_type=self._determine_event_type(m.group(3), m.group(4))
                    ))
        return events
    
    def _determine_event_type(self, from_loc: str, to_loc: str) -> str:
        """确定事件类型"""
        if from_loc == "Not_Known" and to_loc == "In_gpu":
            return "extract"
        elif from_loc == "In_gpu" and to_loc == "In_cpu":
            return "d2h"
        elif from_loc == "In_cpu" and to_loc == "In_cpu":
            return "wait_d2h"
        elif from_loc == "In_cpu" and to_loc == "In_gpu":
            return "h2d"
        elif from_loc == "In_gpu" and to_loc == "In_gpu":
            return "wait_h2d"
        else:
            raise ValueError(f"Unknown transition: {from_loc} -> {to_loc}")
    
    def _build_event_mapping(self):
        """建立 (module_name, event_type) -> 事件列表 的映射"""
        time_to_module = self._probe_modules()
        
        for ev in self.raw_events:
            t = ev.issued_time
            if t not in time_to_module:
                continue
            
            module_name = time_to_module[t]
            ev.module_name = module_name
            
            key = (module_name, ev.event_type)
            if key not in self.module_events:
                self.module_events[key] = []
            self.module_events[key].append(ev)
        
        if self.verbose:
            for (mod, etype), events in self.module_events.items():
                print(f"[HOOK] {mod}: {etype} = {len(events)} events")
    
    def _probe_modules(self) -> Dict[int, str]:
        """探测阶段：建立 time -> module_name 映射"""
        time_to_module: Dict[int, str] = {}
        probe_time = [0]
        hooks = []
        
        def make_probe_hook(name):
            def hook_fn(*args, **kwargs):
                probe_time[0] += 1
                time_to_module[probe_time[0]] = name
            return hook_fn
        
        for name, module in self.model.named_modules():
            if isinstance(module, OP_MAP):
                fwd_hook = module.register_forward_hook(make_probe_hook(name))
                bwd_hook = module.register_full_backward_hook(make_probe_hook(name))
                hooks.extend([fwd_hook, bwd_hook])
        
        try:
            probe_time[0] = 0
            device = f"npu:{self.device}"
            dummy_input = torch.randn(2, 3, 299, 299, device=device)
            output = self.model(dummy_input)
            if isinstance(output, tuple):
                output = output[0]
            output.sum().backward()
        finally:
            for h in hooks:
                h.remove()
        
        return time_to_module
    
    def _build_module_tensor_map(self):
        """建立 module_name -> [tensor_id] 映射（支持多个 tensor）"""
        for (module_name, event_type), events in self.module_events.items():
            if event_type in ["d2h", "extract"]:
                if module_name not in self._module_to_tensor_ids:
                    self._module_to_tensor_ids[module_name] = []
                for ev in events:
                    if ev.tensor_id not in self._module_to_tensor_ids[module_name]:
                        self._module_to_tensor_ids[module_name].append(ev.tensor_id)
        
        if self.verbose:
            for mod, tids in self._module_to_tensor_ids.items():
                print(f"[HOOK] {mod} -> tensor_ids {tids}")
    
    def setup(self, sample_input=None, sample_target=None, criterion=None):
        """设置所有 hooks"""
        self._register_hooks()
        if self.verbose:
            print(f"[HOOK] Setup complete. Wrapped {len(self._wrapped_modules)} modules.")
    
    def _register_hooks(self):
        """注册 forward 和 backward hooks"""
        # 收集所有需要 hook 的模块
        modules_with_hooks = set()
        for (module_name, event_type) in self.module_events.keys():
            modules_with_hooks.add(module_name)
        
        for name, module in self.model.named_modules():
            if name not in modules_with_hooks:
                continue
            
            # 注册 pre_forward hook (wait_d2h)
            if (name, "wait_d2h") in self.module_events:
                pre_hook = module.register_forward_pre_hook(
                    self._make_pre_forward_hook(name)
                )
                self._hooks.append(pre_hook)
            
            # 注册 forward hook (d2h)
            if (name, "d2h") in self.module_events:
                fwd_hook = module.register_forward_hook(
                    self._make_forward_hook(name)
                )
                self._hooks.append(fwd_hook)
                self._wrapped_modules.add(name)
            
            # 注册 backward hook (h2d)
            if (name, "h2d") in self.module_events:
                bwd_hook = module.register_full_backward_hook(
                    self._make_backward_hook(name)
                )
                self._hooks.append(bwd_hook)
    
    def _make_pre_forward_hook(self, module_name: str):
        """
        pre_forward hook: 等待 D2H 完成并释放显存
        
        【关键】一个模块可能有多个 tensor，需要逐个处理
        """
        def hook(module, inputs):
            key = (module_name, "wait_d2h")
            if key not in self.module_events:
                return
            
            tensor_ids = [ev.tensor_id for ev in self.module_events[key]]
            
            if self.verbose:
                print(f"[HOOK] {module_name}: wait_d2h for tensors {tensor_ids}")
            
            for tensor_id in tensor_ids:
                self._wait_d2h_and_release(tensor_id, module_name)
        
        return hook
    
    def _wait_d2h_and_release(self, tensor_id: int, module_name: str):
        """等待 D2H 完成并释放显存"""
        swap_tensor = self.swap_manager.get_swap_tensor(tensor_id)
        if swap_tensor is None:
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} not found, skip")
            return
        
        current_state = swap_tensor.stat
        
        if current_state == "d2h":
            if self.debug:
                print(f"[HOOK-DEBUG] {module_name}: waiting for D2H of tensor {tensor_id}...")
            
            # 等待 D2H 完成
            if swap_tensor.d2h_event is not None:
                torch.npu.current_stream().wait_event(swap_tensor.d2h_event)
            
            if self.debug:
                torch.npu.synchronize()
            
            # 释放显存
            with torch.no_grad():
                swap_tensor.tensor.storage().resize_(0)
            
            swap_tensor.stat = "host"
            
            if self.debug:
                print(f"[HOOK-DEBUG] {module_name}: tensor {tensor_id} released")
            
            with self.swap_manager._lock:
                self.swap_manager._stats["d2h_released"] += 1
        
        elif self.debug and current_state == "host":
            print(f"[HOOK-DEBUG] {module_name}: tensor {tensor_id} already in host")
    
    def _make_forward_hook(self, module_name: str):
        """
        forward hook: 捕获 output，启动 D2H
        
        【关键】需要从 output 中找到对应的 tensor
        """
        def hook(module, inputs, output):
            key = (module_name, "d2h")
            if key not in self.module_events:
                return
            
            # 获取该模块对应的 tensor_ids
            tensor_ids = self._module_to_tensor_ids.get(module_name, [])
            if not tensor_ids:
                return
            
            # 从 output 中提取需要迁移的 tensors
            target_tensors = self._extract_tensors_from_output(output, len(tensor_ids))
            
            if len(target_tensors) != len(tensor_ids):
                if self.verbose:
                    print(f"[HOOK] {module_name}: extracted {len(target_tensors)} tensors but expected {len(tensor_ids)}")
                return
            
            # 为每个 tensor 创建 SwapTensor 并启动 D2H
            for tensor_id, tensor in zip(tensor_ids, target_tensors):
                self._launch_d2h(tensor_id, tensor, module_name)
        
        return hook
    
    def _extract_tensors_from_output(self, output: Any, count: int) -> List[torch.Tensor]:
        """从 output 中提取指定数量的 tensor"""
        tensors = []
        
        if isinstance(output, torch.Tensor):
            if output.requires_grad:
                tensors.append(output)
        elif isinstance(output, (tuple, list)):
            for o in output:
                if len(tensors) >= count:
                    break
                if isinstance(o, torch.Tensor) and o.requires_grad:
                    tensors.append(o)
        
        return tensors[:count]
    
    def _launch_d2h(self, tensor_id: int, tensor: torch.Tensor, module_name: str):
        """启动 D2H 迁移"""
        # 检查是否已经创建过 SwapTensor
        existing = self.swap_manager.get_swap_tensor(tensor_id)
        if existing is not None:
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} already has SwapTensor")
            return
        
        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: d2h for tensor {tensor_id}, shape={tensor.shape}")
        
        # 创建 SwapTensor
        swap_tensor = self.swap_manager.create_swap_tensor(
            tensor, tensor_id, module_name, "output"
        )
        
        # 启动 D2H
        swap_tensor.launch_d2h(
            self.swap_manager.prefetch_stream,
            self.swap_manager.event_pool
        )
        
        if self.debug:
            torch.npu.synchronize()
            print(f"[HOOK-DEBUG] {module_name}: D2H completed for tensor {tensor_id}")
        
        with self.swap_manager._lock:
            self.swap_manager._stats["d2h_launched"] += 1
    
    def _make_backward_hook(self, module_name: str):
        """
        backward hook: 启动 H2D 并等待完成
        
        【关键】一个模块可能有多个 tensor，需要逐个处理
        """
        def hook(module, grad_input, grad_output):
            key = (module_name, "h2d")
            if key not in self.module_events:
                return
            
            tensor_ids = [ev.tensor_id for ev in self.module_events[key]]
            
            if self.verbose:
                print(f"[HOOK] {module_name}: h2d for tensors {tensor_ids}")
            
            for tensor_id in tensor_ids:
                self._launch_h2d_and_wait(tensor_id, module_name)
        
        return hook
    
    def _launch_h2d_and_wait(self, tensor_id: int, module_name: str):
        """启动 H2D 并等待完成"""
        swap_tensor = self.swap_manager.get_swap_tensor(tensor_id)
        if swap_tensor is None:
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} not found")
            return
        
        current_state = swap_tensor.stat
        
        if current_state != "host":
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} not in host state ({current_state})")
            return
        
        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: launching H2D for tensor {tensor_id}...")
        
        # 恢复显存
        with torch.no_grad():
            swap_tensor.tensor.storage().resize_(swap_tensor.storage_size)
        
        # 启动 H2D
        swap_tensor.launch_h2d(
            self.swap_manager.prefetch_stream,
            self.swap_manager.event_pool,
            flag=False  # 已经 resize 过了
        )
        
        if self.debug:
            torch.npu.synchronize()
            print(f"[HOOK-DEBUG] {module_name}: H2D completed for tensor {tensor_id}")
        
        swap_tensor.stat = "device"
        
        with self.swap_manager._lock:
            self.swap_manager._stats["h2d_launched"] += 1
            self.swap_manager._stats["h2d_waited"] += 1
    
    def remove_hooks(self):
        """移除所有 hooks"""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._wrapped_modules.clear()
        if self.verbose:
            print("[HOOK] All hooks removed")
    
    def clear(self):
        """清理状态（每个 batch 后调用）"""
        self.swap_manager.clear()
