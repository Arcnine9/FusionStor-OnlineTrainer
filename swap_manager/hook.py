# hook.py: 基于 MindSpeed saved_tensors_hooks 机制的 Hook 管理器
# 核心设计（完全对齐 MindSpeed）:
# 1. pack_hook 返回 SwapTensor 对象（不是 Handle，不是 view，不是 tensor）
# 2. unpack_hook 接收 SwapTensor 对象，返回原始 tensor
# 3. pre_forward_hook: 等待 D2H 完成并释放 storage
# 4. post_backward_hook: 启动 H2D 预取

import re
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Set, Callable, Any, Tuple
from dataclasses import dataclass, field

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
    event_type: str  # "extract", "d2h", "wait_d2h", "h2d", "wait_h2d"
    tag: str = ""
    from_loc: str = ""
    to_loc: str = ""
    issued_time: int = 0
    module_name: str = ""


class HookManager:
    """
    管理模型 hooks，实现 activation swap
    完全对齐 MindSpeed 实现
    """
    def __init__(self, swap_manager: SwapManager, event_file: str, 
                 model: nn.Module, verbose: bool = False):
        self.swap_manager = swap_manager
        self.model = model
        self.device = swap_manager.device
        self.verbose = verbose
        
        # 加载 prefetch.config
        self.raw_events = self._load_raw_events(event_file)
        
        # 解析事件到模块：key 是 (module_name, event_type)
        self.module_events: Dict[Tuple[str, str], List[TensorEvent]] = {}
        
        # 从 prefetch.config 构建 module_name -> tensor_id 映射
        self._module_to_tensor_id: Dict[str, int] = {}
        
        # 跟踪已包装的模块
        self._wrapped_modules: Set[str] = set()
        
        # 当前 forward 中创建的 swap_tensors
        self._current_forward_swaps: Dict[str, List[int]] = {}
    
    def _load_raw_events(self, file_path: str) -> List[Dict]:
        """加载 prefetch.config 文件"""
        pattern = re.compile(
            r"Issued Time: (\d+) Tensor: (\d+) From: (\w+), To: (\w+) tag: (\w+)"
        )
        events = []
        try:
            with open(file_path, "r") as f:
                for line in f:
                    m = pattern.match(line.strip())
                    if m:
                        events.append({
                            'issued_time': int(m.group(1)),
                            'tensor_id': int(m.group(2)),
                            'from': m.group(3),
                            'to': m.group(4),
                            'tag': m.group(5),
                        })
        except FileNotFoundError:
            print(f"[WARNING] Event file not found: {file_path}")
        
        if self.verbose:
            print(f"[HOOK] Loaded {len(events)} raw events from {file_path}")
        return events
    
    def _get_tensor_id(self, module_name: str, tag: str) -> int:
        """
        从 prefetch.config 中查找 tensor_id
        """
        if module_name in self._module_to_tensor_id:
            return self._module_to_tensor_id[module_name]
        
        # 备选：在 module_events 中查找
        for (mod, etype), events in self.module_events.items():
            if mod == module_name and etype in ["extract", "d2h"] and events:
                return events[0].tensor_id
        
        # 兜底（不应该发生）
        print(f"[WARNING] No tensor_id found for {module_name}")
        return 0
    
    def _determine_event_type(self, from_loc: str, to_loc: str) -> str:
        """根据 prefetch.config 确定事件类型"""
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
            return "unknown"
    
    def setup(self, sample_input: torch.Tensor, sample_target: Optional[torch.Tensor] = None,
              criterion: Optional[nn.Module] = None):
        """
        一键设置：探测模块、解析事件、包装 forward、注册 sync hooks
        """
        # 1. 探测模块，建立时间到模块的映射
        time_to_module = self._probe_modules(sample_input, sample_target, criterion)
        
        # 2. 解析 prefetch.config 到模块事件
        self._build_event_mapping(time_to_module)
        
        # 3. 构建 module_name -> tensor_id 映射
        self._build_module_tensor_id_map()
        
        # 4. 包装需要 swap 的模块的 forward
        self._wrap_module_forwards()
        
        # 5. 注册 pre_forward 和 post_backward hooks
        self._register_sync_hooks()
        
        if self.verbose:
            print(f"[HOOK] Setup complete. Wrapped {len(self._wrapped_modules)} modules.")
    
    def _probe_modules(self, sample_input: torch.Tensor, 
                       sample_target: Optional[torch.Tensor] = None,
                       criterion: Optional[nn.Module] = None) -> Dict[int, str]:
        """
        探测阶段：运行一次 forward + backward，建立时间到模块的映射
        """
        if sample_target is None:
            sample_target = torch.randint(0, 10, (sample_input.size(0),))
            sample_target = sample_target.to(f"npu:{self.device}")
        else:
            sample_target = sample_target.to(f"npu:{self.device}")
        
        if criterion is None:
            criterion = nn.CrossEntropyLoss()
        
        sample_input = sample_input.to(f"npu:{self.device}")
        
        time_to_module: Dict[int, str] = {}
        probe_time = [0]
        hooks = []
        
        def make_probe_hook(name, is_forward):
            def hook_fn(*args, **kwargs):
                probe_time[0] += 1
                current_time = probe_time[0]
                time_to_module[current_time] = name
            return hook_fn
        
        for name, module in self.model.named_modules():
            if isinstance(module, OP_MAP):
                fwd_hook = module.register_forward_hook(make_probe_hook(name, True))
                bwd_hook = module.register_full_backward_hook(make_probe_hook(name, False))
                hooks.extend([fwd_hook, bwd_hook])
        
        try:
            probe_time[0] = 0
            output = self.model(sample_input)
            loss = criterion(output, sample_target)
            loss.backward()
        finally:
            for h in hooks:
                h.remove()
        
        return time_to_module
    
    def _build_event_mapping(self, time_to_module: Dict[int, str]):
        """根据探测结果和 prefetch.config 建立事件映射"""
        for raw_ev in self.raw_events:
            t = raw_ev['issued_time']
            if t not in time_to_module:
                continue
            
            module_name = time_to_module[t]
            event_type = self._determine_event_type(raw_ev['from'], raw_ev['to'])
            
            tensor_ev = TensorEvent(
                tensor_id=raw_ev['tensor_id'],
                event_type=event_type,
                tag=raw_ev['tag'],
                from_loc=raw_ev['from'],
                to_loc=raw_ev['to'],
                issued_time=t,
                module_name=module_name
            )
            
            key = (module_name, event_type)
            if key not in self.module_events:
                self.module_events[key] = []
            self.module_events[key].append(tensor_ev)
        
        if self.verbose:
            for (mod, etype), events in self.module_events.items():
                print(f"[HOOK] {mod}: {etype} = {len(events)} events")
    
    def _build_module_tensor_id_map(self):
        """从 module_events 构建 module_name 到 tensor_id 的映射"""
        for (module_name, event_type), events in self.module_events.items():
            if event_type in ["extract", "d2h"] and events:
                tensor_id = events[0].tensor_id
                if module_name not in self._module_to_tensor_id:
                    self._module_to_tensor_id[module_name] = tensor_id
                    if self.verbose:
                        print(f"[HOOK] Mapped {module_name} -> tensor_id {tensor_id}")
    
    def _wrap_module_forwards(self):
        """包装模块的 forward，使用 saved_tensors_hooks"""
        for name, module in self.model.named_modules():
            if (name, "d2h") in self.module_events:
                self._wrap_module_forward(module, name)
                self._wrapped_modules.add(name)
    
    def _wrap_module_forward(self, module: nn.Module, module_name: str):
        """
        包装单个模块的 forward
        关键：pack_hook 返回 SwapTensor 对象（不是 tensor！）
        """
        original_forward = module.forward
        
        def wrapped_forward(*args, **kwargs):
            self._current_forward_swaps[module_name] = []
            
            def pack_hook(tensor):
                # 基本过滤
                if not isinstance(tensor, torch.Tensor):
                    return tensor
                if not tensor.requires_grad:
                    return tensor
                if tensor.numel() == 0:
                    return tensor
                
                # 获取 tensor_id（从 prefetch.config）
                tensor_id = self._get_tensor_id(module_name, "output")
                
                # 检查是否有 d2h 事件
                if not self._has_d2h_event(module_name, tensor_id):
                    return tensor
                
                # 创建 SwapTensor（内部保存原始 tensor 引用）
                swap_tensor = self.swap_manager.create_swap_tensor(
                    tensor, tensor_id, module_name, "output"
                )
                
                # 启动 D2H（只拷贝，不释放 storage）
                swap_tensor.launch_d2h(self.swap_manager.prefetch_stream, 
                                      self.swap_manager.event_pool)
                
                self._current_forward_swaps[module_name].append(tensor_id)
                
                # ★ 关键：返回 SwapTensor 对象（不是 tensor！）
                # Autograd 会保存这个对象，而不是 tensor 本身
                # 这样我们可以安全地对 swap_tensor.tensor 进行 resize
                return swap_tensor
            
            def unpack_hook(saved):
                # 检查是否是 SwapTensor
                if isinstance(saved, torch.Tensor):
                    # 普通 tensor，直接返回
                    return saved
                
                if not hasattr(saved, 'tensor_id'):
                    # 不是 SwapTensor
                    return saved
                
                # 是 SwapTensor 对象
                tensor_id = saved.tensor_id
                
                # 等待 H2D 完成
                self.swap_manager.wait_h2d_finished(tensor_id, need_wait=True)
                
                # 获取 SwapTensor 并返回原始 tensor
                swap_tensor = self.swap_manager.get_swap_tensor(tensor_id)
                if swap_tensor is None:
                    raise RuntimeError(f"SwapTensor not found for tid={tensor_id}")
                
                return swap_tensor.get_tensor()
            
            with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
                return original_forward(*args, **kwargs)
        
        module.forward = wrapped_forward
    
    def _has_d2h_event(self, module_name: str, tensor_id: int) -> bool:
        """检查 prefetch.config 中是否有该 tensor 的 d2h 事件"""
        key = (module_name, "d2h")
        if key not in self.module_events:
            return False
        return any(ev.tensor_id == tensor_id for ev in self.module_events[key])
    
    def _register_sync_hooks(self):
        """注册 pre_forward_hook 和 post_backward hooks"""
        for name, module in self.model.named_modules():
            if name not in self._wrapped_modules:
                continue
            
            if (name, "wait_d2h") in self.module_events:
                module.register_forward_pre_hook(
                    self._make_pre_forward_hook(name)
                )
                if self.verbose:
                    print(f"[HOOK] Registered pre_forward_hook for {name}")
            
            if (name, "h2d") in self.module_events:
                module.register_full_backward_hook(
                    self._make_post_backward_hook(name)
                )
                if self.verbose:
                    print(f"[HOOK] Registered post_backward_hook for {name}")
    
    def _make_pre_forward_hook(self, module_name: str):
        """
        创建 pre_forward_hook：等待 D2H 完成并释放 storage
        根据 prefetch.config 中的 wait_d2h 事件
        """
        def hook(module, inputs):
            key = (module_name, "wait_d2h")
            if key not in self.module_events:
                return
            
            for event in self.module_events[key]:
                tensor_id = event.tensor_id
                swap_tensor = self.swap_manager.get_swap_tensor(tensor_id)
                if swap_tensor is None:
                    continue
                
                # 等待 D2H 完成并释放 storage
                swap_tensor.wait_d2h_and_release(need_wait=True)
        
        return hook
    
    def _make_post_backward_hook(self, module_name: str):
        """
        创建 post_backward_hook：启动 H2D 预取
        根据 prefetch.config 中的 h2d 事件
        """
        def hook(module, grad_input, grad_output):
            key = (module_name, "h2d")
            if key not in self.module_events:
                return
            
            for event in self.module_events[key]:
                tensor_id = event.tensor_id
                swap_tensor = self.swap_manager.get_swap_tensor(tensor_id)
                if swap_tensor is None:
                    continue
                
                # 只有在 host 状态才启动 H2D
                if swap_tensor.stat == "host":
                    swap_tensor.launch_h2d(
                        self.swap_manager.prefetch_stream, 
                        self.swap_manager.event_pool,
                        flag=True
                    )
        
        return hook
    
    def clear(self):
        """清理所有状态（每个 batch 后调用）"""
        self.swap_manager.clear()
        self._current_forward_swaps.clear()