# hook.py: Module Hook 方案实现，支持调试模式
# 关键特性：
# 1. 通过 module hook 捕获 output tensor
# 2. 支持多个 tensor 同时处理（一个模块多个输出）
# 3. 支持调试模式（同步等待，详细日志）
# 4. 支持生产模式（异步迁移，高性能）
# 5. 自动识别 Forward/Backward 阶段并注册到正确位置

import re
import sys
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Set, Callable, Any, Tuple
from dataclasses import dataclass

from .swapManager import SwapManager, SwapTensor
from .module_transfer import ReLU, Cat, Add, AvgPool2d, MaxPool2d


# 需要 hook 的模块类型（包含 FX 替换后的自定义模块）
OP_MAP = (
    nn.Conv2d,
    nn.ReLU, nn.ReLU6, nn.LeakyReLU,
    nn.MaxPool2d, nn.AdaptiveAvgPool2d,
    nn.Linear,
    nn.Dropout, nn.Dropout2d,
    nn.BatchNorm2d,
    # FX 替换后的自定义模块（必须加入！）
    ReLU, Cat, Add, AvgPool2d, MaxPool2d,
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
    """
    def __init__(self, swap_manager: SwapManager, event_file: str, 
                 model: nn.Module, debug: bool = False, verbose: bool = False,
                 sync_mode: bool = False):
        self.swap_manager = swap_manager
        self.model = model
        self.device = swap_manager.device
        self.debug = debug
        self.verbose = verbose or debug
        self.sync_mode = sync_mode  # True=完全同步迁移，False=异步迁移+事件同步
        
        # Probe 阶段记录的分界点
        self.fwd_end_time: int = 0  # Forward 结束时间戳
        
        # 解析事件文件
        self.raw_events = self._load_events(event_file)
        
        # 按 (module_name, event_type) 组织事件列表
        self.module_events: Dict[Tuple[str, str], List[TensorEvent]] = {}
        # 按 (module_name, event_type, is_forward) 组织，用于区分 FWD/BWD
        self.module_events_directional: Dict[Tuple[str, str, bool], List[TensorEvent]] = {}
        
        self._build_event_mapping()
        
        # module_name -> [tensor_id] 映射（支持多个 tensor）
        self._module_to_tensor_ids: Dict[str, List[int]] = {}
        self._build_module_tensor_map()
        
        # 已注册的 hooks
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._wrapped_modules: Set[str] = set()
        
        if self.verbose:
            print(f"[HOOK] Initialized (debug={debug})", flush=True)
            print(f"[HOOK] Loaded {len(self.raw_events)} raw events", flush=True)
    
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
        """建立事件映射，自动区分 Forward/Backward 阶段"""
        time_to_module, self.fwd_end_time = self._probe_modules()
        
        print(f"\n[MAPPING] Forward end time: {self.fwd_end_time}", flush=True)
        print(f"[MAPPING] Building directional event mapping...", flush=True)
        
        for ev in self.raw_events:
            t = ev.issued_time
            if t not in time_to_module:
                print(f"[MAPPING-WARN] Time {t} not in probe mapping", flush=True)
                continue
            
            module_name = time_to_module[t]
            ev.module_name = module_name
            
            # 判断是 Forward (<= fwd_end_time) 还是 Backward (> fwd_end_time)
            is_forward = (t <= self.fwd_end_time)
            direction = "FWD" if is_forward else "BWD"
            
            # 基础映射（不分方向）
            key = (module_name, ev.event_type)
            if key not in self.module_events:
                self.module_events[key] = []
            self.module_events[key].append(ev)
            
            # 方向映射（区分 FWD/BWD）
            key_dir = (module_name, ev.event_type, is_forward)
            if key_dir not in self.module_events_directional:
                self.module_events_directional[key_dir] = []
            self.module_events_directional[key_dir].append(ev)
            
            # 特别监控 818
            if ev.tensor_id == 818:
                print(f"[MAPPING-818] Time {t} -> {module_name} ({direction}) | {ev.event_type}", flush=True)
        
        # 统计
        if self.verbose:
            print(f"\n[HOOK] Directional mapping summary:", flush=True)
            for (mod, etype, is_fwd), events in sorted(self.module_events_directional.items()):
                direction = "FWD" if is_fwd else "BWD"
                print(f"[HOOK]   {mod}: {etype} [{direction}] = {len(events)}", flush=True)
    
    def _probe_modules(self) -> Tuple[Dict[int, str], int]:
        """探测阶段：建立 time -> module_name 映射，返回映射和Forward结束时间"""
        time_to_module: Dict[int, str] = {}
        probe_time = [0]
        hooks = []
        
        print("[PROBE] Collecting modules to hook...", flush=True)
        hook_candidates = []
        for name, module in self.model.named_modules():
            if isinstance(module, OP_MAP):
                mod_type = type(module).__name__
                hook_candidates.append((name, mod_type))
        
        print(f"[PROBE] Found {len(hook_candidates)} modules matching OP_MAP", flush=True)
        
        def make_probe_hook(name, is_forward=True):
            def hook_fn(*args, **kwargs):
                probe_time[0] += 1
                current_time = probe_time[0]
                time_to_module[current_time] = name
                
                direction = "FWD" if is_forward else "BWD"
                # 打印关键时间戳
                if current_time in [136, 138, 350, 380, 1, 3, 7, 8, 9] or (current_time % 50 == 0):
                    print(f"[PROBE] Time {current_time:4d} | {direction} | {name}", flush=True)
            return hook_fn
        
        # 注册 hooks
        hooked_count = 0
        for name, module in self.model.named_modules():
            if isinstance(module, OP_MAP):
                fwd_hook = module.register_forward_hook(make_probe_hook(name, True))
                bwd_hook = module.register_full_backward_hook(make_probe_hook(name, False))
                hooks.extend([fwd_hook, bwd_hook])
                hooked_count += 1
        
        print(f"[PROBE] Registered {hooked_count} forward and {hooked_count} backward hooks", flush=True)
        
        try:
            probe_time[0] = 0
            device = f"npu:{self.device}"
            dummy_input = torch.randn(2, 3, 299, 299, device=device)
            
            print(f"[PROBE] Running probe forward pass...", flush=True)
            output = self.model(dummy_input)
            if isinstance(output, tuple):
                output = output[0]
            
            fwd_end = probe_time[0]
            print(f"[PROBE] Forward complete. Time: {fwd_end}", flush=True)
            
            print(f"[PROBE] Running probe backward pass...", flush=True)
            loss = output.sum()
            loss.backward()
            
            total_end = probe_time[0]
            print(f"[PROBE] Backward complete. Time: {total_end}", flush=True)
            print(f"[PROBE] Total: {total_end} (FWD: {fwd_end}, BWD: {total_end - fwd_end})", flush=True)
            
        finally:
            for h in hooks:
                h.remove()
            print(f"[PROBE] Probe hooks removed", flush=True)
        
        return time_to_module, fwd_end
    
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
            print(f"\n[HOOK] Module to tensor mapping:", flush=True)
            for mod, tids in sorted(self._module_to_tensor_ids.items()):
                print(f"[HOOK]   {mod} -> tensor_ids {tids}", flush=True)
    
    def setup(self, sample_input=None, sample_target=None, criterion=None):
        """设置所有 hooks"""
        print("\n[SETUP] Starting hook registration...", flush=True)
        
        # 验证 818 的最终绑定结果
        print("[SETUP] Verifying tensor 818 lifecycle:", flush=True)
        for (mod, etype, is_fwd), events in self.module_events_directional.items():
            for ev in events:
                if ev.tensor_id == 818:
                    direction = "FWD" if is_fwd else "BWD"
                    print(f"[SETUP]   818: {ev.event_type} at {mod} [{direction}] (time {ev.issued_time})", flush=True)
        
        self._register_hooks()
        
        if self.verbose:
            print(f"[HOOK] Setup complete. Wrapped {len(self._wrapped_modules)} modules.", flush=True)
    
    def _register_hooks(self):
        """注册 forward 和 backward hooks，支持所有事件类型×方向组合"""
        modules_with_events = set()
        for (module_name, event_type, is_forward) in self.module_events_directional.keys():
            modules_with_events.add(module_name)
        
        print(f"[SETUP] Modules needing hooks: {len(modules_with_events)}", flush=True)
        
        for name, module in self.model.named_modules():
            if name not in modules_with_events:
                continue
            
            fwd_extract = self.module_events_directional.get((name, "extract", True), [])
            fwd_d2h = self.module_events_directional.get((name, "d2h", True), [])
            fwd_wait_d2h = self.module_events_directional.get((name, "wait_d2h", True), [])
            fwd_h2d = self.module_events_directional.get((name, "h2d", True), [])
            fwd_wait_h2d = self.module_events_directional.get((name, "wait_h2d", True), [])
            
            bwd_wait_d2h = self.module_events_directional.get((name, "wait_d2h", False), [])
            bwd_d2h = self.module_events_directional.get((name, "d2h", False), [])
            bwd_h2d = self.module_events_directional.get((name, "h2d", False), [])
            bwd_wait_h2d = self.module_events_directional.get((name, "wait_h2d", False), [])
            
            fwd_pre = fwd_wait_d2h + fwd_h2d + fwd_wait_h2d
            if fwd_pre:
                tids = [e.tensor_id for e in fwd_pre]
                etypes = [e.event_type for e in fwd_pre]
                if self.verbose:
                    print(f"[SETUP] {name}: FWD pre ({','.join(set(etypes))}) for tensors {tids}", flush=True)
                pre_hook = module.register_forward_pre_hook(self._make_pre_forward_hook(name))
                self._hooks.append(pre_hook)
            
            fwd_post = fwd_extract + fwd_d2h
            if fwd_post:
                tids = [e.tensor_id for e in fwd_post]
                etypes = [e.event_type for e in fwd_post]
                if self.verbose:
                    print(f"[SETUP] {name}: FWD post ({','.join(set(etypes))}) for tensors {tids}", flush=True)
                fwd_hook = module.register_forward_hook(self._make_forward_hook(name))
                self._hooks.append(fwd_hook)
                self._wrapped_modules.add(name)
            
            # Backward h2d 必须在计算前完成（pre-hook），否则前一个 layer 的 backward 计算会访问到 CPU 上的 tensor
            if bwd_h2d:
                tids = [e.tensor_id for e in bwd_h2d]
                if self.verbose:
                    print(f"[SETUP] {name}: BWD pre (h2d) for tensors {tids}", flush=True)
                bwd_pre = module.register_full_backward_pre_hook(self._make_backward_pre_hook(name))
                self._hooks.append(bwd_pre)
            
            bwd_post = bwd_wait_d2h + bwd_d2h + bwd_wait_h2d
            if bwd_post:
                tids = [e.tensor_id for e in bwd_post]
                etypes = [e.event_type for e in bwd_post]
                if self.verbose:
                    print(f"[SETUP] {name}: BWD post ({','.join(set(etypes))}) for tensors {tids}", flush=True)
                bwd_hook = module.register_full_backward_hook(self._make_backward_hook(name))
                self._hooks.append(bwd_hook)
        
        print(f"[SETUP] Total {len(self._hooks)} hooks registered", flush=True)
    
    def _make_pre_forward_hook(self, module_name: str):
        def hook(module, inputs):
            input_tensor_ids = self._collect_input_tensor_ids(inputs)
            
            events = self.module_events_directional.get((module_name, "wait_d2h", True), [])
            if events:
                tensor_ids = [ev.tensor_id for ev in events]
                if self.verbose:
                    print(f"[HOOK] {module_name}: wait_d2h [FWD] for tensors {tensor_ids}", flush=True)
                first_wait = True
                for tensor_id in tensor_ids:
                    do_resize = tensor_id not in input_tensor_ids
                    self._wait_d2h_and_release(tensor_id, module_name, True, first_wait, do_resize)
                    first_wait = False
            
            events = self.module_events_directional.get((module_name, "h2d", True), [])
            if events:
                tensor_ids = [ev.tensor_id for ev in events]
                if self.verbose:
                    print(f"[HOOK] {module_name}: h2d [FWD] for tensors {tensor_ids}", flush=True)
                for tensor_id in tensor_ids:
                    self._launch_h2d_and_wait(tensor_id, module_name)
            
            if not self.sync_mode:
                events = self.module_events_directional.get((module_name, "wait_h2d", True), [])
                if events:
                    tensor_ids = [ev.tensor_id for ev in events]
                    if self.verbose:
                        print(f"[HOOK] {module_name}: wait_h2d [FWD] for tensors {tensor_ids}", flush=True)
                    for tensor_id in tensor_ids:
                        self.swap_manager.wait_h2d_finished(tensor_id)
        return hook
    
    def _collect_input_tensor_ids(self, inputs) -> Set[int]:
        ids = set()
        if isinstance(inputs, torch.Tensor):
            ids.add(id(inputs))
        elif isinstance(inputs, (tuple, list)):
            for inp in inputs:
                ids.update(self._collect_input_tensor_ids(inp))
        return ids
    
    def _wait_d2h_and_release(self, tensor_id: int, module_name: str, is_forward: bool, need_wait: bool = True, do_resize: bool = True):
        swap_tensor = self.swap_manager.get_swap_tensor(tensor_id)
        if swap_tensor is None:
            if self.verbose:
                direction = "FWD" if is_forward else "BWD"
                print(f"[HOOK] {module_name}: tensor {tensor_id} not found for wait_d2h [{direction}], skip", flush=True)
            return
        current_state = swap_tensor.stat
        if current_state == "d2h":
            direction = "FWD" if is_forward else "BWD"
            if self.debug:
                print(f"[HOOK-DEBUG] {module_name}: [{direction}] waiting for D2H of tensor {tensor_id}...", flush=True)
            swap_tensor.wait_d2h_and_release(self.swap_manager.prefetch_stream, self.swap_manager.event_pool, need_wait, do_resize)
            if self.debug:
                print(f"[HOOK-DEBUG] {module_name}: tensor {tensor_id} released", flush=True)
            if do_resize:
                with self.swap_manager._lock:
                    self.swap_manager._stats["d2h_released"] += 1
        elif self.debug and current_state == "host":
            print(f"[HOOK-DEBUG] {module_name}: tensor {tensor_id} already in host", flush=True)
    
    def _make_forward_hook(self, module_name: str):
        def hook(module, inputs, output):
            extract_events = self.module_events_directional.get((module_name, "extract", True), [])
            if extract_events:
                tensor_ids = [ev.tensor_id for ev in extract_events]
                target_tensors = self._extract_tensors_from_output(output, len(tensor_ids))
                if len(target_tensors) == len(tensor_ids):
                    for tensor_id, tensor in zip(tensor_ids, target_tensors):
                        self._extract_tensor(tensor_id, tensor, module_name)
                elif self.verbose:
                    print(f"[HOOK] {module_name}: extract extracted {len(target_tensors)} tensors but expected {len(tensor_ids)}", flush=True)
            
            d2h_events = self.module_events_directional.get((module_name, "d2h", True), [])
            if d2h_events:
                tensor_ids = [ev.tensor_id for ev in d2h_events]
                if self.verbose:
                    print(f"[HOOK] {module_name}: d2h [FWD] for tensors {tensor_ids}", flush=True)
                for tensor_id in tensor_ids:
                    self._launch_d2h(tensor_id, module_name)
        return hook
    
    def _extract_tensors_from_output(self, output: Any, count: int) -> List[torch.Tensor]:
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
    
    def _extract_tensor(self, tensor_id: int, tensor: torch.Tensor, module_name: str):
        existing = self.swap_manager.get_swap_tensor(tensor_id)
        if existing is not None:
            return
        swap_tensor = self.swap_manager.create_swap_tensor(tensor, tensor_id, module_name, "output")
        if swap_tensor is None:
            print(f"[HOOK-ERROR] {module_name}: failed to create SwapTensor for {tensor_id}", flush=True)
            return
        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: extracted tensor {tensor_id}, shape={tensor.shape}", flush=True)
    
    def _launch_d2h(self, tensor_id: int, module_name: str):
        swap_tensor = self.swap_manager.get_swap_tensor(tensor_id)
        if swap_tensor is None:
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} not found for d2h, skip", flush=True)
            return
        if swap_tensor.stat != "init":
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} already in state {swap_tensor.stat}, skip d2h", flush=True)
            return
        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: d2h for tensor {tensor_id}", flush=True)
        
        if self.sync_mode:
            # Sync 模式：直接在 current_stream 上做同步 copy，不用 prefetch_stream/event
            with torch.no_grad():
                swap_tensor.cpu_buffer.copy_(swap_tensor.tensor.data, non_blocking=False)
                if swap_tensor.tensor.data.storage().size() > 0:
                    swap_tensor.tensor.data.storage().resize_(0)
                    swap_tensor._released = True
            swap_tensor.stat = "host"
            swap_tensor.d2h_event = None  # 不用 event
        else:
            swap_tensor.launch_d2h(self.swap_manager.prefetch_stream, self.swap_manager.event_pool)
        
        if self.debug:
            torch.npu.synchronize()
            print(f"[HOOK-DEBUG] {module_name}: D2H launched for tensor {tensor_id}", flush=True)
        with self.swap_manager._lock:
            self.swap_manager._stats["d2h_launched"] += 1
    
    def _make_backward_pre_hook(self, module_name: str):
        """Backward pre-hook: 在 backward 计算前执行 h2d，确保 tensor 已回到 GPU"""
        def hook(module, grad_output):
            h2d_events = self.module_events_directional.get((module_name, "h2d", False), [])
            if h2d_events:
                tensor_ids = [ev.tensor_id for ev in h2d_events]
                if self.verbose:
                    print(f"[HOOK] {module_name}: h2d [BWD PRE] for tensors {tensor_ids}", flush=True)
                for tensor_id in tensor_ids:
                    self._launch_h2d_and_wait(tensor_id, module_name)
        return hook
    
    def _make_backward_hook(self, module_name: str):
        def hook(module, grad_input, grad_output):
            for event_type in ["wait_d2h", "d2h", "wait_h2d"]:
                events = self.module_events_directional.get((module_name, event_type, False), [])
                if not events:
                    continue
                tensor_ids = [ev.tensor_id for ev in events]
                
                if event_type == "wait_d2h":
                    if self.verbose:
                        print(f"[HOOK] {module_name}: wait_d2h [BWD] for tensors {tensor_ids}", flush=True)
                    first_wait = True
                    for tensor_id in tensor_ids:
                        self._wait_d2h_and_release(tensor_id, module_name, False, first_wait, True)
                        first_wait = False
                
                elif event_type == "d2h":
                    if self.verbose:
                        print(f"[HOOK] {module_name}: d2h [BWD] for tensors {tensor_ids}", flush=True)
                    target_tensors = self._extract_tensors_from_output(grad_output, len(tensor_ids))
                    if len(target_tensors) == len(tensor_ids):
                        for tensor_id, tensor in zip(tensor_ids, target_tensors):
                            self._extract_tensor(tensor_id, tensor, module_name)
                            self._launch_d2h(tensor_id, module_name)
                    elif self.verbose:
                        print(f"[HOOK] {module_name}: BWD d2h extracted {len(target_tensors)} tensors but expected {len(tensor_ids)}", flush=True)
                
                elif event_type == "wait_h2d":
                    if not self.sync_mode:
                        if self.verbose:
                            print(f"[HOOK] {module_name}: wait_h2d [BWD] for tensors {tensor_ids}", flush=True)
                        for tensor_id in tensor_ids:
                            self.swap_manager.wait_h2d_finished(tensor_id)
        return hook
    
    def _launch_h2d_and_wait(self, tensor_id: int, module_name: str):
        """启动 H2D - 完全异步版：launch 后立即返回，wait 交由专门的 wait_h2d hook 处理"""
        swap_tensor = self.swap_manager.get_swap_tensor(tensor_id)
        if swap_tensor is None:
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} not found for h2d", flush=True)
            return
        
        current_state = swap_tensor.stat
        
        # 如果还在 d2h 状态，先强制完成
        if current_state == "d2h":
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} still in d2h, forcing wait...", flush=True)
            swap_tensor.wait_d2h_and_release(self.swap_manager.prefetch_stream, self.swap_manager.event_pool, True)
        
        if swap_tensor.stat != "host":
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} not in host state ({swap_tensor.stat}), skip h2d", flush=True)
            return
        
        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: launching H2D for tensor {tensor_id}...", flush=True)
        
        if self.sync_mode:
            # Sync 模式：直接在 current_stream 上做同步 copy，不用 prefetch_stream/event
            with torch.no_grad():
                if swap_tensor.tensor.data.storage().size() == 0:
                    swap_tensor.tensor.data.storage().resize_(swap_tensor.storage_size)
                    swap_tensor._released = False
                swap_tensor.tensor.data.copy_(swap_tensor.cpu_buffer, non_blocking=False)
            swap_tensor.stat = "device"
            swap_tensor.h2d_event = None  # 不用 event
        else:
            # 恢复显存（如果已释放）
            with torch.no_grad():
                if swap_tensor.tensor.data.storage().size() == 0:
                    swap_tensor.tensor.data.storage().resize_(swap_tensor.storage_size)
                    swap_tensor._released = False
            
            # 启动 H2D，不等待，让后续计算与 H2D 并行
            swap_tensor.launch_h2d(
                self.swap_manager.prefetch_stream,
                self.swap_manager.event_pool,
                flag=False  # 已经 resize 过了
            )
        
        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: H2D launched for tensor {tensor_id}", flush=True)
        
        with self.swap_manager._lock:
            self.swap_manager._stats["h2d_launched"] += 1
    
    def remove_hooks(self):
        """移除所有 hooks"""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._wrapped_modules.clear()
        if self.verbose:
            print("[HOOK] All hooks removed", flush=True)
    
    def clear(self):
        """清理状态（每个 batch 后调用）"""
        self.swap_manager.clear()


# 保留 Debug 版本别名以便兼容
HookManagerDebug = HookManager