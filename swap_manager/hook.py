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
    barrier_end_time: int = -1


class HookManager:
    """
    Module Hook 实现的 tensor 迁移管理器
    
    两种模式：
    - debug=True: 同步等待，详细日志，用于调试
    - debug=False: 异步迁移，最佳性能，用于生产
    """
    def __init__(self, swap_manager: SwapManager, event_file: str,
                 model: nn.Module, debug: bool = False, verbose: bool = False,
                 sync_mode: bool = False, probe_input_shape=None, probe_input=None,
                 sync_prefetch: bool = False, sync_offload: bool = False):
        self.swap_manager = swap_manager
        self.model = model
        self.device = swap_manager.device
        self.debug = debug
        self.verbose = verbose or debug
        self.sync_mode = sync_mode
        self.sync_prefetch = sync_prefetch
        self.sync_offload = sync_offload
        self.probe_input_shape = probe_input_shape or (2, 3, 299, 299)
        self.probe_input = probe_input
        self._ssd_tensor_ids_by_module: Dict[str, Set[int]] = {}
        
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
        """Load legacy prefetch.config or barrier-aware migration_plan.txt."""
        pattern = re.compile(
            r"Issued Time: (\d+) Tensor: (\d+) From: (\w+), To: (\w+) tag: (\w+)"
        )
        events = []
        media_by_tensor = {}
        self._uses_migration_plan = False

        def append(issued, tensor_id, source, target, barrier=-1):
            events.append(TensorEvent(
                issued_time=issued, tensor_id=tensor_id, from_loc=source,
                to_loc=target, tag="output", barrier_end_time=barrier,
                event_type=self._determine_event_type(source, target)))

        with open(file_path, "r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                line = line.strip()
                match = pattern.match(line)
                if match:
                    append(int(match.group(1)), int(match.group(2)),
                           match.group(3), match.group(4))
                    continue
                if line.startswith("# register ") or line.startswith("# release "):
                    _, action, issued, tensor_id = line.split()
                    self._uses_migration_plan = True
                    if action == "register":
                        append(int(issued), int(tensor_id), "Not_Known", "In_gpu")
                    else:
                        append(int(issued), int(tensor_id), "In_gpu", "Not_present")
                    continue
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) != 4:
                    raise ValueError(f"Invalid migration plan line {line_number}: {line}")
                issued, tensor_id, barrier = int(parts[0]), int(parts[1]), int(parts[3])
                if barrier < issued:
                    raise ValueError(
                        f"Barrier precedes launch at line {line_number}: {issued} > {barrier}")
                self._uses_migration_plan = True
                target = parts[2]
                if target == "0:0":
                    media_by_tensor[tensor_id] = "In_cpu"
                    append(issued, tensor_id, "In_gpu", "In_cpu", barrier)
                    append(barrier, tensor_id, "In_cpu", "In_cpu", barrier)
                elif target == "21:0":
                    media_by_tensor[tensor_id] = "In_ssd"
                    append(issued, tensor_id, "In_gpu", "In_ssd", barrier)
                    append(barrier, tensor_id, "In_ssd", "In_ssd", barrier)
                elif target == "1:0":
                    # Registration is a comment, so a numeric GPU target is a restore.
                    source = media_by_tensor.get(tensor_id, "In_cpu")
                    append(issued, tensor_id, source, "In_gpu", barrier)
                    append(barrier, tensor_id, "In_gpu", "In_gpu", barrier)
                else:
                    raise ValueError(f"Unsupported migration target at line {line_number}: {target}")
        return events
    
    def _determine_event_type(self, from_loc: str, to_loc: str) -> str:
        """确定事件类型，同时支持 NPU<->CPU 和 NPU<->SSD 两条路径"""
        if from_loc == "Not_Known" and to_loc == "In_gpu":
            return "extract"
        # NPU <-> CPU
        elif from_loc == "In_gpu" and to_loc == "In_cpu":
            return "d2h"
        elif from_loc == "In_cpu" and to_loc == "In_cpu":
            return "wait_d2h"
        elif from_loc == "In_cpu" and to_loc == "In_gpu":
            return "h2d"
        elif from_loc == "In_gpu" and to_loc == "In_gpu":
            return "wait_h2d"
        # NPU <-> SSD
        elif from_loc == "In_gpu" and to_loc == "In_ssd":
            return "d2s"
        elif from_loc == "In_ssd" and to_loc == "In_ssd":
            return "wait_d2s"
        elif from_loc == "In_ssd" and to_loc == "In_gpu":
            return "s2d"
        elif from_loc == "In_gpu" and to_loc == "Not_present":
            return "release"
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
        generic = getattr(self, "_uses_migration_plan", False)
        if generic:
            selected_modules = [
                (name, module) for name, module in self.model.named_modules()
                if name and not any(module.children())
            ]
        else:
            selected_modules = [
                (name, module) for name, module in self.model.named_modules()
                if isinstance(module, OP_MAP)
            ]
        hook_candidates = [(name, type(module).__name__) for name, module in selected_modules]
        print(f"[PROBE] Found {len(hook_candidates)} modules (generic={generic})", flush=True)
        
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
        for name, module in selected_modules:
            fwd_hook = module.register_forward_hook(make_probe_hook(name, True))
            bwd_hook = module.register_full_backward_hook(make_probe_hook(name, False))
            hooks.extend([fwd_hook, bwd_hook])
            hooked_count += 1
        
        print(f"[PROBE] Registered {hooked_count} forward and {hooked_count} backward hooks", flush=True)
        
        try:
            probe_time[0] = 0
            device = f"npu:{self.device}"
            if self.probe_input is not None:
                dummy_input = self.probe_input.detach().clone().to(device)
            else:
                dummy_input = torch.randn(*self.probe_input_shape, device=device)
            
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
        if not hasattr(self, "_ssd_tensor_ids_by_module"):
            self._ssd_tensor_ids_by_module = {}
        for (module_name, event_type), events in self.module_events.items():
            if event_type in ["d2h", "d2s", "extract"]:
                if module_name not in self._module_to_tensor_ids:
                    self._module_to_tensor_ids[module_name] = []
                for ev in events:
                    if ev.tensor_id not in self._module_to_tensor_ids[module_name]:
                        self._module_to_tensor_ids[module_name].append(ev.tensor_id)

        # SSD 归属在初始化时一次算好，避免每个 forward hook 重复扫描事件表。
        for (module_name, event_type), events in self.module_events.items():
            if event_type in ("d2s", "wait_d2s", "s2d", "wait_s2d"):
                self._ssd_tensor_ids_by_module.setdefault(module_name, set()).update(
                    ev.tensor_id for ev in events)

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
        """注册 forward 和 backward hooks，根据时间戳自动判断阶段，支持 CPU 和 SSD 路径"""
        modules_with_events = set()
        for (module_name, event_type, is_forward) in self.module_events_directional.keys():
            modules_with_events.add(module_name)
        
        print(f"[SETUP] Modules needing hooks: {len(modules_with_events)}", flush=True)
        
        for name, module in self.model.named_modules():
            if name not in modules_with_events:
                continue
            
            # 分别处理 Forward 和 Backward 事件
            fwd_extract = self.module_events_directional.get((name, "extract", True), [])
            fwd_d2h = self.module_events_directional.get((name, "d2h", True), [])
            fwd_d2s = self.module_events_directional.get((name, "d2s", True), [])
            fwd_wait_d2h = self.module_events_directional.get((name, "wait_d2h", True), [])
            fwd_wait_d2s = self.module_events_directional.get((name, "wait_d2s", True), [])
            fwd_h2d = self.module_events_directional.get((name, "h2d", True), [])
            fwd_s2d = self.module_events_directional.get((name, "s2d", True), [])
            fwd_wait_h2d = self.module_events_directional.get((name, "wait_h2d", True), [])
            fwd_wait_s2d = self.module_events_directional.get((name, "wait_s2d", True), [])
            bwd_wait_d2h = self.module_events_directional.get((name, "wait_d2h", False), [])
            bwd_wait_d2s = self.module_events_directional.get((name, "wait_d2s", False), [])
            bwd_h2d = self.module_events_directional.get((name, "h2d", False), [])
            bwd_s2d = self.module_events_directional.get((name, "s2d", False), [])
            bwd_release = self.module_events_directional.get((name, "release", False), [])

            # 1. Forward wait_d2h / wait_d2s -> pre_forward_hook
            fwd_wait_release = fwd_wait_d2h + fwd_wait_d2s
            if fwd_wait_release:
                tids = [e.tensor_id for e in fwd_wait_release]
                if self.verbose:
                    print(f"[SETUP] {name}: FWD wait_release for tensors {tids}", flush=True)
                pre_hook = module.register_forward_pre_hook(
                    self._make_wait_release_hook(name, is_forward=True)
                )
                self._hooks.append(pre_hook)
            
            # 2. Backward wait_d2h / wait_d2s -> backward_hook
            bwd_wait_release = bwd_wait_d2h + bwd_wait_d2s
            if bwd_wait_release:
                tids = [e.tensor_id for e in bwd_wait_release]
                if self.verbose:
                    print(f"[SETUP] {name}: BWD wait_release for tensors {tids}", flush=True)
                bwd_hook = module.register_full_backward_hook(
                    self._make_wait_release_hook(name, is_forward=False)
                )
                self._hooks.append(bwd_hook)
            
            # 3. Forward extract + d2h + d2s -> forward_hook
            fwd_post = fwd_extract + fwd_d2h + fwd_d2s
            if fwd_post:
                tids = [e.tensor_id for e in fwd_post]
                etypes = [e.event_type for e in fwd_post]
                if self.verbose:
                    print(f"[SETUP] {name}: FWD post ({','.join(set(etypes))}) for tensors {tids}", flush=True)
                fwd_hook = module.register_forward_hook(
                    self._make_forward_hook(name)
                )
                self._hooks.append(fwd_hook)
                self._wrapped_modules.add(name)

            # 4. Forward h2d/s2d -> pre_forward_hook. 前向复用也需要恢复；
            # 先注册 launch，再注册 wait，保证同一消费者前数据已就绪。
            fwd_prefetch = fwd_h2d + fwd_s2d
            if fwd_prefetch:
                tids = [e.tensor_id for e in fwd_prefetch]
                if self.verbose:
                    print(f"[SETUP] {name}: FWD prefetch for tensors {tids}", flush=True)
                pre_hook = module.register_forward_pre_hook(
                    self._make_prefetch_hook(name, is_forward=True)
                )
                self._hooks.append(pre_hook)

            fwd_wait_prefetch = fwd_wait_h2d + fwd_wait_s2d
            if fwd_wait_prefetch:
                tids = [e.tensor_id for e in fwd_wait_prefetch]
                if self.verbose:
                    print(f"[SETUP] {name}: FWD wait_prefetch for tensors {tids}", flush=True)
                pre_hook = module.register_forward_pre_hook(
                    self._make_wait_prefetch_hook(name, is_forward=True)
                )
                self._hooks.append(pre_hook)

            # 5. Backward h2d / s2d -> backward_hook：先注册 launch，
            # 再注册 wait，实际执行顺序才是 launch -> wait。
            bwd_prefetch = bwd_h2d + bwd_s2d
            if bwd_prefetch:
                tids = [e.tensor_id for e in bwd_prefetch]
                if self.verbose:
                    print(f"[SETUP] {name}: BWD prefetch for tensors {tids}", flush=True)
                bwd_hook = module.register_full_backward_hook(
                    self._make_prefetch_hook(name)
                )
                self._hooks.append(bwd_hook)

            bwd_wait_h2d = self.module_events_directional.get((name, "wait_h2d", False), [])
            bwd_wait_s2d = self.module_events_directional.get((name, "wait_s2d", False), [])
            bwd_wait_prefetch = bwd_wait_h2d + bwd_wait_s2d
            if bwd_wait_prefetch:
                tids = [e.tensor_id for e in bwd_wait_prefetch]
                if self.verbose:
                    print(f"[SETUP] {name}: BWD wait_prefetch for tensors {tids}", flush=True)
                # The wait belongs before the consumer's backward computation,
                # not after it. Launch still runs on the earlier backward hook.
                bwd_hook = module.register_full_backward_pre_hook(
                    self._make_wait_prefetch_hook(name)
                )
                self._hooks.append(bwd_hook)

            # 6. 末次消费释放最后注册：完整顺序为 earlier-BWD launch
            # -> consumer BWD-pre wait -> consumer BWD-post release。
            if bwd_release:
                tids = [e.tensor_id for e in bwd_release]
                if self.verbose:
                    print(f"[SETUP] {name}: BWD final release for tensors {tids}", flush=True)
                bwd_hook = module.register_full_backward_hook(
                    self._make_device_release_hook(name)
                )
                self._hooks.append(bwd_hook)

        print(f"[SETUP] Total {len(self._hooks)} hooks registered", flush=True)
    
    def _make_wait_release_hook(self, module_name: str, is_forward: bool):
        """
        wait_d2h / wait_d2s hook: 等待 offload 完成并释放显存
        FWD (pre_forward_hook): 检查 inputs，避免 resize 当前 module 还在使用的输入 tensor
        BWD (backward_hook): 保守处理，只等待不 resize（backward 时 autograd 可能仍引用 tensor）
        """
        def hook(*args):
            # test/eval 阶段（no_grad）不做迁移相关处理（backward hook 在
            # no_grad 下本就不会触发，此门控主要拦截 test 阶段的 pre_forward）
            if not torch.is_grad_enabled():
                return
            events = []
            for etype in ["wait_d2h", "wait_d2s"]:
                events.extend(self.module_events_directional.get((module_name, etype, is_forward), []))
            if not events:
                return
            
            tensor_ids = [ev.tensor_id for ev in events]
            direction = "FWD" if is_forward else "BWD"
            
            if self.verbose:
                print(f"[HOOK] {module_name}: wait_release [{direction}] for tensors {tensor_ids}", flush=True)
            
            # FWD pre_forward_hook: args = (module, inputs)
            # BWD backward_hook: args = (module, grad_input, grad_output)
            if is_forward and len(args) >= 2:
                inputs = args[1]
                input_tensor_ids = self._collect_input_tensor_ids(inputs)
            else:
                input_tensor_ids = set()
            
            first_wait = True
            for tensor_id in tensor_ids:
                is_current_input = is_forward and self._is_module_input(tensor_id, input_tensor_ids)
                do_resize = not is_current_input
                self._wait_offload_and_release(tensor_id, module_name, is_forward, first_wait, do_resize)
                first_wait = False

        return hook

    def _collect_input_tensor_ids(self, inputs) -> Set[int]:
        """从 inputs 中收集运行时 tensor 的 Python id。"""
        ids = set()
        if isinstance(inputs, torch.Tensor):
            ids.add(id(inputs))
        elif isinstance(inputs, (tuple, list)):
            for inp in inputs:
                ids.update(self._collect_input_tensor_ids(inp))
        return ids

    def _is_module_input(self, tensor_id: int, input_tensor_ids: Set[int]) -> bool:
        """把离线 tensor_id 映射回当前运行时对象后再判断输入归属。"""
        swap_tensor = self.swap_manager.get_swap_tensor(tensor_id)
        if swap_tensor is None:
            swap_tensor = self.swap_manager.get_swap_tensor_ssd(tensor_id)
        return swap_tensor is not None and id(swap_tensor.tensor) in input_tensor_ids
    
    def _wait_d2h_and_release(self, tensor_id: int, module_name: str, is_forward: bool,
                              need_wait: bool = True, do_resize: bool = True):
        """等待 D2H 完成并释放显存（CPU 路径）"""
        swap_tensor = self.swap_manager.get_swap_tensor(tensor_id)
        if swap_tensor is None:
            return
        
        direction = "FWD" if is_forward else "BWD"
        if swap_tensor.stat == "d2h":
            if self.debug:
                print(f"[HOOK-DEBUG] {module_name}: [{direction}] waiting for D2H of tensor {tensor_id} (wait={need_wait}, resize={do_resize})...", flush=True)

            self.swap_manager.wait_d2h_and_release(
                tensor_id, need_wait=need_wait, do_resize=do_resize)

            if self.debug:
                print(f"[HOOK-DEBUG] {module_name}: tensor {tensor_id} released", flush=True)
        elif self.debug and swap_tensor.stat == "host":
            print(f"[HOOK-DEBUG] {module_name}: tensor {tensor_id} already in host", flush=True)
    
    def _wait_d2s_and_release(self, tensor_id: int, module_name: str, is_forward: bool,
                              need_wait: bool = True, do_resize: bool = True):
        """等待 D2S 完成并释放显存（SSD 路径）"""
        swap_tensor = self.swap_manager.get_swap_tensor_ssd(tensor_id)
        if swap_tensor is None:
            return
        
        direction = "FWD" if is_forward else "BWD"
        if swap_tensor.stat == "d2s":
            if self.debug:
                print(f"[HOOK-DEBUG] {module_name}: [{direction}] waiting for D2S of tensor {tensor_id} (wait={need_wait}, resize={do_resize})...", flush=True)
            
            # lazy_release 已停用（见 AGENTS.md §5.5）：保留代码以便后续参考，走立即释放路径
            # if self.swap_manager.lazy_release and do_resize:
            #     swap_tensor.wait_d2s_and_release(
            #         self.swap_manager.prefetch_stream,
            #         self.swap_manager.event_pool,
            #         need_wait,
            #         do_resize=False
            #     )
            #     self.swap_manager.defer_release(swap_tensor)
            # else:
            swap_tensor.wait_d2s_and_release(
                self.swap_manager.prefetch_stream,
                self.swap_manager.event_pool,
                need_wait,
                do_resize
            )
            
            if self.debug:
                print(f"[HOOK-DEBUG] {module_name}: tensor {tensor_id} released", flush=True)
            if do_resize:
                with self.swap_manager._lock:
                    self.swap_manager._stats["d2s_released"] += 1
        elif self.debug and swap_tensor.stat == "ssd":
            print(f"[HOOK-DEBUG] {module_name}: tensor {tensor_id} already in ssd", flush=True)
    
    def _wait_offload_and_release(self, tensor_id: int, module_name: str, is_forward: bool,
                                  need_wait: bool = True, do_resize: bool = True):
        """根据 tensor 所在路径，分别调用 D2H 或 D2S 的 wait + release"""
        swap_tensor = self.swap_manager.get_swap_tensor(tensor_id)
        swap_tensor_ssd = self.swap_manager.get_swap_tensor_ssd(tensor_id)
        
        if swap_tensor is None and swap_tensor_ssd is None:
            if self.verbose:
                direction = "FWD" if is_forward else "BWD"
                print(f"[HOOK] {module_name}: tensor {tensor_id} not found for wait_release [{direction}], skip", flush=True)
            return
        
        self._wait_d2h_and_release(tensor_id, module_name, is_forward, need_wait, do_resize)
        self._wait_d2s_and_release(tensor_id, module_name, is_forward, need_wait, do_resize)
    
    def _make_forward_hook(self, module_name: str):
        """forward hook: extract 捕获 output; d2h/d2s 启动对应 offload 迁移"""
        def hook(module, inputs, output):
            # test/eval 阶段（no_grad）不做迁移：激活不被 autograd 保存，
            # swap 无意义，白耗 D2H 带宽并残留 swap entries
            if not torch.is_grad_enabled():
                return
            ssd_tensor_ids = getattr(self, "_ssd_tensor_ids_by_module", {}).get(module_name, set())
            
            # 1. 处理 extract 事件：在产生 tensor 的模块处捕获
            extract_events = self.module_events_directional.get((module_name, "extract", True), [])
            if extract_events:
                tensor_ids = [ev.tensor_id for ev in extract_events]
                target_tensors = self._extract_tensors_from_output(output, len(tensor_ids))
                if len(target_tensors) == len(tensor_ids):
                    for tensor_id, tensor in zip(tensor_ids, target_tensors):
                        if tensor_id in ssd_tensor_ids:
                            self._extract_ssd_tensor(tensor_id, tensor, module_name)
                        else:
                            self._extract_cpu_tensor(tensor_id, tensor, module_name)
                elif self.verbose:
                    print(f"[HOOK] {module_name}: extract extracted {len(target_tensors)} tensors but expected {len(tensor_ids)}", flush=True)
            
            # 2. 处理 d2h 事件（CPU 路径卸载）
            d2h_events = self.module_events_directional.get((module_name, "d2h", True), [])
            if d2h_events:
                tensor_ids = [ev.tensor_id for ev in d2h_events]
                if self.verbose:
                    print(f"[HOOK] {module_name}: d2h [FWD] for tensors {tensor_ids}", flush=True)
                for event in d2h_events:
                    self._launch_d2h(event.tensor_id, module_name, event.barrier_end_time)
            
            # 3. 处理 d2s 事件（SSD 路径卸载）
            d2s_events = self.module_events_directional.get((module_name, "d2s", True), [])
            if d2s_events:
                tensor_ids = [ev.tensor_id for ev in d2s_events]
                if self.verbose:
                    print(f"[HOOK] {module_name}: d2s [FWD] for tensors {tensor_ids}", flush=True)
                for tensor_id in tensor_ids:
                    self._launch_d2s(tensor_id, module_name)
        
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
    
    def _extract_cpu_tensor(self, tensor_id: int, tensor: torch.Tensor, module_name: str):
        """extract (CPU 路径): 创建 SwapTensor，但不启动 D2H"""
        existing = self.swap_manager.get_swap_tensor(tensor_id)
        if existing is not None:
            return
        swap_tensor = self.swap_manager.create_swap_tensor(
            tensor, tensor_id, module_name, "output"
        )
        if swap_tensor is None:
            print(f"[HOOK-ERROR] {module_name}: failed to create SwapTensor for {tensor_id}", flush=True)
            return
        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: extracted CPU tensor {tensor_id}, shape={tensor.shape}", flush=True)

    def _extract_ssd_tensor(self, tensor_id: int, tensor: torch.Tensor, module_name: str):
        """extract (SSD 路径): 创建 SwapTensorSSD，但不启动 D2S"""
        existing = self.swap_manager.get_swap_tensor_ssd(tensor_id)
        if existing is not None:
            return
        swap_tensor = self.swap_manager.create_swap_tensor_ssd(
            tensor, tensor_id, module_name, "output"
        )
        if swap_tensor is None:
            print(f"[HOOK-ERROR] {module_name}: failed to create SwapTensorSSD for {tensor_id}", flush=True)
            return
        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: extracted SSD tensor {tensor_id}, shape={tensor.shape}", flush=True)
    
    def _launch_d2h(self, tensor_id: int, module_name: str, deadline: int = -1):
        """启动 D2H 迁移（CPU 路径卸载，SwapTensor 必须已存在）"""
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
        
        self.swap_manager.launch_d2h(tensor_id, deadline=deadline)

        if (self.sync_mode or self.sync_offload) and swap_tensor.d2h_event is not None:
            torch.npu.current_stream().wait_event(swap_tensor.d2h_event)

        if self.debug:
            torch.npu.synchronize()
            print(f"[HOOK-DEBUG] {module_name}: D2H launched for tensor {tensor_id}", flush=True)
    
    def _launch_d2s(self, tensor_id: int, module_name: str):
        """启动 D2S 迁移（SSD 路径卸载，SwapTensorSSD 必须已存在）"""
        swap_tensor = self.swap_manager.get_swap_tensor_ssd(tensor_id)
        if swap_tensor is None:
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} not found for d2s, skip", flush=True)
            return
        if swap_tensor.stat != "init":
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} already in state {swap_tensor.stat}, skip d2s", flush=True)
            return
        
        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: d2s for tensor {tensor_id}", flush=True)
        
        swap_tensor.launch_d2s(self.swap_manager.prefetch_stream, self.swap_manager.event_pool)
        
        # sync_mode: 阻塞直到 D2S 实际完成（同步模式 launch_d2s 内部已完成，无需额外等待）
        if (self.sync_mode or self.sync_offload) and swap_tensor.async_mode and swap_tensor._d2s_future is not None:
            swap_tensor._d2s_future.result()
        
        if self.debug:
            torch.npu.synchronize()
            print(f"[HOOK-DEBUG] {module_name}: D2S launched for tensor {tensor_id}", flush=True)
        
        with self.swap_manager._lock:
            self.swap_manager._stats["d2s_launched"] += 1
    
    def _make_prefetch_hook(self, module_name: str, is_forward: bool = False):
        """pre_forward/backward hook: 启动 H2D / S2D，wait 由专门 hook 处理"""
        def hook(module, *args):
            # CPU 路径
            h2d_events = self.module_events_directional.get((module_name, "h2d", is_forward), [])
            if h2d_events:
                tensor_ids = [ev.tensor_id for ev in h2d_events]
                if self.verbose:
                    print(f"[HOOK] {module_name}: h2d for tensors {tensor_ids}", flush=True)
                for event in h2d_events:
                    self._launch_h2d(event.tensor_id, module_name, event.barrier_end_time)

            # SSD 路径
            s2d_events = self.module_events_directional.get((module_name, "s2d", is_forward), [])
            if s2d_events:
                tensor_ids = [ev.tensor_id for ev in s2d_events]
                if self.verbose:
                    print(f"[HOOK] {module_name}: s2d for tensors {tensor_ids}", flush=True)
                for tensor_id in tensor_ids:
                    self._launch_s2d(tensor_id, module_name)
        
        return hook
    
    def _make_wait_prefetch_hook(self, module_name: str, is_forward: bool = False):
        """pre_forward/backward hook: 等待 H2D / S2D 完成"""
        def hook(module, *args):
            # CPU 路径
            wait_h2d_events = self.module_events_directional.get((module_name, "wait_h2d", is_forward), [])
            if wait_h2d_events:
                tensor_ids = [ev.tensor_id for ev in wait_h2d_events]
                if self.verbose:
                    print(f"[HOOK] {module_name}: wait_h2d for tensors {tensor_ids}", flush=True)
                for tensor_id in tensor_ids:
                    self._wait_h2d(tensor_id, module_name)

            # SSD 路径
            wait_s2d_events = self.module_events_directional.get((module_name, "wait_s2d", is_forward), [])
            if wait_s2d_events:
                tensor_ids = [ev.tensor_id for ev in wait_s2d_events]
                if self.verbose:
                    print(f"[HOOK] {module_name}: wait_s2d for tensors {tensor_ids}", flush=True)
                for tensor_id in tensor_ids:
                    self._wait_s2d(tensor_id, module_name)
        
        return hook
    
    def _wait_h2d(self, tensor_id: int, module_name: str):
        """消费者同步点；计划缺失时由 manager 按需恢复。"""
        if not self.swap_manager.ensure_on_device(tensor_id) and self.verbose:
            print(f"[HOOK-WARN] {module_name}: tensor {tensor_id} cannot be restored", flush=True)
    
    def _wait_s2d(self, tensor_id: int, module_name: str):
        """等待 S2D 完成；计划缺失时按需恢复。"""
        if not self.swap_manager.ensure_on_device(tensor_id) and self.verbose:
            print(f"[HOOK-WARN] {module_name}: tensor {tensor_id} cannot be restored", flush=True)

    def _make_device_release_hook(self, module_name: str):
        """在末次 backward 消费后释放已恢复的 tensor。"""
        def hook(module, *args):
            events = self.module_events_directional.get((module_name, "release", False), [])
            for ev in events:
                if self.verbose:
                    print(f"[HOOK] {module_name}: final release for tensor {ev.tensor_id}", flush=True)
                self.swap_manager.release_device(ev.tensor_id)
        return hook

    def _launch_h2d(self, tensor_id: int, module_name: str, deadline: int = -1):
        """启动 H2D（CPU 路径预取）- 不等待，wait 由专门的 wait_h2d hook 处理"""
        swap_tensor = self.swap_manager.get_swap_tensor(tensor_id)
        if swap_tensor is None:
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} not found for h2d", flush=True)
            return
        
        # Manager 会在必要时先完成 D2H，再恢复 storage 并选择 H2D 流。
        if swap_tensor.stat == "d2h" and self.verbose:
            print(f"[HOOK] {module_name}: tensor {tensor_id} still in d2h, manager will force wait...", flush=True)

        if swap_tensor.stat == "released":
            swap_tensor.stat = "host"
        if swap_tensor.stat not in ("d2h", "host", "h2d"):
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} not in offloadable state ({swap_tensor.stat}), skip h2d", flush=True)
            return

        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: launching H2D for tensor {tensor_id}...", flush=True)

        self.swap_manager.launch_h2d(tensor_id, deadline=deadline)

        if self.sync_mode or self.sync_prefetch:
            self.swap_manager.wait_h2d_finished(tensor_id, need_wait=True)

        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: H2D launched for tensor {tensor_id}", flush=True)
    
    def _launch_s2d(self, tensor_id: int, module_name: str):
        """启动 S2D（SSD 路径预取）- 不等待，wait 由专门的 wait_s2d hook 处理"""
        swap_tensor = self.swap_manager.get_swap_tensor_ssd(tensor_id)
        if swap_tensor is None:
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} not found for s2d", flush=True)
            return
        
        # 如果还在 D2S 状态，先强制完成并释放显存
        if swap_tensor.stat == "d2s":
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} still in d2s, forcing wait...", flush=True)
            swap_tensor.wait_d2s_and_release(self.swap_manager.prefetch_stream, self.swap_manager.event_pool, True)
        
        if swap_tensor.stat != "ssd":
            if self.verbose:
                print(f"[HOOK] {module_name}: tensor {tensor_id} not in ssd state ({swap_tensor.stat}), skip s2d", flush=True)
            return
        
        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: launching S2D for tensor {tensor_id}...", flush=True)
        
        # 恢复显存（如果已释放）
        with torch.no_grad():
            if swap_tensor.tensor.data.untyped_storage().size() == 0:
                swap_tensor.tensor.data.untyped_storage().resize_(swap_tensor.storage_size)
                swap_tensor._released = False
        
        swap_tensor.launch_s2d(self.swap_manager.prefetch_stream, self.swap_manager.event_pool, flag=False)
        
        if self.sync_mode or self.sync_prefetch:
            swap_tensor.wait_s2d_finished(self.swap_manager.event_pool, need_wait=True)
        
        if self.debug:
            print(f"[HOOK-DEBUG] {module_name}: S2D launched for tensor {tensor_id}", flush=True)
        
        with self.swap_manager._lock:
            self.swap_manager._stats["s2d_launched"] += 1
    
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