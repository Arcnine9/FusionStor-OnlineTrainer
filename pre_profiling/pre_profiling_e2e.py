#!/usr/bin/env python3
"""Measure every hook in a few whole-model training steps.

Unlike pre_profiling_v2.py, this does not create and synchronize hundreds of
isolated modules. It records pre/post NPU Events for all modules in the same
forward/backward pass and writes the standard hook_profiling.txt format.
"""

import argparse
import statistics
import sys
from pathlib import Path

import torch
import torch_npu

try:
    from .layer_config_parser import LayerConfigParser
    from .pre_profiling_v2 import PreProfiler
    from .timing_fit import robust_location
except ImportError:
    from layer_config_parser import LayerConfigParser
    from pre_profiling_v2 import PreProfiler
    from timing_fit import robust_location


class WholeModelProfiler:
    def __init__(self, model, layer_config_path, device_id=0, runs=3, warmup=1):
        self.model = model
        self.layer_config_path = layer_config_path
        self.device_id = device_id
        self.device = torch.device(f"npu:{device_id}")
        self.runs = runs
        self.warmup = warmup
        self.layer_info = LayerConfigParser.parse(layer_config_path)
        torch.npu.set_device(device_id)
        self.model.to(self.device)

    def _module_mapping(self):
        # Reuse the proven hook_id mapping and its FX-aware probe.
        probe = PreProfiler(self.model, self.layer_config_path, self.device_id)
        return probe._match_modules_by_time()

    @staticmethod
    def _event_pair():
        return (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))

    def run(self):
        mapping = self._module_mapping()
        if not mapping:
            raise RuntimeError("No hook modules matched")
        self.model.train()
        fwd_events = {hid: self._event_pair() for hid in mapping}
        bwd_events = {hid: self._event_pair() for hid in mapping}
        handles = []

        for hid, (name, module, _) in mapping.items():
            def fwd_pre(module, inputs, hid=hid):
                fwd_events[hid][0].record()

            def fwd_post(module, inputs, output, hid=hid):
                fwd_events[hid][1].record()

            def bwd_pre(module, grad_output, hid=hid):
                bwd_events[hid][0].record()

            def bwd_post(module, grad_input, grad_output, hid=hid):
                bwd_events[hid][1].record()

            handles.append(module.register_forward_pre_hook(fwd_pre))
            handles.append(module.register_forward_hook(fwd_post))
            handles.append(module.register_full_backward_pre_hook(bwd_pre))
            handles.append(module.register_full_backward_hook(bwd_post))

        first_layer = self.layer_info[min(self.layer_info)]
        shape = first_layer.get_input_shape()
        if not shape:
            raise ValueError("First hook has no input shape")
        inputs = torch.randn(*shape, device=self.device)
        samples = {hid: {"fwd": [], "bwd": []} for hid in mapping}

        try:
            for iteration in range(self.warmup + self.runs):
                self.model.zero_grad(set_to_none=True)
                output = self.model(inputs)
                if isinstance(output, tuple):
                    output = output[0]
                output.sum().backward()
                torch_npu.npu.synchronize()
                if iteration < self.warmup:
                    continue
                for hid in mapping:
                    samples[hid]["fwd"].append(fwd_events[hid][0].elapsed_time(fwd_events[hid][1]) * 1000.0)
                    samples[hid]["bwd"].append(bwd_events[hid][0].elapsed_time(bwd_events[hid][1]) * 1000.0)
        finally:
            for handle in handles:
                handle.remove()
            self.model.zero_grad(set_to_none=True)
            del inputs
            torch_npu.npu.empty_cache()
        return mapping, samples


def save_results(mapping, samples, device_id, module_output, hook_output):
    with open(module_output, "w", encoding="utf-8") as f:
        f.write(f"# Module Profiling Results (NPU:{device_id})\n")
        f.write("# Timing semantics: backward_only_event_v2\n")
        f.write("# Measurement: whole-model pre/post hook events\n")
        for hid in sorted(mapping):
            name, _, info = mapping[hid]
            fwd = samples[hid]["fwd"]
            bwd = samples[hid]["bwd"]
            fwd_mean = statistics.fmean(fwd)
            bwd_mean = statistics.fmean(bwd)
            fwd_std = statistics.pstdev(fwd) if len(fwd) > 1 else 0.0
            bwd_std = statistics.pstdev(bwd) if len(bwd) > 1 else 0.0
            f.write(f"Hook:{hid} | {name} | Type:{info.layer_type} | "
                    f"FWD:{fwd_mean:.2f}±{fwd_std:.2f}us | BWD:{bwd_mean:.2f}±{bwd_std:.2f}us\n")
            f.write(f"# RAW_FWD: {fwd}\n# RAW_BWD: {bwd}\n\n")

    with open(hook_output, "w", encoding="utf-8") as f:
        f.write(f"# Hook Profiling Results (NPU:{device_id})\n")
        f.write("# Timing semantics: backward_only_event_v2\n")
        f.write("# Format: hook_id|fwd_time_us|bwd_time_us|module_name|layer_type\n")
        for hid in sorted(mapping):
            name, _, info = mapping[hid]
            fwd, _ = robust_location(samples[hid]["fwd"])
            bwd, _ = robust_location(samples[hid]["bwd"])
            module = name.replace("|", "_").replace(" ", "_")
            f.write(f"{hid}|{fwd:.6f}|{bwd:.6f}|{module}|{info.layer_type}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--model", default="inception_v3",
                        choices=["resnet18", "resnet34", "resnet50", "resnet101", "resnet152", "inception_v3"])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--output", default="module_profiling.txt")
    parser.add_argument("--hook-output", default="hook_profiling.txt")
    args = parser.parse_args()
    if not torch.npu.is_available():
        raise RuntimeError("NPU unavailable")

    from torchvision.models import inception_v3, resnet18, resnet34, resnet50, resnet101, resnet152
    constructors = {
        "resnet18": resnet18, "resnet34": resnet34, "resnet50": resnet50,
        "resnet101": resnet101, "resnet152": resnet152,
    }
    model = constructors[args.model](weights=None) if args.model in constructors else inception_v3(weights=None, aux_logits=False)
    parent = str(Path(__file__).resolve().parents[1])
    if parent not in sys.path:
        sys.path.insert(0, parent)
    from swap_manager.module_transfer import replace_functional
    model = replace_functional(model, verbose=False)

    profiler = WholeModelProfiler(model, str(args.config), args.device, args.runs, args.warmup)
    mapping, samples = profiler.run()
    save_results(mapping, samples, args.device, args.output, args.hook_output)
    print(f"[E2E] Saved {args.output} and {args.hook_output}; hooks={len(mapping)}, runs={args.runs}, warmup={args.warmup}")


if __name__ == "__main__":
    main()
