#!/usr/bin/env python3
"""Record per-module allocated/reserved memory for one BERT training step."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu

from bert_migration_benchmark import build_model, synthetic_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=30522)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--intermediate-size", type=int, default=3072)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vmm", action="store_true")
    args = parser.parse_args()
    if args.vmm:
        from swap_manager.vmm_allocator import install_vmm_allocator
        install_vmm_allocator()
    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    model = build_model(args).to(device)
    tokens, labels = synthetic_batch(args, device)
    records = []
    handles = []

    def record(name, phase):
        records.append({
            "time_ns": time.perf_counter_ns(), "module": name, "phase": phase,
            "allocated_mb": torch.npu.memory_allocated(device) / 2**20,
            "reserved_mb": torch.npu.memory_reserved(device) / 2**20,
        })

    for name, module in model.named_modules():
        if not name or any(module.children()):
            continue
        handles.append(module.register_forward_pre_hook(
            lambda module, inputs, name=name: record(name, "fwd_pre")))
        handles.append(module.register_forward_hook(
            lambda module, inputs, output, name=name: record(name, "fwd_post")))
        handles.append(module.register_full_backward_pre_hook(
            lambda module, grad_output, name=name: record(name, "bwd_pre")))
        handles.append(module.register_full_backward_hook(
            lambda module, grad_input, grad_output, name=name: record(name, "bwd_post")))

    torch.npu.reset_peak_memory_stats(device)
    model.train()
    record("<step>", "start")
    logits = model(tokens)
    record("<step>", "forward_end")
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    record("<step>", "backward_end")
    torch_npu.npu.synchronize()
    for handle in handles:
        handle.remove()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(row) for row in records) + "\n")
    top = sorted(records, key=lambda row: row["allocated_mb"], reverse=True)[:20]
    print(json.dumps(top, indent=2, ensure_ascii=False))
    print(f"peak_allocated={max(row['allocated_mb'] for row in records):.2f}MiB "
          f"peak_reserved={max(row['reserved_mb'] for row in records):.2f}MiB")


if __name__ == "__main__":
    main()
