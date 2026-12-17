#!/usr/bin/env python3
"""Measure synchronous pinned NPU<->CPU copy bandwidth for offline L2 settings."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def measure(direction, device_tensor, host_tensor, iterations, warmup):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    source, destination = ((device_tensor, host_tensor) if direction == "d2h"
                           else (host_tensor, device_tensor))
    for _ in range(warmup):
        destination.copy_(source, non_blocking=True)
    torch.npu.synchronize()
    samples = []
    for _ in range(iterations):
        start.record()
        destination.copy_(source, non_blocking=True)
        end.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end))
    median_ms = statistics.median(samples)
    return {
        "median_ms": median_ms,
        "std_ms": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "bandwidth_GBps": device_tensor.numel() * device_tensor.element_size()
        / (median_ms / 1000) / 1e9,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=2)
    parser.add_argument("--size-mb", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    elements = args.size_mb * 2**20 // 4
    device_tensor = torch.arange(elements, dtype=torch.float32, device=f"npu:{args.device}")
    host_tensor = torch.empty(elements, dtype=torch.float32, pin_memory=True)
    result = {
        "device": args.device,
        "size_mb": args.size_mb,
        "iterations": args.iterations,
        "d2h": measure("d2h", device_tensor, host_tensor, args.iterations, args.warmup),
    }
    host_tensor.copy_(torch.arange(elements, dtype=torch.float32))
    result["h2d"] = measure("h2d", device_tensor, host_tensor, args.iterations, args.warmup)
    # The scheduler uses one full-duplex-independent bandwidth value. Use the
    # slower direction as a conservative estimate for large migration tensors.
    result["recommended_CPU_PCIe_bandwidth_GBps"] = min(
        result["d2h"]["bandwidth_GBps"], result["h2d"]["bandwidth_GBps"])
    text = json.dumps(result, indent=2) + "\n"
    print(text, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
