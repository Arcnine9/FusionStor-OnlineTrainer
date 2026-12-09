#!/usr/bin/env python3
"""Aggregate offline and online metrics for large migration experiments."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path


FUSIONSTOR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FUSIONSTOR))
import test_offline_migration as offline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--policies", nargs="+", default=["AscendHook", "UNLIMITED", "L2"])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    base = args.base.resolve()
    results = {}

    for policy in args.policies:
        row = {"offline": {}, "online": {}}
        mem_path = base / policy / "event/statistics/mem_estimate.config"
        if mem_path.exists():
            mem = offline.parse_mem_estimate(mem_path)
            row["offline"] = {
                "baseline_peak_gb": mem["baseline_peak_bytes"] / 2**30,
                "migrated_peak_gb": mem["peak_gpu_bytes"] / 2**30,
                "target_gb": mem["target_gpu_bytes"] / 2**30,
                "estimated_stall_us": mem["estimated_stall_us"],
                "wait_budget_us": mem["wait_budget_us"],
            }
        metrics_path = base / "online" / f"{policy}.jsonl"
        if metrics_path.exists() and metrics_path.stat().st_size:
            metrics = [json.loads(line) for line in metrics_path.read_text().splitlines()]
            steady = metrics[args.warmup:]
            times = [row["step_time_ms"] for row in steady] or [row["step_time_ms"] for row in metrics]
            last = metrics[-1]
            row["online"] = {
                "batches": len(metrics),
                "memory_fraction": None,
                "steady_median_ms": statistics.median(times),
                "steady_mean_ms": statistics.fmean(times),
                "peak_reserved_mb": max(row["peak_reserved_mb"] for row in metrics),
                "peak_allocated_mb": max(row["peak_allocated_mb"] for row in metrics),
                "all_loss_finite": all(math.isfinite(row["loss"]) for row in metrics),
                "d2h_per_batch": last["swap_stats"].get("d2h_launched", 0) / len(metrics),
                "h2d_per_batch": last["swap_stats"].get("h2d_launched", 0) / len(metrics),
                "device_released_per_batch": last["swap_stats"].get("device_released", 0) / len(metrics),
            }
            config_path = base / "online" / f"{policy}.yaml"
            if config_path.exists():
                import yaml
                config = yaml.safe_load(config_path.read_text())
                row["online"]["memory_fraction"] = config["train"].get("memory_fraction")
        results[policy] = row

    valid = {p: r for p, r in results.items() if r["online"].get("all_loss_finite")}
    best = min(valid, key=lambda p: valid[p]["online"]["steady_median_ms"]) if valid else None
    summary = {"base": str(base), "warmup_batches": args.warmup, "results": results, "best_policy": best}
    output = args.output or base / "summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[SUMMARY] Wrote {output}")


if __name__ == "__main__":
    main()
