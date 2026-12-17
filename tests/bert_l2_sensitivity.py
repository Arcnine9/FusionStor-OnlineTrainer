#!/usr/bin/env python3
"""Run and analyze BERT L2 target/wait-budget sensitivity experiments."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "tests/bert_migration_benchmark.py"
sys.path.insert(0, str(ROOT.parent))
import test_offline_migration as offline_parser


def invoke(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    print(f"[SENSITIVITY] rc={result.returncode} log={log}")
    return result.returncode


def is_complete(metrics, batches):
    return (metrics.exists() and metrics.stat().st_size > 0
            and len(metrics.read_text(encoding="utf-8").splitlines()) >= batches
            and not metrics.with_suffix(".error").exists())


def preserve_attempt(metrics, log):
    """Keep partial metrics and errors; never overwrite a failed experiment."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for path in (metrics, metrics.with_suffix(".error"), log):
        if path.exists():
            backup = path.with_name(f"{path.stem}.{stamp}{path.suffix}")
            path.rename(backup)


def run_grid(args):
    base = args.base.resolve()
    base.mkdir(parents=True, exist_ok=True)
    semantics = base / "semantics/0/semantics.in"
    semantics.parent.mkdir(parents=True, exist_ok=True)
    if not semantics.exists():
        shutil.copytree(args.semantics_source.resolve(), semantics.parent.parent, dirs_exist_ok=True)
    common = [
        "--device", str(args.device), "--batch-size", "128", "--seq-len", "512",
    ]
    baseline = base / "online/baseline.jsonl"
    if not is_complete(baseline, args.batches):
        invoke([
            sys.executable, str(BENCHMARK), "run", "--output", str(baseline),
            "--batches", str(args.batches), "--vmm", "--memory-fraction", "0.90625",
        ] + common, base / "online/baseline.log")
    for target in args.targets:
        for wait in args.wait_ratios:
            tag = f"T{target:g}_W{int(round(wait * 100)):02d}"
            event_dir = base / tag / "event"
            plan = event_dir / "statistics/migration_plan.txt"
            metrics = base / "online" / f"{tag}.jsonl"
            log = base / "online" / f"{tag}.log"
            if is_complete(metrics, args.batches):
                continue
            if not plan.exists():
                invoke([
                    sys.executable, str(BENCHMARK), "offline",
                    "--semantics", str(semantics), "--output", str(event_dir),
                    "--policy", "L2", "--target-gb", str(target),
                    "--wait-ratio", str(wait),
                    "--cpu-bandwidth-gbps", str(args.cpu_bandwidth_gbps),
                    "--system-latency-us", str(args.system_latency_us),
                ] + common, base / tag / "offline.log")
            for attempt in range(args.retries):
                # VMM physical chunks can be released asynchronously after process
                # exit. Back-to-back runs otherwise fail spuriously in aclrtMallocPhysical.
                preserve_attempt(metrics, log)
                print(f"[SENSITIVITY] {tag} attempt={attempt + 1}/{args.retries}; "
                      f"cooldown={args.cooldown_seconds}s", flush=True)
                time.sleep(args.cooldown_seconds)
                invoke([
                    sys.executable, str(BENCHMARK), "run", "--output", str(metrics),
                    "--batches", str(args.batches), "--vmm",
                    "--memory-fraction", "0.90625", "--plan", str(plan),
                    "--drain-d2h-before-h2d", "--reserved-cache-target-gb", "28",
                ] + common, log)
                if is_complete(metrics, args.batches):
                    break


def read_metrics(path, warmup, expected_batches=None):
    error_path = path.with_suffix(".error")
    error = error_path.read_text(encoding="utf-8").strip() if error_path.exists() else ""
    lower_error = error.lower()
    status = "OOM" if "phyblock" in lower_error or "out of memory" in lower_error else "ERROR" if error else "MISSING"
    rows = []
    if path.exists() and path.stat().st_size > 0:
        lines = [line for line in path.read_text().splitlines() if line.strip()]
        for index, line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A concurrent plot may observe the actively-written final line.
                # Malformed completed records are still an error.
                if index != len(lines) - 1:
                    raise
                break
    if rows and not error:
        status = "OK" if expected_batches is None or len(rows) >= expected_batches else "INCOMPLETE"
    result = {
        "status": status, "failure_reason": error.splitlines()[0] if error else "",
        "batches": len(rows), "median_ms": float("nan"), "mean_ms": float("nan"),
        "std_ms": float("nan"), "peak_reserved_mb": float("nan"),
        "peak_allocated_mb": float("nan"), "d2h_per_batch": float("nan"),
        "loss_max_abs_error": float("nan"), "step_times_ms": [],
    }
    if not rows:
        return result
    steady = rows[warmup:] or rows
    last = rows[-1]
    result.update({
        "median_ms": statistics.median(row["step_time_ms"] for row in steady),
        "mean_ms": statistics.fmean(row["step_time_ms"] for row in steady),
        "std_ms": statistics.stdev(row["step_time_ms"] for row in steady) if len(steady) > 1 else 0.0,
        "peak_reserved_mb": max(row["peak_reserved_mb"] for row in rows),
        "peak_allocated_mb": max(row["peak_allocated_mb"] for row in rows),
        "d2h_per_batch": last["swap_stats"].get("d2h_launched", 0) / len(rows),
        "step_times_ms": [row["step_time_ms"] for row in rows],
    })
    return result


def offline_summary(base, tag):
    event_dir = base / tag / "event"
    parsed = offline_parser.parse_mem_estimate(event_dir / "statistics/mem_estimate.config")
    plan_path = event_dir / "statistics/migration_plan.txt"
    plan_bytes = plan_path.read_bytes()
    sizes = {}
    for line in (base / "semantics/0/semantics.in").read_text().splitlines():
        if "|" not in line:
            continue
        tensor_id, size, _ = line.split("|", 2)
        if tensor_id.isdigit():
            sizes[int(tensor_id)] = int(size)
    migrated_ids = {
        int(line.split()[1]) for line in plan_bytes.decode().splitlines()
        if line and not line.startswith("#") and line.split()[2] == "0:0"
    }
    config = dict(
        line.split(maxsplit=1) for line in (base / tag / "offline_event.config").read_text().splitlines()
        if line.strip()
    )
    return {
        "offline_peak_mb": parsed["peak_gpu_bytes"] / 2**20,
        "offline_baseline_mb": parsed["baseline_peak_bytes"] / 2**20,
        "offline_stall_ms": parsed["estimated_stall_us"] / 1000,
        "offline_budget_ms": parsed["wait_budget_us"] / 1000,
        "offline_cpu_bandwidth_gbps": float(config["CPU_PCIe_bandwidth_GBps"]),
        "offline_system_latency_us": float(config["system_latency_us"]),
        "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "migrated_tensors": len(migrated_ids),
        "migrated_mb": sum(sizes.get(tensor_id, 0) for tensor_id in migrated_ids) / 2**20,
    }


def collect(args):
    records = []
    for target in args.targets:
        for wait in args.wait_ratios:
            tag = f"T{target:g}_W{int(round(wait * 100)):02d}"
            record = {
                "tag": tag, "target_gb": target, "wait_ratio": wait,
                **read_metrics(args.base / "online" / f"{tag}.jsonl", args.warmup, args.batches),
                **offline_summary(args.base, tag),
            }
            record["objective_ms_gib"] = record["median_ms"] * record["peak_reserved_mb"] / 1024
            records.append(record)
    baseline_path = args.base / "online/baseline.jsonl"
    baseline_rows = [json.loads(line) for line in baseline_path.read_text().splitlines() if line.strip()]
    for record in records:
        if record["status"] != "OK":
            continue
        rows = [json.loads(line) for line in
                (args.base / "online" / f"{record['tag']}.jsonl").read_text().splitlines() if line.strip()]
        record["loss_max_abs_error"] = max(
            abs(row["loss"] - reference["loss"])
            for row, reference in zip(rows, baseline_rows)
        )
    seen_plans = {}
    for record in records:
        record["plan_duplicate_of"] = seen_plans.get(record["plan_sha256"], "")
        seen_plans.setdefault(record["plan_sha256"], record["tag"])
    return records


def select_offline_candidates(records):
    """Select complementary calibration anchors without using online metrics."""
    unique = [record for record in records if not record["plan_duplicate_of"]]
    compute_samples = [record["offline_budget_ms"] / record["wait_ratio"]
                       for record in unique if record["wait_ratio"] > 0]
    compute_ms = statistics.median(compute_samples) if compute_samples else 1.0
    performance = min(unique, key=lambda record: (
        record["offline_stall_ms"], record["migrated_mb"], record["offline_peak_mb"]))
    memory = min(unique, key=lambda record: (
        record["offline_peak_mb"], record["offline_stall_ms"], record["migrated_mb"]))
    balanced = min(unique, key=lambda record: (
        record["offline_peak_mb"] / record["offline_baseline_mb"]
        * (1 + record["offline_stall_ms"] / compute_ms),
        record["offline_stall_ms"], record["migrated_mb"]))
    anchors = []
    for record in (performance, memory, balanced):
        if record["tag"] not in anchors:
            anchors.append(record["tag"])
    return {
        "performance_candidate": performance["tag"],
        "memory_candidate": memory["tag"],
        "balanced_candidate": balanced["tag"],
        "online_calibration_anchors": anchors,
        "note": "Candidates use hardware-dependent offline metrics only; final selection requires online anchors.",
    }


def duplicate_plan_variability(records):
    groups = {}
    for record in records:
        if record["status"] == "OK":
            groups.setdefault(record["plan_sha256"], []).append(record)
    variability = []
    for plan_hash, group in groups.items():
        if len(group) < 2:
            continue
        variability.append({
            "plan_sha256": plan_hash,
            "tags": [record["tag"] for record in group],
            "median_ms_range": [min(record["median_ms"] for record in group),
                                max(record["median_ms"] for record in group)],
            "peak_reserved_mb_range": [min(record["peak_reserved_mb"] for record in group),
                                       max(record["peak_reserved_mb"] for record in group)],
        })
    return variability


def spearman(xs, ys):
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")
    def ranks(values):
        order = sorted(range(len(values)), key=lambda index: values[index])
        result = [0.0] * len(values)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and values[order[end]] == values[order[start]]:
                end += 1
            average_rank = (start + end - 1) / 2
            for position in range(start, end):
                result[order[position]] = average_rank
            start = end
        return result
    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    numerator = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    denominator = math.sqrt(sum((x - mx)**2 for x in rx) * sum((y - my)**2 for y in ry))
    return numerator / denominator if denominator else float("nan")


def plot(args, records):
    output = args.base / "figures"
    output.mkdir(parents=True, exist_ok=True)
    targets, waits = args.targets, args.wait_ratios
    shape = (len(targets), len(waits))
    step = np.array([record["median_ms"] for record in records]).reshape(shape)
    memory = np.array([record["peak_reserved_mb"] / 1024 for record in records]).reshape(shape)
    statuses = np.array([record["status"] for record in records]).reshape(shape)
    valid_records = [record for record in records if record["status"] == "OK"]
    if not valid_records:
        raise RuntimeError("All L2 configurations failed")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, values, title, label, fmt in [
        (axes[0], step, "(a) Median step time", "Time (ms)", "{:.0f}"),
        (axes[1], memory, "(b) Peak Reserved", "Reserved (GiB)", "{:.1f}"),
    ]:
        shown = values.T
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("#D9D9D9")
        masked = np.ma.masked_where((statuses.T != "OK") | ~np.isfinite(shown), shown)
        image = ax.imshow(masked, aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(targets)), [f"{target:g}" for target in targets])
        ax.set_yticks(range(len(waits)), [f"{int(round(wait*100))}%" for wait in waits])
        ax.set_xlabel("Offline target (GB)")
        ax.set_ylabel("Allowed synchronous wait")
        ax.set_title(title)
        for row in range(len(waits)):
            for col in range(len(targets)):
                status = statuses[col, row]
                text = fmt.format(shown[row, col]) if status == "OK" else status
                ax.text(col, row, text, ha="center", va="center",
                        color="white" if status == "OK" else "#A00000",
                        fontsize=8, fontweight="bold")
        fig.colorbar(image, ax=ax, label=label)
    fig.subplots_adjust(wspace=0.35)
    fig.savefig(output / "fig1_l2_sensitivity_heatmap.pdf", bbox_inches="tight")
    fig.savefig(output / "fig1_l2_sensitivity_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for record in valid_records:
        x = record["peak_reserved_mb"] / 1024
        y = record["median_ms"]
        ax.scatter(x, y, s=42, color="#4C78A8", zorder=3)
        ax.annotate(f"{record['target_gb']:g}/{int(record['wait_ratio']*100)}%",
                    (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Peak Reserved (GiB)")
    ax.set_ylabel("Median step time (ms)")
    ax.set_title("BERT L2 parameter Pareto view (successful runs only)")
    ax.grid(True)
    fig.savefig(output / "fig2_l2_pareto.pdf", bbox_inches="tight")
    fig.savefig(output / "fig2_l2_pareto.png", bbox_inches="tight")
    plt.close(fig)

    fields = ["tag", "target_gb", "wait_ratio", "status", "failure_reason", "median_ms", "mean_ms",
              "std_ms", "peak_reserved_mb", "peak_allocated_mb", "objective_ms_gib", "offline_peak_mb",
              "offline_stall_ms", "offline_budget_ms", "offline_cpu_bandwidth_gbps",
              "offline_system_latency_us", "migrated_tensors", "migrated_mb", "plan_sha256",
              "plan_duplicate_of", "d2h_per_batch", "loss_max_abs_error", "batches"]
    with (output / "sensitivity_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    best_time = min(valid_records, key=lambda record: record["median_ms"])
    best_memory = min(valid_records, key=lambda record: record["peak_reserved_mb"])
    best_balanced = min(valid_records, key=lambda record: record["objective_ms_gib"])
    offline_best_time = min(valid_records, key=lambda record: record["offline_stall_ms"])
    offline_best_memory = min(valid_records, key=lambda record: record["offline_peak_mb"])
    offline_best_all_time = min(records, key=lambda record: record["offline_stall_ms"])
    offline_best_all_memory = min(records, key=lambda record: record["offline_peak_mb"])
    valid_unique = [record for record in valid_records if not record["plan_duplicate_of"]]
    offline_selection = select_offline_candidates(records)
    comparison = {
        "best_online_time": best_time["tag"],
        "best_online_memory": best_memory["tag"],
        "best_online_balanced": best_balanced["tag"],
        "best_offline_time_among_valid": offline_best_time["tag"],
        "best_offline_memory_among_valid": offline_best_memory["tag"],
        "best_offline_time_all": offline_best_all_time["tag"],
        "best_offline_memory_all": offline_best_all_memory["tag"],
        "offline_time_matches_online": offline_best_time["tag"] == best_time["tag"],
        "offline_memory_matches_online": offline_best_memory["tag"] == best_memory["tag"],
        "offline_candidate_performance_matches_online":
            offline_selection["performance_candidate"] == best_time["tag"],
        "offline_candidate_memory_matches_online":
            offline_selection["memory_candidate"] == best_memory["tag"],
        "offline_candidate_performance_plan_matches_online":
            next(record for record in records
                 if record["tag"] == offline_selection["performance_candidate"])["plan_sha256"]
            == best_time["plan_sha256"],
        "offline_candidate_memory_plan_matches_online":
            next(record for record in records
                 if record["tag"] == offline_selection["memory_candidate"])["plan_sha256"]
            == best_memory["plan_sha256"],
        "offline_rank_of_online_best_time": sorted(
            valid_records, key=lambda record: record["offline_stall_ms"]).index(best_time) + 1,
        "spearman_offline_peak_vs_online_reserved": spearman(
            [r["offline_peak_mb"] for r in valid_unique], [r["peak_reserved_mb"] for r in valid_unique]),
        "spearman_offline_stall_vs_online_time": spearman(
            [r["offline_stall_ms"] for r in valid_unique], [r["median_ms"] for r in valid_unique]),
        "hardware_aware_offline_selection": offline_selection,
        "duplicate_plan_variability": duplicate_plan_variability(valid_records),
        "records": records,
    }
    (output / "summary.json").write_text(json.dumps(comparison, indent=2) + "\n")
    with (output / "tables.md").open("w", encoding="utf-8") as stream:
        stream.write("# BERT L2 sensitivity\n\n")
        stream.write("| Target (GB) | Wait | Status | Batches | Median (ms) | Reserved (MiB) | Objective (ms·GiB) | Offline peak (MiB) | Offline stall (ms) |\n")
        stream.write("|---|---|---|---:|---:|---:|---:|---:|---:|\n")
        for record in records:
            stream.write(f"| {record['target_gb']:g} | {int(record['wait_ratio']*100)}% | {record['status']} | "
                         f"{record['batches']} | {record['median_ms']:.3f} | {record['peak_reserved_mb']:.0f} | "
                         f"{record['objective_ms_gib']:.1f} | {record['offline_peak_mb']:.1f} | "
                         f"{record['offline_stall_ms']:.3f} |\n")
        stream.write(f"\nOnline best time: **{best_time['tag']}**, best memory: **{best_memory['tag']}**, "
                     f"best balanced: **{best_balanced['tag']}**.\n\n")
        stream.write(f"Offline best among valid runs: **{offline_best_time['tag']}** (time), "
                     f"**{offline_best_memory['tag']}** (memory).\n\n")
        stream.write(f"Spearman offline peak/online Reserved: {comparison['spearman_offline_peak_vs_online_reserved']:.4f}\n\n")
        stream.write(f"Spearman offline stall/online time: {comparison['spearman_offline_stall_vs_online_time']:.4f}\n")
    print(json.dumps({key: value for key, value in comparison.items() if key != "records"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "plot"], nargs="?", default="run")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--semantics-source", type=Path,
                        default=ROOT.parent / "test_results_large/BertBase_b128_s512_g58_async_attention/semantics")
    parser.add_argument("--device", type=int, default=2)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--cooldown-seconds", type=float, default=30)
    parser.add_argument("--cpu-bandwidth-gbps", type=float, default=17.5)
    parser.add_argument("--system-latency-us", type=float, default=45)
    parser.add_argument("--targets", nargs="+", type=float, default=[28, 36, 44])
    parser.add_argument("--wait-ratios", nargs="+", type=float, default=[0, 0.05, 0.2, 0.5])
    args = parser.parse_args()
    if args.mode == "run":
        run_grid(args)
    plot(args, collect(args))


if __name__ == "__main__":
    main()
