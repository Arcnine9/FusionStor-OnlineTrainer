#!/usr/bin/env python3
"""Generate publication-style BERT migration figures from measured results."""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FUSIONSTOR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FUSIONSTOR))
import test_offline_migration as offline


COLORS = {
    "baseline": "#4C78A8",
    "AscendHook": "#59A14F",
    "UNLIMITED": "#E15759",
    "L2": "#B07AA1",
}
LABELS = {
    "baseline": "Baseline (no swap)",
    "AscendHook": "L0 AscendHook",
    "UNLIMITED": "L1 Unlimited",
    "L2": "L2 Adaptive",
}


def rows(path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(path, warmup):
    data = rows(path)
    error = path.with_suffix(".error")
    log = path.with_suffix(".log")
    log_text = log.read_text(errors="ignore") if log.exists() else ""
    if not data:
        status = "OOM" if "out of memory" in log_text.lower() or "PhyBlock" in log_text else "ERROR"
        return {"status": status, "batches": 0}
    steady = data[warmup:] or data
    times = [row["step_time_ms"] for row in steady]
    status = "OK" if all(math.isfinite(row["loss"]) for row in data) else "NaN"
    if error.exists() or "RuntimeError" in log_text or "PhyBlock" in log_text:
        status = "OOM" if "out of memory" in log_text.lower() or "PhyBlock" in log_text else "ERROR"
    return {
        "status": status,
        "batches": len(data),
        "median_ms": statistics.median(times),
        "mean_ms": statistics.fmean(times),
        "std_ms": statistics.stdev(times) if len(times) > 1 else 0.0,
        "peak_reserved_mb": max(row["peak_reserved_mb"] for row in data),
        "peak_allocated_mb": max(row["peak_allocated_mb"] for row in data),
        "d2h_per_batch": data[-1]["swap_stats"].get("d2h_launched", 0) / len(data),
        "h2d_per_batch": data[-1]["swap_stats"].get("h2d_launched", 0) / len(data),
    }


def offline_summary(base, tag):
    path = base / tag / "event/statistics/mem_estimate.config"
    if not path.exists():
        return {}
    parsed = offline.parse_mem_estimate(path)
    return {
        "baseline_gb": parsed["baseline_peak_bytes"] / 2**30,
        "peak_gb": parsed["peak_gpu_bytes"] / 2**30,
        "target_gb": parsed["target_gpu_bytes"] / 2**30,
        "stall_ms": parsed["estimated_stall_us"] / 1000,
        "budget_ms": parsed["wait_budget_us"] / 1000,
    }


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.labelsize": 10, "axes.titlesize": 10,
        "legend.fontsize": 8, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.linewidth": 0.8, "grid.linewidth": 0.5, "grid.alpha": 0.25,
        "figure.dpi": 150, "savefig.dpi": 300,
    })


def save(fig, output, name):
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--main-l2-target", type=float, default=56)
    parser.add_argument("--compare-base", type=Path,
                        help="Optional synchronous result directory for a sync/async figure")
    args = parser.parse_args()
    base = args.base.resolve()
    output = base / "figures"
    setup_style()

    main_l2 = f"L2_g{args.main_l2_target:g}"
    main_tags = ["baseline", "AscendHook", "UNLIMITED", main_l2]
    main_data = {}
    for tag in main_tags:
        family = "L2" if tag.startswith("L2") else tag
        main_data[tag] = {
            "family": family,
            "label": LABELS[family] + (f" ({args.main_l2_target:g}GB)" if family == "L2" else ""),
            "online": summarize(base / "online" / f"{tag}.jsonl", args.warmup),
            "offline": offline_summary(base, tag),
        }

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for ax, key, title, ylabel, scale in [
        (axes[0], "median_ms", "(a) Median training step time", "Time (ms)", 1),
        (axes[1], "peak_reserved_mb", "(b) Peak reserved memory", "Reserved (GiB)", 1 / 1024),
    ]:
        values = [main_data[tag]["online"].get(key, np.nan) * scale for tag in main_tags]
        x = np.arange(len(main_tags))
        bars = ax.bar(x, values, color=[COLORS[main_data[tag]["family"]] for tag in main_tags], width=0.62, zorder=3)
        ax.set_xticks(x, [main_data[tag]["label"] for tag in main_tags], rotation=18, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", zorder=0)
        finite = [value for value in values if math.isfinite(value)]
        top = max(finite) * 1.18 if finite else 1.0
        ax.set_ylim(0, top)
        for bar, value, tag in zip(bars, values, main_tags):
            if math.isfinite(value):
                ax.text(bar.get_x() + bar.get_width()/2, value + top*0.015,
                        f"{value:.1f}", ha="center", va="bottom", fontsize=8)
            else:
                ax.text(bar.get_x() + bar.get_width()/2, top*0.05,
                        main_data[tag]["online"]["status"], ha="center", color="#C00000")
    fig.subplots_adjust(wspace=0.30)
    save(fig, output, "fig1_bert_policy_comparison")

    l2_paths = sorted((base / "online").glob("L2_g*.jsonl"))
    targets = sorted((float(path.stem[4:]), path) for path in l2_paths)
    if targets:
        x = [item[0] for item in targets]
        summaries = [summarize(item[1], args.warmup) for item in targets]
        times = [item["median_ms"] if item["status"] == "OK" else np.nan for item in summaries]
        memory = [item["peak_reserved_mb"] / 1024 if item["status"] == "OK" else np.nan for item in summaries]
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        ax.plot(x, times, marker="o", color="#4C78A8", label="Median step time")
        ax.set_xlabel("Offline L2 target (GB)")
        ax.set_ylabel("Median step time (ms)", color="#4C78A8")
        ax.set_xticks(x)
        ax.grid(True)
        ax2 = ax.twinx()
        ax2.plot(x, memory, marker="s", color="#E15759", label="Peak reserved")
        ax2.set_ylabel("Peak reserved (GiB)", color="#E15759")
        finite_times = [value for value in times if math.isfinite(value)]
        finite_mem = [value for value in memory if math.isfinite(value)]
        time_top = max(finite_times) * 1.25 if finite_times else 1.0
        mem_top = max(finite_mem) * 1.25 if finite_mem else 1.0
        for target, summary in zip(x, summaries):
            if summary["status"] != "OK":
                ax.text(target, time_top*0.85, summary["status"], color="#C00000", ha="center", fontweight="bold")
        ax.set_ylim(0, time_top)
        ax2.set_ylim(0, mem_top)
        ax.set_xlim(min(x) - 1.0, max(x) + 1.0)
        lines = ax.get_lines() + ax2.get_lines()
        ax.legend(lines, [line.get_label() for line in lines], loc="best")
        save(fig, output, "fig2_bert_l2_target_tradeoff")

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for tag in main_tags:
        data = rows(base / "online" / f"{tag}.jsonl")
        if not data:
            continue
        family = main_data[tag]["family"]
        ax.plot(range(1, len(data)+1), [row["step_time_ms"] for row in data],
                label=main_data[tag]["label"], color=COLORS[family], linewidth=1.4)
    ax.axvline(args.warmup + 0.5, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Step time (ms, log scale)")
    ax.set_yscale("log")
    ax.grid(True, which="both")
    ax.legend(ncol=2)
    save(fig, output, "fig3_bert_step_time_curves")

    if args.compare_base:
        compare_base = args.compare_base.resolve()
        compare_tags = ["baseline", "AscendHook", "UNLIMITED", "L2_g44"]
        compare_labels = ["Baseline", "L0 AscendHook", "L1 Unlimited", "L2 (44GB)"]
        sync_values = [summarize(compare_base / "online" / f"{tag}.jsonl", args.warmup)["median_ms"]
                       for tag in compare_tags]
        async_values = [summarize(base / "online" / f"{tag}.jsonl", args.warmup)["median_ms"]
                        for tag in compare_tags]
        x = np.arange(len(compare_tags))
        width = 0.36
        fig, ax = plt.subplots(figsize=(7.0, 3.4))
        sync_bars = ax.bar(x - width/2, sync_values, width, label="Synchronous", color="#4C78A8", zorder=3)
        async_bars = ax.bar(x + width/2, async_values, width, label="Asynchronous", color="#F28E2B", zorder=3)
        ax.set_xticks(x, compare_labels)
        ax.set_ylabel("Median step time (ms)")
        ax.set_title("Synchronous vs asynchronous migration")
        ax.grid(axis="y", zorder=0)
        ax.legend()
        top = max(sync_values + async_values) * 1.20
        ax.set_ylim(0, top)
        for sync_bar, async_bar, sync_value, async_value in zip(sync_bars, async_bars, sync_values, async_values):
            for bar, value in [(sync_bar, sync_value), (async_bar, async_value)]:
                ax.text(bar.get_x() + bar.get_width()/2, value + top*0.012,
                        f"{value:.0f}", ha="center", va="bottom", fontsize=8)
            if async_value > 0:
                ax.text(async_bar.get_x() + async_bar.get_width()/2, top*0.92,
                        f"{sync_value/async_value:.2f}×", ha="center", fontsize=8, color="#555555")
        save(fig, output, "fig4_bert_sync_async_comparison")

    result_rows = []
    for tag in main_tags:
        result_rows.append({
            "experiment": "policy_comparison", "tag": tag,
            "policy": main_data[tag]["label"],
            **main_data[tag]["offline"], **main_data[tag]["online"],
        })
    for target, path in targets:
        tag = path.stem
        result_rows.append({
            "experiment": "l2_target_sweep", "tag": tag,
            "policy": f"L2 target={target:g}GB",
            **offline_summary(base, tag), **summarize(path, args.warmup),
        })
    fields = ["experiment", "tag", "policy", "target_gb", "peak_gb", "stall_ms", "budget_ms",
              "status", "batches", "median_ms", "mean_ms", "std_ms", "peak_reserved_mb",
              "peak_allocated_mb", "d2h_per_batch", "h2d_per_batch"]
    with (output / "experiment_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in result_rows:
            writer.writerow(row)

    def number(value, digits=3):
        if value in (None, ""):
            return "--"
        return f"{float(value):.{digits}f}"

    with (output / "tables.md").open("w", encoding="utf-8") as stream:
        stream.write("# BERT migration experiment tables\n\n")
        stream.write("| Experiment | Policy | Offline peak (GiB) | Stall (ms) | Median (ms) | Mean±std (ms) | Reserved (MiB) | Status |\n")
        stream.write("|---|---|---:|---:|---:|---:|---:|---|\n")
        for row in result_rows:
            stream.write(f"| {row['experiment']} | {row['policy']} | {number(row.get('peak_gb'))} | "
                         f"{number(row.get('stall_ms'))} | {number(row.get('median_ms'))} | "
                         f"{number(row.get('mean_ms'))}±{number(row.get('std_ms'))} | "
                         f"{number(row.get('peak_reserved_mb'), 1)} | {row['status']} |\n")
    with (output / "tables.tex").open("w", encoding="utf-8") as stream:
        stream.write("\\begin{tabular}{llrrrrl}\n\\toprule\n")
        stream.write("Experiment & Policy & Offline peak (GiB) & Stall (ms) & Median (ms) & Mean$\\pm$std (ms) & Reserved (MiB) & Status \\\\\n")
        stream.write("\\midrule\n")
        for row in result_rows:
            mean_std = f"{number(row.get('mean_ms'))}$\\pm${number(row.get('std_ms'))}"
            stream.write(f"{row['experiment']} & {row['policy']} & {number(row.get('peak_gb'))} & "
                         f"{number(row.get('stall_ms'))} & {number(row.get('median_ms'))} & {mean_std} & "
                         f"{number(row.get('peak_reserved_mb'), 1)} & {row['status']} \\\\\n")
        stream.write("\\bottomrule\n\\end{tabular}\n")
    (base / "summary.json").write_text(json.dumps({
        "base": str(base), "warmup_batches": args.warmup,
        "main_l2_target_gb": args.main_l2_target,
        "results": result_rows,
    }, indent=2), encoding="utf-8")
    print(f"[BERT-PLOTS] Wrote {output}")


if __name__ == "__main__":
    main()
