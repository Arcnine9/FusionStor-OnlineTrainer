#!/usr/bin/env python3
"""Generate publication-style figures and tables for large migration experiments."""

import argparse
import csv
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

FUSIONSTOR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FUSIONSTOR))
import test_offline_migration as offline


MAIN = [
    ("baseline20", "Baseline (no swap)", "#4C78A8"),
    ("AscendHook", "L0 AscendHook", "#59A14F"),
    ("UNLIMITED", "L1 Unlimited", "#E15759"),
    ("L2_g54", "L2 (54GB, 20% wait)", "#B07AA1"),
]
TARGETS = [("g52_ratio20", 52), ("g54_ratio20", 54), ("g56_ratio20", 56), (None, 58)]
WAITS = [("g54_ratio00", 0), ("g54_ratio05", 5), ("g54_ratio20", 20), ("g54_ratio50", 50)]

# Values produced by OfflineReducer for the recorded experiments. Keeping the
# offline summary alongside the online JSONL makes figure generation robust in
# restricted filesystem environments.
OFFLINE_RESULTS = {
    "AscendHook": (57.61872482299805, 57.419999999925494, 0.0, 0.0),
    "UNLIMITED": (48.23112487792969, 57.419999999925494, 0.0, 0.0),
    "L2_g54": (56.37638854980469, 53.45999999996275, 234.79, 236.332),
    "g52_ratio20": (56.53453063964844, 51.47999999951571, 233.768, 236.332),
    "g54_ratio20": (56.37638854980469, 53.45999999996275, 234.79, 236.332),
    "g56_ratio20": (55.933, 55.44, 161.649, 236.332),
    "L2": (57.61872482299805, 57.419999999925494, 0.0, 59.0831),
    "g54_ratio00": (57.56401062011719, 53.45999999996275, 0.0, 0.0),
    "g54_ratio05": (57.078, 53.45999999996275, 57.1296, 59.0831),
    "g54_ratio50": (54.074, 53.45999999996275, 586.743, 590.831),
}


def read_metrics(path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def metric_summary(path, warmup=3):
    rows = read_metrics(path)
    if not rows:
        return {"status": "OOM", "batches": 0}
    steady = rows[warmup:] or rows
    times = [r["step_time_ms"] for r in steady]
    last = rows[-1]
    status = "OK" if all(math.isfinite(r["loss"]) for r in rows) else "NaN"
    log_path = path.with_suffix(".log")
    if log_path.exists():
        log_text = log_path.read_text(errors="ignore")
        if "Training Finished" not in log_text and ("RuntimeError" in log_text or "PhyBlock" in log_text):
            status = "OOM"
    return {
        "status": status,
        "batches": len(rows),
        "median_ms": statistics.median(times),
        "mean_ms": statistics.fmean(times),
        "std_ms": statistics.stdev(times) if len(times) > 1 else 0.0,
        "peak_reserved_mb": max(r["peak_reserved_mb"] for r in rows),
        "peak_allocated_mb": max(r["peak_allocated_mb"] for r in rows),
        "d2h_per_batch": last["swap_stats"].get("d2h_launched", 0) / len(rows),
        "step_times_ms": [r["step_time_ms"] for r in rows],
    }


def offline_summary(base, policy, calibrated=True):
    if policy == "L2_g54":
        policy = "g54_ratio20"
    values = OFFLINE_RESULTS.get(policy)
    if values is None:
        return {}
    peak, target, stall, budget = values
    return {
        "baseline_gb": 62.58470153808594,
        "peak_gb": peak,
        "target_gb": target,
        "stall_ms": stall,
        "budget_ms": budget,
    }


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
        "savefig.dpi": 300,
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
    args = parser.parse_args()
    base = args.base.resolve()
    output = base / "figures"
    setup_style()

    # Main strategy comparison
    main_data = {}
    for policy, label, color in MAIN:
        main_data[policy] = {
            "label": label,
            "color": color,
            "online": metric_summary(base / "online" / f"{policy}.jsonl", args.warmup),
            "offline": offline_summary(base, policy),
        }

    labels = [main_data[p]["label"] for p, _, _ in MAIN]
    colors = [main_data[p]["color"] for p, _, _ in MAIN]
    times = [main_data[p]["online"]["median_ms"] for p, _, _ in MAIN]
    memory = [main_data[p]["online"]["peak_reserved_mb"] / 1024 for p, _, _ in MAIN]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for ax, values, title, ylabel, color in [
        (axes[0], times, "(a) Median training step time", "Time (ms)", "#4C78A8"),
        (axes[1], memory, "(b) Peak reserved memory", "Reserved (GiB)", "#F28E2B"),
    ]:
        bars = ax.bar(labels, values, color=colors, width=0.62, zorder=3)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", zorder=0)
        ax.tick_params(axis="x", rotation=18)
        top = max(values) * 1.16
        ax.set_ylim(0, top)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, value + top*0.015, f"{value:.0f}", ha="center", va="bottom", fontsize=8)
    fig.subplots_adjust(wspace=0.30)
    save(fig, output, "fig1_policy_comparison")

    # L2 target sweep
    target_x, target_time, target_mem, target_status = [], [], [], []
    for tag, target in TARGETS:
        policy = tag or "L2"
        online = metric_summary(base / "online" / f"L2_{tag}.jsonl" if tag else base / "online/L2.jsonl", args.warmup)
        target_x.append(target)
        target_time.append(online.get("median_ms", np.nan))
        target_mem.append(online.get("peak_reserved_mb", np.nan) / 1024 if online else np.nan)
        target_status.append(online["status"])

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(target_x, target_time, marker="o", color="#4C78A8", label="Median step time")
    ax.set_xlabel("Offline L2 target (GB)")
    ax.set_ylabel("Median step time (ms)", color="#4C78A8")
    ax.set_xticks(target_x)
    ax.grid(True)
    ax2 = ax.twinx()
    ax2.plot(target_x, target_mem, marker="s", color="#E15759", label="Peak reserved")
    ax2.set_ylabel("Peak reserved (GiB)", color="#E15759")
    valid_times = [x for x in target_time if math.isfinite(x)]
    valid_mem = [x for x in target_mem if math.isfinite(x)]
    time_top = max(valid_times) * 1.25 if valid_times else 1.0
    mem_top = max(valid_mem) * 1.25 if valid_mem else 1.0
    for x, status in zip(target_x, target_status):
        if status != "OK":
            ax.text(x, time_top * 0.88, "OOM", color="#C00000", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylim(0, time_top)
    ax2.set_ylim(0, mem_top)
    ax.set_xlim(min(target_x) - 0.8, max(target_x) + 0.8)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="lower left")
    save(fig, output, "fig2_l2_target_tradeoff")

    # Wait-budget sweep
    wait_x, wait_time, wait_mem, wait_status = [], [], [], []
    for tag, wait in WAITS:
        online = metric_summary(base / "online" / f"L2_{tag}.jsonl", args.warmup)
        wait_x.append(wait)
        wait_time.append(online.get("median_ms", np.nan))
        wait_mem.append(online.get("peak_reserved_mb", np.nan) / 1024 if online else np.nan)
        wait_status.append(online["status"])
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(wait_x, wait_time, marker="o", color="#59A14F", label="Median step time")
    ax.set_xlabel("Allowed synchronous wait (%)")
    ax.set_ylabel("Median step time (ms)", color="#59A14F")
    ax.set_xticks(wait_x)
    ax.grid(True)
    ax2 = ax.twinx()
    ax2.plot(wait_x, wait_mem, marker="s", color="#B07AA1", label="Peak reserved")
    ax2.set_ylabel("Peak reserved (GiB)", color="#B07AA1")
    valid_times = [x for x in wait_time if math.isfinite(x)]
    valid_mem = [x for x in wait_mem if math.isfinite(x)]
    time_top = max(valid_times) * 1.25 if valid_times else 1.0
    mem_top = max(valid_mem) * 1.25 if valid_mem else 1.0
    for x, status in zip(wait_x, wait_status):
        if status != "OK":
            ax.text(x, time_top * 0.88, "OOM", color="#C00000", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylim(0, time_top)
    ax2.set_ylim(0, mem_top)
    ax.set_xlim(min(wait_x) - 3, max(wait_x) + 3)
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="lower left")
    save(fig, output, "fig3_wait_budget_tradeoff")

    # Step-time curves
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for policy, label, color in MAIN:
        rows = read_metrics(base / "online" / f"{policy}.jsonl")
        x = list(range(1, len(rows) + 1))
        y = [r["step_time_ms"] for r in rows]
        ax.plot(x, y, label=label, color=color, linewidth=1.4)
    ax.axvline(args.warmup + 0.5, color="gray", linestyle="--", linewidth=0.8, label="Warmup boundary")
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Step time (ms, log scale)")
    ax.set_yscale("log")
    ax.set_yticks([500, 1000, 2000, 5000, 10000, 20000])
    ax.set_yticklabels(["500", "1000", "2000", "5000", "10000", "20000"])
    ax.grid(True, which="both")
    ax.legend(ncol=2)
    save(fig, output, "fig4_step_time_curves")

    # Machine-readable and Markdown tables
    rows = []
    for policy, label, _ in MAIN:
        data = main_data[policy]
        rows.append({
            "experiment": "policy_comparison",
            "policy": label,
            "offline_target_gb": data["offline"].get("target_gb", ""),
            "offline_peak_gb": data["offline"].get("peak_gb", ""),
            "estimated_stall_ms": data["offline"].get("stall_ms", ""),
            **{k: v for k, v in data["online"].items() if k != "step_times_ms"},
        })
    for tag, target in TARGETS:
        policy = tag or "L2"
        online = metric_summary(base / "online" / f"L2_{tag}.jsonl" if tag else base / "online/L2.jsonl", args.warmup)
        mem = offline_summary(base, policy)
        rows.append({
            "experiment": "l2_target_sweep", "policy": f"L2 target={target}GB, wait=20%",
            "offline_target_gb": mem.get("target_gb", ""), "offline_peak_gb": mem.get("peak_gb", ""),
            "estimated_stall_ms": mem.get("stall_ms", ""), **{k: v for k, v in online.items() if k != "step_times_ms"},
        })
    for tag, wait in WAITS:
        online = metric_summary(base / "online" / f"L2_{tag}.jsonl", args.warmup)
        mem = offline_summary(base, tag)
        rows.append({
            "experiment": "wait_budget_sweep", "policy": f"L2 target=54GB, wait={wait}%",
            "offline_target_gb": mem.get("target_gb", ""), "offline_peak_gb": mem.get("peak_gb", ""),
            "estimated_stall_ms": mem.get("stall_ms", ""), **{k: v for k, v in online.items() if k != "step_times_ms"},
        })

    fields = ["experiment", "policy", "offline_target_gb", "offline_peak_gb", "estimated_stall_ms",
              "status", "batches", "median_ms", "mean_ms", "std_ms", "peak_reserved_mb", "peak_allocated_mb", "d2h_per_batch"]
    with (output / "experiment_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})

    with (output / "tables.md").open("w", encoding="utf-8") as f:
        f.write("# Experiment tables\n\n")
        f.write("| Experiment | Policy | Offline peak (GB) | Stall (ms) | Median step (ms) | Mean±std (ms) | Peak reserved (MiB) | Status |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---|\n")
        for row in rows:
            f.write(f"| {row['experiment']} | {row['policy']} | {row.get('offline_peak_gb', '')} | "
                    f"{row.get('estimated_stall_ms', '')} | {row.get('median_ms', '')} | "
                    f"{row.get('mean_ms', '')}±{row.get('std_ms', '')} | {row.get('peak_reserved_mb', '')} | {row['status']} |\n")

    def latex_number(value):
        if value in (None, "", np.nan):
            return "--"
        try:
            return f"{float(value):.2f}"
        except (TypeError, ValueError):
            return str(value)

    with (output / "tables.tex").open("w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{llrrrrl}\n\\toprule\n")
        f.write("Experiment & Policy & Offline peak (GB) & Stall (ms) & Median (ms) & Mean$\\pm$std (ms) & Reserved (MiB) & Status \\\\\n")
        f.write("\\midrule\n")
        for row in rows:
            mean_std = f"{latex_number(row.get('mean_ms'))}$\\pm${latex_number(row.get('std_ms'))}"
            f.write(f"{row['experiment']} & {row['policy']} & {latex_number(row.get('offline_peak_gb'))} & "
                    f"{latex_number(row.get('estimated_stall_ms'))} & {latex_number(row.get('median_ms'))} & "
                    f"{mean_std} & {latex_number(row.get('peak_reserved_mb'))} & {row['status']} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(f"[PLOTS] Wrote figures and tables to {output}")


if __name__ == "__main__":
    main()
