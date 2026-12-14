#!/usr/bin/env python3
"""Run a reproducible BERT profile -> offline -> online experiment matrix."""

import argparse
import subprocess
import sys
from pathlib import Path


BENCHMARK = Path(__file__).with_name("bert_migration_benchmark.py")


def invoke(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    print(f"[STUDY] rc={proc.returncode} log={log_path}")
    return proc.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--device", type=int, default=2)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--hidden-size", type=int, default=768)
    parser.add_argument("--heads", type=int, default=12)
    parser.add_argument("--intermediate-size", type=int, default=3072)
    parser.add_argument("--memory-fraction", type=float, default=0.90625)
    parser.add_argument("--policies", nargs="+", default=["baseline", "AscendHook", "UNLIMITED", "L2"])
    parser.add_argument("--l2-targets", nargs="+", type=float, default=[56])
    parser.add_argument("--policy-target", type=float, default=40)
    parser.add_argument("--wait-ratio", type=float, default=0.2)
    parser.add_argument("--sync-mode", action="store_true")
    parser.add_argument("--sync-release", action="store_true")
    parser.add_argument("--drain-d2h-before-h2d", action="store_true")
    parser.add_argument("--reserved-cache-target-gb", type=float)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.batch_size, args.seq_len, args.layers = 4, 32, 2
        args.hidden_size, args.heads, args.intermediate_size = 64, 4, 128
        args.l2_targets = [0.001]
        args.batches = min(args.batches, 3)

    base = args.base.resolve()
    semantics = base / "semantics/0/semantics.in"
    common = [
        "--device", str(args.device), "--batch-size", str(args.batch_size),
        "--seq-len", str(args.seq_len), "--layers", str(args.layers),
        "--hidden-size", str(args.hidden_size), "--heads", str(args.heads),
        "--intermediate-size", str(args.intermediate_size),
    ]
    profile_cmd = [sys.executable, str(BENCHMARK), "profile", "--output", str(base / "semantics")] + common
    if semantics.exists():
        print(f"[STUDY] Reusing {semantics}")
    elif invoke(profile_cmd, base / "semantics/profile.log") != 0:
        raise SystemExit("BERT profiling failed")

    for policy in args.policies:
        targets = args.l2_targets if policy == "L2" else [args.policy_target]
        for target in targets:
            tag = policy if policy != "L2" else f"L2_g{target:g}"
            event_dir = base / tag / "event"
            plan = event_dir / "statistics/migration_plan.txt"
            if policy != "baseline":
                offline_cmd = [
                    sys.executable, str(BENCHMARK), "offline",
                    "--semantics", str(semantics), "--output", str(event_dir),
                    "--policy", policy, "--target-gb", str(target),
                    "--wait-ratio", str(args.wait_ratio),
                ] + common
                if invoke(offline_cmd, base / tag / "offline.log") != 0:
                    continue
            run_cmd = [
                sys.executable, str(BENCHMARK), "run",
                "--output", str(base / "online" / f"{tag}.jsonl"),
                "--batches", str(args.batches), "--vmm",
                "--memory-fraction", str(args.memory_fraction),
            ] + common
            if policy != "baseline":
                run_cmd += ["--plan", str(plan)]
            if args.sync_mode:
                run_cmd.append("--sync-mode")
            if args.sync_release:
                run_cmd.append("--sync-release")
            if args.drain_d2h_before_h2d:
                run_cmd.append("--drain-d2h-before-h2d")
            if args.reserved_cache_target_gb is not None:
                run_cmd += ["--reserved-cache-target-gb", str(args.reserved_cache_target_gb)]
            invoke(run_cmd, base / "online" / f"{tag}.log")


if __name__ == "__main__":
    main()
