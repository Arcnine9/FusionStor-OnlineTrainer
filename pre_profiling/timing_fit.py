#!/usr/bin/env python3
"""Robustly fit per-hook timings and calibrate them to whole-step profiling.

The offline scheduler consumes microseconds. This tool keeps that unit and the
standard hook_profiling.txt format, while adding three corrections:

1. median/MAD outlier rejection for raw per-layer samples;
2. legacy backward-minus-forward correction (old v2 sampled both together);
3. optional forward/backward scaling to independently measured whole-step times.

Reference JSON format (either key is optional):
{"forward_time_us": 123456.0, "backward_time_us": 234567.0}
"""

import argparse
import ast
import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class HookTiming:
    hook_id: int
    module: str
    layer_type: str
    forward_samples: List[float] = field(default_factory=list)
    backward_samples: List[float] = field(default_factory=list)
    fitted_forward_us: float = 0.0
    fitted_backward_us: float = 0.0


def robust_location(samples: Sequence[float], mad_z: float = 3.0) -> Tuple[float, List[float]]:
    """Return the inlier mean and inliers, using a median/MAD rejection rule."""
    clean = [float(x) for x in samples if math.isfinite(float(x)) and float(x) >= 0]
    if not clean:
        return 0.0, []
    if len(clean) < 3:
        return statistics.fmean(clean), clean

    median = statistics.median(clean)
    mad = statistics.median(abs(x - median) for x in clean)
    if mad == 0:
        inliers = [x for x in clean if x == median]
        # A constant timing plus one or two outliers is common on a busy NPU.
        return statistics.fmean(inliers), inliers

    limit = mad_z * 1.4826 * mad
    inliers = [x for x in clean if abs(x - median) <= limit]
    if not inliers:
        inliers = [median]
    return statistics.fmean(inliers), inliers


def parse_hook_profiling(path: Path) -> List[HookTiming]:
    records: Dict[int, HookTiming] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("|")
        if len(parts) < 5:
            raise ValueError(f"Invalid hook profiling line: {line}")
        hook_id = int(parts[0])
        if hook_id in records:
            raise ValueError(f"Duplicate hook_id: {hook_id}")
        fwd = float(parts[1])
        bwd = float(parts[2])
        if fwd < 0 or bwd < 0:
            raise ValueError(f"Negative timing at hook {hook_id}")
        records[hook_id] = HookTiming(
            hook_id=hook_id,
            module=parts[3],
            layer_type=parts[4],
            forward_samples=[fwd],
            backward_samples=[bwd],
        )
    return [records[k] for k in sorted(records)]


def merge_raw_samples(records: List[HookTiming], path: Path) -> bool:
    """Merge RAW_FWD/RAW_BWD lists. Return True for the new backward-only format."""
    text = path.read_text(encoding="utf-8")
    backward_only = "backward_only_event_v2" in text
    by_id = {r.hook_id: r for r in records}
    current: Optional[HookTiming] = None
    saw_raw = False

    for line in text.splitlines():
        match = re.match(r"Hook:(\d+)\s*\|", line)
        if match:
            current = by_id.get(int(match.group(1)))
            continue
        if current is None:
            continue
        if line.startswith("# RAW_FWD:"):
            current.forward_samples = [float(x) for x in ast.literal_eval(line.split(":", 1)[1].strip())]
            saw_raw = True
        elif line.startswith("# RAW_BWD:"):
            current.backward_samples = [float(x) for x in ast.literal_eval(line.split(":", 1)[1].strip())]
            saw_raw = True

    if not saw_raw:
        raise ValueError(f"No RAW_FWD/RAW_BWD samples found in {path}")
    return backward_only


def fit_timings(records: List[HookTiming], backward_only: bool,
                reference: Optional[Dict[str, float]] = None) -> Dict:
    if not records:
        raise ValueError("No hook timings to fit")

    raw_forward_total = 0.0
    raw_backward_total = 0.0
    dropped_samples = 0
    for record in records:
        fwd, fwd_inliers = robust_location(record.forward_samples)
        corrected_backward = record.backward_samples
        if not backward_only:
            # Old _measure_backward_single included module forward, RNG and host
            # synchronization. Only the forward component is recoverable here;
            # resampling is still recommended for old data.
            corrected_backward = [max(0.0, x - fwd) for x in corrected_backward]
        bwd, bwd_inliers = robust_location(corrected_backward)
        dropped_samples += len(record.forward_samples) - len(fwd_inliers)
        dropped_samples += len(corrected_backward) - len(bwd_inliers)
        record.fitted_forward_us = fwd
        record.fitted_backward_us = bwd
        raw_forward_total += fwd
        raw_backward_total += bwd

    reference = reference or {}
    forward_reference = float(reference.get("forward_time_us", 0.0))
    backward_reference = float(reference.get("backward_time_us", 0.0))
    if forward_reference < 0 or backward_reference < 0:
        raise ValueError("Reference times must be non-negative")

    forward_scale = forward_reference / raw_forward_total if forward_reference > 0 and raw_forward_total > 0 else 1.0
    backward_scale = backward_reference / raw_backward_total if backward_reference > 0 and raw_backward_total > 0 else 1.0
    for record in records:
        record.fitted_forward_us *= forward_scale
        record.fitted_backward_us *= backward_scale

    return {
        "hook_count": len(records),
        "legacy_backward_includes_forward": not backward_only,
        "dropped_outlier_samples": dropped_samples,
        "robust_forward_total_us": raw_forward_total,
        "robust_backward_total_us": raw_backward_total,
        "reference_forward_time_us": forward_reference or None,
        "reference_backward_time_us": backward_reference or None,
        "forward_scale": forward_scale,
        "backward_scale": backward_scale,
        "fitted_forward_total_us": sum(r.fitted_forward_us for r in records),
        "fitted_backward_total_us": sum(r.fitted_backward_us for r in records),
    }


def write_fitted_profile(records: List[HookTiming], output: Path, summary: Dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        f.write("# Fitted Hook Profiling Results\n")
        f.write("# Format: hook_id|fwd_time_us|bwd_time_us|module_name|layer_type\n")
        f.write("# Fit: median/MAD inlier mean; optional whole-step calibration\n")
        f.write(f"# Legacy backward correction: {summary['legacy_backward_includes_forward']}\n")
        f.write(f"# Forward scale: {summary['forward_scale']:.9f}\n")
        f.write(f"# Backward scale: {summary['backward_scale']:.9f}\n")
        for r in records:
            module = r.module.replace("|", "_").replace(" ", "_")
            f.write(f"{r.hook_id}|{r.fitted_forward_us:.6f}|{r.fitted_backward_us:.6f}|{module}|{r.layer_type}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hook-input", type=Path, required=True)
    parser.add_argument("--raw-input", type=Path, help="module_profiling.txt with RAW_FWD/RAW_BWD")
    parser.add_argument("--reference", type=Path, help="whole-step forward/backward JSON timings")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, help="fit summary JSON path")
    args = parser.parse_args()

    records = parse_hook_profiling(args.hook_input)
    backward_only = False
    if args.raw_input:
        backward_only = merge_raw_samples(records, args.raw_input)
    elif "backward_only_event_v2" in args.hook_input.read_text(encoding="utf-8"):
        backward_only = True

    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    summary = fit_timings(records, backward_only=backward_only, reference=reference)
    write_fitted_profile(records, args.output, summary)
    report_path = args.report or args.output.with_suffix(".fit.json")
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[FIT] Wrote {args.output} and {report_path}")


if __name__ == "__main__":
    main()
