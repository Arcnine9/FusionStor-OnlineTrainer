#!/usr/bin/env python3
"""Export whole-step timing reference JSON for timing_fit.py."""

import argparse
import json
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-first", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.metrics.read_text().splitlines() if line.strip()]
    rows = rows[args.skip_first:args.skip_first + args.iterations]
    if not rows:
        raise ValueError("No metric rows after --skip-first")
    for row in rows:
        if "forward_time_ms" not in row or "backward_time_ms" not in row:
            raise ValueError("Metrics were produced without forward/backward phase timing")

    reference = {
        "forward_time_us": statistics.median(row["forward_time_ms"] for row in rows) * 1000.0,
        "backward_time_us": statistics.median(row["backward_time_ms"] for row in rows) * 1000.0,
    }
    args.output.write_text(json.dumps(reference, indent=2), encoding="utf-8")
    print(json.dumps(reference, indent=2))
    print(f"[REFERENCE] Wrote {args.output} from {len(rows)} batches")


if __name__ == "__main__":
    main()
