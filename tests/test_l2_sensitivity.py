#!/usr/bin/env python3
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import bert_l2_sensitivity as sensitivity


class SensitivityResultTest(unittest.TestCase):
    def test_phyblock_is_oom_and_partial_metrics_are_not_success(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "case.jsonl"
            path.write_text(json.dumps({
                "iteration": 0, "step_time_ms": 100, "peak_reserved_mb": 1024,
                "peak_allocated_mb": 768, "loss": 1.0, "swap_stats": {},
            }) + "\n")
            path.with_suffix(".error").write_text("RuntimeError: PhyBlock Construct Failed\n")
            result = sensitivity.read_metrics(path, warmup=0, expected_batches=20)
            self.assertEqual(result["status"], "OOM")
            self.assertEqual(result["batches"], 1)
            self.assertEqual(result["median_ms"], 100)
            self.assertFalse(sensitivity.is_complete(path, batches=20))

    def test_concurrent_trailing_partial_line_is_incomplete(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "case.jsonl"
            row = {
                "iteration": 0, "step_time_ms": 100, "peak_reserved_mb": 1024,
                "peak_allocated_mb": 768, "loss": 1.0, "swap_stats": {},
            }
            path.write_text(json.dumps(row) + '\n{"iteration":')
            result = sensitivity.read_metrics(path, warmup=0, expected_batches=20)
            self.assertEqual(result["status"], "INCOMPLETE")
            self.assertEqual(result["batches"], 1)

    def test_offline_candidates_ignore_duplicate_plans(self):
        def record(tag, wait, peak, stall, migrated, duplicate=""):
            return {
                "tag": tag, "wait_ratio": wait, "offline_peak_mb": peak,
                "offline_baseline_mb": 60000, "offline_stall_ms": stall,
                "offline_budget_ms": 1000 * wait, "migrated_mb": migrated,
                "migrated_tensors": 1, "plan_duplicate_of": duplicate,
            }
        records = [
            record("fast", 0, 50000, 0, 1000),
            record("fast_duplicate", 0.05, 50000, 0, 1000, "fast"),
            record("balanced", 0.2, 48000, 100, 2000),
            record("memory", 0.5, 45000, 300, 3000),
        ]
        selected = sensitivity.select_offline_candidates(records)
        self.assertEqual(selected["performance_candidate"], "fast")
        self.assertEqual(selected["memory_candidate"], "memory")
        self.assertNotIn("fast_duplicate", selected["online_calibration_anchors"])
        self.assertEqual(selected["online_calibration_anchors"],
                         list(dict.fromkeys(selected["online_calibration_anchors"])))
        self.assertLessEqual(set(selected["online_calibration_anchors"]), {"fast", "balanced", "memory"})

    def test_spearman_uses_average_ranks_for_ties(self):
        left = sensitivity.spearman([0, 0, 1, 2], [0, 1, 2, 3])
        right = sensitivity.spearman([0, 0, 1, 2], [1, 0, 2, 3])
        self.assertAlmostEqual(left, right)

    def test_plot_marks_oom_and_keeps_successful_results(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            records = []
            for index, (target, wait) in enumerate(((28, 0), (28, 0.2), (44, 0), (44, 0.2))):
                status = "OOM" if index == 0 else "OK"
                median = float("nan") if status == "OOM" else 1000 + index * 100
                reserved = float("nan") if status == "OOM" else 38000 + index * 128
                records.append({
                    "tag": f"T{target}_W{int(wait * 100):02d}", "target_gb": target,
                    "wait_ratio": wait, "status": status, "failure_reason": "",
                    "batches": 0 if status == "OOM" else 20, "median_ms": median,
                    "mean_ms": median, "std_ms": 0, "peak_reserved_mb": reserved,
                    "peak_allocated_mb": reserved, "objective_ms_gib": median * reserved / 1024,
                    "offline_peak_mb": 50000 - index * 100, "offline_baseline_mb": 60000,
                    "offline_stall_ms": index * 10, "offline_budget_ms": wait * 1000,
                    "offline_cpu_bandwidth_gbps": 17.5, "offline_system_latency_us": 45,
                    "migrated_tensors": 10, "migrated_mb": 1000, "plan_sha256": str(index),
                    "plan_duplicate_of": "", "d2h_per_batch": 10, "loss_max_abs_error": 0,
                })
            args = sensitivity.argparse.Namespace(
                base=Path(directory), targets=[28, 44], wait_ratios=[0, 0.2])
            sensitivity.plot(args, records)
            self.assertTrue((args.base / "figures/fig1_l2_sensitivity_heatmap.png").exists())
            summary = json.loads((args.base / "figures/summary.json").read_text())
            self.assertEqual(summary["records"][0]["status"], "OOM")
            self.assertEqual(summary["best_online_time"], "T28_W20")


if __name__ == "__main__":
    unittest.main()
