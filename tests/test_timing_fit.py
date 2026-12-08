#!/usr/bin/env python3
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "pre_profiling" / "timing_fit.py"
SPEC = importlib.util.spec_from_file_location("timing_fit", MODULE_PATH)
timing_fit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(timing_fit)


class TimingFitTest(unittest.TestCase):
    def test_robust_location_rejects_busy_device_outlier(self):
        fitted, inliers = timing_fit.robust_location([100.0, 102.0, 98.0, 101.0, 900.0])
        self.assertAlmostEqual(fitted, 100.25)
        self.assertEqual(len(inliers), 4)

    def test_legacy_backward_has_forward_removed(self):
        records = [timing_fit.HookTiming(1, "conv", "Conv2d", [100.0], [350.0])]
        summary = timing_fit.fit_timings(records, backward_only=False)
        self.assertEqual(records[0].fitted_forward_us, 100.0)
        self.assertEqual(records[0].fitted_backward_us, 250.0)
        self.assertTrue(summary["legacy_backward_includes_forward"])

    def test_backward_only_samples_are_not_subtracted(self):
        records = [timing_fit.HookTiming(1, "relu", "ReLU", [100.0], [40.0])]
        timing_fit.fit_timings(records, backward_only=True)
        self.assertEqual(records[0].fitted_backward_us, 40.0)

    def test_whole_step_reference_calibrates_each_direction(self):
        records = [
            timing_fit.HookTiming(1, "a", "Conv2d", [100.0], [200.0]),
            timing_fit.HookTiming(2, "b", "ReLU", [300.0], [100.0]),
        ]
        summary = timing_fit.fit_timings(
            records,
            backward_only=True,
            reference={"forward_time_us": 800.0, "backward_time_us": 600.0},
        )
        self.assertEqual(summary["forward_scale"], 2.0)
        self.assertEqual(summary["backward_scale"], 2.0)
        self.assertEqual(summary["fitted_forward_total_us"], 800.0)
        self.assertEqual(summary["fitted_backward_total_us"], 600.0)

    def test_round_trip_preserves_hook_format(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root = Path(tmp)
            source = root / "hook.txt"
            source.write_text("# legacy\n1|100.0|350.0|conv|Conv2d\n", encoding="utf-8")
            records = timing_fit.parse_hook_profiling(source)
            summary = timing_fit.fit_timings(records, backward_only=False)
            output = root / "fitted.txt"
            timing_fit.write_fitted_profile(records, output, summary)
            loaded = timing_fit.parse_hook_profiling(output)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].hook_id, 1)
            self.assertEqual(loaded[0].backward_samples, [250.0])


if __name__ == "__main__":
    unittest.main()
