"""Measured placement timing and model observations have independent validity."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cross_r2g.triage.placement_sta import compare_cutoff_timing, read_placement_sta


class TestPlacementSta(unittest.TestCase):
    def test_measured_timing_is_scaled_and_flags_disagreement(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "3_5_place_dp.json"
            path.write_text(json.dumps({
                "detailedplace__timing__setup__ws": -389.431,
                "detailedplace__timing__setup__tns": -2778.18,
                "detailedplace__timing__drv__setup_violation_count": 9,
            }))
            measured = read_placement_sta(path, run_id="test", time_unit_ns=0.001)
        self.assertEqual(measured["status"], "valid")
        self.assertAlmostEqual(measured["setup_slack_ns"], -0.389431)
        self.assertEqual(measured["setup_violations"], 9)
        comparison = compare_cutoff_timing(measured, teacher_slack_ns=0.088, synth_slack_ns=-0.452)
        self.assertEqual(comparison["placement_signal"], "setup_violation_signal")
        self.assertEqual(comparison["teacher_signal"], "no_setup_violation_signal")
        self.assertEqual(comparison["timing_evidence"], "timing_deficit_seen_at_synth_and_place")

    def test_missing_sentinel_and_inconsistent_metrics_stay_unavailable(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "3_5_place_dp.json"
            missing = read_placement_sta(path, run_id="test", time_unit_ns=1.0)
            self.assertIsNone(missing["setup_slack_ns"])
            for value, count in ((1e30, 0), (float("nan"), 0), (-0.3, 0), (1.0, True)):
                with self.subTest(value=value, count=count):
                    path.write_text(json.dumps({
                        "detailedplace__timing__setup__ws": value,
                        "detailedplace__timing__setup__tns": 0,
                        "detailedplace__timing__drv__setup_violation_count": count,
                    }))
                    measured = read_placement_sta(path, run_id="test", time_unit_ns=1.0)
                    self.assertEqual(measured["status"], "unavailable")
                    self.assertIsNone(measured["setup_slack_ns"])

            wrong_stage = Path(work) / "6_report.json"
            with self.assertRaises(ValueError):
                read_placement_sta(wrong_stage, run_id="test", time_unit_ns=1.0)
