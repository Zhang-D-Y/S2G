"""Retained DRT evidence survives compression without changing timeout eligibility."""

import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cross_r2g.adapters.signoff_harness import _run_platform_drc, _run_platform_lvs
from cross_r2g.data.report_outcomes import CheckState, StrictSignoffVerdict, parse_reports_directory


class TestCompactedGrtEvidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.run = root / "RUN_ARCHIVE"
        self.reports = root / "reports"
        for folder in (self.reports, self.run / "results", self.run / "logs", self.run / "reports_orfs"):
            folder.mkdir(parents=True)
        self.grt = self.run / "results/5_1_grt.odb"
        self.compressed = self.grt.with_suffix(".odb.gz")
        self.raw = b"original GRT checkpoint bytes" * 128
        self.grt.write_bytes(self.raw)
        (self.run / "results/5_2_drt_entry_stamp.json").write_text(json.dumps(
            {"command": "detailed_route", "called": True, "run_id": self.run.name}
        ))
        (self.run / "logs/5_2_route.log").write_text(f"CR2G_DRT_ENTERED detailed_route run_id={self.run.name}\n")
        (self.run / "reports_orfs/5_route_drc.rpt").write_text("")
        self.route = {
            "status": "clean", "completed": True, "grt_status": 0, "grt_completed": True, "drt_status": 0,
            "drt_completed": True, "drt_entered": True, "drt_timed_out": False, "artificial_timeout": False,
            "final_route_drc_rpt_present": True, "final_route_drc_violations": 0,
            "grt_odb_sha256": hashlib.sha256(self.raw).hexdigest(), "run_tag": self.run.name,
        }
        self.substages = [
            {"substage": "grt", "status": 0, "timed_out": False, "termination_reason": "completed"},
            {"substage": "drt", "status": 0, "timed_out": False, "termination_reason": "completed"},
        ]

    def parse(self):
        (self.reports / "route.json").write_text(json.dumps(self.route))
        (self.run / "substage_log.jsonl").write_text(
            "".join(json.dumps({"run_id": self.run.name, **row}) + "\n" for row in self.substages)
        )
        return parse_reports_directory(self.reports, run_dir=self.run)

    def test_clean_result_survives_archiving_and_rejects_mismatches(self):
        raw = self.parse()
        self.assertEqual(raw.route_state, CheckState.CLEAN)
        self.grt.unlink()
        self.compressed.write_bytes(gzip.compress(self.raw))
        self.assertEqual(self.parse().to_training_targets(), raw.to_training_targets())

        self.compressed.write_bytes(gzip.compress(b"wrong checkpoint"))
        self.assertEqual(self.parse().to_training_targets()["route_fail_valid"], 0.0)
        self.compressed.write_bytes(gzip.compress(self.raw)[:-10])
        self.assertEqual(self.parse().to_training_targets()["route_fail_valid"], 0.0)
        self.compressed.write_bytes(gzip.compress(self.raw))
        self.substages[1]["run_id"] = "RUN_FOREIGN"
        self.assertEqual(self.parse().to_training_targets()["route_fail_valid"], 0.0)

    def test_timeout_requires_raw_grt_even_with_valid_compressed_bytes(self):
        self.route.update(status="timeout", completed=False, drt_status=124, drt_completed=False,
                          drt_timed_out=True, drt_timeout_s=1200, drt_elapsed_s=1200,
                          termination_reason="drt_budget_timeout")
        self.substages[1].update(status=124, timed_out=True, timeout_s=1200, elapsed_s=1200,
                                termination_reason="budget_timeout", artificial_timeout=False)
        self.assertTrue(self.parse().qualified_drt_timeout)
        self.grt.unlink()
        self.compressed.write_bytes(gzip.compress(self.raw))
        compact = self.parse()
        self.assertFalse(compact.qualified_drt_timeout)
        self.assertEqual(compact.to_training_targets()["route_fail_valid"], 0.0)

    def test_postfinish_checker_timeout_keeps_completed_drt_label(self):
        project = self.reports.parent
        flow = project / "flow"
        platform = flow / "platforms/nangate45"
        for name in ("deck.lydrc", "deck.lylvs", "masters.cdl"):
            platform.mkdir(parents=True, exist_ok=True)
            (platform / name).write_text("test rule")
        for name in ("6_final.gds", "6_final.def", "6_final.odb"):
            (self.run / "results" / name).write_text("test artifact")
        params = dict(proj_dir=project, run_dir=self.run, platform="nangate45", flow_dir=flow,
                      pins={"KLAYOUT_CMD": "klayout", "OPENROAD_EXE": "openroad"},
                      sl_scripts=project, sl_extract=project, env={})

        def invoke(command, **kwargs):
            if command[0] == "klayout":
                raise subprocess.TimeoutExpired(command, kwargs["timeout"], output=b"partial stdout")
            (project / "lvs/6_final.cdl").write_text("generated CDL")
            return subprocess.CompletedProcess(command, 0, "", "")

        with patch("cross_r2g.adapters.signoff_harness.subprocess.run", side_effect=invoke):
            _run_platform_drc(**params, top_module="top", drc_timeout_s=3)
            _run_platform_lvs(**params, design_name="top", flow_variant="default", lvs_timeout_s=4)
        parsed = self.parse()
        self.assertEqual(parsed.drc_state, CheckState.TIMEOUT)
        self.assertEqual(parsed.lvs_state, CheckState.TIMEOUT)
        self.assertEqual(parsed.strict_verdict, StrictSignoffVerdict.DIRTY)
        targets = parsed.to_training_targets()
        self.assertEqual(targets["route_fail_valid"], 1.0)
        self.assertEqual(targets["route_fail"], 0.0)
        self.assertEqual(targets["signoff_drc_fail_valid"], 0.0)
        self.assertEqual(targets["strict_signoff_pass"], 0.0)
        for name, budget in (("drc", 3), ("lvs", 4)):
            report = json.loads((self.reports / f"{name}.json").read_text())
            self.assertEqual(report["timeout_s"], budget)
            self.assertEqual(report["run_tag"], self.run.name)
            self.assertIn("partial stdout", Path(report["timeout_evidence"]["log"]).read_text())

    def test_magic_timeout_report_is_preserved_by_lvs_adapter(self):
        project = self.reports.parent
        (self.run / "results/6_final.gds").write_text("test artifact")

        def invoke(command, **kwargs):
            self.assertEqual(command[0], "bash")
            (project / "lvs/netgen_lvs_result.json").write_text(json.dumps({
                "status": "error", "reason": "Magic SPICE extraction timeout",
            }))
            return subprocess.CompletedProcess(command, 1, "", "")

        with patch("cross_r2g.adapters.signoff_harness.subprocess.run", side_effect=invoke):
            _run_platform_lvs(proj_dir=project, run_dir=self.run, platform="sky130hd",
                              design_name="top", flow_variant="default", flow_dir=project / "flow",
                              pins={}, sl_scripts=project, sl_extract=project, env={}, lvs_timeout_s=4)
        parsed = self.parse()
        self.assertEqual(parsed.lvs_state, CheckState.TIMEOUT)
        self.assertEqual(parsed.strict_verdict, StrictSignoffVerdict.DIRTY)
        self.assertEqual(parsed.to_training_targets()["route_fail_valid"], 1.0)
