"""Strict-only admission, checker budget isolation, and retry evidence."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_training_dataset import read_json, retention_status, retry_proof, sha256_file, write_json
from cross_r2g.adapters.signoff_harness import _run_dynamic_endpoint_and_equiv_checks


class StrictTrainingRetry(unittest.TestCase):
    def test_admission(self):
        self.assertEqual(retention_status(True, True, False, False), "accepted")
        self.assertEqual(retention_status(True, True, False, True), "graph_only")
        self.assertEqual(retention_status(True, True, True, True), "accepted")
        self.assertEqual(retention_status(False, True, True, True), "route_label_only")
        self.assertEqual(retention_status(False, False, False, True), "unqualified_labels")

    def test_longer_check_does_not_replay_cached_timeout(self):
        with TemporaryDirectory() as tmp:
            project = Path(tmp) / "case"
            run = project / "backend/RUN_case"
            (run / "results").mkdir(parents=True)
            rtl = project / "generic.v"
            rtl.write_text("module top; endmodule")
            (run / "results/1_2_yosys.v").write_text(rtl.read_text())
            calls = []

            def invoke(cmd, **kwargs):
                if cmd[0] == "yosys":
                    calls.append(kwargs["timeout"])
                    raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
                return subprocess.CompletedProcess(cmd, 0, "CR2G_EP_TOTAL 1\n", "")

            with patch("cross_r2g.adapters.signoff_harness.subprocess.run", side_effect=invoke):
                for timeout in (60, 60, 600):
                    _run_dynamic_endpoint_and_equiv_checks(
                        proj_dir=project, run_dir=run, top_module="top", liberty_files=[],
                        frozen_parent_rtl_files=[rtl], candidate_rtl_files=[rtl],
                        pins={"YOSYS_EXE": "yosys", "OPENROAD_EXE": "openroad"},
                        env={}, equiv_timeout_s=timeout)
            self.assertEqual(calls, [60, 600])
            self.assertFalse(read_json(project / "reports/equivalence_proof.json")["proven"])

    def test_retry_requires_positive_proof_and_rebinds_both_reports(self):
        with TemporaryDirectory() as tmp:
            stage = Path(tmp) / "retained"
            reports = stage / "reports"
            mapped = stage / "backend/RUN_case/results/1_2_yosys.v"
            mapped.parent.mkdir(parents=True)
            mapped.write_text("mapped")
            gold = stage / "generic.v"
            gold.write_text("gold")
            write_json(reports / "ppa.json", {"geometry": {}})
            write_json(reports / "equivalence_proof.json", {
                "proven": False, "reference_rtl_sha256": sha256_file(gold),
                "candidate_rtl_sha256": sha256_file(gold), "verified_netlist_sha256": sha256_file(mapped)})
            (reports / "equivalence_proof.log").write_text("timeout")
            proof = Path(tmp) / "formal_retry/proof.log"
            proof.parent.mkdir()
            for ok in (False, True):
                proof.write_text("proven" if ok else "timeout")
                result = (ok, "eqy", proof.read_text(), 2, {"log_sha256": sha256_file(proof)})
                with patch("reprove_training_signoff.run_formal_equivalence_cascade", return_value=result):
                    retry_proof(stage, SimpleNamespace(run_id="RUN_case"), "top",
                                {"liberty": "lib", "eqy": "eqy", "timeout_s": 5}, {})
                doc = read_json(reports / "equivalence_proof.json")
                self.assertIs(doc["proven"], ok)
            self.assertEqual(doc, read_json(stage / "cutoff/generated/reports/equivalence_proof.json"))
            self.assertEqual(doc["proof_artifact_sha256"], sha256_file(stage / doc["proof_log_path"]))
            self.assertEqual((reports / "initial_proof.log").read_text(), "timeout")
