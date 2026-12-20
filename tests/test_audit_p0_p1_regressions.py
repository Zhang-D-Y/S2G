"""Adversarial regression and live online-vs-offline parity tests for all 6 P0/P1 audit findings."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cross_r2g.adapters import BoundPaths
from cross_r2g.data.report_outcomes import (
    CheckState,
    StrictSignoffVerdict,
    parse_reports_directory,
)
from cross_r2g.models import (
    AllInfeasiblePolicy,
    CandidateGroundTruth,
    FunnelCandidatePrediction,
    evaluate_candidate_pool_regret,
    rank_distilled_funnel,
    select_distilled_funnel,
)
from cross_r2g.orchestrator import FlowCostLedger, SignoffAttestation
from cross_r2g.pdk import (
    extract_pdk_anchor_from_collateral,
    extract_run_bound_pdk_anchor,
    resolve_pdk_anchor,
)
from cross_r2g.triage import (
    CounterfactualArmOutcome,
    StageRiskAssessment,
    TriageAction,
    TriageThresholds,
    decide_stage3_triage,
    evaluate_paired_action_arms,
)

try:
    import torch
    from cross_r2g.adapters.online_stage_probe import (
        backfill_post_route_labels,
        export_cutoff_feature_graphs,
    )
    from cross_r2g.data import (
        CrossPDKTransferRegime,
        PairedStageDataset,
        discover_four_stage_samples,
        split_leave_one_pdk_out,
    )
    from cross_r2g.models import pairwise_margin_ranking_loss
    from cross_r2g.pdk.tensor_transform import CrossPDKTensorTransform
    HAS_TORCH_PYG = True
except ImportError:
    HAS_TORCH_PYG = False


def _tensors_equal_with_nan(a: "torch.Tensor", b: "torch.Tensor") -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    nan_a = torch.isnan(a)
    nan_b = torch.isnan(b)
    if not torch.equal(nan_a, nan_b):
        return False
    return torch.allclose(a[~nan_a], b[~nan_b], atol=1e-6, rtol=1e-6)


class TestAuditP0P1Regressions(unittest.TestCase):
    # ------------------------------------------------------------------
    # P0-1: `total_violations`, DRT timeout (124), and `lvs=unverified`
    # ------------------------------------------------------------------
    def test_p0_1_report_parser_catches_total_violations_and_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Case 1a: Completed DRT clean (`route=0`), post-finish signoff `drc=17` violations ->
            #          `route_fail=0` (DRT succeeded) while `signoff_drc_fail=1` & `strict_verdict=DIRTY`!
            rdir = Path(tmp) / "reports_drc17"
            rdir.mkdir()
            (rdir / "ppa.json").write_text(json.dumps({
                "orfs_status": "complete",
                "geometry": {"stdcell_area_um2": 320.0},
                "summary": {"timing": {"setup_wns": 0.12, "hold_wns": 0.04, "max_cap_violations": 0, "max_slew_violations": 0}},
            }))
            (rdir / "route.json").write_text(json.dumps({
                "status": "clean",
                "total_violations": 0,
                "final_route_drc_rpt_present": True,
                "final_route_drc_violations": 0,
                "completed": True,
                "route_stage_status": 0,
                "backend_run": "RUN_1",
            }))
            (rdir / "drc.json").write_text(json.dumps({
                "status": "dirty", "total_violations": 17, "exit_code": 0, "run_tag": "RUN_1", "gds_sha256": "abc"
            }))
            (rdir / "lvs.json").write_text(json.dumps({
                "status": "clean", "mismatch_count": 0, "run_tag": "RUN_1", "gds_sha256": "abc"
            }))

            out_drc = parse_reports_directory(rdir)
            self.assertEqual(out_drc.route_state, CheckState.CLEAN)
            self.assertEqual(out_drc.drc_state, CheckState.FAIL)
            self.assertEqual(out_drc.drc_total_violations, 17)
            self.assertEqual(out_drc.strict_verdict, StrictSignoffVerdict.DIRTY)
            t_drc = out_drc.to_training_targets()
            self.assertEqual(t_drc["route_fail"], 0.0)
            self.assertEqual(t_drc["route_fail_valid"], 1.0)
            self.assertEqual(t_drc["signoff_drc_fail"], 1.0)
            self.assertEqual(t_drc["signoff_drc_fail_valid"], 1.0)

            # Case 1b: Completed DRT with explicit nonzero residual (`5_route_drc.rpt` = 17) -> `route_fail=1, valid=1`
            rfdir = Path(tmp) / "reports_drt_residual17"
            rfdir.mkdir()
            (rfdir / "ppa.json").write_text(json.dumps({"orfs_status": "complete"}))
            (rfdir / "route.json").write_text(json.dumps({
                "status": "fail",
                "total_violations": 17,
                "final_route_drc_rpt_present": True,
                "final_route_drc_violations": 17,
                "completed": True,
                "drt_completed": True,
                "route_stage_status": 0,
            }))
            out_rf = parse_reports_directory(rfdir)
            self.assertEqual(out_rf.route_state, CheckState.FAIL)
            self.assertEqual(out_rf.route_total_violations, 17)
            t_rf = out_rf.to_training_targets()
            self.assertEqual(t_rf["route_fail"], 1.0)
            self.assertEqual(t_rf["route_fail_valid"], 1.0)
            self.assertEqual(t_rf["route_timeout"], 0.0)

            # Case 2a: Bare `make route` exit 124 WITHOUT substage DRT-entry evidence -> MASKED (`valid=0`)!
            tdir_unv = Path(tmp) / "reports_timeout_unverified"
            tdir_unv.mkdir()
            (tdir_unv / "ppa.json").write_text(json.dumps({"orfs_status": "fail", "orfs_fail_stage": "route"}))
            (tdir_unv / "route.json").write_text(json.dumps({
                "status": "timeout", "total_violations": None, "completed": False, "route_stage_status": 124
            }))
            out_unv = parse_reports_directory(tdir_unv)
            self.assertEqual(out_unv.route_state, CheckState.TIMEOUT)
            self.assertIsNone(out_unv.drt_entered)
            self.assertFalse(out_unv.qualified_drt_timeout)
            self.assertEqual(out_unv.to_training_targets()["route_fail_valid"], 0.0)

            # Case 2b: Pre-DRT GRT timeout (`grt_status=124, grt_completed=False`) -> `NOT_REACHED`, MASKED (`valid=0`)
            tdir_grt = Path(tmp) / "reports_grt_timeout"
            tdir_grt.mkdir()
            (tdir_grt / "ppa.json").write_text(json.dumps({"orfs_status": "fail", "orfs_fail_stage": "route"}))
            (tdir_grt / "route.json").write_text(json.dumps({
                "status": "not_reached",
                "grt_status": 124,
                "grt_completed": False,
                "drt_entered": False,
                "completed": False,
                "route_stage_status": 124,
            }))
            out_grt = parse_reports_directory(tdir_grt)
            self.assertEqual(out_grt.grt_state, CheckState.TIMEOUT)
            self.assertEqual(out_grt.route_state, CheckState.NOT_REACHED)
            self.assertEqual(out_grt.to_training_targets()["route_fail_valid"], 0.0)

            # Case 2c: Forced short DRT timeout (`drt_entered=True`, `drt_timeout_s=0.05 < 1200`) -> MASKED (`valid=0`)
            tdir_art = Path(tmp) / "reports_artificial_timeout"
            tdir_art.mkdir()
            (tdir_art / "ppa.json").write_text(json.dumps({"orfs_status": "fail", "orfs_fail_stage": "route"}))
            (tdir_art / "route.json").write_text(json.dumps({
                "status": "timeout",
                "grt_status": 0,
                "grt_completed": True,
                "drt_status": 124,
                "drt_entered": True,
                "drt_entry_evidence": "5_2_drt_entry_stamp.json+5_2_route.log",
                "drt_timeout_s": 0.05,
                "completed": False,
                "route_stage_status": 124,
            }))
            out_art = parse_reports_directory(tdir_art)
            self.assertEqual(out_art.route_state, CheckState.TIMEOUT)
            self.assertTrue(out_art.drt_entered)
            self.assertTrue(out_art.artificial_timeout)
            self.assertEqual(out_art.to_training_targets()["route_fail_valid"], 0.0)

            # Case 2d-summary-only (Round-4 Gap 1 counterexample):
            # Summary-only `route.json` WITHOUT on-disk dual entry files (`5_2_drt_entry_stamp.json` + `5_2_route.log`)
            # and WITHOUT independent `substage_log.jsonl` timer record MUST stay MASKED (`valid=0`),
            # both when `drt_timed_out` is omitted AND when `drt_timed_out=True` is claimed in `route.json`!
            for tag, extra_to in (("inferred_from_reason", {}), ("claimed_in_summary", {"drt_timed_out": True})):
                tdir_sum = Path(tmp) / f"reports_summary_only_{tag}"
                tdir_sum.mkdir()
                (tdir_sum / "ppa.json").write_text(json.dumps({"orfs_status": "fail", "orfs_fail_stage": "route"}))
                sum_payload = {
                    "status": "timeout",
                    "total_violations": None,
                    "grt_status": 0,
                    "grt_completed": True,
                    "drt_status": 124,
                    "drt_entered": True,
                    "drt_entry_evidence": "5_2_drt_entry_stamp.json+5_2_route.log",
                    "drt_timeout_s": 1200.0,
                    "drt_elapsed_s": 1200.2,
                    "termination_reason": "drt_budget_timeout",
                    "artificial_timeout": False,
                    "completed": False,
                    "route_stage_status": 124,
                    "run_tag": "RUN_QTO_SUM",
                    "backend_run": "RUN_QTO_SUM",
                }
                sum_payload.update(extra_to)
                (tdir_sum / "route.json").write_text(json.dumps(sum_payload))
                out_sum = parse_reports_directory(tdir_sum)
                self.assertFalse(out_sum.on_disk_drt_timeout_verified)
                self.assertFalse(out_sum.qualified_drt_timeout)
                self.assertEqual(out_sum.to_training_targets()["route_fail_valid"], 0.0)

            # Case 2d-artifact-backed: Qualified full-budget (`1,200 s`) DRT timeout WITH on-disk same-run
            # dual entry artifacts AND independent `substage_log.jsonl` timer record -> `route_fail=1, valid=1`!
            run_qto = Path(tmp) / "RUN_QTO"
            (run_qto / "results").mkdir(parents=True)
            (run_qto / "logs").mkdir(parents=True)
            (run_qto / "results" / "5_1_grt.odb").write_bytes(b"GRT_ODB")
            (run_qto / "results" / "5_2_drt_entry_stamp.json").write_text(
                json.dumps({"command": "detailed_route", "called": True, "run_id": "RUN_QTO"})
            )
            (run_qto / "logs" / "5_2_route.log").write_text("CR2G_DRT_ENTERED detailed_route run_id=RUN_QTO\n")
            substage_log = run_qto / "substage_log.jsonl"
            substage_rows = [
                {"run_id": "RUN_QTO", "substage": "grt", "status": 0, "elapsed_s": 12.4,
                 "timeout_s": 600.0, "timed_out": False, "artificial_timeout": False, "termination_reason": "completed"},
                {"run_id": "RUN_QTO", "substage": "drt", "status": 124, "elapsed_s": 1200.2,
                 "timeout_s": 1200.0, "timed_out": True, "artificial_timeout": False, "termination_reason": "budget_timeout"},
            ]
            substage_log.write_text("\n".join(map(json.dumps, substage_rows)) + "\n")
            tdir_qto = Path(tmp) / "reports_qualified_drt_timeout"
            tdir_qto.mkdir()
            (tdir_qto / "ppa.json").write_text(json.dumps({"orfs_status": "fail", "orfs_fail_stage": "route"}))
            (tdir_qto / "route.json").write_text(json.dumps({
                "status": "timeout",
                "total_violations": None,
                "grt_status": 0,
                "grt_completed": True,
                "drt_status": 124,
                "drt_entered": True,
                "drt_entry_evidence": "5_2_drt_entry_stamp.json+5_2_route.log",
                "drt_timeout_s": 1200.0,
                "drt_elapsed_s": 1200.2,
                "drt_timed_out": True,
                "termination_reason": "drt_budget_timeout",
                "artificial_timeout": False,
                "completed": False,
                "route_stage_status": 124,
                "run_tag": "RUN_QTO",
                "backend_run": "RUN_QTO",
            }))
            out_to = parse_reports_directory(tdir_qto, run_dir=run_qto)
            self.assertEqual(out_to.route_state, CheckState.TIMEOUT)
            self.assertTrue(out_to.on_disk_drt_timeout_verified)
            self.assertTrue(out_to.qualified_drt_timeout)
            self.assertEqual(out_to.strict_verdict, StrictSignoffVerdict.DIRTY)
            t_to = out_to.to_training_targets()
            self.assertEqual(t_to["route_fail"], 1.0)
            self.assertEqual(t_to["route_fail_valid"], 1.0)
            original_substage_log = substage_log.read_text()
            substage_log.write_text(original_substage_log.replace('"RUN_QTO"', '"RUN_FOREIGN"'))
            mismatched = parse_reports_directory(tdir_qto, run_dir=run_qto)
            self.assertEqual(mismatched.to_training_targets()["route_fail_valid"], 0.0)
            substage_log.write_text(original_substage_log)
            (run_qto / "logs" / "5_2_route.log").write_text("CR2G_DRT_ENTERED detailed_route\n")
            unbound = parse_reports_directory(tdir_qto, run_dir=run_qto)
            self.assertEqual(unbound.to_training_targets()["route_fail_valid"], 0.0)
            self.assertEqual(t_to["route_timeout"], 1.0)
            self.assertEqual(t_to["route_timeout_valid"], 1.0)

            # Case 2e: ASAP7 route-transfer cohort (`route=clean`, `drc=skipped`, `lvs=skipped`) ->
            #          `route_fail=0, valid=1`, `signoff_drc_fail_valid=0`, `strict_verdict=UNVERIFIED`!
            adir = Path(tmp) / "reports_asap7_clean"
            adir.mkdir()
            (adir / "ppa.json").write_text(json.dumps({"orfs_status": "complete"}))
            (adir / "route.json").write_text(json.dumps({
                "status": "clean",
                "total_violations": 0,
                "final_route_drc_rpt_present": True,
                "final_route_drc_violations": 0,
                "completed": True,
                "route_stage_status": 0,
            }))
            (adir / "drc.json").write_text(json.dumps({"status": "skipped"}))
            (adir / "lvs.json").write_text(json.dumps({"status": "skipped"}))
            out_a7 = parse_reports_directory(adir)
            self.assertEqual(out_a7.route_state, CheckState.CLEAN)
            self.assertEqual(out_a7.drc_state, CheckState.SKIPPED)
            self.assertEqual(out_a7.lvs_state, CheckState.SKIPPED)
            self.assertEqual(out_a7.strict_verdict, StrictSignoffVerdict.UNVERIFIED)
            t_a7 = out_a7.to_training_targets()
            self.assertEqual(t_a7["route_fail"], 0.0)
            self.assertEqual(t_a7["route_fail_valid"], 1.0)
            self.assertEqual(t_a7["signoff_drc_fail_valid"], 0.0)
            self.assertEqual(t_a7["strict_signoff_pass"], 0.0)

            # Case 3: Missing reports must NOT fabricate `route_fail = 0, valid = 1`
            mdir = Path(tmp) / "reports_empty"
            mdir.mkdir()
            out_m = parse_reports_directory(mdir)
            self.assertEqual(out_m.strict_verdict, StrictSignoffVerdict.MISSING)
            self.assertEqual(out_m.to_training_targets()["route_fail_valid"], 0.0)

    def test_p0_1_and_p1_6_real_10designs_lvs_unverified_blocks_strict_ledger(self) -> None:
        bound = BoundPaths.load()
        matmul_rdir = (
            bound.repo_root
            / "data"
            / "raw"
            / "four_stage_heterograph_10designs_20261128"
            / "matmul"
            / "reports"
        )
        if not matmul_rdir.is_dir():
            self.skipTest("10-design dataset not present locally")
        out = parse_reports_directory(matmul_rdir)
        self.assertEqual(out.route_state, CheckState.CLEAN)
        self.assertEqual(out.drc_state, CheckState.CLEAN)
        self.assertEqual(out.lvs_state, CheckState.UNVERIFIED)
        self.assertNotEqual(out.strict_verdict, StrictSignoffVerdict.STRICT_PASS)

        # Ledger MUST refuse to mark `strict_signed_off=True` when LVS is `unverified`!
        ledger = FlowCostLedger("matmul", "nangate45", frozen_rtl_sha256="r0", frozen_sdc_sha256="s0")
        ok, reasons = ledger.record_verified_signoff(
            42.0,
            SignoffAttestation(
                outcome=out,
                parent_rtl_sha256="r0",
                candidate_rtl_sha256="r0",
                frozen_sdc_sha256="s0",
                run_sdc_sha256="s0",
                config_mk_sha256="c0",
                equivalence_proven=True,
            ),
        )
        self.assertFalse(ok)
        self.assertFalse(ledger.strict_signed_off)
        self.assertTrue(any("lvs" in r for r in reasons), reasons)

    # ------------------------------------------------------------------
    # P0-2: Leak-free LOPO split on paired designs & empty-test rejection
    # ------------------------------------------------------------------
    @unittest.skipUnless(HAS_TORCH_PYG, "Requires PyTorch and PyTorch Geometric")
    def test_p0_2_lopo_paired_designs_zero_overlap_and_missing_pdk_fails(self) -> None:
        bound = BoundPaths.load()
        recs = discover_four_stage_samples(bound.dataset_roots)
        if len(recs) < 4:
            self.skipTest("10-design dataset not present locally")

        # Missing target PDK (`asap7`) MUST fail closed instead of producing 0-test summary
        with self.assertRaises(ValueError):
            split_leave_one_pdk_out(recs, "asap7")

        # Reproduce user's exact paired scenario: clone all 10 Nangate45 records onto `sky130hd`
        paired_recs = list(recs) + [
            replace(r, platform="sky130hd", sample_id=f"sky130hd:{r.design_name}") for r in recs
        ]
        splits = split_leave_one_pdk_out(
            paired_recs,
            "sky130hd",
            regime=CrossPDKTransferRegime.UNSEEN_DESIGN_UNSEEN_PDK,
            seed=42,
        )
        self.assertGreater(len(splits["train"]), 0)
        self.assertGreater(len(splits["test"]), 0)
        seen_fams = {r.design_family for r in splits["train"]} | {r.design_family for r in splits["val"]}
        test_fams = {r.design_family for r in splits["test"]}
        self.assertEqual(seen_fams & test_fams, set())

    # ------------------------------------------------------------------
    # P0-3: Student stage-cutoff violation guard & entity-identity guard
    # ------------------------------------------------------------------
    @unittest.skipUnless(HAS_TORCH_PYG, "Requires PyTorch and PyTorch Geometric")
    def test_p0_3_cts_graph_into_student_transform_and_missing_names_rejected(self) -> None:
        bound = BoundPaths.load()
        recs = discover_four_stage_samples(bound.dataset_roots)
        if not recs:
            self.skipTest("10-design dataset not present locally")

        rec = recs[0]
        anchor = resolve_pdk_anchor(rec.platform)
        raw_fp = torch.load(rec.stage_pt_paths["floorplan"], map_location="cpu", weights_only=False)
        raw_cts = torch.load(rec.stage_pt_paths["cts"], map_location="cpu", weights_only=False)

        tf_student = CrossPDKTensorTransform(anchor, expected_stage="floorplan", include_spatial_edges=False)
        # 1. Passing `cts` directly to Student transform MUST fail
        with self.assertRaises(ValueError):
            tf_student(raw_cts, graph_targets=rec.graph_targets)

        # 2. Even forging `prediction_stage='floorplan'` and deleting `congestion_geom` MUST fail because placed coords exist!
        forged = raw_cts.clone()
        forged["prediction_stage"] = "floorplan"
        forged["feature_cutoff"] = "post_yosys"
        if ("gate", "congestion_geom", "gate") in forged.edge_types:
            del forged["gate", "congestion_geom", "gate"]
        with self.assertRaises(ValueError):
            tf_student(forged, graph_targets=rec.graph_targets)

        # 3. Missing `inst_name` or `pin_name` MUST fail `_assert_canonical_alignment` (never degrade to count check!)
        stripped_fp = raw_fp.clone()
        del stripped_fp["gate"].inst_name
        with self.assertRaises(AssertionError):
            PairedStageDataset._assert_canonical_alignment(stripped_fp, raw_cts, rec.sample_id)

    # ------------------------------------------------------------------
    # P0-3 Gold-Standard Acceptance: Live ORFS pre-route dir online vs offline parity (atol=rtol=1e-6)
    # ------------------------------------------------------------------
    @unittest.skipUnless(HAS_TORCH_PYG, "Requires PyTorch and PyTorch Geometric")
    def test_p0_3_live_pre_route_online_vs_offline_tolerance_parity(self) -> None:
        bound = BoundPaths.load()
        sdffe_dir = (
            bound.repo_root
            / "data"
            / "raw"
            / "four_stage_heterograph_10designs_20261128"
            / "vtr_verilog_to_routing_min_odin_ii_regression_test_benchmark_verilog_common_sdffe"
        )
        if not sdffe_dir.is_dir():
            self.skipTest("sdffe benchmark sample not present locally")

        pins = bound.resolve_pinned_tools()
        orfs_root = Path(pins["ORFS_ROOT"])
        flow_dir = orfs_root / "flow"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            proj_dir = tmp_p / "sdffe_live"
            shutil.copytree(sdffe_dir / "rtl", proj_dir / "rtl")
            shutil.copytree(sdffe_dir / "constraints", proj_dir / "constraints")

            # Rewrite `config.mk` VERILOG_FILES / SDC_FILE to point at our isolated temp copy
            rtl_files = sorted((proj_dir / "rtl").rglob("*.v"))
            sdc_file = proj_dir / "constraints" / "constraint.sdc"
            cfg_mk = proj_dir / "constraints" / "config.mk"
            cfg_text = (
                "export DESIGN_NAME = sdffe\n"
                "export PLATFORM = nangate45\n"
                f"export VERILOG_FILES = {' '.join(str(p) for p in rtl_files)}\n"
                f"export SDC_FILE = {sdc_file}\n"
                "export ABC_AREA = 1\n"
                "export DIE_AREA = 0 0 36 36\n"
                "export CORE_AREA = 2 2 34 34\n"
            )
            cfg_mk.write_text(cfg_text, encoding="utf-8")

            variant = f"parity_{os.getpid()}"
            res_dir = flow_dir / "results" / "nangate45" / "sdffe" / variant
            log_dir = flow_dir / "logs" / "nangate45" / "sdffe" / variant
            rpt_dir = flow_dir / "reports" / "nangate45" / "sdffe" / variant

            env = dict(os.environ)
            for k, v in pins.items():
                env[k] = v
            for leak in ("PYTHONHOME", "PYTHONEXECUTABLE", "PYTHONNOUSERSITE"):
                env.pop(leak, None)

            try:
                # Phase A: Run ORFS ONLY up to `place` (`3_place.odb`)!
                p_place = subprocess.run(
                    [
                        "make",
                        "-C",
                        str(flow_dir),
                        f"DESIGN_CONFIG={cfg_mk}",
                        f"FLOW_VARIANT={variant}",
                        "place",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                    timeout=180,
                    check=False,
                )
                self.assertEqual(
                    p_place.returncode, 0, f"ORFS place failed:\n{(p_place.stderr or p_place.stdout)[-2000:]}"
                )

                # Verify post-placement artifacts (`4_cts.odb`, `5_route.odb`, `6_final.spef`) DO NOT EXIST!
                self.assertTrue((res_dir / "1_2_yosys.v").is_file())
                self.assertTrue((res_dir / "3_place.odb").is_file())
                self.assertFalse((res_dir / "4_cts.odb").exists())
                self.assertFalse((res_dir / "5_route.odb").exists())
                self.assertFalse((res_dir / "6_final.spef").exists())

                online_out = tmp_p / "online_cutoff"
                online_bundle = export_cutoff_feature_graphs(
                    design_name="sdffe",
                    platform="nangate45",
                    yosys_netlist=res_dir / "1_2_yosys.v",
                    out_dir=online_out,
                    cutoff_stage="place",
                    place_def_or_odb=res_dir / "3_place.odb",
                    floorplan_def_or_odb=res_dir / "2_floorplan.odb",
                    sdc_path=res_dir / "3_place.sdc",
                    config_mk_path=cfg_mk,
                    bound_paths=bound,
                )

                # Verify online graphs transform cleanly through `CrossPDKTensorTransform(allow_unlabeled=True)`
                anchor = resolve_pdk_anchor("nangate45")
                tf_s = CrossPDKTensorTransform(anchor, expected_stage="floorplan", allow_unlabeled=True)
                tf_t = CrossPDKTensorTransform(anchor, expected_stage="cts", allow_unlabeled=True)
                _ = tf_s(online_bundle.stage_graphs["floorplan"])
                _ = tf_t(online_bundle.stage_graphs["cts"])

                # Phase B: Finish `cts -> route -> finish` on the EXACT SAME ORFS run and run offline R2G2.0 builder
                p_fin = subprocess.run(
                    [
                        "make",
                        "-C",
                        str(flow_dir),
                        f"DESIGN_CONFIG={cfg_mk}",
                        f"FLOW_VARIANT={variant}",
                        "finish",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                    timeout=240,
                    check=False,
                )
                self.assertEqual(
                    p_fin.returncode, 0, f"ORFS finish failed:\n{(p_fin.stderr or p_fin.stdout)[-2000:]}"
                )
                self.assertTrue((res_dir / "6_final.spef").is_file())

                # Stage into an R2G backend run layout and run `make_sample_config -> 01 -> 02 -> 03 -> 04`
                run_dir = proj_dir / "backend" / "RUN_PARITY"
                shutil.copytree(res_dir, run_dir / "results")
                (run_dir / "run-meta.json").write_text(json.dumps({
                    "design_name": "sdffe",
                    "platform": "nangate45",
                    "config_mk": str(cfg_mk),
                }))
                offline_out = tmp_p / "offline_full"
                graph_py = pins["R2G_GRAPH_PYTHON"]
                make_cfg_py = bound.def_graph_skill / "scripts" / "stage_dataset" / "make_sample_config.py"
                r2g2_dir = bound.def_graph_skill / "scripts" / "r2g2"

                env_r2g = dict(env)
                extra_bins = [
                    str(Path(pins[k]).parent)
                    for k in ("YOSYS_EXE", "OPENROAD_EXE")
                    if pins.get(k) and Path(pins[k]).is_file()
                ]
                if extra_bins:
                    env_r2g["PATH"] = ":".join(extra_bins + [env_r2g.get("PATH", "")])
                env_r2g["ORFS_ROOT"] = str(orfs_root)
                env_r2g["FLOW_DIR"] = str(flow_dir)
                for cmd in (
                    [graph_py, str(make_cfg_py), "--run-dir", str(run_dir), "--out-dir", str(offline_out), "--platform", "nangate45"],
                    [graph_py, str(r2g2_dir / "01_build_base_graph.py"), "--config", str(offline_out / "sdffe.json")],
                    [graph_py, str(r2g2_dir / "02_extract_features.py"), "--config", str(offline_out / "sdffe.json")],
                    [graph_py, str(r2g2_dir / "03_extract_labels.py"), "--config", str(offline_out / "sdffe.json")],
                    [graph_py, str(r2g2_dir / "04_assemble_heterograph.py"), "--config", str(offline_out / "sdffe.json")],
                ):
                    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env_r2g, check=False)
                    self.assertEqual(r.returncode, 0, f"Offline step {cmd[1]} failed:\n{(r.stderr or r.stdout)[-2000:]}")

                for stg in ("floorplan", "cts"):
                    g_on = online_bundle.stage_graphs[stg]
                    g_off = torch.load(
                        offline_out / "generated" / "stages" / stg / "heterograph.pt",
                        map_location="cpu",
                        weights_only=False,
                    )
                    self.assertTrue(
                        _tensors_equal_with_nan(g_on["global_features"], g_off["global_features"]),
                        f"global_features mismatch at {stg}",
                    )
                    for nt in ("gate", "net", "io_pin", "pin"):
                        self.assertTrue(
                            _tensors_equal_with_nan(g_on[nt].x, g_off[nt].x),
                            f"Node feature mismatch at {stg}[{nt}]",
                        )
                    for et in (("gate", "has", "pin"), ("pin", "connects_to", "net"), ("io_pin", "connects_to", "net")):
                        self.assertTrue(torch.equal(g_on[et].edge_index, g_off[et].edge_index))
                        self.assertTrue(_tensors_equal_with_nan(g_on[et].edge_attr, g_off[et].edge_attr))
                    if stg == "cts":
                        cg = ("gate", "congestion_geom", "gate")
                        self.assertTrue(torch.equal(g_on[cg].edge_index, g_off[cg].edge_index))
                        self.assertTrue(_tensors_equal_with_nan(g_on[cg].edge_attr, g_off[cg].edge_attr))
            finally:
                for p in (res_dir, log_dir, rpt_dir):
                    shutil.rmtree(p, ignore_errors=True)

    # ------------------------------------------------------------------
    # P1-4: Negative stage shift (`R_place=0.30, R_topo=0.60, slack<0`) & uncertainty guard
    # ------------------------------------------------------------------
    def test_p1_4_negative_stage_shift_and_uncertainty_guard(self) -> None:
        cfg = TriageThresholds()
        # Exact user counterexample: R_place=0.30, R_topo=0.60, pred_slack_fo4=-1.5 -> shift = -0.30
        dec = decide_stage3_triage(
            StageRiskAssessment(r_topo=0.60, r_place=0.30, pred_slack_fo4=-1.5, backend_attempts_used=0),
            cfg,
        )
        self.assertAlmostEqual(dec.stage_belief_shift, -0.30)
        self.assertEqual(dec.action, TriageAction.ESCALATE_RTL_REWRITE_L3)
        self.assertEqual(dec.evidence_status, "synthesis_intrinsic_bottleneck")

        # High uncertainty straddling clean threshold -> continue flow to verify with real checker
        dec_unc = decide_stage3_triage(
            StageRiskAssessment(
                r_topo=0.20,
                r_place=0.34,
                pred_slack_fo4=-0.2,
                backend_attempts_used=0,
                place_risk_uncertainty=0.10,
                slack_uncertainty_fo4=0.5,
            ),
            cfg,
        )
        self.assertEqual(dec_unc.action, TriageAction.CONTINUE_TO_SIGNOFF)
        self.assertEqual(dec_unc.evidence_status, "insufficient_evidence_continue")

        # Paired 3-arm empirical evaluation
        arm_eval = evaluate_paired_action_arms(
            TriageAction.BACKEND_REPAIR_L1_L2,
            {
                "continue_original": CounterfactualArmOutcome("continue_original", False, -2.0, 140.0, 1),
                "backend_l1_l2": CounterfactualArmOutcome("backend_l1_l2", True, 0.8, 95.0, 1),
                "rtl_rewrite_l3": CounterfactualArmOutcome("rtl_rewrite_l3", True, 1.1, 130.0, 1),
            },
        )
        self.assertTrue(arm_eval["matched_oracle_closure"])
        self.assertTrue(arm_eval["matched_oracle_arm"])
        self.assertAlmostEqual(arm_eval["wall_s_saved_vs_continue"], 45.0)

    # ------------------------------------------------------------------
    # P1-5: Intra-pool pairwise ranking & all-infeasible funnel policy
    # ------------------------------------------------------------------
    def test_p1_5_funnel_all_infeasible_policy_and_intra_pool_ranking(self) -> None:
        bad_cands = [
            FunnelCandidatePrediction("c1", "h1", "wl1", pred_route_risk=0.75, pred_area_inflation_ratio=1.5, synth_area_ge=100.0, pred_slack_fo4=2.0),
            FunnelCandidatePrediction("c2", "h2", "wl2", pred_route_risk=0.60, pred_area_inflation_ratio=1.4, synth_area_ge=100.0, pred_slack_fo4=1.0),
        ]
        # Default `KEEP_PARENT_NO_OP`: must NOT re-promote infeasible candidates!
        res_keep = select_distilled_funnel(bad_cands, max_route_risk=0.35, top_k=1)
        self.assertEqual(res_keep.selected, [])
        self.assertEqual(res_keep.status, "all_infeasible_keep_parent")
        self.assertFalse(res_keep.exploratory_fallback_used)

        # Explicit exploratory mode stamps `exploratory_fallback_used=True`
        res_exp = select_distilled_funnel(
            bad_cands,
            max_route_risk=0.35,
            top_k=1,
            on_all_infeasible=AllInfeasiblePolicy.EXPLORATORY_LEAST_RISK,
        )
        self.assertEqual(len(res_exp.selected), 1)
        self.assertEqual(res_exp.selected[0].candidate_id, "c2")
        self.assertTrue(res_exp.exploratory_fallback_used)

        regret = evaluate_candidate_pool_regret(
            res_keep,
            {
                "c1": CandidateGroundTruth("c1", False, 150.0, -1.0),
                "c2": CandidateGroundTruth("c2", False, 140.0, -0.5),
            },
            parent_baseline=CandidateGroundTruth("parent", True, 98.0, 0.4),
        )
        self.assertEqual(regret["pnr_runs_spent"], 0)
        self.assertTrue(regret["feasible_hit"])

        if HAS_TORCH_PYG:
            pred = torch.tensor([1.0, 2.0, 3.0])
            targ = torch.tensor([1.0, 5.0, 9.0])
            mask = torch.tensor([True, True, True])
            # Distinct design families -> 0 intra-pool pairs!
            loss_distinct, n_distinct = pairwise_margin_ranking_loss(
                pred, targ, mask, pool_group_ids=["pdk:famA:s0", "pdk:famB:s0", "pdk:famC:s0"]
            )
            self.assertEqual(n_distinct, 0)
            self.assertEqual(float(loss_distinct.item()), 0.0)

            # Same parent pool -> active pairs!
            _, n_same = pairwise_margin_ranking_loss(
                pred, targ, mask, pool_group_ids=["pdk:famA:s0", "pdk:famA:s0", "pdk:famA:s0"]
            )
            self.assertEqual(n_same, 3)

    # ------------------------------------------------------------------
    # P1-6: GF180 BC (5.5V) vs TC (5.0V) corner binding & strict no-fallback
    # ------------------------------------------------------------------
    def test_p1_6_gf180_corner_binding_and_strict_no_fallback(self) -> None:
        bound = BoundPaths.load()
        pins = bound.resolve_pinned_tools()
        orfs_root = Path(pins["ORFS_ROOT"])

        # Default GF180 ORFS corner is BC (5.5V)
        anchor_bc, bind_bc = extract_run_bound_pdk_anchor(
            "gf180",
            config_mk=None,
            def_graph_skill_dir=bound.def_graph_skill,
            orfs_root=orfs_root,
        )
        self.assertAlmostEqual(anchor_bc.vdd_v, 5.5, places=2)
        self.assertTrue(bind_bc.liberty_sha256s[0])

        # Explicit CORNER=TC config.mk resolves 5.0V typical Liberty with a distinct SHA256!
        with tempfile.TemporaryDirectory() as tmp:
            tc_mk = Path(tmp) / "config_tc.mk"
            tc_mk.write_text("export PLATFORM = gf180\nexport CORNER = TC\n", encoding="utf-8")
            anchor_tc, bind_tc = extract_run_bound_pdk_anchor(
                "gf180",
                config_mk=tc_mk,
                def_graph_skill_dir=bound.def_graph_skill,
                orfs_root=orfs_root,
            )
            self.assertAlmostEqual(anchor_tc.vdd_v, 5.0, places=2)
            self.assertNotEqual(bind_bc.liberty_sha256s, bind_tc.liberty_sha256s)

            # Strict extraction MUST fail on empty/corrupted Liberty instead of falling back to priors
            bad_lib = Path(tmp) / "empty.lib"
            bad_lib.write_text("library(empty) {}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                extract_pdk_anchor_from_collateral(
                    "gf180",
                    bad_lib,
                    Path(bind_tc.tech_lef_path),
                    strict=True,
                )

    # ------------------------------------------------------------------
    # Round-3 P0: 1s self-exit 124 under 1200s budget, stamp-only without log,
    #             cross-run stamp mismatch, and completed route with `drt_entered=False`
    # ------------------------------------------------------------------
    def test_r3_p0_drt_self_exit_124_stamp_only_and_drt_entered_false_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # 1. Exact Round-3 P0 counterexample:
            #    Process ran for ONLY 1.0 s and self-exited 124 under a configured 1,200 s budget ->
            #    MUST be rejected (`qualified_drt_timeout=False`, `route_fail_valid=0.0`), BOTH when
            #    `drt_timed_out=False` AND even if `drt_timed_out=True` is spoofed with 1s elapsed!
            for label, extra_fields in (
                ("self_exit_124_1s", {"drt_timed_out": False, "termination_reason": "drt_nonzero_exit_124"}),
                ("spoofed_timer_1s", {"drt_timed_out": True, "termination_reason": "drt_budget_timeout"}),
                ("full_time_no_timer", {"drt_elapsed_s": 1205.0, "drt_timed_out": False, "termination_reason": "drt_nonzero_exit_124"}),
            ):
                rdir = base / f"r_{label}"
                rdir.mkdir()
                (rdir / "ppa.json").write_text(json.dumps({"orfs_status": "fail", "orfs_fail_stage": "route"}))
                rt_payload = {
                    "status": "timeout",
                    "grt_status": 0,
                    "grt_completed": True,
                    "drt_status": 124,
                    "drt_entered": True,
                    "drt_entry_evidence": "5_2_drt_entry_stamp.json+5_2_route.log",
                    "drt_timeout_s": 1200.0,
                    "drt_elapsed_s": 1.0,
                    "artificial_timeout": False,
                    "completed": False,
                    "route_stage_status": 124,
                    "run_tag": "RUN_SELF124",
                    "backend_run": "RUN_SELF124",
                }
                rt_payload.update(extra_fields)
                (rdir / "route.json").write_text(json.dumps(rt_payload))
                out = parse_reports_directory(rdir)
                self.assertFalse(out.qualified_drt_timeout, f"{label} should NOT qualify as DRT timeout")
                self.assertEqual(out.to_training_targets()["route_fail_valid"], 0.0, f"{label} must stay masked")

            # 2. Stamp-only (`5_2_drt_entry_stamp.json` WITHOUT `5_2_route.log`) on disk & in JSON -> REJECTED!
            run_stamp_only = base / "RUN_STAMP_ONLY"
            (run_stamp_only / "results").mkdir(parents=True)
            (run_stamp_only / "reports_orfs").mkdir(parents=True)
            (run_stamp_only / "results" / "5_1_grt.odb").write_bytes(b"GRT")
            (run_stamp_only / "results" / "5_2_drt_entry_stamp.json").write_text(
                json.dumps({"command": "detailed_route", "called": True, "run_id": "RUN_STAMP_ONLY"})
            )
            (run_stamp_only / "reports_orfs" / "5_route_drc.rpt").write_text("")
            rdir_so = base / "reports_stamp_only"
            rdir_so.mkdir()
            (rdir_so / "ppa.json").write_text(json.dumps({"orfs_status": "complete"}))
            (rdir_so / "route.json").write_text(json.dumps({
                "status": "clean",
                "total_violations": 0,
                "completed": True,
                "drt_completed": True,
                "grt_status": 0,
                "grt_completed": True,
                "drt_status": 0,
                "drt_entered": True,
                "drt_entry_evidence": "5_2_drt_entry_stamp.json",
                "final_route_drc_rpt_present": True,
                "final_route_drc_violations": 0,
                "run_tag": "RUN_STAMP_ONLY",
                "backend_run": "RUN_STAMP_ONLY",
            }))
            out_so = parse_reports_directory(rdir_so, run_dir=run_stamp_only)
            self.assertFalse(out_so.drt_entered)
            self.assertEqual(out_so.route_state, CheckState.UNVERIFIED)
            self.assertEqual(out_so.to_training_targets()["route_fail_valid"], 0.0)

            # 3. Cross-run stamp mismatch (`RUN_FOREIGN` stamp inside `RUN_CURRENT` directory) -> REJECTED!
            run_mm = base / "RUN_CURRENT"
            (run_mm / "results").mkdir(parents=True)
            (run_mm / "logs").mkdir(parents=True)
            (run_mm / "results" / "5_1_grt.odb").write_bytes(b"GRT")
            (run_mm / "results" / "5_2_drt_entry_stamp.json").write_text(
                json.dumps({"command": "detailed_route", "called": True, "run_id": "RUN_FOREIGN"})
            )
            (run_mm / "logs" / "5_2_route.log").write_text("CR2G_DRT_ENTERED detailed_route run_id=RUN_FOREIGN\n")
            rdir_mm = base / "reports_run_mm"
            rdir_mm.mkdir()
            (rdir_mm / "ppa.json").write_text(json.dumps({"orfs_status": "fail", "orfs_fail_stage": "route"}))
            (rdir_mm / "route.json").write_text(json.dumps({
                "status": "timeout",
                "grt_status": 0,
                "grt_completed": True,
                "drt_status": 124,
                "drt_entered": True,
                "drt_entry_evidence": "5_2_drt_entry_stamp.json+5_2_route.log",
                "drt_timeout_s": 1200.0,
                "drt_elapsed_s": 1201.0,
                "drt_timed_out": True,
                "termination_reason": "drt_budget_timeout",
                "artificial_timeout": False,
                "completed": False,
                "route_stage_status": 124,
                "run_tag": "RUN_CURRENT",
                "backend_run": "RUN_CURRENT",
            }))
            out_mm = parse_reports_directory(rdir_mm, run_dir=run_mm)
            self.assertFalse(out_mm.drt_entered)
            self.assertIn("route_run_id_mismatch", out_mm.blockers)
            self.assertFalse(out_mm.qualified_drt_timeout)
            self.assertEqual(out_mm.to_training_targets()["route_fail_valid"], 0.0)

            # 4. Completed route (`status="clean"` or `"fail"`, `completed=True`) with explicit `drt_entered=False` -> REJECTED!
            for st_val, viols in (("clean", 0), ("fail", 9)):
                rdir_f = base / f"reports_completed_drt_false_{st_val}"
                rdir_f.mkdir()
                (rdir_f / "ppa.json").write_text(json.dumps({"orfs_status": "complete"}))
                (rdir_f / "route.json").write_text(json.dumps({
                    "status": st_val,
                    "total_violations": viols,
                    "final_route_drc_rpt_present": True,
                    "final_route_drc_violations": viols,
                    "completed": True,
                    "drt_completed": True,
                    "drt_entered": False,
                    "route_stage_status": 0,
                }))
                out_f = parse_reports_directory(rdir_f)
                self.assertFalse(out_f.drt_entered)
                self.assertEqual(out_f.route_state, CheckState.UNVERIFIED)
                self.assertIn("drt_entry_not_verified", out_f.blockers)
                self.assertEqual(out_f.to_training_targets()["route_fail_valid"], 0.0)


if __name__ == "__main__":
    unittest.main()
