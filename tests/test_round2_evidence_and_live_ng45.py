"""Round-2 evidence-chain adversarial regressions & 3 live Nangate45 end-to-end sample flows."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cross_r2g.adapters import BoundPaths
from cross_r2g.data import (
    CheckState,
    StrictSignoffVerdict,
    parse_reports_directory,
)
from cross_r2g.models import (
    CandidateGroundTruth,
    FunnelCandidatePrediction,
    evaluate_candidate_pool_regret,
    select_distilled_funnel,
)
from cross_r2g.orchestrator import (
    EquivalenceProofReceipt,
    FlowCostLedger,
    SignoffAttestation,
    hash_rtl_sources,
)
from cross_r2g.pdk import (
    extract_pdk_anchor_with_provenance,
    load_and_verify_sample_pdk_binding,
    save_sample_pdk_binding,
)
from cross_r2g.triage import StageRiskAssessment, TriageAction, decide_stage3_triage

try:
    import torch
    from torch.utils.data import DataLoader
    from cross_r2g.adapters import (
        backfill_post_route_labels,
        execute_staged_orfs_and_backfill,
    )
    from cross_r2g.data import (
        CrossPDKTransferRegime,
        PairedStageDataset,
        build_candidate_pool_key,
        collate_paired_stages,
        discover_four_stage_samples,
        split_leave_one_pdk_out,
    )
    from cross_r2g.models import (
        build_teacher_student_pair,
        compute_distillation_loss,
        compute_supervised_loss,
    )
    HAS_TORCH_PYG = True
except ImportError:
    HAS_TORCH_PYG = False


class TestRound2EvidenceAndLiveNangate45(unittest.TestCase):
    # ------------------------------------------------------------------
    # Round-2 P0-1: Incomplete / 1e30 / NaN-coverage / dirty-gate bundle MUST FAIL
    # ------------------------------------------------------------------
    def test_r2_p0_1_adversarial_incomplete_report_bundle_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "reports"
            rdir.mkdir()
            gds_sha = "a" * 64
            def_sha = "b" * 64

            # Exact adversarial bundle constructed in review:
            # - Missing ORFS completion status (`orfs_status` omitted),
            # - Missing `rcx.json`,
            # - Missing DRV counts (`max_cap_violations` / `max_slew_violations` / `drv` omitted),
            # - `setup_wns = 1e30` (OpenSTA unconstrained sentinel!),
            # - `endpoint_coverage_ratio = NaN`,
            # - Upstream `signoff_gate.json` `status = "dirty"`,
            # - Bare `equivalence_proven = True` without bound `EquivalenceProofReceipt`.
            (rdir / "ppa.json").write_text(json.dumps({
                "geometry": {"stdcell_area_um2": 100.0},
                "summary": {"timing": {"setup_wns": 1e30, "hold_wns": 0.05}},
            }))
            (rdir / "route.json").write_text(json.dumps({
                "status": "clean",
                "total_violations": 0,
                "completed": True,
                "route_stage_status": 0,
                "backend_run": "RUN_ADV",
            }))
            (rdir / "drc.json").write_text(json.dumps({
                "status": "clean",
                "total_violations": 0,
                "exit_code": 0,
                "drc_mode": "full",
                "run_tag": "RUN_ADV",
                "gds_sha256": gds_sha,
                "provenance": {"run_tag": "RUN_ADV", "gds_sha256": gds_sha, "def_sha256": def_sha},
            }))
            (rdir / "lvs.json").write_text(json.dumps({
                "status": "clean",
                "mismatch_count": 0,
                "run_tag": "RUN_ADV",
                "gds_sha256": gds_sha,
                "provenance": {"run_tag": "RUN_ADV", "gds_sha256": gds_sha, "def_sha256": def_sha},
            }))
            (rdir / "timing_check.json").write_text(json.dumps({
                "run_tag": "RUN_ADV",
                "tier": "clean",
                "wns": 1e30,
                "hold_wns": 0.05,
            }))
            (rdir / "signoff_gate.json").write_text(json.dumps({
                "status": "dirty",
                "blockers": ["lvs"],
                "checks": {
                    "binding": {"status": "bound", "def_fingerprint": {"sha256": def_sha}},
                    "report_binding": {"status": "bound"},
                    "artifact_digest": {"status": "bound", "actual_gds_sha256": gds_sha},
                },
            }))

            out = parse_reports_directory(rdir)
            self.assertNotEqual(out.strict_verdict, StrictSignoffVerdict.STRICT_PASS)
            self.assertEqual(out.rcx_state, CheckState.MISSING)
            self.assertEqual(out.timing_state, CheckState.UNVERIFIED)

            h_rtl = "1" * 64
            h_sdc = "2" * 64
            h_cfg = "3" * 64
            ledger = FlowCostLedger("adv", "nangate45", frozen_rtl_sha256=h_rtl, frozen_sdc_sha256=h_sdc)
            ok, reasons = ledger.record_verified_signoff(
                10.0,
                SignoffAttestation(
                    outcome=out,
                    parent_rtl_sha256=h_rtl,
                    candidate_rtl_sha256=h_rtl,
                    frozen_sdc_sha256=h_sdc,
                    run_sdc_sha256=h_sdc,
                    config_mk_sha256=h_cfg,
                    equivalence_proven=True,
                    endpoint_coverage_ratio=float("nan"),
                ),
            )
            self.assertFalse(ok)
            self.assertFalse(ledger.strict_signed_off)
            for must_catch in (
                "orfs_not_complete",
                "rcx_not_strict_clean(missing)",
                "setup_slack_unverified_or_negative",
                "drv_unverified_or_nonzero",
                "endpoint_coverage_invalid_or_nan",
                "upstream_signoff_gate_not_pass(dirty)",
                "equivalence_receipt_missing",
            ):
                self.assertIn(must_catch, reasons)

            # Mismatched synthesized netlist digest in equivalence receipt MUST also reject
            spef_sha = "c" * 64
            clean_out = replace(
                out,
                orfs_complete=True,
                rcx_state=CheckState.CLEAN,
                spef_sha256=spef_sha,
                timing_state=CheckState.CLEAN,
                setup_wns_ns=0.20,
                drv_violations=0,
                endpoints_total=8,
                unconstrained_endpoints=0,
                upstream_gate_status="pass",
                provenance_bound=True,
                strict_verdict=StrictSignoffVerdict.STRICT_PASS,
                blockers=(),
                caveats=(),
            )
            ok_mm, reasons_mm = SignoffAttestation(
                outcome=clean_out,
                parent_rtl_sha256=h_rtl,
                candidate_rtl_sha256=h_rtl,
                frozen_sdc_sha256=h_sdc,
                run_sdc_sha256=h_sdc,
                config_mk_sha256=h_cfg,
                synth_netlist_sha256="4" * 64,
                equivalence_receipt=EquivalenceProofReceipt(
                    proven=True,
                    method="yosys_miter_sat",
                    reference_rtl_sha256=h_rtl,
                    candidate_rtl_sha256=h_rtl,
                    verified_netlist_sha256="9" * 64,  # foreign netlist!
                    proof_artifact_sha256="5" * 64,
                ),
                endpoint_coverage_ratio=1.0,
            ).verify_strict_closure()
            self.assertFalse(ok_mm)
            self.assertIn("equivalence_netlist_mismatch_against_backend_run", reasons_mm)

    # ------------------------------------------------------------------
    # Round-2 P0-2: CTS failure (`status=unknown, completed=false`) != `route_fail=1`
    # ------------------------------------------------------------------
    def test_r2_p0_2_cts_abort_not_reached_and_run_id_backfill_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "reports_cts_fail"
            rdir.mkdir()
            (rdir / "ppa.json").write_text(json.dumps({
                "orfs_status": "fail",
                "orfs_fail_stage": "cts",
                "geometry": {"stdcell_area_um2": 210.0},
                "summary": {"timing": {"setup_wns": -0.35, "hold_wns": 0.02}},
            }))
            # Exact upstream `extract_route.py` payload when `stage_log.jsonl` has no `route` entry:
            (rdir / "route.json").write_text(json.dumps({
                "status": "unknown",
                "total_violations": None,
                "completed": False,
                "route_stage_status": None,
                "stage": "route",
                "backend_run": "RUN_CTS_FAIL",
            }))

            out = parse_reports_directory(rdir)
            self.assertEqual(out.route_state, CheckState.NOT_REACHED)
            self.assertFalse(out.route_entered)
            self.assertFalse(out.final_measurements_valid)

            targs = out.to_training_targets()
            self.assertEqual(targs["route_entered"], 0.0)
            self.assertEqual(targs["route_fail"], 0.0)
            self.assertEqual(targs["route_fail_valid"], 0.0)
            self.assertEqual(targs["route_timeout_valid"], 0.0)
            self.assertEqual(targs["final_measurements_valid"], 0.0)
            # Pre-route placement/CTS area & timing must NOT leak as post-route labels!
            self.assertNotIn("routed_stdcell_area_um2", targs)
            self.assertNotIn("setup_wns_ns", targs)

            if HAS_TORCH_PYG:
                proj = Path(tmp) / "proj"
                run_a = proj / "backend" / "RUN_A"
                run_b = proj / "backend" / "RUN_B"
                run_a.mkdir(parents=True)
                run_b.mkdir(parents=True)
                bundle_dir = Path(tmp) / "cutoff_bundle" / "generated"
                bundle_dir.mkdir(parents=True)
                (bundle_dir / "metadata.json").write_text(json.dumps({"run_id": "RUN_A"}))
                with self.assertRaises(ValueError):
                    backfill_post_route_labels(
                        project_dir=proj,
                        run_dir=run_b,
                        out_dir=Path(tmp) / "cutoff_bundle",
                        cutoff_bundle_dir=bundle_dir,
                        platform="nangate45",
                    )

    # ------------------------------------------------------------------
    # Round-2 P1-3: Few-Shot (`K=2`) LOPO has ZERO pairwise overlap across train/val/test
    # ------------------------------------------------------------------
    @unittest.skipUnless(HAS_TORCH_PYG, "Requires PyTorch and PyTorch Geometric")
    def test_r2_p1_3_few_shot_lopo_zero_pairwise_overlap_across_all_seeds(self) -> None:
        bound = BoundPaths.load()
        recs = discover_four_stage_samples(bound.dataset_roots)
        if len(recs) < 6:
            self.skipTest("10-design dataset not present locally")

        paired = list(recs) + [
            replace(r, platform="sky130hd", sample_id=f"sky130hd:{r.design_name}")
            for r in recs
        ]
        for k_shot in (0, 1, 2, 3):
            for seed in (0, 1, 7, 42, 99):
                splits = split_leave_one_pdk_out(
                    paired,
                    "sky130hd",
                    regime=CrossPDKTransferRegime.UNSEEN_DESIGN_UNSEEN_PDK,
                    few_shot_k_families=k_shot,
                    seed=seed,
                )
                tr_f = {r.design_family for r in splits["train"]}
                va_f = {r.design_family for r in splits["val"]}
                te_f = {r.design_family for r in splits["test"]}
                self.assertEqual(
                    tr_f & va_f,
                    set(),
                    f"train & val family overlap at K={k_shot}, seed={seed}: {tr_f & va_f}",
                )
                self.assertEqual(
                    tr_f & te_f,
                    set(),
                    f"train & test family overlap at K={k_shot}, seed={seed}: {tr_f & te_f}",
                )
                self.assertEqual(
                    va_f & te_f,
                    set(),
                    f"val & test family overlap at K={k_shot}, seed={seed}: {va_f & te_f}",
                )
                target_in_train = {r.design_family for r in splits["train"] if r.platform == "sky130hd"}
                self.assertEqual(len(target_in_train), k_shot)

    # ------------------------------------------------------------------
    # Round-2 P1-4: Same-voltage different-temp/corner PDK binding & tamper verification
    # ------------------------------------------------------------------
    @unittest.skipUnless(HAS_TORCH_PYG, "Requires PyTorch and PyTorch Geometric")
    def test_r2_p1_4_same_voltage_different_temp_corner_binding_and_tamper_guard(self) -> None:
        bound = BoundPaths.load()
        recs = discover_four_stage_samples(bound.dataset_roots)
        if not recs:
            self.skipTest("10-design dataset not present locally")

        pins = bound.resolve_pinned_tools()
        ng45_dir = Path(pins["ORFS_ROOT"]) / "flow" / "platforms" / "nangate45"
        typ_lib = ng45_dir / "lib" / "NangateOpenCellLibrary_typical.lib"
        tech_lef = ng45_dir / "lef" / "NangateOpenCellLibrary.tech.lef"
        rc_tcl = ng45_dir / "setRC.tcl"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # Construct a second Liberty file with IDENTICAL `nom_voltage : 1.1` (0.00V delta!)
            # but `nom_temperature : 125.0` and 1.6x slower NLDM table entries on `INV_X1`
            raw_lib = typ_lib.read_text(encoding="utf-8", errors="ignore")
            hot_lib_txt = re.sub(
                r"library\s*\(\s*NangateOpenCellLibrary\s*\)",
                "library (NangateOpenCellLibrary_1p10V_125C)",
                raw_lib,
                count=1,
            )
            hot_lib_txt = re.sub(
                r"(nom_temperature\s*:\s*)[0-9.eE+-]+",
                r"\g<1>125.0",
                hot_lib_txt,
                count=1,
            )
            # Scale `values(...)` inside `INV_X1` by 1.6x (matching balanced braces!) so `fo4_delay_ns` shifts
            m_hdr = re.search(r"cell\s*\(\s*INV_X1\s*\)\s*\{", hot_lib_txt)
            self.assertIsNotNone(m_hdr)
            start_i = m_hdr.start()  # type: ignore[union-attr]
            pos = m_hdr.end()        # type: ignore[union-attr]
            depth = 1
            while pos < len(hot_lib_txt) and depth > 0:
                if hot_lib_txt[pos] == "{":
                    depth += 1
                elif hot_lib_txt[pos] == "}":
                    depth -= 1
                pos += 1
            inv_blk = hot_lib_txt[start_i:pos]
            scaled_inv = re.sub(
                r"(values\s*\()(.*?)(\)\s*;)",
                lambda m: m.group(1)
                + re.sub(r"([0-9]+\.[0-9]+)", lambda nm: f"{float(nm.group(1)) * 1.6:.6f}", m.group(2))
                + m.group(3),
                inv_blk,
                flags=re.S,
            )
            hot_lib_txt = hot_lib_txt[:start_i] + scaled_inv + hot_lib_txt[pos:]
            hot_lib = tmp_p / "Nangate_1p10V_125C.lib"
            hot_lib.write_text(hot_lib_txt, encoding="utf-8")

            anchor_25c, bind_25c = extract_pdk_anchor_with_provenance(
                "nangate45", typ_lib, tech_lef, set_rc_path=rc_tcl, strict=True
            )
            anchor_125c, bind_125c = extract_pdk_anchor_with_provenance(
                "nangate45", hot_lib, tech_lef, set_rc_path=rc_tcl, strict=True
            )
            self.assertAlmostEqual(anchor_25c.vdd_v, 1.1, places=3)
            self.assertAlmostEqual(anchor_125c.vdd_v, 1.1, places=3)
            self.assertAlmostEqual(bind_25c.nom_temperature_c or 0.0, 25.0, places=1)
            self.assertAlmostEqual(bind_125c.nom_temperature_c or 0.0, 125.0, places=1)
            self.assertGreater(anchor_125c.fo4_delay_ns, anchor_25c.fo4_delay_ns * 1.3)

            # Copy one sample into two directories bound to the two 1.10V corners
            src_sample = recs[0].sample_dir
            s_25 = tmp_p / "sample_25c"
            s_125 = tmp_p / "sample_125c"
            shutil.copytree(src_sample, s_25)
            shutil.copytree(src_sample, s_125)
            save_sample_pdk_binding(s_25, anchor_25c, bind_25c)
            save_sample_pdk_binding(s_125, anchor_125c, bind_125c)

            loaded_recs = discover_four_stage_samples([s_25, s_125], require_pdk_binding=True)
            self.assertEqual(len(loaded_recs), 2)
            ds = PairedStageDataset(loaded_recs, require_pdk_binding=True, cache_in_memory=False)
            it0, it1 = ds[0], ds[1]
            self.assertNotEqual(it0["pdk_anchor"].fo4_delay_ns, it1["pdk_anchor"].fo4_delay_ns)
            self.assertFalse(torch.allclose(it0["student"]["z_pdk"], it1["student"]["z_pdk"]))
            self.assertIsNotNone(it0["collateral_binding"])
            self.assertIsNotNone(it1["collateral_binding"])

            # Tampering with the Liberty file on disk MUST fail `load_and_verify_sample_pdk_binding`!
            hot_lib.write_text(hot_lib_txt + "\n/* tampered */\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_and_verify_sample_pdk_binding(s_125, verify_on_disk_files=True)

    # ------------------------------------------------------------------
    # Round-2 P1-5: NaN triage fallback, parent-RTL pool key, & failed-query regret
    # ------------------------------------------------------------------
    def test_r2_p1_5_nan_triage_parent_rtl_pool_key_and_failed_query_regret(self) -> None:
        # 1. `R_topo = NaN` (and other non-finite/out-of-range inputs) MUST return CONTINUE_TO_SIGNOFF
        for bad_obs in (
            StageRiskAssessment(r_topo=float("nan"), r_place=0.80, pred_slack_fo4=-2.0, backend_attempts_used=0),
            StageRiskAssessment(r_topo=0.30, r_place=float("nan"), pred_slack_fo4=-1.0, backend_attempts_used=0),
            StageRiskAssessment(r_topo=0.30, r_place=0.70, pred_slack_fo4=float("inf"), backend_attempts_used=0),
            StageRiskAssessment(r_topo=1.25, r_place=0.70, pred_slack_fo4=-1.0, backend_attempts_used=0),
        ):
            dec = decide_stage3_triage(bad_obs)
            self.assertEqual(dec.action, TriageAction.CONTINUE_TO_SIGNOFF)
            self.assertEqual(dec.evidence_status, "invalid_prediction_continue")
            self.assertTrue(math.isnan(dec.stage_belief_shift))

        # 2. Candidate pool key binds `(platform, parent_rtl_sha256, frozen_sdc_sha256)`
        if HAS_TORCH_PYG:
            k_unverified_a = build_candidate_pool_key(
                platform="nangate45",
                sample_id="nangate45:a",
                sample_dir=Path("/tmp/a"),
                parent_rtl_sha256="",
                frozen_sdc_sha256="2" * 64,
            )
            k_unverified_b = build_candidate_pool_key(
                platform="nangate45",
                sample_id="nangate45:b",
                sample_dir=Path("/tmp/b"),
                parent_rtl_sha256="",
                frozen_sdc_sha256="2" * 64,
            )
            self.assertTrue(k_unverified_a.startswith("unverified_singleton:"))
            self.assertNotEqual(k_unverified_a, k_unverified_b)

            k_bound_1 = build_candidate_pool_key(
                platform="nangate45",
                sample_id="nangate45:c1",
                sample_dir=Path("/tmp/c1"),
                parent_rtl_sha256="a" * 64,
                frozen_sdc_sha256="b" * 64,
            )
            k_bound_2 = build_candidate_pool_key(
                platform="nangate45",
                sample_id="nangate45:c2",
                sample_dir=Path("/tmp/c2"),
                parent_rtl_sha256="a" * 64,
                frozen_sdc_sha256="b" * 64,
            )
            k_diff_parent = build_candidate_pool_key(
                platform="nangate45",
                sample_id="nangate45:c3",
                sample_dir=Path("/tmp/c3"),
                parent_rtl_sha256="c" * 64,
                frozen_sdc_sha256="b" * 64,
            )
            self.assertEqual(k_bound_1, k_bound_2)
            self.assertNotEqual(k_bound_1, k_diff_parent)

        # 3. Failed query accounting in `evaluate_candidate_pool_regret`:
        #    `c_bad` looks best in predicted slack (+4.0 FO4) and predicted risk (0.10),
        #    so the funnel picks `c_bad` (`top_k=1`), while `c_bad` actually FAILED strict signoff
        #    and `c_good` (+1.5 FO4) actually PASSED strict signoff within area cap!
        cands = [
            FunnelCandidatePrediction("c_bad", "h1", "wl1", pred_route_risk=0.10, pred_area_inflation_ratio=1.05, synth_area_ge=100.0, pred_slack_fo4=4.0),
            FunnelCandidatePrediction("c_good", "h2", "wl2", pred_route_risk=0.15, pred_area_inflation_ratio=1.10, synth_area_ge=100.0, pred_slack_fo4=1.5),
        ]
        sel = select_distilled_funnel(cands, max_final_area_ge=125.0, max_route_risk=0.35, top_k=1)
        self.assertEqual(sel.selected[0].candidate_id, "c_bad")
        reg = evaluate_candidate_pool_regret(
            sel,
            {
                "c_bad": CandidateGroundTruth("c_bad", strict_clean=False, final_area_ge=140.0, verified_wns_fo4=3.0),
                "c_good": CandidateGroundTruth("c_good", strict_clean=True, final_area_ge=112.0, verified_wns_fo4=1.5),
            },
            max_final_area_ge=125.0,
        )
        self.assertTrue(reg["query_solvable"])
        self.assertTrue(reg["query_failed"])
        self.assertFalse(reg["feasible_hit"])
        # Must NOT be None — failed queries are explicitly penalized in `top1_wns_regret_fo4`!
        self.assertIsNotNone(reg["top1_wns_regret_fo4"])
        self.assertGreater(reg["top1_wns_regret_fo4"], 5.0)

    # ------------------------------------------------------------------
    # Three Live End-to-End Nangate45 Samples through Unified Export, Backfill & Ledger
    # ------------------------------------------------------------------
    @unittest.skipUnless(HAS_TORCH_PYG, "Requires PyTorch and PyTorch Geometric")
    def test_r2_three_live_nangate45_e2e_samples_unified_export_backfill_and_ledger(self) -> None:
        bound = BoundPaths.load()
        raw_root = bound.repo_root / "data" / "raw" / "four_stage_heterograph_10designs_20261128"
        sdffe_src = raw_root / "vtr_verilog_to_routing_min_odin_ii_regression_test_benchmark_verilog_common_sdffe"
        matmul_src = raw_root / "matmul"
        if not sdffe_src.is_dir() or not matmul_src.is_dir():
            self.skipTest("Local 10-design Nangate45 fixtures not present")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            e2e_dataset_root = tmp_p / "e2e_dataset"
            e2e_dataset_root.mkdir()

            def _stage_project(src_dir: Path, dst_proj: Path, design_name: str, die_wh: int = 36) -> tuple[list[Path], Path]:
                shutil.copytree(src_dir / "rtl", dst_proj / "rtl")
                shutil.copytree(src_dir / "constraints", dst_proj / "constraints")
                rtl_files = sorted(list((dst_proj / "rtl").rglob("*.v")) + list((dst_proj / "rtl").rglob("*.sv")))
                sdc_file = dst_proj / "constraints" / "constraint.sdc"
                cfg_mk = dst_proj / "constraints" / "config.mk"
                core_hi = die_wh - 2
                cfg_mk.write_text(
                    f"export DESIGN_NAME = {design_name}\n"
                    "export PLATFORM = nangate45\n"
                    f"export VERILOG_FILES = {' '.join(str(p) for p in rtl_files)}\n"
                    f"export SDC_FILE = {sdc_file}\n"
                    "export ABC_AREA = 1\n"
                    f"export DIE_AREA = 0 0 {die_wh} {die_wh}\n"
                    f"export CORE_AREA = 2 2 {core_hi} {core_hi}\n",
                    encoding="utf-8",
                )
                return rtl_files, sdc_file

            # ==============================================================
            # Sample 1: Real Strict Signoff Pass (`sdffe` -> DRC+LVS+RCX+STA+Equiv clean)
            # ==============================================================
            proj1 = tmp_p / "proj_strict_pass"
            rtl1, sdc1 = _stage_project(sdffe_src, proj1, "sdffe", die_wh=36)
            ledger1 = FlowCostLedger(
                "sdffe_strict",
                "nangate45",
                frozen_rtl_sha256=hash_rtl_sources(rtl1),
                frozen_sdc_sha256=hashlib.sha256(sdc1.read_bytes()).hexdigest(),
            )
            res1 = execute_staged_orfs_and_backfill(
                project_dir=proj1,
                out_bundle_dir=e2e_dataset_root / "s1_strict_pass",
                platform="nangate45",
                design_name="sdffe",
                design_family="sdffe_fam",
                flow_variant=f"e2e_pass_{os.getpid()}",
                frozen_parent_rtl_files=rtl1,
                frozen_sdc_path=sdc1,
                ledger=ledger1,
                bound_paths=bound,
            )
            self.assertTrue(res1.ledger_accepted, f"Strict pass rejected: {res1.ledger_reasons}")
            self.assertEqual(res1.ledger_reasons, [])
            self.assertTrue(ledger1.strict_signed_off)
            self.assertEqual(res1.backfill.label_tier, "full_post_route_spef")
            self.assertEqual(res1.backfill.outcome.strict_verdict, StrictSignoffVerdict.STRICT_PASS)
            self.assertEqual(res1.backfill.outcome.grt_state, CheckState.CLEAN)
            self.assertTrue(res1.backfill.outcome.drt_entered)
            self.assertIn("5_2_drt_entry_stamp.json", res1.backfill.outcome.drt_entry_evidence)
            self.assertIn("5_2_route.log", res1.backfill.outcome.drt_entry_evidence)
            self.assertEqual(res1.backfill.outcome.lvs_state, CheckState.CLEAN)
            self.assertEqual(res1.backfill.outcome.rcx_state, CheckState.CLEAN)
            self.assertEqual(res1.backfill.training_targets["route_fail"], 0.0)
            self.assertEqual(res1.backfill.training_targets["route_fail_valid"], 1.0)
            self.assertEqual(res1.backfill.training_targets["final_measurements_valid"], 1.0)

            # ==============================================================
            # Sample 2a: Forced 50 ms Interrupted-Flow Control -> Exercises SPEF-less Backfill,
            #            MUST Stay MASKED (`route_fail_valid = 0.0`, no DRT entry / artificial timeout)!
            # ==============================================================
            proj2a = tmp_p / "proj_forced_short_timeout"
            rtl2a, sdc2a = _stage_project(matmul_src, proj2a, "matrix_multiplication", die_wh=36)
            ledger2a = FlowCostLedger(
                "matmul_short_to",
                "nangate45",
                frozen_rtl_sha256=hash_rtl_sources(rtl2a),
                frozen_sdc_sha256=hashlib.sha256(sdc2a.read_bytes()).hexdigest(),
            )
            res2a = execute_staged_orfs_and_backfill(
                project_dir=proj2a,
                out_bundle_dir=e2e_dataset_root / "s2a_forced_short_timeout",
                platform="nangate45",
                design_name="matrix_multiplication",
                design_family="matmul_short_fam",
                flow_variant=f"e2e_short_{os.getpid()}",
                frozen_parent_rtl_files=rtl2a,
                frozen_sdc_path=sdc2a,
                ledger=ledger2a,
                route_timeout_s=0.05,
                bound_paths=bound,
            )
            self.assertFalse((res2a.run_dir / "results" / "6_final.spef").exists())
            self.assertEqual(res2a.backfill.label_tier, "cutoff_outcome_only")
            self.assertTrue(res2a.backfill.outcome.artificial_timeout)
            self.assertFalse(res2a.backfill.outcome.qualified_drt_timeout)
            self.assertEqual(res2a.backfill.training_targets["route_fail_valid"], 0.0)
            self.assertEqual(res2a.backfill.training_targets["final_measurements_valid"], 0.0)
            self.assertFalse(res2a.ledger_accepted)

            # ==============================================================
            # Sample 2b: `3_place` + `grt` Success -> Real Completed DRT Nonzero Residual (`route_fail = 1.0`)
            # ==============================================================
            proj2b = tmp_p / "proj_drt_residual"
            rtl2b, sdc2b = _stage_project(matmul_src, proj2b, "matrix_multiplication", die_wh=36)
            ledger2b = FlowCostLedger(
                "matmul_drt_fail",
                "nangate45",
                frozen_rtl_sha256=hash_rtl_sources(rtl2b),
                frozen_sdc_sha256=hashlib.sha256(sdc2b.read_bytes()).hexdigest(),
            )
            res2b = execute_staged_orfs_and_backfill(
                project_dir=proj2b,
                out_bundle_dir=e2e_dataset_root / "s2b_drt_residual",
                platform="nangate45",
                design_name="matrix_multiplication",
                design_family="matmul_fam",
                flow_variant=f"e2e_drt_{os.getpid()}",
                frozen_parent_rtl_files=rtl2b,
                frozen_sdc_path=sdc2b,
                ledger=ledger2b,
                drt_make_overrides={"DETAILED_ROUTE_END_ITERATION": "0"},
                run_signoff_checkers=False,
                bound_paths=bound,
            )
            self.assertEqual(res2b.backfill.outcome.grt_state, CheckState.CLEAN)
            self.assertTrue(res2b.backfill.outcome.drt_entered)
            self.assertEqual(res2b.backfill.outcome.route_state, CheckState.FAIL)
            self.assertGreater(res2b.backfill.outcome.route_total_violations or 0, 0)
            self.assertEqual(res2b.backfill.training_targets["route_fail"], 1.0)
            self.assertEqual(res2b.backfill.training_targets["route_fail_valid"], 1.0)
            self.assertEqual(res2b.backfill.training_targets["route_timeout"], 0.0)
            self.assertFalse(res2b.ledger_accepted)
            self.assertFalse(ledger2b.strict_signed_off)

            # ==============================================================
            # Sample 3: `3_place` Success -> CTS Abort (Never Entered GRT or DRT!)
            # ==============================================================
            proj3 = tmp_p / "proj_cts_abort"
            rtl3, sdc3 = _stage_project(sdffe_src, proj3, "sdffe", die_wh=36)
            abort_cts_tcl = proj3 / "constraints" / "abort_cts.tcl"
            abort_cts_tcl.write_text('utl::error CTS 999 "Injected CTS failure before routing"\n', encoding="utf-8")
            ledger3 = FlowCostLedger(
                "sdffe_cts_abort",
                "nangate45",
                frozen_rtl_sha256=hash_rtl_sources(rtl3),
                frozen_sdc_sha256=hashlib.sha256(sdc3.read_bytes()).hexdigest(),
            )
            res3 = execute_staged_orfs_and_backfill(
                project_dir=proj3,
                out_bundle_dir=e2e_dataset_root / "s3_cts_abort",
                platform="nangate45",
                design_name="sdffe",
                design_family="sdffe_cts_fam",
                flow_variant=f"e2e_cts_{os.getpid()}",
                frozen_parent_rtl_files=rtl3,
                frozen_sdc_path=sdc3,
                ledger=ledger3,
                cts_make_overrides={"POST_CTS_TCL": str(abort_cts_tcl)},
                bound_paths=bound,
            )
            self.assertFalse((res3.run_dir / "results" / "5_1_grt.odb").exists())
            self.assertFalse((res3.run_dir / "results" / "5_route.odb").exists())
            self.assertFalse((res3.run_dir / "results" / "6_final.spef").exists())
            self.assertEqual(res3.backfill.label_tier, "cutoff_outcome_only")
            self.assertEqual(res3.backfill.outcome.cts_state, CheckState.FAIL)
            self.assertEqual(res3.backfill.outcome.grt_state, CheckState.NOT_REACHED)
            self.assertEqual(res3.backfill.outcome.route_state, CheckState.NOT_REACHED)
            self.assertEqual(res3.backfill.training_targets["route_entered"], 0.0)
            self.assertEqual(res3.backfill.training_targets["route_fail_valid"], 0.0)
            self.assertEqual(res3.backfill.training_targets["final_measurements_valid"], 0.0)
            self.assertFalse(res3.ledger_accepted)
            self.assertFalse(ledger3.strict_signed_off)

            # ==============================================================
            # Joint Dataset Discovery, PDK-Binding Verification, Collation & Training Step
            # ==============================================================
            e2e_recs = discover_four_stage_samples([e2e_dataset_root], require_pdk_binding=True)
            self.assertEqual(len(e2e_recs), 4)
            by_dir = {r.sample_dir.parent.name: r for r in e2e_recs}
            ordered = [
                by_dir["s1_strict_pass"],
                by_dir["s2a_forced_short_timeout"],
                by_dir["s2b_drt_residual"],
                by_dir["s3_cts_abort"],
            ]

            ds = PairedStageDataset(ordered, require_pdk_binding=True, cache_in_memory=False)
            loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_paired_stages)
            batch = next(iter(loader))
            gmask = batch.student["graph_y_mask"].tolist()
            # Row 0 (`strict_pass`): all 4 graph targets valid!
            self.assertEqual(gmask[0], [True, True, True, True])
            self.assertEqual(float(batch.student["graph_y"][0, 0].item()), 0.0)
            # Row 1 (`forced_short_timeout`): ALL 4 graph targets MASKED (no unverified timeout contamination)!
            self.assertEqual(gmask[1], [False, False, False, False])
            # Row 2 (`drt_residual`): `route_fail == 1.0` valid!
            self.assertTrue(gmask[2][0])
            self.assertEqual(float(batch.student["graph_y"][2, 0].item()), 1.0)
            # Row 3 (`cts_abort`): ZERO graph targets valid (`route_fail` NOT contaminated)!
            self.assertEqual(gmask[3], [False, False, False, False])

            teacher, student = build_teacher_student_pair(
                {"hidden_dim": 32, "num_layers": 2, "dropout": 0.0, "use_film": True, "image_in_channels": 0}
            )
            out_t = teacher(batch.teacher)
            loss_t, _ = compute_supervised_loss(out_t, batch.teacher, pool_group_ids=batch.pool_group_ids)
            self.assertTrue(torch.isfinite(loss_t).item())
            loss_t.backward()

            out_s = student(batch.student)
            loss_s, _ = compute_distillation_loss(
                out_s, out_t, batch.student, pool_group_ids=batch.pool_group_ids
            )
            self.assertTrue(torch.isfinite(loss_s).item())
            loss_s.backward()


if __name__ == "__main__":
    unittest.main()
