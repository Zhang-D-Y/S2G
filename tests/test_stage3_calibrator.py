"""Unit tests for Stage-3 observation-mode calibrator, tie-breaking, and Clopper-Pearson audit gate."""
from __future__ import annotations

from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cross_r2g.triage import (
    ReplayTrajectoryRecord,
    check_calibration_eligibility,
    clopper_pearson_one_sided_upper_bound,
    evaluate_replay_with_profile_breakdown,
    evaluate_subset_metrics,
    select_observation_threshold,
)


def _load_exp03_module(script_name: str):
    p = REPO_ROOT / "experiments" / "exp03_stage3_early_stop_triage" / script_name
    spec = importlib.util.spec_from_file_location(f"exp03_{script_name[:-3]}", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mk_rec(
    cid: str,
    fam: str,
    split: str,
    rf: int | None,
    p_place: float,
    p_synth: float = 0.2,
    post_s: float = 40.0,
    probe_s: float = 2.0,
    profile: str = "baseline",
    primary: bool = True,
    strict_qual: bool = True,
    strict_pass: bool = False,
) -> ReplayTrajectoryRecord:
    return ReplayTrajectoryRecord(
        case_id=cid,
        family=fam,
        platform="nangate45",
        split=split,
        profile=profile,
        effective_config_key=f"ng45:{fam}:{cid}",
        is_primary_effective_config=primary,
        route_fail_valid=(rf is not None),
        route_fail=rf,
        strict_platform_qualified=strict_qual,
        strict_signoff_pass=strict_pass,
        post_place_orfs_wall_s=post_s,
        probe_cost_s=probe_s,
        placement_risk=p_place,
        synthesis_risk=p_synth,
    )


class TestStage3Calibrator(unittest.TestCase):
    def test_clopper_pearson_58_vs_59_exact_clean_family_boundary(self) -> None:
        # 58 clean families with 0 misses -> upper bound > 0.05 (cannot deploy!)
        ub_58 = clopper_pearson_one_sided_upper_bound(0, 58, confidence=0.95)
        self.assertGreater(ub_58, 0.05)

        # 59 clean families with 0 misses -> upper bound <= 0.05 (exact threshold in exp03/README.md!)
        ub_59 = clopper_pearson_one_sided_upper_bound(0, 59, confidence=0.95)
        self.assertLessEqual(ub_59, 0.05)

        # 1 miss in 59 clean families -> upper bound > 0.05
        ub_1_59 = clopper_pearson_one_sided_upper_bound(1, 59, confidence=0.95)
        self.assertGreater(ub_1_59, 0.05)

    def test_eligibility_gate_requires_three_distinct_families_per_class_and_both_in_cal(self) -> None:
        # Only 2 failed families -> ineligible -> fallback to `continue_all`!
        rows = [
            _mk_rec("c1", "f1", "development", 0, 0.1),
            _mk_rec("c2", "f2", "development", 0, 0.1),
            _mk_rec("c3", "f3", "calibration", 0, 0.1),
            _mk_rec("c4", "f4", "development", 1, 0.95),
            _mk_rec("c5", "f3", "calibration", 1, 0.95),
        ]
        elig = check_calibration_eligibility(rows)
        self.assertFalse(elig["eligible"])
        sel = select_observation_threshold(rows, [0.5, 0.7, 0.9])
        self.assertEqual(sel["selected_policy"], "continue_all")
        self.assertIsNone(sel["selected_threshold"])

    def test_zero_clean_stop_selection_tie_breaks_toward_higher_threshold(self) -> None:
        # 3 clean families (f1, f2, f3) and 3 failed families (f4, f5, f3) across dev ∪ cal,
        # with both classes in `calibration` (`f3` has clean baseline=0.55 and failed stress=0.96).
        rows = [
            _mk_rec("d1", "f1", "development", 0, 0.10),
            _mk_rec("d2", "f2", "development", 0, 0.20),
            _mk_rec("d3", "f4", "development", 1, 0.92),
            _mk_rec("d4", "f5", "development", 1, 0.94),
            # Calibration split:
            # - clean trajectory has placement_risk = 0.55 (so tau=0.50 falsely stops it!)
            # - failed trajectory has placement_risk = 0.96 (stopped at 0.6, 0.7, 0.8, 0.9, 0.95 with identical saving,
            #   NOT stopped at 0.99!)
            _mk_rec("cal_clean", "f3", "calibration", 0, 0.55, post_s=30.0, probe_s=2.0, strict_pass=True),
            _mk_rec("cal_fail", "f3", "calibration", 1, 0.96, post_s=50.0, probe_s=2.0, profile="joint_tight"),
        ]
        sel = select_observation_threshold(rows, [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
        self.assertTrue(sel["eligibility"]["eligible"])
        # Thresholds 0.6..0.95 all save 50 - (2+2) = +46s with 0 clean stops; tie-break picks 0.95!
        self.assertEqual(sel["selected_threshold"], 0.95)

        # Evaluate on holdout including deduplicated effective config & masked run
        holdout = [
            _mk_rec("h1_base", "h_fam1", "holdout", 0, 0.20, post_s=25.0, probe_s=1.5, profile="baseline", primary=True, strict_pass=True),
            _mk_rec("h1_dup", "h_fam1", "holdout", 0, 0.20, post_s=25.0, probe_s=1.5, profile="floorplan_medium", primary=False, strict_pass=True),
            _mk_rec("h2_fail", "h_fam2", "holdout", 1, 0.98, post_s=60.0, probe_s=1.5, profile="joint_tight", primary=True),
            _mk_rec("h2_mask", "h_fam2", "holdout", None, 0.40, post_s=10.0, probe_s=1.5, profile="clock_tight", primary=True),
        ]
        rep = evaluate_replay_with_profile_breakdown(holdout, threshold=0.95)
        ov = rep["overall"]
        self.assertEqual(ov["planned_cases"], 4)
        self.assertEqual(ov["reachable_valid_labels_raw"], 3)
        self.assertEqual(ov["effective_configs_total"], 3)
        self.assertEqual(ov["reachable_valid_labels_effective"], 2)
        self.assertEqual(ov["false_stops_route_clean"], 0)
        self.assertEqual(ov["false_stops_strict_pass"], 0)
        self.assertEqual(ov["true_failures_intercepted"], 1)
        # Saved 60.0s on h2_fail minus 4 * 1.5s = 6.0s probe cost across all 4 executed cases -> +54.0s!
        self.assertAlmostEqual(ov["net_stage_time_saved_s"], 54.0, places=4)
        # Only 1 clean family in holdout (< 59) -> MUST remain in `observation_mode`!
        self.assertEqual(ov["operating_mode"], "observation_mode")
        self.assertFalse(ov["deployment_audit_passed"])

    def test_r3_p0_masked_long_run_excluded_from_net_savings_and_never_selected(self) -> None:
        # Exact Round-3 P0 counterexample:
        # Calibration has 3 runs (1.0s probe cost each -> 3.0s total probe overhead):
        # - `cal_clean` (`route_fail=0`, risk=0.20, post_s=30s)
        # - `cal_fail` (`route_fail=1`, risk=0.75, post_s=50s)
        # - `cal_masked_long` (`route_fail_valid=False`, risk=0.92, post_s=1000s)
        # At tau=0.80, `true_failures_intercepted == 0`, and ONLY `cal_masked_long` (1000s) is stopped.
        # Previously this gave +997s net savings and selected tau=0.80; now verified savings MUST be 0s
        # (net -3.0s), masked stopped time MUST be reported separately (1000.0s), and selector MUST reject 0.80!
        rows = [
            _mk_rec("d1", "f1", "development", 0, 0.10, probe_s=1.0),
            _mk_rec("d2", "f2", "development", 0, 0.20, probe_s=1.0),
            _mk_rec("d3", "f4", "development", 1, 0.90, probe_s=1.0),
            _mk_rec("d4", "f5", "development", 1, 0.94, probe_s=1.0),
            _mk_rec("cal_clean", "f3", "calibration", 0, 0.20, post_s=30.0, probe_s=1.0, strict_pass=True),
            _mk_rec("cal_fail", "f3", "calibration", 1, 0.75, post_s=50.0, probe_s=1.0, profile="joint_tight"),
            _mk_rec("cal_masked_long", "f6", "calibration", None, 0.92, post_s=1000.0, probe_s=1.0, profile="clock_tight"),
        ]
        cal_only = [r for r in rows if r.split == "calibration"]
        m_080 = evaluate_subset_metrics(cal_only, threshold=0.80)
        self.assertEqual(m_080["true_failures_intercepted"], 0)
        self.assertEqual(m_080["masked_runs_stopped"], 1)
        self.assertAlmostEqual(m_080["masked_unknown_outcome_stopped_time_s"], 1000.0, places=4)
        self.assertAlmostEqual(m_080["verified_failure_time_saved_s"], 0.0, places=4)
        self.assertAlmostEqual(m_080["gross_post_place_time_saved_s"], 0.0, places=4)
        self.assertAlmostEqual(m_080["probe_overhead_s"], 3.0, places=4)
        self.assertAlmostEqual(m_080["net_stage_time_saved_s"], -3.0, places=4)

        sel_only_080 = select_observation_threshold(rows, [0.80])
        self.assertEqual(sel_only_080["selected_policy"], "continue_all")
        self.assertIsNone(sel_only_080["selected_threshold"])

        # When both 0.70 (intercepts verified 50s failure -> net +47s) and 0.80 (intercepts only 1000s masked)
        # are offered, selector MUST choose 0.70 rather than 0.80!
        sel_both = select_observation_threshold(rows, [0.70, 0.80])
        self.assertEqual(sel_both["selected_threshold"], 0.70)

    def test_r3_p1_release_inventory_digest_verifier_and_tamper_detection(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("evaluate_calibration imports torch")
        eval_mod = _load_exp03_module("evaluate_calibration.py")

        def _sha(p: Path) -> str:
            return hashlib.sha256(p.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            plan_dir = Path(tmp) / "plan_scan"

            def _mk_disk_case(cid: str, run_id: str, family: str, split: str, top: str) -> tuple[dict, dict, Path]:
                run_dir = plan_dir / cid / "backend" / run_id
                sample_dir = plan_dir / cid / "cutoff" / "generated"
                in_cdir = plan_dir / cid / "constraints"
                (run_dir / "results").mkdir(parents=True)
                (run_dir / "logs").mkdir(parents=True)
                (run_dir / "reports_orfs").mkdir(parents=True)
                in_cdir.mkdir(parents=True)
                (sample_dir / "constraints").mkdir(parents=True)
                (sample_dir / "stages" / "floorplan").mkdir(parents=True)
                (sample_dir / "stages" / "cts").mkdir(parents=True)
                (sample_dir / "reports").mkdir(parents=True)

                in_sdc = in_cdir / "constraint.sdc"
                in_cfg = in_cdir / "config.mk"
                net_p = run_dir / "results" / "1_2_yosys.v"
                grt_p = run_dir / "results" / "5_1_grt.odb"
                stamp_p = run_dir / "results" / "5_2_drt_entry_stamp.json"
                log_p = run_dir / "logs" / "5_2_route.log"
                drc_rpt = run_dir / "reports_orfs" / "5_route_drc.rpt"
                pdk_p = sample_dir / "pdk_binding.json"
                g_fp = sample_dir / "stages" / "floorplan" / "heterograph.pt"
                g_cts = sample_dir / "stages" / "cts" / "heterograph.pt"
                ppa_p = sample_dir / "reports" / "ppa.json"
                rt_p = sample_dir / "reports" / "route.json"

                in_sdc.write_text(f"create_clock -period 10 [get_ports clk] ;# {cid}\n", encoding="utf-8")
                in_cfg.write_text(f"export DESIGN_NAME = {top}\n", encoding="utf-8")
                net_p.write_text(f"module {top}(input clk); endmodule\n", encoding="utf-8")
                grt_p.write_bytes(b"ODB_GRT_PAYLOAD")
                stamp_p.write_text(
                    json.dumps({"command": "detailed_route", "called": True, "run_id": run_id}),
                    encoding="utf-8",
                )
                log_p.write_text(f"CR2G_DRT_ENTERED detailed_route run_id={run_id}\n", encoding="utf-8")
                drc_rpt.write_text("", encoding="utf-8")
                pdk_p.write_text(json.dumps({"platform": "nangate45"}), encoding="utf-8")
                (sample_dir / "metadata.json").write_text(
                    json.dumps({"design_family": family, "platform": "nangate45", "run_id": run_id}),
                    encoding="utf-8",
                )
                g_fp.write_bytes(b"FP_GRAPH_" + cid.encode())
                g_cts.write_bytes(b"CTS_GRAPH_" + cid.encode())
                ppa_p.write_text(json.dumps({"orfs_status": "complete"}), encoding="utf-8")
                rt_p.write_text(
                    json.dumps(
                        {
                            "status": "clean",
                            "total_violations": 0,
                            "completed": True,
                            "drt_completed": True,
                            "grt_status": 0,
                            "grt_completed": True,
                            "drt_status": 0,
                            "drt_entered": True,
                            "drt_entry_evidence": "5_2_drt_entry_stamp.json+5_2_route.log",
                            "final_route_drc_rpt_present": True,
                            "final_route_drc_violations": 0,
                            "run_tag": run_id,
                            "backend_run": run_id,
                        }
                    ),
                    encoding="utf-8",
                )
                rtl_sha = hashlib.sha256(top.encode()).hexdigest()
                plan_row = {
                    "case_id": cid,
                    "role": "sampling",
                    "profile": "baseline",
                    "split": split,
                    "family": family,
                    "top": top,
                    "platform": "nangate45",
                    "period_ps": 10000,
                    "core_utilization_pct": 40,
                    "rtl_sha256": rtl_sha,
                    "sdc": f"{cid}/constraints/constraint.sdc",
                    "sdc_sha256": _sha(in_sdc),
                    "config_mk": f"{cid}/constraints/config.mk",
                    "config_mk_sha256": _sha(in_cfg),
                }
                inv_row = {
                    "case_id": cid,
                    "role": "sampling",
                    "profile": "baseline",
                    "split": split,
                    "family": family,
                    "top": top,
                    "platform": "nangate45",
                    "period_ps": 10000,
                    "core_utilization_target_pct": 40,
                    "pre_cutoff_failed": False,
                    "run_id": run_id,
                    "run_dir": f"{cid}/backend/{run_id}",
                    "sample_dir": f"{cid}/cutoff/generated",
                    "rtl_sha256": rtl_sha,
                    "sdc_sha256": _sha(in_sdc),
                    "config_mk_sha256": _sha(in_cfg),
                    "mapped_netlist_sha256": _sha(net_p),
                    "collateral_hashes": {"pdk_binding_sha256": _sha(pdk_p)},
                    "graph_hashes": {"floorplan": _sha(g_fp), "cts": _sha(g_cts)},
                    "report_hashes": {"ppa.json": _sha(ppa_p), "route.json": _sha(rt_p)},
                    "training_targets": {"route_fail": 0.0, "route_fail_valid": 1.0},
                }
                return plan_row, inv_row, rt_p

            p_c1, i_c1, rt_p1 = _mk_disk_case("c1", "RUN_UNIT_001", "fam_dev", "development", "u1")
            p_c2, i_c2, _ = _mk_disk_case("c2", "RUN_UNIT_002", "fam_hold", "holdout", "u2")

            plan_doc = {
                "matrix_sha256": "m" * 64,
                "floorplan_hook_sha256": "h" * 64,
                "cases": [p_c1, p_c2],
            }
            (plan_dir / "plan.json").write_text(json.dumps(plan_doc, indent=2), encoding="utf-8")

            def _make_inv(cases_list: list[dict]) -> dict:
                return {
                    "exported_before_class_balance_and_fitting": True,
                    "matrix_sha256": "m" * 64,
                    "floorplan_hook_sha256": "h" * 64,
                    "planned_sampling_cases": len(cases_list),
                    "executed_sampling_cases": len(cases_list),
                    "cases": json.loads(json.dumps(cases_list)),
                }

            inv_path = plan_dir / "release_inventory.json"
            inv_path.write_text(json.dumps(_make_inv([i_c1, i_c2]), indent=2), encoding="utf-8")

            ver = eval_mod.verify_release_inventory_digests(plan_dir, inv_path)
            self.assertTrue(ver["release_inventory_sha256_verified"])
            self.assertTrue(ver["plan_case_set_and_splits_verified"])
            self.assertEqual(ver["release_inventory_sha256"], _sha(inv_path))
            self.assertEqual(ver["verified_artifact_digest_counts"]["report_jsons"], 4)

            # 1. Tampering with `route.json` on disk MUST fail digest verification!
            orig_rt = rt_p1.read_bytes()
            rt_p1.write_bytes(orig_rt + b" ")
            with self.assertRaises(ValueError):
                eval_mod.verify_release_inventory_digests(plan_dir, inv_path)
            rt_p1.write_bytes(orig_rt)

            # 2. Round-4 Gap 2 Counterexample A: Flipping `holdout` -> `development` in `release_inventory.json`
            #    while all artifact hashes match MUST fail!
            bad_split = _make_inv([i_c1, {**i_c2, "split": "development"}])
            inv_path.write_text(json.dumps(bad_split, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                eval_mod.verify_release_inventory_digests(plan_dir, inv_path)

            # 3. Round-4 Gap 2 Counterexample B: Deleting one case (`2 -> 1`, analogous to `150 -> 149`)
            #    in `release_inventory.json` MUST fail!
            bad_deleted = _make_inv([i_c1])
            inv_path.write_text(json.dumps(bad_deleted, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                eval_mod.verify_release_inventory_digests(plan_dir, inv_path)

            # 4. Mutating `family` in `release_inventory.json` MUST fail!
            bad_fam = _make_inv([i_c1, {**i_c2, "family": "spoofed_fam"}])
            inv_path.write_text(json.dumps(bad_fam, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                eval_mod.verify_release_inventory_digests(plan_dir, inv_path)

            # 5. Spoofing `training_targets` in `release_inventory.json` to disagree with on-disk `route.json` MUST fail!
            bad_targ = _make_inv([{**i_c1, "training_targets": {"route_fail": 1.0, "route_fail_valid": 1.0}}, i_c2])
            inv_path.write_text(json.dumps(bad_targ, indent=2), encoding="utf-8")
            with self.assertRaises(ValueError):
                eval_mod.verify_release_inventory_digests(plan_dir, inv_path)

    def test_r3_p1_rtl_catalog_top_clock_scoping_and_lineage_grouping(self) -> None:
        cat_mod = _load_exp03_module("catalog_rtl_corpus.py")

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1. Submodule has two clocks (`clk_sub_a`, `clk_sub_b`), while TOP module has NO clock (combinational) ->
            #    MUST NOT inherit submodule clocks and MUST be excluded (`no_top_clock_excluded`)!
            sub_v = base / "sub.v"
            top_comb_v = base / "top_comb.v"
            sub_v.write_text(
                "module inner_fifo(input wire clk_sub_a, input wire clk_sub_b, input wire d, output wire q);\n"
                "  assign q = d;\nendmodule\n",
                encoding="utf-8",
            )
            top_comb_v.write_text(
                "module comb_top(input wire [7:0] a, b, output wire [7:0] y);\n"
                "  assign y = a ^ b;\nendmodule\n",
                encoding="utf-8",
            )
            info_comb = cat_mod.inspect_verilog_design([sub_v, top_comb_v], explicit_top="comb_top")
            self.assertEqual(info_comb["top_clock_candidates"], [])
            self.assertEqual(info_comb["submodule_only_clock_signals"], ["clk_sub_a", "clk_sub_b"])
            self.assertFalse(info_comb["single_top_clock_ready"])
            self.assertEqual(info_comb["clock_screening_status"], "no_top_clock_excluded")

            # 2. Multi-clock top module (`s_axis_clk`, `m_axis_clk`) -> MUST be excluded (`multi_clock_top_excluded`)!
            mclk_v = base / "async_bridge.v"
            mclk_v.write_text(
                "module async_bridge #(parameter W = 8) (\n"
                "  input wire s_axis_clk, m_axis_clk,\n"
                "  input wire [W-1:0] din,\n"
                "  output wire [W-1:0] dout\n"
                ");\n  assign dout = din;\nendmodule\n",
                encoding="utf-8",
            )
            info_mclk = cat_mod.inspect_verilog_design([mclk_v], explicit_top="async_bridge")
            self.assertEqual(info_mclk["top_clock_candidates"], ["s_axis_clk", "m_axis_clk"])
            self.assertFalse(info_mclk["single_top_clock_ready"])
            self.assertEqual(info_mclk["clock_screening_status"], "multi_clock_top_excluded")

            # 3. Single-clock top module with `clk_en` control port -> `clk` ONLY (`single_top_clock_ready=True`)!
            sclk_v = base / "sync_core.v"
            sclk_v.write_text(
                "module sync_core(input wire i_clk, input wire clk_en, input wire d, output reg q);\n"
                "  always @(posedge i_clk) if (clk_en) q <= d;\nendmodule\n",
                encoding="utf-8",
            )
            info_sclk = cat_mod.inspect_verilog_design([sclk_v], explicit_top="sync_core")
            self.assertEqual(info_sclk["top_clock_candidates"], ["i_clk"])
            self.assertTrue(info_sclk["single_top_clock_ready"])

            # 4. Same-origin variants (`ansiportlist` vs `ansiportlist_2`, `iccad2015_unit01_in1` vs `in2`,
            #    and `wb2axip_*` overlapping v1) MUST collapse to identical conservative lineages!
            self.assertEqual(
                cat_mod.infer_corpus_family_lineage("ansiportlist"),
                cat_mod.infer_corpus_family_lineage("ansiportlist_2"),
            )
            self.assertEqual(
                cat_mod.infer_corpus_family_lineage("iccad2015_unit01_in1"),
                cat_mod.infer_corpus_family_lineage("iccad2015_unit01_in2"),
            )
            wb_lin = cat_mod.infer_corpus_family_lineage("wb2axip_axildouble")
            self.assertIn(wb_lin, cat_mod._PILOT_V1_LINEAGES)

    def test_r4_v2_draft_matrix_9_lineages_and_stage_yield_accounting(self) -> None:
        prep_mod = _load_exp03_module("prepare_matrix.py")
        pilot_mod = _load_exp03_module("run_stage3_pilot.py")
        draft_path = REPO_ROOT / "experiments" / "exp03_stage3_early_stop_triage" / "matrix.v2_ng45_sky130hd_probe.draft.json"
        self.assertTrue(draft_path.is_file())
        draft = json.loads(draft_path.read_text(encoding="utf-8"))
        self.assertEqual(draft["status"], "draft_probe_not_frozen")

        sampled = [d for d in draft["designs"] if d["split"] != "infrastructure"]
        self.assertEqual(len(sampled), 10)
        distinct_fams = {d["family"] for d in sampled}
        # 10 designs grouped conservatively into 9 lineage families (`arm_core` + `koios_gemm_layer` share `vtr_flow_benchmarks`)
        self.assertEqual(len(distinct_fams), 9)
        by_src = {d["source"]: d for d in sampled}
        self.assertEqual(by_src["arm_core"]["family"], "vtr_flow_benchmarks")
        self.assertEqual(by_src["koios_gemm_layer"]["family"], "vtr_flow_benchmarks")
        self.assertEqual(by_src["arm_core"]["split"], by_src["koios_gemm_layer"]["split"])

        # Dry-run plan generation if `/data1/zhangdy/RTL` corpus is mounted locally
        if Path(draft["source_root"]).is_dir():
            with tempfile.TemporaryDirectory() as tmp:
                out_p = Path(tmp) / "v2_dryrun_plan"
                summary = prep_mod.plan(out_p, None, matrix_path=draft_path)
                self.assertEqual(summary["counts_by_role"]["infrastructure"], 2)
                self.assertEqual(summary["counts_by_role"]["place_reference"], 20)
                self.assertEqual(summary["counts_by_role"]["sampling"], 60)
                initial_plan = json.loads((out_p / "plan.json").read_text())
                refs = {}
                for row in initial_plan["cases"]:
                    if row["role"] != "place_reference":
                        continue
                    refs[row["case_id"]] = {
                        "stage": "3_place",
                        "rtl_sha256": row["rtl_sha256"],
                        "sdc_sha256": row["sdc_sha256"],
                        "endpoints_total": 1,
                        "unconstrained_endpoints": 0,
                        "clock_count": 1,
                        "run_id": f"test_{row['case_id']}",
                        "place_odb_sha256": "a" * 64,
                        "pdk_binding_sha256": "b" * 64,
                        "sta_report_sha256": "c" * 64,
                        "worst_setup_slack_ps": row["period_ps"] // 2,
                    }
                receipt_path = Path(tmp) / "references.json"
                receipt_path.write_text(json.dumps({
                    "matrix_sha256": initial_plan["matrix_sha256"],
                    "floorplan_hook_sha256": initial_plan["floorplan_hook_sha256"],
                    "references": refs,
                }))
                scan_dir = Path(tmp) / "v2_scan"
                summary = prep_mod.plan(scan_dir, receipt_path, matrix_path=draft_path)
                self.assertEqual(summary["counts_by_config_status"], {"materialized": 82})
                scan = json.loads((scan_dir / "plan.json").read_text())
                for ref_id in refs:
                    pair = [r for r in scan["cases"] if r.get("reference_case_id") == ref_id]
                    self.assertEqual(len({r["period_ps"] for r in pair}), 1)
                    self.assertEqual(len({r["sdc_sha256"] for r in pair}), 1)
                    self.assertEqual({r["core_utilization_pct"] for r in pair}, {40, 68, 80})
                with self.assertRaisesRegex(ValueError, "Matrix SHA256"):
                    pilot_mod._load_matrix_for_plan(scan, prep_mod.MATRIX_PATH)

        # Verify stage-level failure-yield accounting separates `place`, `grt`, `drt` residual & `drt` timeout
        syn_cases = [
            {"platform": "nangate45", "profile": "baseline", "pre_cutoff_failed": True, "error": "missing post-route report"},
            {"platform": "nangate45", "profile": "floorplan_extreme_util", "pre_cutoff_failed": True, "pre_cutoff_fail_stage": "place"},
            {"platform": "nangate45", "profile": "floorplan_high_util", "pre_cutoff_failed": False, "outcome": {"cts_state": "clean", "grt_state": "fail", "route_state": "not_reached"}, "training_targets": {"route_fail": 0.0, "route_fail_valid": 0.0}},
            {"platform": "sky130hd", "profile": "floorplan_high_util", "pre_cutoff_failed": False, "outcome": {"cts_state": "clean", "grt_state": "clean", "route_state": "fail"}, "training_targets": {"route_fail": 1.0, "route_fail_valid": 1.0, "route_timeout": 0.0}},
            {"platform": "sky130hd", "profile": "floorplan_extreme_util", "pre_cutoff_failed": False, "outcome": {"cts_state": "clean", "grt_state": "clean", "route_state": "timeout"}, "training_targets": {"route_fail": 1.0, "route_fail_valid": 1.0, "route_timeout": 1.0}},
            {"platform": "nangate45", "profile": "baseline", "pre_cutoff_failed": False, "outcome": {"cts_state": "clean", "grt_state": "clean", "route_state": "clean"}, "training_targets": {"route_fail": 0.0, "route_fail_valid": 1.0, "route_timeout": 0.0}},
        ]
        y = pilot_mod.summarize_stage_failure_yield(syn_cases)
        self.assertEqual(y["valid_drt_positive_yield_count"], 2)
        self.assertEqual(y["valid_drt_negative_yield_count"], 1)
        self.assertEqual(y["pre_drt_choked_count"], 2)
        self.assertEqual(y["overall"]["execution_error_unclassified"], 1)
        self.assertEqual(y["overall"]["pre_cutoff_place_fail"], 1)
        self.assertEqual(y["overall"]["post_place_grt_fail"], 1)
        self.assertEqual(y["overall"]["drt_residual_violations_fail"], 1)
        self.assertEqual(y["overall"]["drt_qualified_timeout_fail"], 1)
        self.assertEqual(y["overall"]["drt_route_clean"], 1)


if __name__ == "__main__":
    unittest.main()
