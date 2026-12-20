"""Unit tests for CrossR2G core contracts (PDK normalization, Triage, Distilled Funnel, Verified Ledger)."""
from __future__ import annotations

import unittest

from cross_r2g.adapters import BoundPaths
from cross_r2g.data.report_outcomes import CheckState, SignoffOutcomeRecord, StrictSignoffVerdict
from cross_r2g.models import FunnelCandidatePrediction, rank_distilled_funnel
from cross_r2g.orchestrator import EquivalenceProofReceipt, FlowCostLedger, SignoffAttestation
from cross_r2g.pdk import DEFAULT_APPROX_ANCHORS
from cross_r2g.triage import StageRiskAssessment, TriageAction, TriageThresholds, decide_stage3_triage


class TestCrossR2GContracts(unittest.TestCase):
    def test_internal_assets_exist(self) -> None:
        paths = BoundPaths.load()
        checks = paths.check_entrypoints()
        for name, info in checks.items():
            if name.startswith("internal_"):
                self.assertTrue(info["exists"], f"Missing internal asset {name}: {info['path']}")

    def test_external_agent_r2g_bindings(self) -> None:
        paths = BoundPaths.load()
        if not paths.agent_r2g_root.is_dir():
            self.skipTest("external agent-r2g checkout not configured in paths.local.json")
        checks = paths.check_entrypoints()
        for name, info in checks.items():
            if not name.startswith("internal_"):
                self.assertTrue(info["exists"], f"Missing upstream entrypoint {name}: {info['path']}")

    def test_cross_pdk_dimensionless_scaling(self) -> None:
        n45 = DEFAULT_APPROX_ANCHORS["nangate45"]
        a7 = DEFAULT_APPROX_ANCHORS["asap7"]
        m_n45 = n45.normalize_scalar_metrics(area_um2=10.0 * n45.inv1_area_um2, slack_ns=2.0 * n45.fo4_delay_ns)
        m_a7 = a7.normalize_scalar_metrics(area_um2=10.0 * a7.inv1_area_um2, slack_ns=2.0 * a7.fo4_delay_ns)
        self.assertAlmostEqual(m_n45["area_ge"], 10.0)
        self.assertAlmostEqual(m_a7["area_ge"], 10.0)
        self.assertAlmostEqual(m_n45["slack_fo4"], 2.0)
        self.assertAlmostEqual(m_a7["slack_fo4"], 2.0)
        self.assertEqual(len(n45.conditioning_vector()), 6)
        self.assertEqual(len(a7.conditioning_vector()), 6)

    def test_stage3_counterfactual_triage(self) -> None:
        cfg = TriageThresholds()
        d_clean = decide_stage3_triage(StageRiskAssessment(0.15, 0.20, 1.5, 0), cfg)
        self.assertEqual(d_clean.action, TriageAction.CONTINUE_TO_SIGNOFF)

        d_layout = decide_stage3_triage(StageRiskAssessment(0.22, 0.78, -1.2, 0), cfg)
        self.assertEqual(d_layout.action, TriageAction.BACKEND_REPAIR_L1_L2)
        self.assertGreater(d_layout.stage_belief_shift, 0.5)

        d_topo = decide_stage3_triage(StageRiskAssessment(0.75, 0.82, -4.0, 0), cfg)
        self.assertEqual(d_topo.action, TriageAction.ESCALATE_RTL_REWRITE_L3)

        d_exhausted = decide_stage3_triage(StageRiskAssessment(0.35, 0.60, -0.8, 2), cfg)
        self.assertEqual(d_exhausted.action, TriageAction.ESCALATE_RTL_REWRITE_L3)

    def test_stage3_risk_decrease_with_positive_slack_does_not_trigger_backend_repair(self) -> None:
        # Replay the placement receipt of the matched mul8 development case.
        result = decide_stage3_triage(StageRiskAssessment(
            r_topo=0.3407726287841797, r_place=0.3054971396923065,
            pred_slack_fo4=4.0045952796936035, pred_topo_slack_fo4=4.062918186187744,
            backend_attempts_used=0,
        ))
        self.assertLess(result.stage_belief_shift, 0)
        self.assertEqual(result.action, TriageAction.CONTINUE_TO_SIGNOFF)

        mild_deficit = decide_stage3_triage(StageRiskAssessment(0.22, 0.24, -0.4, 0))
        severe_deficit = decide_stage3_triage(StageRiskAssessment(0.22, 0.24, -2.0, 0))
        self.assertEqual(mild_deficit.action, TriageAction.BACKEND_REPAIR_L1_L2)
        self.assertEqual(severe_deficit.action, TriageAction.CONTINUE_TO_SIGNOFF)

    def test_distilled_funnel_dedup_and_inflation_screening(self) -> None:
        cands = [
            FunnelCandidatePrediction("c1", "h1", "wl_a", pred_route_risk=0.20, pred_area_inflation_ratio=1.35, synth_area_ge=90.0, pred_slack_fo4=3.0),
            FunnelCandidatePrediction("c1_dup", "h2", "wl_a", pred_route_risk=0.20, pred_area_inflation_ratio=1.35, synth_area_ge=90.0, pred_slack_fo4=3.0),
            FunnelCandidatePrediction("c2", "h3", "wl_b", pred_route_risk=0.15, pred_area_inflation_ratio=1.10, synth_area_ge=95.0, pred_slack_fo4=2.5),
        ]
        winners = rank_distilled_funnel(cands, max_final_area_ge=110.0, top_k=1)
        self.assertEqual(len(winners), 1)
        self.assertEqual(winners[0].candidate_id, "c2")

    def test_cost_ledger_accounting(self) -> None:
        h_rtl0 = "1" * 64
        h_rtl1 = "2" * 64
        h_sdc = "3" * 64
        h_cfg = "4" * 64
        h_net = "5" * 64
        h_prf = "6" * 64
        h_spef = "7" * 64
        h_def = "8" * 64
        h_gds = "9" * 64

        ledger = FlowCostLedger("alu32", "sky130hd", frozen_rtl_sha256=h_rtl0, frozen_sdc_sha256=h_sdc)
        ledger.record_place_early_stop(18.0, "backend_repair_l1_l2")
        ledger.record_synth_probe(2.5, "student_funnel_k4")
        ledger.record_equivalence_check(1.2, proven=True, candidate_id="cand_1")

        clean_outcome = SignoffOutcomeRecord(
            orfs_complete=True,
            orfs_fail_stage=None,
            route_state=CheckState.CLEAN,
            route_total_violations=0,
            route_exit_code=0,
            rcx_state=CheckState.CLEAN,
            spef_sha256=h_spef,
            drc_state=CheckState.CLEAN,
            drc_total_violations=0,
            drc_deck_sha256="a" * 64,
            lvs_state=CheckState.CLEAN,
            lvs_mismatch_count=0,
            lvs_rule_sha256="b" * 64,
            timing_state=CheckState.CLEAN,
            setup_wns_ns=0.25,
            setup_tns_ns=0.0,
            hold_wns_ns=0.08,
            hold_tns_ns=0.0,
            drv_violations=0,
            endpoints_total=32,
            unconstrained_endpoints=0,
            routed_stdcell_area_um2=410.0,
            upstream_gate_status="pass",
            provenance_bound=True,
            run_tag="RUN_TEST",
            def_sha256=h_def,
            gds_sha256=h_gds,
            strict_verdict=StrictSignoffVerdict.STRICT_PASS,
            blockers=(),
            caveats=(),
        )
        # Bare `equivalence_proven=True` without `equivalence_receipt` MUST be rejected
        bad_ok, bad_reasons = SignoffAttestation(
            outcome=clean_outcome,
            parent_rtl_sha256=h_rtl0,
            candidate_rtl_sha256=h_rtl1,
            frozen_sdc_sha256=h_sdc,
            run_sdc_sha256=h_sdc,
            config_mk_sha256=h_cfg,
            synth_netlist_sha256=h_net,
            equivalence_proven=True,
            endpoint_coverage_ratio=1.0,
        ).verify_strict_closure()
        self.assertFalse(bad_ok)
        self.assertIn("equivalence_receipt_missing", bad_reasons)

        ok, reasons = ledger.record_verified_signoff(
            95.0,
            SignoffAttestation(
                outcome=clean_outcome,
                parent_rtl_sha256=h_rtl0,
                candidate_rtl_sha256=h_rtl1,
                frozen_sdc_sha256=h_sdc,
                run_sdc_sha256=h_sdc,
                config_mk_sha256=h_cfg,
                synth_netlist_sha256=h_net,
                equivalence_receipt=EquivalenceProofReceipt(
                    proven=True,
                    method="yosys_miter_sat",
                    reference_rtl_sha256=h_rtl0,
                    candidate_rtl_sha256=h_rtl1,
                    verified_netlist_sha256=h_net,
                    proof_artifact_sha256=h_prf,
                ),
                endpoint_coverage_ratio=1.0,
            ),
        )
        self.assertTrue(ok, reasons)
        self.assertEqual(ledger.place_early_stops, 1)
        self.assertEqual(ledger.full_route_signoff_runs, 1)
        self.assertTrue(ledger.strict_signed_off)


if __name__ == "__main__":
    unittest.main()
