"""Integration tests for four-stage dataset splitting, FiLM GNN models, and distillation loss."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    import torch
    from torch.utils.data import DataLoader
    from cross_r2g.adapters.workspace_paths import BoundPaths
    from cross_r2g.data import (
        CheckState,
        CrossPDKTransferRegime,
        FourStageSampleRecord,
        PairedStageDataset,
        SignoffOutcomeRecord,
        StrictSignoffVerdict,
        collate_paired_stages,
        discover_four_stage_samples,
        infer_design_family,
        split_by_design_family,
        split_leave_one_pdk_out,
    )
    from cross_r2g.models import (
        ResidualFiLMLayer,
        build_teacher_student_pair,
        compute_distillation_loss,
        compute_supervised_loss,
        predict_funnel_candidates,
        rank_distilled_funnel,
    )
    HAS_TORCH_PYG = True
except ImportError:
    HAS_TORCH_PYG = False


def _dummy_outcome() -> "SignoffOutcomeRecord":
    return SignoffOutcomeRecord(
        orfs_complete=True,
        orfs_fail_stage=None,
        route_state=CheckState.CLEAN,
        route_total_violations=0,
        route_exit_code=0,
        rcx_state=CheckState.CLEAN,
        spef_sha256="1" * 64,
        drc_state=CheckState.CLEAN,
        drc_total_violations=0,
        drc_deck_sha256="2" * 64,
        lvs_state=CheckState.CLEAN,
        lvs_mismatch_count=0,
        lvs_rule_sha256="3" * 64,
        timing_state=CheckState.CLEAN,
        setup_wns_ns=0.2,
        setup_tns_ns=0.0,
        hold_wns_ns=0.05,
        hold_tns_ns=0.0,
        drv_violations=0,
        endpoints_total=16,
        unconstrained_endpoints=0,
        routed_stdcell_area_um2=100.0,
        upstream_gate_status="pass",
        provenance_bound=True,
        run_tag="RUN_0",
        def_sha256="4" * 64,
        gds_sha256="5" * 64,
        strict_verdict=StrictSignoffVerdict.STRICT_PASS,
        blockers=(),
        caveats=(),
    )


@unittest.skipUnless(HAS_TORCH_PYG, "Requires PyTorch and PyTorch Geometric (r2g-graph env)")
class TestStageDatasetAndDistill(unittest.TestCase):
    def test_design_family_and_lopo_split_isolation(self) -> None:
        self.assertEqual(infer_design_family("riscv_alu32__run04"), "riscv_alu32")
        self.assertEqual(infer_design_family("riscv_alu32_cand07"), "riscv_alu32")

        dummy_recs = []
        for pdk in ("nangate45", "sky130hd", "asap7"):
            for fam_idx in range(5):
                for var_idx in range(2):
                    dname = f"mod_{fam_idx}_cand{var_idx}"
                    fam = infer_design_family(dname)
                    parent_sha = f"{fam_idx + 1}" * 64
                    sdc_sha = "a" * 64
                    dummy_recs.append(
                        FourStageSampleRecord(
                            sample_id=f"{pdk}:{dname}",
                            design_name=dname,
                            top_module=f"mod_{fam_idx}",
                            design_family=fam,
                            platform=pdk,
                            pool_group_id=f"{pdk}:rtl_{parent_sha[:12]}:sdc_{sdc_sha[:12]}",
                            parent_rtl_sha256=parent_sha,
                            candidate_rtl_sha256=f"{var_idx + 1}" * 64,
                            frozen_sdc_sha256=sdc_sha,
                            label_tier="full_post_route_spef",
                            sample_dir=Path(f"/tmp/{pdk}/{dname}"),
                            config_mk_path=None,
                            sdc_path=None,
                            pdk_binding_path=None,
                            stage_pt_paths={},
                            stage_image_paths={},
                            outcome=_dummy_outcome(),
                            graph_targets={},
                            node_counts={},
                            validation_passed=True,
                        )
                    )

        fam_splits = split_by_design_family(dummy_recs, ratios=(0.6, 0.2, 0.2), seed=7)
        tr_f = {r.design_family for r in fam_splits["train"]}
        va_f = {r.design_family for r in fam_splits["val"]}
        te_f = {r.design_family for r in fam_splits["test"]}
        self.assertEqual(len(tr_f & va_f), 0)
        self.assertEqual(len(tr_f & te_f), 0)
        self.assertEqual(len(va_f & te_f), 0)

        # Paired 5-family benchmark across all 3 PDKs MUST still yield ZERO family overlap!
        lopo0 = split_leave_one_pdk_out(
            dummy_recs,
            "asap7",
            regime=CrossPDKTransferRegime.UNSEEN_DESIGN_UNSEEN_PDK,
            few_shot_k_families=0,
            seed=7,
        )
        self.assertTrue(all(r.platform != "asap7" for r in lopo0["train"]))
        self.assertTrue(all(r.platform == "asap7" for r in lopo0["test"]))
        seen_fams_0 = {r.design_family for r in lopo0["train"]} | {r.design_family for r in lopo0["val"]}
        test_fams_0 = {r.design_family for r in lopo0["test"]}
        self.assertEqual(len(seen_fams_0 & test_fams_0), 0)

        # 1-family Few-Shot adaptation: test families on asap7 must NOT appear in train or val
        lopo1 = split_leave_one_pdk_out(
            dummy_recs,
            "asap7",
            regime=CrossPDKTransferRegime.UNSEEN_DESIGN_UNSEEN_PDK,
            few_shot_k_families=1,
            seed=7,
        )
        test_fams_1 = {r.design_family for r in lopo1["test"]}
        seen_fams_1 = {r.design_family for r in lopo1["train"]} | {r.design_family for r in lopo1["val"]}
        self.assertEqual(len(test_fams_1 & seen_fams_1), 0)

    def test_residual_film_zero_init_identity(self) -> None:
        film = ResidualFiLMLayer(hidden_dim=16, cond_dim=6, node_types=("gate",))
        x = {"gate": torch.randn(5, 16)}
        b = {"gate": torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)}
        z1 = torch.randn(2, 6)
        z2 = torch.randn(2, 6) * 10.0
        out1 = film(x, b, z1)["gate"]
        out2 = film(x, b, z2)["gate"]
        self.assertTrue(torch.allclose(out1, out2, atol=1e-6))

    def test_live_10designs_paired_batch_and_distill_step(self) -> None:
        bound = BoundPaths.load()
        recs = discover_four_stage_samples(bound.dataset_roots)
        if not recs:
            self.skipTest("No local four-stage dataset unpacked under data/")

        self.assertGreaterEqual(len(recs), 2)
        ds = PairedStageDataset(recs[:3])
        loader = DataLoader(ds, batch_size=3, shuffle=False, collate_fn=collate_paired_stages)
        batch = next(iter(loader))
        self.assertEqual(batch.batch_size, 3)

        teacher, student = build_teacher_student_pair(
            {"hidden_dim": 32, "num_layers": 2, "dropout": 0.0, "use_film": True, "image_in_channels": 5}
        )
        fake_imgs = torch.randn(3, 5, 16, 16)
        out_t = teacher(batch.teacher, stage_images=fake_imgs)
        loss_t, _ = compute_supervised_loss(out_t, batch.teacher, pool_group_ids=batch.pool_group_ids)
        self.assertTrue(torch.isfinite(loss_t).item())
        loss_t.backward()

        out_s = student(batch.student)
        loss_s, m_s = compute_distillation_loss(
            out_s, out_t, batch.student, pool_group_ids=batch.pool_group_ids
        )
        self.assertTrue(torch.isfinite(loss_s).item())
        self.assertIn("loss_feat_align", m_s)
        loss_s.backward()

        cand_preds = predict_funnel_candidates(
            student,
            [
                {
                    "candidate_id": f"cand_{i}",
                    "rtl_hash": f"h_{i}",
                    "mapped_wl_fingerprint": f"wl_{i}",
                    "floorplan_graph": ds[i]["student"],
                }
                for i in range(3)
            ],
        )
        winners = rank_distilled_funnel(cand_preds, max_route_risk=1.0, top_k=1)
        self.assertEqual(len(winners), 1)

    def test_clock_anchored_slack_and_wide_fo4_targets(self) -> None:
        ng45_samples = Path("/data1/zhangdy/CrossR2G/data/raw/r2g_ng45_1000_v2/samples")
        if not ng45_samples.is_dir():
            self.skipTest("r2g_ng45_1000_v2 not present")
        sample_dirs = sorted(p for p in ng45_samples.iterdir() if p.is_dir())[:2]
        recs = discover_four_stage_samples(sample_dirs)
        self.assertEqual(len(recs), 2)
        ds = PairedStageDataset(recs)
        loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_paired_stages)
        batch = next(iter(loader))

        # Verify 12ns (>200 FO4) slack targets are preserved without truncation at +200 FO4
        self.assertTrue((batch.student["graph_y"][:, 2] > 250.0).any().item())
        self.assertTrue((batch.student["clk_period_fo4"] > 500.0).all().item())

        teacher, student = build_teacher_student_pair(
            {
                "hidden_dim": 32,
                "num_layers": 2,
                "dropout": 0.0,
                "use_film": True,
                "clock_anchored_slack": True,
            }
        )
        teacher.eval()
        student.eval()
        out_t = teacher(batch.teacher)
        out_s = student(batch.student)
        loss_s, _ = compute_distillation_loss(out_s, out_t, batch.student, pool_group_ids=batch.pool_group_ids)
        self.assertTrue(torch.isfinite(loss_s).item())

        # Shifting clk_period_fo4 by -250 FO4 shifts predicted pin/iopin slacks by -250 FO4
        shifted = batch.student.clone()
        shifted["clk_period_fo4"] = batch.student["clk_period_fo4"] - 250.0
        out_s_shifted = student(shifted)
        if out_s.iopin_setup_slack_fo4.numel() > 0:
            diff_iop = (out_s_shifted.iopin_setup_slack_fo4 - out_s.iopin_setup_slack_fo4) + 250.0
            self.assertTrue(torch.allclose(diff_iop, torch.zeros_like(diff_iop), atol=1e-4))


if __name__ == "__main__":
    unittest.main()
