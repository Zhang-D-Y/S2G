"""Guard the boundary between a cutoff decision and signoff evidence."""

from pathlib import Path
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    from cross_r2g.adapters.signoff_harness import (
        StagedFlowEarlyStop, SubstageExecutionRecord, execute_staged_orfs_and_backfill,
    )
    from cross_r2g.orchestrator.closure_loop import PlacementObserver
except ModuleNotFoundError as exc:
    if exc.name not in {"torch", "torch_geometric"}:
        raise
    HAS_GRAPH = False
else:
    HAS_GRAPH = True

from cross_r2g.core.utils import read_json, sha256_file
from cross_r2g.orchestrator.ledger import FlowCostLedger
from cross_r2g.triage.policy import TriageAction


@unittest.skipUnless(HAS_GRAPH, "graph dependencies required")
class TestClosureCutoff(unittest.TestCase):
    def test_stop_before_cts_never_records_signoff(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rtl, sdc = root / "candidate.v", root / "constraint.sdc"
            rtl.write_text("module top; endmodule\n")
            sdc.write_text("# test SDC\n")
            bundle = object()
            ledger = FlowCostLedger("top", "nangate45")
            bound = Mock()
            bound.resolve_pinned_tools.return_value = {"ORFS_ROOT": str(root)}

            def bounded_stage(*, substage, **kwargs):
                self.assertIn(substage, {"synth", "floorplan", "place"})
                return SubstageExecutionRecord(substage, 0, 0.1, None, False, False, "completed", "", "")

            harness = "cross_r2g.adapters.signoff_harness"
            stop = Mock(return_value=TriageAction.ESCALATE_RTL_REWRITE_L3.value)
            with (
                patch(f"{harness}._build_pinned_env", return_value={}),
                patch(f"{harness}._run_bounded_substage", side_effect=bounded_stage) as run_stage,
                patch(f"{harness}._sync_orfs_tree_to_run_dir"),
                patch(f"{harness}.export_cutoff_feature_graphs", return_value=bundle),
                patch(f"{harness}.backfill_post_route_labels") as backfill,
            ):
                result = execute_staged_orfs_and_backfill(
                    project_dir=root, out_bundle_dir=root / "cutoff", platform="nangate45",
                    design_name="top", flow_variant="test", frozen_parent_rtl_files=[rtl],
                    frozen_sdc_path=sdc, ledger=ledger, bound_paths=bound, on_place_cutoff=stop,
                )

            self.assertIsInstance(result, StagedFlowEarlyStop)
            self.assertEqual(run_stage.call_count, 3)
            stop.assert_called_once_with(bundle)
            backfill.assert_not_called()
            self.assertEqual(ledger.place_early_stops, 1)
            self.assertEqual(ledger.full_route_signoff_runs, 0)
            self.assertFalse(ledger.strict_signed_off)
            self.assertEqual(read_json(result.run_dir / "early_stop.json")["run_id"], result.run_id)

    def test_observation_persists_cutoff_and_continues_despite_rewrite_suggestion(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "checkpoint"
            ckpt.mkdir()
            for name in ("teacher.pt", "student.pt"):
                (ckpt / name).write_text(name)
            calibration = root / "calibration.json"
            calibration.write_text('{"operating_mode": "observation_mode"}')
            floorplan, cts = root / "f.pt", root / "c.pt"
            floorplan.write_text("cutoff topology")
            cts.write_text("cutoff physical")
            bundle = SimpleNamespace(
                cutoff_stage="place", run_id="r", sample_dir=root, stage_graphs={"floorplan": 1, "cts": 2},
                stage_pt_paths={"floorplan": floorplan, "cts": cts},
            )
            backend = root / "backend"
            sta_path = backend / bundle.run_id / "logs" / "3_5_place_dp.json"
            sta_path.parent.mkdir(parents=True)
            sta_path.write_text(json.dumps({
                "detailedplace__timing__setup__ws": 0.1,
                "detailedplace__timing__setup__tns": 0,
                "detailedplace__timing__drv__setup_violation_count": 0,
            }))

            def mock_model(risk):
                model = Mock()
                model.eval.return_value = model
                model.return_value = SimpleNamespace(
                    route_risk_prob=Mock(item=Mock(return_value=risk)),
                    wns_fo4=Mock(item=Mock(return_value=-2.0)),
                )
                return model

            loop = "cross_r2g.orchestrator.closure_loop"
            receipt_path = root / "decision.json"
            observe = PlacementObserver(ckpt, calibration, receipt_path, backend_root=backend)
            with (
                patch(f"{loop}.torch.load", return_value={"model_cfg": {}, "state_dict": {}}),
                patch(f"{loop}.build_teacher_student_pair", return_value=(mock_model(0.8), mock_model(0.9))),
                patch(f"{loop}.load_and_verify_sample_pdk_binding", return_value=(
                    SimpleNamespace(fo4_delay_ns=0.02), SimpleNamespace(time_unit_ns_scale=1.0),
                )),
                patch(f"{loop}.CrossPDKTensorTransform", return_value=lambda x: x),
            ):
                self.assertIsNone(observe(bundle))
            receipt = read_json(receipt_path)
            self.assertEqual(receipt["applied_action"], TriageAction.CONTINUE_TO_SIGNOFF.value)
            self.assertEqual(receipt["diagnostic_uncalibrated_suggestion"]["action"],
                             TriageAction.ESCALATE_RTL_REWRITE_L3.value)
            self.assertEqual(receipt["placement_sta"]["sha256"], sha256_file(sta_path))
            self.assertEqual(receipt["timing_comparison"]["placement_signal"], "no_setup_violation_signal")
            self.assertEqual(receipt["timing_comparison"]["teacher_signal"], "setup_violation_signal")
            cts.write_text("subsequent label backfill")
            self.assertEqual(receipt["graph_sha256"]["cts"], sha256_file(root / "placement_inputs" / "cts.pt"))
            self.assertNotEqual(receipt["graph_sha256"]["cts"], sha256_file(cts))
