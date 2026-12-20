"""Run stage-graph triage on a live cutoff while calibration is in observation mode."""

from dataclasses import asdict
import math
from pathlib import Path
import shutil
import time

import torch

from ..core.utils import require, sha256_file, write_json
from ..models.teacher_student import build_teacher_student_pair
from ..pdk.extractor import load_and_verify_sample_pdk_binding
from ..pdk.tensor_transform import CrossPDKTensorTransform
from ..triage.placement_sta import compare_cutoff_timing, read_placement_sta
from ..triage.policy import StageRiskAssessment, TriageAction, decide_stage3_triage


class PlacementObserver:
    """Persist the suggested action before CTS, then continue to measure the trajectory."""

    def __init__(self, checkpoint_dir: Path, calibration_report: Path, receipt_path: Path,
                 backend_root: Path | None = None):
        self.checkpoint_dir = checkpoint_dir
        self.calibration_report = calibration_report
        self.receipt_path = receipt_path
        self.backend_root = backend_root

    def __call__(self, bundle):
        started = time.monotonic()
        require(bundle.cutoff_stage == "place", "triage requires a placement cutoff")
        teacher_ckpt = self.checkpoint_dir / "teacher.pt"
        student_ckpt = self.checkpoint_dir / "student.pt"
        t = torch.load(teacher_ckpt, map_location="cpu", weights_only=True)
        s = torch.load(student_ckpt, map_location="cpu", weights_only=True)
        require(t["model_cfg"] == s["model_cfg"], "Teacher and Student settings differ")
        teacher, student = build_teacher_student_pair(t["model_cfg"])
        teacher.load_state_dict(t["state_dict"])
        student.load_state_dict(s["state_dict"])
        anchor, binding = load_and_verify_sample_pdk_binding(bundle.sample_dir, verify_on_disk_files=True)
        placement = None
        if self.backend_root is not None:
            placement = read_placement_sta(
                self.backend_root / bundle.run_id / "logs" / "3_5_place_dp.json",
                run_id=bundle.run_id, time_unit_ns=binding.time_unit_ns_scale,
            )
        with torch.inference_mode():
            predictions = {}
            for stage, model in (("floorplan", student), ("cts", teacher)):
                transform = CrossPDKTensorTransform(anchor, expected_stage=stage, allow_unlabeled=True)
                result = model.eval()(transform(bundle.stage_graphs[stage]))
                predictions[stage] = {
                    "risk": result.route_risk_prob.item(),
                    "setup_slack_fo4": result.wns_fo4.item(),
                }
        assessment = StageRiskAssessment(
            r_topo=predictions["floorplan"]["risk"],
            r_place=predictions["cts"]["risk"],
            pred_slack_fo4=predictions["cts"]["setup_slack_fo4"],
            pred_topo_slack_fo4=predictions["floorplan"]["setup_slack_fo4"],
            backend_attempts_used=0,
        )
        suggestion = decide_stage3_triage(assessment)
        snapshots = self.receipt_path.parent / "placement_inputs"
        snapshots.mkdir()
        graph_hashes = {}
        for stage, path in bundle.stage_pt_paths.items():
            snapshot = snapshots / f"{stage}.pt"
            shutil.copy2(path, snapshot)
            graph_hashes[stage] = sha256_file(snapshot)
        write_json(self.receipt_path, {
            "run_id": bundle.run_id,
            "source": "PREDICTED",
            "mode": "observation_only",
            "uncertainty": "unavailable",
            "applied_action": TriageAction.CONTINUE_TO_SIGNOFF.value,
            "diagnostic_uncalibrated_suggestion": {
                **asdict(suggestion),
                "stage_belief_shift": suggestion.stage_belief_shift
                if math.isfinite(suggestion.stage_belief_shift) else None,
            },
            "predictions": {
                stage: {k: v if math.isfinite(v) else None for k, v in prediction.items()}
                for stage, prediction in predictions.items()
            },
            "checkpoint_sha256": {"teacher": sha256_file(teacher_ckpt), "student": sha256_file(student_ckpt)},
            "graph_sha256": graph_hashes,
            "calibration_report_sha256": sha256_file(self.calibration_report),
            "placement_sta": placement,
            "timing_comparison": (
                compare_cutoff_timing(placement, teacher_slack_ns=predictions["cts"]["setup_slack_fo4"] * anchor.fo4_delay_ns)
                if placement is not None else None
            ),
            "elapsed_s": time.monotonic() - started,
        })
