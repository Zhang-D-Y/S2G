"""Observation-mode timing control from the detailed-placement ORFS report."""

import json
import math
from pathlib import Path

from ..core.utils import sha256_file


def finite_slack(value):
    """Reject absent values and the unconstrained OpenSTA sentinel."""
    return type(value) in (int, float) and math.isfinite(value) and abs(value) < 1e20


def read_placement_sta(path: Path, *, run_id: str, time_unit_ns: float) -> dict:
    if path.name != "3_5_place_dp.json":
        raise ValueError("Expected the detailed-placement metrics report")
    receipt = {
        "source": "MEASURED", "stage": "3_place", "run_id": run_id, "path": str(path),
        "sha256": None, "setup_slack_ns": None, "setup_tns_ns": None, "setup_violations": None,
        "status": "unavailable",
    }
    if not path.is_file():
        return receipt
    receipt["sha256"] = sha256_file(path)
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return receipt
    if not isinstance(raw, dict) or not finite_slack(time_unit_ns) or time_unit_ns <= 0:
        return receipt
    ws = raw.get("detailedplace__timing__setup__ws")
    tns = raw.get("detailedplace__timing__setup__tns")
    count = raw.get("detailedplace__timing__drv__setup_violation_count")
    if not finite_slack(ws) or not finite_slack(tns) or type(count) is not int or count < 0:
        return receipt
    if (ws < 0 and (count == 0 or tns >= 0)) or (ws >= 0 and (count or tns < 0)):
        return receipt
    receipt.update(status="valid", setup_slack_ns=ws * time_unit_ns, setup_tns_ns=tns * time_unit_ns,
                   setup_violations=count)
    return receipt


def timing_signal(setup_slack_ns) -> str:
    if not finite_slack(setup_slack_ns):
        return "unavailable"
    return "setup_violation_signal" if setup_slack_ns < 0 else "no_setup_violation_signal"


def compare_cutoff_timing(placement: dict, *, teacher_slack_ns, synth_slack_ns=None) -> dict:
    """Read the timing signs independently, with an optional synthesis-to-place contrast."""
    measured_signal = timing_signal(placement["setup_slack_ns"])
    synth_signal = timing_signal(synth_slack_ns)
    when_observed = "no_placement_timing_issue"
    if measured_signal == "unavailable":
        when_observed = "placement_evidence_unavailable"
    elif measured_signal == "setup_violation_signal":
        when_observed = {
            "setup_violation_signal": "timing_deficit_seen_at_synth_and_place",
            "no_setup_violation_signal": "timing_deficit_first_seen_at_place",
            "unavailable": "timing_deficit_seen_at_place_synth_unknown",
        }[synth_signal]
    return {
        "placement_signal": measured_signal,
        "teacher_signal": timing_signal(teacher_slack_ns),
        "synthesis_signal": synth_signal,
        "timing_evidence": when_observed,
    }
