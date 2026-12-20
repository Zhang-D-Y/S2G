"""Zero-wireload synthesis STA probe and mapping-completeness validator."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, Tuple

from ..core.utils import tcl_quote
from .netlist_graph import infer_area_unit


def build_mapped_sta_tcl(
    *,
    tech_lef: str | Path,
    cell_lef: str | Path,
    liberty: str | Path,
    netlist: str | Path,
    top: str,
    sdc: str | Path,
    paths_json: str | Path,
    max_paths: int = 8,
) -> str:
    return "\n".join(
        [
            f"read_lef {tcl_quote(tech_lef)}",
            f"read_lef {tcl_quote(cell_lef)}",
            f"read_liberty {tcl_quote(liberty)}",
            f"read_verilog {tcl_quote(netlist)}",
            f"link_design {top}",
            f"read_sdc {tcl_quote(sdc)}",
            "puts S2G_CHECK_SETUP_BEGIN",
            "check_setup -verbose -unconstrained_endpoints -no_clock -loops -generated_clocks",
            "puts S2G_CHECK_SETUP_END",
            'puts "S2G_ENDPOINTS [llength [sta::endpoints]]"',
            f"report_checks -path_delay max -group_path_count {max_paths} -endpoint_path_count 1 "
            f"-fields {{input_pin slew cap fanout}} -format json > {tcl_quote(paths_json)}",
            'puts "S2G_SETUP_WS [sta::worst_slack_cmd max]"',
            'puts "S2G_HOLD_WS [sta::worst_slack_cmd min]"',
            'puts "S2G_SETUP_TNS [sta::total_negative_slack_cmd max]"',
            "report_check_types -max_slew -max_capacitance -max_fanout -violators",
            'puts "S2G_SLEW_COUNT [sta::max_slew_violation_count]"',
            'puts "S2G_CAP_COUNT [sta::max_capacitance_violation_count]"',
            'puts "S2G_FANOUT_COUNT [sta::max_fanout_violation_count]"',
            "puts S2G_STA_COMPLETE",
            "",
        ]
    )


def parse_mapped_sta_output(log_text: str, paths_json_text: str, job_result: Dict[str, Any]) -> Dict[str, Any]:
    """Parse OpenSTA output strictly; unconstrained 1e30 slacks become UNKNOWN, never valid."""
    out: Dict[str, Any] = {
        "status": "ERROR",
        "reason": None,
        "endpoints": None,
        "unconstrained_endpoints": None,
        "check_setup": [],
        "paths": [],
    }
    if (
        job_result.get("timed_out")
        or job_result.get("exit_code") != 0
        or "S2G_STA_COMPLETE" not in log_text
        or re.search(r"^\[?ERROR", log_text, re.M)
    ):
        out["reason"] = "STA timed out" if job_result.get("timed_out") else f"STA failed (exit {job_result.get('exit_code')})"
        return out

    cs = re.search(r"S2G_CHECK_SETUP_BEGIN\n(.*?)S2G_CHECK_SETUP_END", log_text, re.S)
    lines = [ln.strip() for ln in (cs.group(1) if cs else "").splitlines() if ln.strip()]
    out["check_setup"] = lines[:40]
    out["unconstrained_endpoints"] = sum(int(n) for n in re.findall(r"There (?:is|are) (\d+) unconstrained endpoint", log_text))

    def _num(key: str) -> float | None:
        m = re.search(rf"^S2G_{key} (\S+)$", log_text, re.M)
        return float(m.group(1)) if m else None

    ep = _num("ENDPOINTS")
    out["endpoints"] = int(ep) if ep is not None else None
    for key in ("SETUP_WS", "HOLD_WS", "SETUP_TNS"):
        val = _num(key)
        out[key.lower()] = val if val is not None and abs(val) < 1e20 else None
    for key in ("SLEW", "CAP", "FANOUT"):
        val = _num(key + "_COUNT")
        out[key.lower() + "_violations"] = int(val) if val is not None else None

    try:
        out["paths"] = json.loads(paths_json_text).get("checks", []) if paths_json_text.strip() else []
    except ValueError:
        out["reason"] = "path report unparsable"
        return out

    problems = [ln for ln in lines if ln.startswith("Warning") or "Error" in ln]
    if out["unconstrained_endpoints"] or problems:
        out.update(status="UNKNOWN", reason="timing constraints incomplete: " + "; ".join(problems[:3]))
    elif out["setup_ws"] is None or not out["endpoints"]:
        out.update(status="UNKNOWN", reason="no finite constrained slack reported")
    else:
        out["status"] = "VALID"
    return out


def parse_yosys_stat_area(
    stat_json: Dict[str, Any],
    lib_cells: Dict[str, Dict[str, Any]],
    lef_sizes: Dict[str, Tuple[float, float]],
) -> Dict[str, Any]:
    mod = next(iter(stat_json["modules"].values()))
    by_type = mod.get("num_cells_by_type", {})
    unmapped = {t: n for t, n in by_type.items() if t.startswith("$") or t not in lib_cells}
    unit = infer_area_unit({c: lib_cells[c] for c in by_type if c in lib_cells}, lef_sizes)
    if unmapped:
        area = {"value": None, "unit": unit["unit"], "status": "INVALID", "reason": f"unmapped cells: {unmapped}"}
    elif unit["unit"] is None:
        area = {"value": None, "unit": None, "status": "UNKNOWN", "reason": unit["basis"]}
    else:
        area = {"value": round(mod["area"], 6), "unit": unit["unit"], "status": "VALID", "reason": None}
    return {
        "mapped_area": area,
        "cell_count": mod["num_cells"],
        "cell_histogram": by_type,
        "unmapped_cell_types": unmapped,
    }
