#!/usr/bin/env python3
"""Materialize the Stage-3 sampling plan and ORFS inputs, without running tools."""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
MATRIX_PATH = Path(__file__).with_name("matrix.v1.json")
FLOORPLAN_HOOK = MATRIX_PATH.with_name("min_pdn_core.tcl")
sys.path.insert(0, str(REPO_ROOT / "src"))

from cross_r2g.orchestrator.ledger import hash_rtl_sources


def parse_json(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sdc_text(top, clock_port, platform, clock, period_ps):
    scale = {"ps": Decimal(1), "ns": Decimal(1000)}[platform["sdc_time_unit"]]
    reference_ps = platform["reference_period_ps"]
    io_delay = reference_ps * clock["io_delay_fraction_of_reference"] / scale
    setup_uncertainty = reference_ps * clock["setup_uncertainty_fraction_of_reference"] / scale
    hold_uncertainty = clock["hold_uncertainty_ps"] / scale
    return (
        f"current_design {top}\n"
        f"set clock_pin [get_ports {{{clock_port}}}]\n"
        "if {[llength $clock_pin] != 1} { error {Expected exactly one clock port} }\n"
        f"create_clock -name core_clk -period {period_ps / scale:f} $clock_pin\n"
        f"set_clock_uncertainty -setup {setup_uncertainty:f} [get_clocks core_clk]\n"
        f"set_clock_uncertainty -hold {hold_uncertainty:f} [get_clocks core_clk]\n"
        "set data_inputs [lsearch -all -inline -not -exact [all_inputs] [lindex $clock_pin 0]]\n"
        f"set_input_delay {io_delay:f} -clock core_clk $data_inputs\n"
        f"set_output_delay {io_delay:f} -clock core_clk [all_outputs]\n"
    )


def make_text(row, platform, flow, sources, sdc_path):
    lb_addon = row.get("place_density_lb_addon")
    if lb_addon is None:
        lb_addon = flow["place_density_lb_addon"]
    values = {
        "DESIGN_NAME": row["top"],
        "DESIGN_NICKNAME": row["top"],
        "PLATFORM": row["platform"],
        "FLOW_VARIANT": row["case_id"],
        "VERILOG_FILES": " ".join(map(str, sources)),
        "SDC_FILE": sdc_path,
        "ABC_CLOCK_PERIOD_IN_PS": row["period_ps"],
        "CORE_UTILIZATION": row["core_utilization_pct"],
        "CORE_ASPECT_RATIO": flow["core_aspect_ratio"],
        "CORE_MARGIN": flow["core_margin_um"],
        "PRE_FLOORPLAN_TCL": FLOORPLAN_HOOK,
        "STAGE3_MIN_CORE_SIDE_UM": row["min_core_side_um"],
        "PLACE_DENSITY_LB_ADDON": lb_addon,
        "NUM_CORES": flow["threads"],
        "OR_SEED": flow["or_seed"],
        "SKIP_DETAILED_ROUTE": 0,
        **platform["make"],
    }
    return "".join(f"export {name} = {value}\n" for name, value in values.items())


def clock_anchor_ps(reference, receipt, clock):
    if receipt is None:
        return None
    if (
        receipt["stage"] != "3_place"
        or receipt["rtl_sha256"] != reference["rtl_sha256"]
        or receipt["sdc_sha256"] != reference["sdc_sha256"]
        or type(receipt["endpoints_total"]) is not int
        or receipt["endpoints_total"] <= 0
        or receipt["unconstrained_endpoints"] != 0
        or receipt["clock_count"] != 1
        or not receipt["run_id"]
    ):
        raise ValueError(f"Unqualified place reference for {reference['case_id']}")
    for name in ("place_odb_sha256", "pdk_binding_sha256", "sta_report_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", receipt[name]):
            raise ValueError(f"Invalid {name} for {reference['case_id']}")
    slack = Decimal(str(receipt["worst_setup_slack_ps"]))
    period = reference["period_ps"]
    if not slack.is_finite() or slack < 0 or slack >= period:
        raise ValueError(f"Reference needs finite constrained slack in [0, period) for {reference['case_id']}")
    anchor = (period - slack) * clock["setup_margin_multiplier"]
    return min(period, int(anchor.to_integral_value(rounding=ROUND_CEILING)))


def _resolve_source_root(raw_root: str) -> Path:
    p = Path(raw_root)
    return p if p.is_absolute() else (REPO_ROOT / p)


def _format_rtl_path(p: Path) -> str:
    return str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)


def plan(out, reference_path, matrix_path: Path = MATRIX_PATH):
    resolved_matrix = matrix_path.resolve()
    hook_path = resolved_matrix.with_name("min_pdn_core.tcl")
    matrix = parse_json(resolved_matrix)
    matrix_sha = file_digest(resolved_matrix)
    hook_sha = file_digest(hook_path)
    references = {}
    if reference_path is not None:
        supplied = parse_json(reference_path)
        if (supplied["matrix_sha256"], supplied["floorplan_hook_sha256"]) != (matrix_sha, hook_sha):
            raise ValueError("Place receipts belong to a different matrix")
        references = dict(supplied["references"])

    rows, files = [], {}
    flow, clock = matrix["flow"], matrix["clock"]
    profiles = matrix["profiles"]
    baseline, = (p for p in profiles if p["id"] == "baseline")
    case_prefix_tag = str(matrix.get("case_prefix", "s3v1"))
    family_splits = {}
    default_source_root = _resolve_source_root(str(matrix["source_root"]))
    for design in matrix["designs"]:
        family, split = design["family"], design["split"]
        if family_splits.setdefault(family, split) != split:
            raise ValueError(f"Family crosses splits: {family}")
        d_src_root = (
            _resolve_source_root(str(design["source_root"]))
            if "source_root" in design
            else default_source_root
        )
        cand_dir = d_src_root / design["source"]
        rtl_root = (cand_dir / "rtl") if (cand_dir / "rtl").is_dir() else cand_dir
        sources = sorted((*rtl_root.rglob("*.v"), *rtl_root.rglob("*.sv")))
        if hash_rtl_sources(sources) != design["rtl_sha256"]:
            raise ValueError(f"Missing or changed RTL: {rtl_root}")
        if len({p.name for p in sources}) != len(sources):
            raise ValueError(f"Duplicate RTL basename: {rtl_root}")
        for path in (*sources, out):
            if not re.fullmatch(r"[A-Za-z0-9_./-]+", str(path)):
                raise ValueError(f"Path is not safe for an ORFS config: {path}")

        design_slug = str(design.get("slug") or design["top"]).lower()
        pin_count = design.get("pin_count", 0)
        if type(pin_count) is not int or pin_count < 0:
            raise ValueError(f"Invalid pin count for {design_slug}")
        for pdk, platform in matrix["platforms"].items():
            prefix = f"{case_prefix_tag}__{pdk}__{design_slug}"
            role = "infrastructure" if split == "infrastructure" else "place_reference"
            pvt = platform["expected_pvt"]
            place_row = {
                **design,
                "platform": pdk,
                "expected_pvt": {**pvt, "voltage_v": float(pvt["voltage_v"])},
                "min_core_side_um": max(
                    platform["min_core_side_um"], (pin_count + 3) // 4,
                    design.get("min_core_side_overrides_um", {}).get(pdk, 0),
                ),
                "period_ps": platform["reference_period_ps"],
                "core_utilization_pct": baseline["core_utilization_pct"],
                "place_density_lb_addon": float(baseline.get("place_density_lb_addon", flow["place_density_lb_addon"])),
                "rtl_files": [_format_rtl_path(p) for p in sources],
                "case_id": f"{prefix}__{role}",
                "role": role,
                "profile": role,
            }
            put_row(rows, files, out, place_row, platform, flow, clock, sources)
            if role == "infrastructure":
                continue
            receipt = references.pop(place_row["case_id"], None)
            anchor = clock_anchor_ps(place_row, receipt, clock)
            for profile in profiles:
                period_ps = None
                if anchor is not None:
                    period = anchor * Decimal(profile["clock_multiplier"])
                    period_ps = int(period.to_integral_value(rounding=ROUND_CEILING))
                row = {
                    **place_row,
                    "case_id": f"{prefix}__{profile['id']}",
                    "role": "sampling",
                    "profile": profile["id"],
                    "reference_case_id": place_row["case_id"],
                    "reference_run_id": receipt["run_id"] if receipt else None,
                    "reference_pdk_binding_sha256": receipt["pdk_binding_sha256"] if receipt else None,
                    "reference_place_odb_sha256": receipt["place_odb_sha256"] if receipt else None,
                    "reference_sta_report_sha256": receipt["sta_report_sha256"] if receipt else None,
                    "core_utilization_pct": profile["core_utilization_pct"],
                    "place_density_lb_addon": float(profile.get("place_density_lb_addon", flow["place_density_lb_addon"])),
                    "period_ps": period_ps,
                }
                put_row(rows, files, out, row, platform, flow, clock, sources)

    if references:
        raise ValueError(f"Unexpected reference case IDs: {sorted(references)}")
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate case ID")
    plan_doc = {
        "schema": "cross_r2g.stage3_sampling_plan.v1",
        "matrix_sha256": matrix_sha,
        "floorplan_hook_sha256": hook_sha,
        "counts_by_role": dict(Counter(r["role"] for r in rows)),
        "counts_by_config_status": dict(Counter(r["config_status"] for r in rows)),
        "cases": rows,
    }
    out.mkdir(parents=True, exist_ok=False)
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (out / "plan.json").write_text(json.dumps(plan_doc, indent=2) + "\n", encoding="utf-8")
    return {k: v for k, v in plan_doc.items() if k.startswith("counts_")}


def put_row(rows, files, out, row, platform, flow, clock, sources):
    for name in ("config_mk", "config_mk_sha256", "sdc", "sdc_sha256"):
        row[name] = None
    row["config_status"] = "awaiting_place_reference"
    if row["period_ps"] is not None:
        constraints = out / row["case_id"] / "constraints"
        sdc_path, cfg_path = constraints / "constraint.sdc", constraints / "config.mk"
        files[sdc_path] = sdc_text(row["top"], row["clock_port"], platform, clock, row["period_ps"])
        files[cfg_path] = make_text(row, platform, flow, sources, sdc_path)
        for name, path in (("sdc", sdc_path), ("config_mk", cfg_path)):
            row[name] = str(path.relative_to(out))
            row[f"{name}_sha256"] = sha256(files[path].encode("utf-8")).hexdigest()
        row["config_status"] = "materialized"
    rows.append(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New directory for configs and plan.json")
    parser.add_argument("--matrix", type=Path, default=MATRIX_PATH, help="Matrix JSON specification")
    parser.add_argument("--references", type=Path, help="Clock reference receipts from qualified 3_place runs")
    args = parser.parse_args()
    try:
        summary = plan(args.out.resolve(), args.references, matrix_path=args.matrix.resolve())
    except (OSError, ValueError, KeyError, ArithmeticError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
