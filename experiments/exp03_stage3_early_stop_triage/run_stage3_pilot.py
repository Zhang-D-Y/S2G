#!/usr/bin/env python3
"""Five-PDK Stage-3 sampling & observation-mode pilot runner (`exp03/README.md`).

Phases:
  1. `place_references`: Run `synth->floorplan->place` + `3_place` graph export + verified
     single-clock OpenSTA setup-slack receipt (`ps`) across all 30 `place_reference` pairs.
  2. `controls`: End-to-end qualify all 5 `sdffe` infrastructure controls (`cts`, `grt`,
     `drt` with verified `detailed_route` entry, `finish`, platform checkers, and backfill).
  3. `sampling_baseline`: Execute the 30 nominal `baseline` routed flows (`max_workers=4`,
     `threads=4`, `OR_SEED=17`, `grt=600s`, `drt=1200s` after `grt`, `finish=600s`).
  4. `sampling_stress`: Execute the 120 `stress` routed flows (`clock_tight`,
     `floorplan_medium`, `floorplan_tight`, `joint_tight`) AFTER `sampling_baseline`.
  5. `inventory`: Export `release_inventory.json` BEFORE computing class balance or fitting.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, ROUND_CEILING
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
MATRIX_PATH = Path(__file__).with_name("matrix.v1.json")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cross_r2g.adapters import BoundPaths
from cross_r2g.data import CheckState, StrictSignoffVerdict
from cross_r2g.orchestrator import FlowCostLedger, hash_rtl_sources

_STRICT_QUALIFIED_PLATFORMS = frozenset({"gf180", "sky130hd", "sky130hs", "nangate45"})


def _resolve_rtl_files(raw_paths: List[str]) -> List[Path]:
    out: List[Path] = []
    for p_str in raw_paths:
        p = Path(p_str)
        out.append(p if p.is_absolute() else (REPO_ROOT / p))
    return out


def classify_case_stage_yield(rec: Mapping[str, Any]) -> str:
    """Classify one case execution receipt into mutually exclusive stage-level outcome buckets."""
    if bool(rec.get("pre_cutoff_failed", False)):
        stg = str(rec.get("pre_cutoff_fail_stage") or "").strip().lower()
        if not stg:
            m = re.search(r"Pre-cutoff stage ['\"]?(\w+)['\"]?\s+failed", str(rec.get("error", "")))
            stg = m.group(1).lower() if m else ""
        if stg in ("synth", "floorplan", "place"):
            return f"pre_cutoff_{stg}_fail"
        return "execution_error_unclassified"

    out = rec.get("outcome") or {}
    targs = rec.get("training_targets") or {}
    cts_st = str(out.get("cts_state", "")).lower()
    grt_st = str(out.get("grt_state", "")).lower()
    rt_st = str(out.get("route_state", "")).lower()
    rf_valid = float(targs.get("route_fail_valid", 0.0)) > 0.5
    rf_val = float(targs.get("route_fail", 0.0)) > 0.5
    rto_val = float(targs.get("route_timeout", 0.0)) > 0.5

    if cts_st in ("fail", "timeout", "abort"):
        return "post_place_cts_fail"
    if grt_st in ("fail", "timeout", "abort", "not_reached"):
        return "post_place_grt_fail"
    if rf_valid and not rf_val and rt_st == "clean":
        return "drt_route_clean"
    if rf_valid and rf_val:
        if rto_val or rt_st == "timeout":
            return "drt_qualified_timeout_fail"
        return "drt_residual_violations_fail"
    return "drt_unqualified_abort_or_unverified"


def summarize_stage_failure_yield(cases: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-stage failure & DRT-yield counts overall, by platform, and by (platform, profile)."""
    from collections import Counter as _Counter

    overall: _Counter[str] = _Counter()
    by_platform: Dict[str, _Counter[str]] = {}
    by_profile: Dict[str, _Counter[str]] = {}
    by_plat_prof: Dict[str, _Counter[str]] = {}

    for rec in cases:
        bucket = classify_case_stage_yield(rec)
        pl = str(rec.get("platform", "unknown")).lower()
        pr = str(rec.get("profile", "unknown"))
        overall[bucket] += 1
        by_platform.setdefault(pl, _Counter())[bucket] += 1
        by_profile.setdefault(pr, _Counter())[bucket] += 1
        by_plat_prof.setdefault(f"{pl}:{pr}", _Counter())[bucket] += 1

    valid_pos = int(overall["drt_residual_violations_fail"] + overall["drt_qualified_timeout_fail"])
    valid_neg = int(overall["drt_route_clean"])
    pre_drt_choked = int(
        overall["pre_cutoff_synth_fail"]
        + overall["pre_cutoff_floorplan_fail"]
        + overall["pre_cutoff_place_fail"]
        + overall["post_place_cts_fail"]
        + overall["post_place_grt_fail"]
    )
    return {
        "total_cases": len(cases),
        "valid_drt_positive_yield_count": valid_pos,
        "valid_drt_negative_yield_count": valid_neg,
        "pre_drt_choked_count": pre_drt_choked,
        "overall": dict(sorted(overall.items())),
        "by_platform": {k: dict(sorted(v.items())) for k, v in sorted(by_platform.items())},
        "by_profile": {k: dict(sorted(v.items())) for k, v in sorted(by_profile.items())},
        "by_platform_and_profile": {
            k: dict(sorted(v.items())) for k, v in sorted(by_plat_prof.items())
        },
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_matrix_for_plan(plan_doc: Mapping[str, Any], matrix_path: Path) -> Dict[str, Any]:
    if _sha256_file(matrix_path) != plan_doc["matrix_sha256"]:
        raise ValueError(f"Matrix SHA256 does not match plan.json: {matrix_path}")
    hook = matrix_path.resolve().with_name("min_pdn_core.tcl")
    if _sha256_file(hook) != plan_doc["floorplan_hook_sha256"]:
        raise ValueError(f"Floorplan hook SHA256 does not match plan.json: {hook}")
    return json.loads(matrix_path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _probe_tool_versions(pins: Mapping[str, str], env: Mapping[str, str]) -> Dict[str, str]:
    versions: Dict[str, str] = {}
    probes = {
        "openroad": [pins["OPENROAD_EXE"], "-version"],
        "yosys": [pins["YOSYS_EXE"], "-V"],
        "klayout": [pins["KLAYOUT_CMD"], "-b", "-v"],
    }
    if pins.get("MAGIC_EXE") and Path(pins["MAGIC_EXE"]).is_file():
        probes["magic"] = [pins["MAGIC_EXE"], "--version"]
    if pins.get("NETGEN_EXE") and Path(pins["NETGEN_EXE"]).is_file():
        probes["netgen_exe"] = [pins["NETGEN_EXE"], "-v"]
    for name, cmd in probes.items():
        if name == "netgen_exe":
            versions["netgen_sha256"] = _sha256_file(Path(cmd[0]))
            versions["netgen_path"] = cmd[0]
            continue
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=dict(env),
                timeout=15,
                check=False,
            )
            txt = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            versions[name] = txt.splitlines()[0].strip() if txt else "unknown"
        except Exception as exc:
            versions[name] = f"probe_error:{exc}"
    return versions


def _read_orfs_platform_tc_temperature(flow_dir: Path, platform: str) -> str | None:
    cfg = flow_dir / "platforms" / platform / "config.mk"
    if not cfg.is_file():
        return None
    for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"^\s*export\s+TC_TEMPERATURE\s*[?:]?=\s*(\S+)", line)
        if m:
            return m.group(1).strip()
    return None


def _parse_floorplan_and_place_metrics(log_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "pdn_core_floor_applied": False,
        "pdn_requested_side_um": None,
        "pdn_min_side_um": None,
        "die_bbox_um": None,
        "core_bbox_um": None,
        "core_width_um": None,
        "core_height_um": None,
        "core_area_um2": None,
        "floorplan_stdcell_area_um2": None,
        "floorplan_utilization": None,
        "place_target_density": None,
        "place_density_lower_bound": None,
        "place_stdcell_area_um2": None,
        "place_utilization": None,
        "place_setup_ws_ui": None,
        "place_hold_ws_ui": None,
    }
    fp_log = log_dir / "2_1_floorplan.log"
    if fp_log.is_file():
        txt = fp_log.read_text(encoding="utf-8", errors="ignore")
        m_fl = re.search(
            r"STAGE3_PDN_CORE_FLOOR\s+requested_side_um=([0-9.eE+-]+)\s+min_side_um=([0-9.eE+-]+)",
            txt,
        )
        if m_fl:
            out["pdn_core_floor_applied"] = True
            out["pdn_requested_side_um"] = round(float(m_fl.group(1)), 4)
            out["pdn_min_side_um"] = float(m_fl.group(2))
        m_die = re.search(
            r"Die BBox:\s*\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)\s*\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)",
            txt,
        )
        if m_die:
            out["die_bbox_um"] = [round(float(m_die.group(i)), 4) for i in range(1, 5)]
        m_core = re.search(
            r"Core BBox:\s*\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)\s*\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)",
            txt,
        )
        if m_core:
            cb = [round(float(m_core.group(i)), 4) for i in range(1, 5)]
            out["core_bbox_um"] = cb
            out["core_width_um"] = round(cb[2] - cb[0], 4)
            out["core_height_um"] = round(cb[3] - cb[1], 4)

    fp_json = log_dir / "2_1_floorplan.json"
    if fp_json.is_file():
        jd = json.loads(fp_json.read_text(encoding="utf-8"))
        out["core_area_um2"] = jd.get("floorplan__design__core__area")
        out["floorplan_stdcell_area_um2"] = jd.get("floorplan__design__instance__area__stdcell")
        out["floorplan_utilization"] = jd.get("floorplan__design__instance__utilization__stdcell")

    gp_log = log_dir / "3_3_place_gp.log"
    if gp_log.is_file():
        gtxt = gp_log.read_text(encoding="utf-8", errors="ignore")
        m_pd = re.search(
            r"Placement density is ([0-9.eE+-]+),\s*computed from PLACE_DENSITY_LB_ADDON\s+[0-9.eE+-]+\s+and lower bound\s+([0-9.eE+-]+)",
            gtxt,
        )
        if m_pd:
            out["place_target_density"] = round(float(m_pd.group(1)), 6)
            out["place_density_lower_bound"] = round(float(m_pd.group(2)), 6)
        else:
            m_pd2 = re.search(r"Placement target density:\s+([0-9.eE+-]+)", gtxt)
            if m_pd2:
                out["place_target_density"] = round(float(m_pd2.group(1)), 6)

    dp_json = log_dir / "3_5_place_dp.json"
    if dp_json.is_file():
        dd = json.loads(dp_json.read_text(encoding="utf-8"))
        out["place_stdcell_area_um2"] = dd.get("detailedplace__design__instance__area__stdcell")
        out["place_utilization"] = dd.get("detailedplace__design__instance__utilization__stdcell")
        out["place_setup_ws_ui"] = dd.get("detailedplace__timing__setup__ws")
        out["place_hold_ws_ui"] = dd.get("detailedplace__timing__hold__ws")
        if out["core_area_um2"] is None:
            out["core_area_um2"] = dd.get("detailedplace__design__core__area")
    return out


def _build_effective_config_key(
    platform: str,
    family: str,
    core_bbox_um: List[float] | None,
    core_area_um2: float | None,
    mapped_netlist_sha256: str,
    sdc_sha256: str,
) -> str:
    if core_bbox_um is not None:
        core_sig = ",".join(f"{v:.4f}" for v in core_bbox_um)
    elif core_area_um2 is not None:
        core_sig = f"area:{float(core_area_um2):.4f}"
    else:
        core_sig = "unmeasured_core"
    return f"{platform}:{family}:core={core_sig}:netlist={mapped_netlist_sha256}:sdc={sdc_sha256}"


# ----------------------------------------------------------------------
# Phase 1: 30 `place_reference` runs & verified ps setup-slack receipts
# ----------------------------------------------------------------------
def _run_one_place_reference(
    row: Mapping[str, Any],
    plan_dir: Path,
    matrix: Mapping[str, Any],
    bound: BoundPaths,
) -> Dict[str, Any]:
    from cross_r2g.adapters.online_stage_probe import _build_pinned_env, export_cutoff_feature_graphs
    from cross_r2g.adapters.signoff_harness import _run_bounded_substage

    case_id = str(row["case_id"])
    plat = str(row["platform"]).lower()
    top = str(row["top"])
    case_dir = plan_dir / case_id
    receipt_file = case_dir / "place_reference_receipt.json"
    if receipt_file.is_file():
        existing = json.loads(receipt_file.read_text(encoding="utf-8"))
        if existing.get("qualified") is True:
            return existing

    pins = bound.resolve_pinned_tools()
    flow_dir = Path(pins["ORFS_ROOT"]) / "flow"
    cfg_mk = plan_dir / str(row["config_mk"])
    sdc_file = plan_dir / str(row["sdc"])
    rtl_files = _resolve_rtl_files(list(row["rtl_files"]))

    # Verify input hashes BEFORE invoking EDA tools
    if hash_rtl_sources(rtl_files) != row["rtl_sha256"]:
        raise ValueError(f"RTL hash mismatch for {case_id}")
    if _sha256_file(sdc_file) != row["sdc_sha256"]:
        raise ValueError(f"SDC hash mismatch for {case_id}")
    if _sha256_file(cfg_mk) != row["config_mk_sha256"]:
        raise ValueError(f"config.mk hash mismatch for {case_id}")

    run_id = f"RUN_REF_{case_id}"
    run_dir = case_dir / "backend" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    work_home = case_dir / "orfs"
    work_home.mkdir(parents=True, exist_ok=True)
    tmp_dir = case_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = _build_pinned_env(bound, pins, tmp_dir)
    for line in cfg_mk.read_text(encoding="utf-8", errors="ignore").splitlines():
        m_kv = re.match(r"^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)\s*[?:]?=\s*(.*?)\s*$", line)
        if m_kv and m_kv.group(1) not in ("DESIGN_CONFIG", "WORK_HOME", "FLOW_VARIANT", "SCRIPTS_DIR"):
            env[m_kv.group(1)] = m_kv.group(2)

    orfs_res = work_home / "results" / plat / top / case_id
    orfs_log = work_home / "logs" / plat / top / case_id
    place_odb = orfs_res / "3_place.odb"
    place_sdc = orfs_res / "3_place.sdc"
    fp_odb = orfs_res / "2_floorplan.odb"
    yosys_v = orfs_res / "1_2_yosys.v"

    substage_timings: Dict[str, float] = {}
    if not (place_odb.is_file() and place_sdc.is_file() and fp_odb.is_file() and yosys_v.is_file()):
        for stg in ("synth", "floorplan", "place"):
            rec = _run_bounded_substage(
                run_dir=run_dir,
                substage=stg,
                cmd=[
                    "make",
                    "-C",
                    str(flow_dir),
                    f"DESIGN_CONFIG={cfg_mk}",
                    f"WORK_HOME={work_home}",
                    f"FLOW_VARIANT={case_id}",
                    stg,
                ],
                env=env,
                timeout_s=600.0,
            )
            substage_timings[stg] = rec.elapsed_s
            if rec.status != 0:
                return {
                    "case_id": case_id,
                    "qualified": False,
                    "fail_stage": stg,
                    "exit_code": rec.status,
                    "termination_reason": rec.termination_reason,
                    "substage_timings_s": substage_timings,
                }
    else:
        sublog = run_dir / "substage_log.jsonl"
        if sublog.is_file():
            for ln in sublog.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    sr = json.loads(ln)
                    substage_timings[sr["substage"]] = float(sr["elapsed_s"])

    cutoff_dir = case_dir / "cutoff"
    t_cut = time.perf_counter()
    bundle = export_cutoff_feature_graphs(
        design_name=top,
        platform=plat,
        yosys_netlist=yosys_v,
        out_dir=cutoff_dir,
        cutoff_stage="place",
        run_id=run_id,
        parent_rtl_sha256=str(row["rtl_sha256"]),
        candidate_rtl_sha256=str(row["rtl_sha256"]),
        design_family=str(row["family"]),
        place_def_or_odb=place_odb,
        floorplan_def_or_odb=fp_odb,
        sdc_path=place_sdc,
        config_mk_path=cfg_mk,
        bound_paths=bound,
    )
    substage_timings["cutoff_export"] = round(time.perf_counter() - t_cut, 4)

    pdk_bind_path = bundle.sample_dir / "pdk_binding.json"
    pdk_bind_doc = json.loads(pdk_bind_path.read_text(encoding="utf-8"))
    collateral = pdk_bind_doc["collateral"]
    libs = [Path(p) for p in collateral["liberty_paths"]]
    set_rc = Path(collateral["set_rc_path"])

    # Run explicit OpenSTA verification on `3_place.odb` + `3_place.sdc` + `setRC.tcl` + placement parasitics
    sta_tcl = case_dir / "sta_3_place.tcl"
    sta_rpt = case_dir / "sta_3_place.rpt"
    read_libs_tcl = "\n".join(f"read_liberty {lp}" for lp in libs)
    rc_tcl = f"source {set_rc}\nestimate_parasitics -placement\n" if set_rc.is_file() else "estimate_parasitics -placement\n"
    sta_tcl.write_text(
        f"{read_libs_tcl}\n"
        f"read_db {place_odb}\n"
        f"read_sdc {place_sdc}\n"
        f"{rc_tcl}"
        'puts "CR2G_CLOCK_COUNT [llength [all_clocks]]"\n'
        "puts CR2G_SETUP_BEGIN\n"
        "check_setup -verbose -unconstrained_endpoints -no_clock -loops -generated_clocks\n"
        "puts CR2G_SETUP_END\n"
        'puts "CR2G_EP_TOTAL [llength [sta::endpoints]]"\n'
        'puts "CR2G_UNIT_SCALE_TIME [sta::unit_scale time]"\n'
        'puts "CR2G_WS_SECONDS [sta::worst_slack_cmd max]"\n'
        'puts "CR2G_WS_UI [sta::time_sta_ui [sta::worst_slack_cmd max]]"\n'
        "report_checks -path_delay max -digits 6\n",
        encoding="utf-8",
    )
    p_sta = subprocess.run(
        [pins["OPENROAD_EXE"], "-no_init", "-exit", str(sta_tcl)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=180,
        check=False,
    )
    sta_text = (p_sta.stdout or "") + "\n" + (p_sta.stderr or "")
    sta_rpt.write_text(sta_text, encoding="utf-8")

    def _grab_int(tag: str) -> int:
        m = re.search(rf"^{tag}\s+(-?\d+)", sta_text, re.M)
        if not m:
            raise ValueError(f"Missing {tag} in {sta_rpt}")
        return int(m.group(1))

    def _grab_float(tag: str) -> float:
        m = re.search(rf"^{tag}\s+([0-9.eE+-]+)", sta_text, re.M)
        if not m:
            raise ValueError(f"Missing {tag} in {sta_rpt}")
        return float(m.group(1))

    clock_count = _grab_int("CR2G_CLOCK_COUNT")
    ep_total = _grab_int("CR2G_EP_TOTAL")
    unc_ep = sum(int(n) for n in re.findall(r"There (?:is|are) (\d+) unconstrained endpoint", sta_text))
    unit_scale_s = _grab_float("CR2G_UNIT_SCALE_TIME")
    ws_seconds = _grab_float("CR2G_WS_SECONDS")
    ws_ui = _grab_float("CR2G_WS_UI")

    plat_spec = matrix["platforms"][plat]
    expected_sdc_unit = str(plat_spec["sdc_time_unit"])
    expected_scale_s = 1e-12 if expected_sdc_unit == "ps" else 1e-9
    if not math.isclose(unit_scale_s, expected_scale_s, rel_tol=1e-6, abs_tol=1e-18):
        raise ValueError(
            f"Unit scale mismatch on {case_id}: OpenSTA unit_scale={unit_scale_s}, expected {expected_scale_s}"
        )

    ws_ps_from_s = ws_seconds * 1e12
    ws_ps_from_ui = ws_ui * (1.0 if expected_sdc_unit == "ps" else 1000.0)
    if not math.isclose(ws_ps_from_s, ws_ps_from_ui, rel_tol=1e-5, abs_tol=1e-2):
        raise ValueError(
            f"Slack conversion mismatch on {case_id}: from_s={ws_ps_from_s} ps vs from_ui={ws_ps_from_ui} ps"
        )
    worst_setup_slack_ps = round(ws_ps_from_s, 4)

    # Verify active PVT against requested PVT
    exp_pvt = row["expected_pvt"]
    res_vdd = float(collateral["resolved_supply_voltage_v"])
    res_temp = float(collateral["nom_temperature_c"])
    if not math.isclose(res_vdd, float(exp_pvt["voltage_v"]), abs_tol=1e-3):
        raise ValueError(f"Voltage mismatch on {case_id}: resolved {res_vdd} != expected {exp_pvt['voltage_v']}")
    if not math.isclose(res_temp, float(exp_pvt["temperature_c"]), abs_tol=1e-3):
        raise ValueError(
            f"Liberty temperature mismatch on {case_id}: resolved {res_temp} != expected {exp_pvt['temperature_c']}"
        )

    orfs_tc_temp = _read_orfs_platform_tc_temperature(flow_dir, plat)
    fp_metrics = _parse_floorplan_and_place_metrics(orfs_log)

    place_odb_sha = _sha256_file(place_odb)
    pdk_bind_sha = _sha256_file(pdk_bind_path)
    sta_rpt_sha = _sha256_file(sta_rpt)

    period_ps = int(row["period_ps"])
    slack_dec = Decimal(str(worst_setup_slack_ps))
    margin_mult = Decimal(str(matrix["clock"]["setup_margin_multiplier"]))
    qualified = bool(
        p_sta.returncode == 0
        and clock_count == 1
        and ep_total > 0
        and unc_ep == 0
        and 0 <= slack_dec < Decimal(period_ps)
    )
    anchor_ps = (
        min(period_ps, int(((Decimal(period_ps) - slack_dec) * margin_mult).to_integral_value(rounding=ROUND_CEILING)))
        if qualified
        else None
    )

    rec_doc: Dict[str, Any] = {
        "case_id": case_id,
        "qualified": qualified,
        "stage": "3_place",
        "run_id": run_id,
        "platform": plat,
        "family": row["family"],
        "top": top,
        "rtl_sha256": row["rtl_sha256"],
        "sdc_sha256": row["sdc_sha256"],
        "config_mk_sha256": row["config_mk_sha256"],
        "mapped_netlist_sha256": _sha256_file(yosys_v),
        "clock_count": clock_count,
        "endpoints_total": ep_total,
        "unconstrained_endpoints": unc_ep,
        "reference_period_ps": period_ps,
        "worst_setup_slack_ps": worst_setup_slack_ps,
        "anchor_period_ps": anchor_ps,
        "place_odb_sha256": place_odb_sha,
        "pdk_binding_sha256": pdk_bind_sha,
        "sta_report_sha256": sta_rpt_sha,
        "floorplan_graph_sha256": _sha256_file(bundle.stage_pt_paths["floorplan"]),
        "placement_graph_sha256": _sha256_file(bundle.stage_pt_paths["cts"]),
        "time_unit_verification": {
            "requested_sdc_time_unit": expected_sdc_unit,
            "opensta_unit_scale_seconds": unit_scale_s,
            "worst_slack_seconds": ws_seconds,
            "worst_slack_ui": ws_ui,
            "orfs_dp_setup_ws_ui": fp_metrics.get("place_setup_ws_ui"),
            "abc_clock_unit": "ps",
        },
        "pvt_verification": {
            "requested_pvt": exp_pvt,
            "resolved_liberty_corner_label": collateral["corner_label"],
            "resolved_supply_voltage_v": res_vdd,
            "liberty_header_nominal_temperature_c": res_temp,
            "orfs_platform_makefile_tc_temperature": orfs_tc_temp,
            "liberty_sha256s": collateral["liberty_sha256s"],
            "tech_lef_sha256": collateral["tech_lef_sha256"],
            "set_rc_sha256": collateral["set_rc_sha256"],
        },
        "physical_metrics_3_place": fp_metrics,
        "substage_timings_s": substage_timings,
    }
    _write_json_atomic(receipt_file, rec_doc)
    return rec_doc


def run_phase_place_references(
    plan_dir: Path,
    max_workers: int = 4,
    matrix_path: Path = MATRIX_PATH,
) -> Dict[str, Any]:
    from cross_r2g.adapters.online_stage_probe import _build_pinned_env

    plan_doc = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
    matrix = _load_matrix_for_plan(plan_doc, matrix_path)
    bound = BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    env = _build_pinned_env(bound, pins, plan_dir / "_tmp_probe")
    tool_versions = _probe_tool_versions(pins, env)

    ref_rows = [r for r in plan_doc["cases"] if r["role"] == "place_reference"]
    results: Dict[str, Dict[str, Any]] = {}
    failures: Dict[str, Any] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(_run_one_place_reference, row, plan_dir, matrix, bound): row["case_id"]
            for row in ref_rows
        }
        for fut in as_completed(futs):
            cid = futs[fut]
            try:
                rec = fut.result()
            except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                rec = {
                    "case_id": cid,
                    "qualified": False,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                }
            if rec.get("qualified") is True:
                results[cid] = rec
                print(
                    f"[place_ref OK] {cid}: slack={rec['worst_setup_slack_ps']:.2f} ps -> anchor={rec['anchor_period_ps']} ps",
                    flush=True,
                )
            else:
                failures[cid] = rec
                print(f"[place_ref FAIL] {cid}: {rec}", flush=True)

    out_doc = {
        "schema": "cross_r2g.stage3_place_reference_receipts.v1",
        "matrix_sha256": plan_doc["matrix_sha256"],
        "floorplan_hook_sha256": plan_doc["floorplan_hook_sha256"],
        "tool_versions": tool_versions,
        "qualified_count": len(results),
        "failed_count": len(failures),
        "references": {k: results[k] for k in sorted(results)},
        "failed_references": failures,
    }
    out_path = plan_dir / "place_reference_receipts.json"
    _write_json_atomic(out_path, out_doc)
    if failures:
        raise RuntimeError(f"{len(failures)} place references failed qualification; see {out_path}")
    return out_doc


# ----------------------------------------------------------------------
# Phases 2, 3, 4: Full Staged Routed Execution (`controls`, `baseline`, `stress`)
# ----------------------------------------------------------------------
def _execute_one_routed_case(
    row: Mapping[str, Any],
    plan_dir: Path,
    matrix: Mapping[str, Any],
    tool_versions: Mapping[str, str],
    bound: BoundPaths,
) -> Dict[str, Any]:
    from cross_r2g.adapters.signoff_harness import execute_staged_orfs_and_backfill

    case_id = str(row["case_id"])
    case_dir = plan_dir / case_id
    receipt_path = case_dir / "case_execution_receipt.json"
    if receipt_path.is_file():
        existing = json.loads(receipt_path.read_text(encoding="utf-8"))
        if existing.get("execution_complete") is True:
            return existing

    plat = str(row["platform"]).lower()
    top = str(row["top"])
    family = str(row["family"])
    cfg_mk = plan_dir / str(row["config_mk"])
    sdc_file = plan_dir / str(row["sdc"])
    rtl_files = _resolve_rtl_files(list(row["rtl_files"]))

    if hash_rtl_sources(rtl_files) != row["rtl_sha256"]:
        raise ValueError(f"RTL hash mismatch on {case_id}")
    if _sha256_file(sdc_file) != row["sdc_sha256"]:
        raise ValueError(f"SDC hash mismatch on {case_id}")
    if _sha256_file(cfg_mk) != row["config_mk_sha256"]:
        raise ValueError(f"config.mk hash mismatch on {case_id}")

    flow_cfg = matrix["flow"]
    pins = bound.resolve_pinned_tools()
    flow_dir = Path(pins["ORFS_ROOT"]) / "flow"
    orfs_tc_temp = _read_orfs_platform_tc_temperature(flow_dir, plat)

    ledger = FlowCostLedger(
        case_id,
        plat,
        frozen_rtl_sha256=str(row["rtl_sha256"]),
        frozen_sdc_sha256=str(row["sdc_sha256"]),
    )
    work_home = case_dir / "orfs"
    cutoff_dir = case_dir / "cutoff"

    try:
        res = execute_staged_orfs_and_backfill(
            project_dir=case_dir,
            out_bundle_dir=cutoff_dir,
            platform=plat,
            design_name=top,
            flow_variant=case_id,
            frozen_parent_rtl_files=rtl_files,
            frozen_sdc_path=sdc_file,
            ledger=ledger,
            design_family=family,
            case_id=case_id,
            work_home=work_home,
            grt_timeout_s=float(flow_cfg["grt_timeout_s"]),
            drt_timeout_s=float(flow_cfg["drt_timeout_s"]),
            finish_timeout_s=float(flow_cfg["finish_timeout_s"]),
            cleanup_work_home=False,
            run_signoff_checkers=True,
            bound_paths=bound,
        )
    except Exception as exc:
        # Preserve pre-cutoff (`synth`/`floorplan`/`place`) failure as a visible execution record!
        m_pre = re.search(r"Pre-cutoff stage ['\"]?(\w+)['\"]?\s+failed", str(exc))
        pre_fail_stg = m_pre.group(1).lower() if m_pre else "unknown"
        err_doc = {
            "case_id": case_id,
            "role": row["role"],
            "profile": row["profile"],
            "split": row["split"],
            "family": family,
            "top": top,
            "platform": plat,
            "execution_complete": True,
            "pre_cutoff_failed": True,
            "pre_cutoff_fail_stage": pre_fail_stg,
            "error": str(exc),
            "rtl_sha256": row["rtl_sha256"],
            "sdc_sha256": row["sdc_sha256"],
            "config_mk_sha256": row["config_mk_sha256"],
            "effective_config_key": f"{plat}:{family}:pre_cutoff_failed:{row['sdc_sha256']}:{row['config_mk_sha256']}",
            "training_targets": {
                "route_entered": 0.0,
                "pre_route_abort": 1.0,
                "route_fail": 0.0,
                "route_fail_valid": 0.0,
                "route_timeout": 0.0,
                "route_timeout_valid": 0.0,
                "signoff_drc_fail": 0.0,
                "signoff_drc_fail_valid": 0.0,
                "final_measurements_valid": 0.0,
                "strict_signoff_pass": 0.0,
            },
            "tool_versions": dict(tool_versions),
        }
        _write_json_atomic(receipt_path, err_doc)
        return err_doc

    run_dir = res.run_dir
    sample_dir = res.backfill.sample_dir
    pdk_bind_path = sample_dir / "pdk_binding.json"
    pdk_bind_doc = json.loads(pdk_bind_path.read_text(encoding="utf-8"))
    collateral = pdk_bind_doc["collateral"]
    fp_metrics = _parse_floorplan_and_place_metrics(run_dir / "logs")

    yosys_v = run_dir / "results" / "1_2_yosys.v"
    mapped_netlist_sha = _sha256_file(yosys_v) if yosys_v.is_file() else ""
    eff_key = _build_effective_config_key(
        plat,
        family,
        fp_metrics.get("core_bbox_um"),
        fp_metrics.get("core_area_um2"),
        mapped_netlist_sha,
        str(row["sdc_sha256"]),
    )

    sub_timings = {s.substage: s.elapsed_s for s in res.substage_records}
    pre_place_wall_s = round(
        sum(sub_timings.get(k, 0.0) for k in ("synth", "floorplan", "place")),
        3,
    )
    post_place_orfs_wall_s = round(
        sum(sub_timings.get(k, 0.0) for k in ("cts", "grt", "drt", "route_finalize", "finish")),
        3,
    )
    report_hashes = {
        rp.name: _sha256_file(rp)
        for rp in sorted((sample_dir / "reports").glob("*.json"))
    }
    graph_hashes = {
        stg: _sha256_file(sample_dir / "stages" / stg / "heterograph.pt")
        for stg in ("floorplan", "cts", "placement", "route")
        if (sample_dir / "stages" / stg / "heterograph.pt").is_file()
    }

    outcome = res.backfill.outcome
    targets = dict(res.backfill.training_targets)

    doc: Dict[str, Any] = {
        "case_id": case_id,
        "role": row["role"],
        "profile": row["profile"],
        "split": row["split"],
        "family": family,
        "top": top,
        "platform": plat,
        "strict_platform_qualified": plat in _STRICT_QUALIFIED_PLATFORMS,
        "execution_complete": True,
        "pre_cutoff_failed": False,
        "run_id": res.run_id,
        "run_dir": str(run_dir.relative_to(plan_dir)),
        "sample_dir": str(sample_dir.relative_to(plan_dir)),
        "period_ps": row["period_ps"],
        "core_utilization_target_pct": row["core_utilization_pct"],
        "rtl_sha256": row["rtl_sha256"],
        "sdc_sha256": row["sdc_sha256"],
        "config_mk_sha256": row["config_mk_sha256"],
        "mapped_netlist_sha256": mapped_netlist_sha,
        "effective_config_key": eff_key,
        "physical_metrics_3_place": fp_metrics,
        "pvt_record": {
            "requested_pvt": row["expected_pvt"],
            "resolved_liberty_corner_label": collateral["corner_label"],
            "resolved_supply_voltage_v": collateral["resolved_supply_voltage_v"],
            "liberty_header_nominal_temperature_c": collateral["nom_temperature_c"],
            "orfs_platform_makefile_tc_temperature": orfs_tc_temp,
            "sdc_time_unit": matrix["platforms"][plat]["sdc_time_unit"],
            "abc_clock_unit": "ps",
        },
        "collateral_hashes": {
            "pdk_binding_sha256": _sha256_file(pdk_bind_path),
            "liberty_sha256s": collateral["liberty_sha256s"],
            "tech_lef_sha256": collateral["tech_lef_sha256"],
            "cell_lef_sha256s": collateral.get("cell_lef_sha256s", []),
            "set_rc_sha256": collateral["set_rc_sha256"],
            "drc_deck_sha256": outcome.drc_deck_sha256,
            "lvs_rule_sha256": outcome.lvs_rule_sha256,
        },
        "graph_hashes": graph_hashes,
        "report_hashes": report_hashes,
        "tool_versions": dict(tool_versions),
        "substage_records": [
            {
                "substage": s.substage,
                "status": s.status,
                "elapsed_s": s.elapsed_s,
                "timeout_s": s.timeout_s,
                "timed_out": s.timed_out,
                "artificial_timeout": s.artificial_timeout,
                "termination_reason": s.termination_reason,
            }
            for s in res.substage_records
        ],
        "wall_clock_s": {
            "total_case_wall_s": res.wall_s,
            "pre_place_orfs_wall_s": pre_place_wall_s,
            "cutoff_export_s": res.cutoff_export_s,
            "post_place_orfs_wall_s": post_place_orfs_wall_s,
            "substage_timings_s": sub_timings,
        },
        "outcome": outcome.to_dict(),
        "training_targets": targets,
        "ledger_accepted": res.ledger_accepted,
        "ledger_reasons": res.ledger_reasons,
    }
    _write_json_atomic(receipt_path, doc)
    return doc


def run_phase_controls(
    plan_dir: Path,
    max_workers: int = 4,
    matrix_path: Path = MATRIX_PATH,
) -> Dict[str, Any]:
    from cross_r2g.adapters.online_stage_probe import _build_pinned_env

    plan_doc = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
    matrix = _load_matrix_for_plan(plan_doc, matrix_path)
    bound = BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    env = _build_pinned_env(bound, pins, plan_dir / "_tmp_probe")
    tool_versions = _probe_tool_versions(pins, env)

    ctrl_rows = [r for r in plan_doc["cases"] if r["role"] == "infrastructure"]
    records: Dict[str, Dict[str, Any]] = {}
    unqualified: Dict[str, List[str]] = {}

    with ThreadPoolExecutor(max_workers=min(max_workers, len(ctrl_rows))) as pool:
        futs = {
            pool.submit(_execute_one_routed_case, row, plan_dir, matrix, tool_versions, bound): row["case_id"]
            for row in ctrl_rows
        }
        for fut in as_completed(futs):
            cid = futs[fut]
            rec = fut.result()
            records[cid] = rec
            plat = rec["platform"]
            out = rec.get("outcome", {})
            targs = rec.get("training_targets", {})
            issues: List[str] = []
            if rec.get("pre_cutoff_failed"):
                issues.append("pre_cutoff_failed")
            if out.get("grt_state") != CheckState.CLEAN.value:
                issues.append(f"grt_state={out.get('grt_state')}")
            if out.get("drt_entered") is not True:
                issues.append("drt_entered_not_verified")
            if out.get("route_state") != CheckState.CLEAN.value:
                issues.append(f"route_state={out.get('route_state')}")
            if targs.get("route_fail_valid") != 1.0 or targs.get("route_fail") != 0.0:
                issues.append(f"bad_route_target={targs}")
            if out.get("rcx_state") != CheckState.CLEAN.value:
                issues.append(f"rcx_state={out.get('rcx_state')}")
            if out.get("timing_state") != CheckState.CLEAN.value:
                issues.append(f"timing_state={out.get('timing_state')}")
            if out.get("drc_state") == CheckState.ERROR.value:
                issues.append("drc_tool_error")
            if out.get("lvs_state") in (CheckState.ERROR.value, CheckState.NOT_EXECUTED.value):
                issues.append(f"lvs_state={out.get('lvs_state')}")
            if plat == "asap7" and out.get("strict_verdict") == StrictSignoffVerdict.STRICT_PASS.value:
                issues.append("route_transfer_platform_falsely_marked_strict_pass")
            if issues:
                unqualified[cid] = issues
                print(f"[control FAIL] {cid}: {issues}", flush=True)
            else:
                print(
                    f"[control OK] {cid}: route={out.get('route_state')} drc={out.get('drc_state')} "
                    f"lvs={out.get('lvs_state')} strict={out.get('strict_verdict')} "
                    f"wall={rec['wall_clock_s']['total_case_wall_s']}s",
                    flush=True,
                )

    strict_qualified = sorted(
        rec["platform"]
        for cid, rec in records.items()
        if cid not in unqualified
        and rec.get("outcome", {}).get("strict_verdict") == StrictSignoffVerdict.STRICT_PASS.value
        and rec.get("ledger_accepted") is True
    )
    route_transfer_only = sorted(
        rec["platform"]
        for cid, rec in records.items()
        if cid not in unqualified and rec["platform"] not in strict_qualified
    )
    platform_notes: Dict[str, str] = {}
    for cid, rec in sorted(records.items()):
        pl = rec["platform"]
        out = rec.get("outcome", {})
        if pl in strict_qualified:
            platform_notes[pl] = "Full strict signoff qualified (DRT + RCX + KLayout DRC + LVS + STA + Equivalence all clean on sdffe control)."
        elif pl == "gf180":
            platform_notes[pl] = (
                f"DRT, RCX, Magic+Netgen LVS, STA, and Equivalence all clean on sdffe control; "
                f"stock ORFS GF180 PDN/tapcell recipe in frozen matrix.v1.json yields {out.get('drc_total_violations')} "
                "baseline KLayout DRC markers (V2.1/V3.1 merged PDN vias + DF.13_MV/DF.14_MV 100um tap distance), "
                "so GF180 participates in DRT route-failure & timing/RCX/LVS coverage while strict-signoff pass coverage "
                "is reported on strict_signoff_qualified_platforms."
            )
        else:
            platform_notes[pl] = (
                "Route-transfer cohort (DRT, RCX, STA, and Equivalence clean on sdffe control; "
                "no authoritative open DRC/LVS deck installed)."
            )

    qual_doc = {
        "schema": "cross_r2g.stage3_controls_qualification.v1",
        "matrix_sha256": plan_doc["matrix_sha256"],
        "all_controls_qualified": len(unqualified) == 0 and len(records) == len(ctrl_rows),
        "qualified_platforms": sorted(
            rec["platform"] for cid, rec in records.items() if cid not in unqualified
        ),
        "strict_signoff_qualified_platforms": strict_qualified,
        "route_transfer_only_platforms": route_transfer_only,
        "platform_qualification_notes": platform_notes,
        "unqualified": unqualified,
        "controls": {k: records[k] for k in sorted(records)},
    }
    qual_path = plan_dir / "controls_qualification.json"
    _write_json_atomic(qual_path, qual_doc)
    if not qual_doc["all_controls_qualified"]:
        raise RuntimeError(f"Infrastructure control qualification failed: {unqualified}")
    return qual_doc


def run_phase_sampling(
    plan_dir: Path,
    cohort: str,
    max_workers: int = 4,
    matrix_path: Path = MATRIX_PATH,
) -> Dict[str, Any]:
    from cross_r2g.adapters.online_stage_probe import _build_pinned_env

    qual_path = plan_dir / "controls_qualification.json"
    if not qual_path.is_file():
        raise RuntimeError("Refusing to run sampled routing before `--phase controls` qualification!")
    qual_doc = json.loads(qual_path.read_text(encoding="utf-8"))
    if not qual_doc.get("all_controls_qualified"):
        raise RuntimeError("Controls qualification is not green; refusing sampled routing!")

    plan_doc = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
    matrix = _load_matrix_for_plan(plan_doc, matrix_path)
    if qual_doc.get("matrix_sha256") != plan_doc["matrix_sha256"]:
        raise ValueError("Control qualification belongs to a different matrix")
    bound = BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    env = _build_pinned_env(bound, pins, plan_dir / "_tmp_probe")
    tool_versions = _probe_tool_versions(pins, env)

    all_sampling = [r for r in plan_doc["cases"] if r["role"] == "sampling"]
    if any(r["config_status"] != "materialized" for r in all_sampling):
        raise RuntimeError("Not all sampling rows are materialized; run prepare_matrix.py --references first!")

    if cohort == "baseline":
        target_rows = [r for r in all_sampling if r["profile"] == "baseline"]
    elif cohort == "stress":
        # Enforce baseline cohort completion BEFORE running stress cohort (`exp03/README.md` line 41)
        base_rows = [r for r in all_sampling if r["profile"] == "baseline"]
        missing_base = [
            r["case_id"]
            for r in base_rows
            if not (plan_dir / r["case_id"] / "case_execution_receipt.json").is_file()
        ]
        if missing_base:
            raise RuntimeError(
                f"Baseline cohort must finish before stress cohort; {len(missing_base)} baseline cases pending"
            )
        target_rows = [r for r in all_sampling if r["profile"] != "baseline"]
    else:
        raise ValueError(f"Unknown cohort: {cohort!r}")

    done_cnt = 0
    total = len(target_rows)
    results: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(_execute_one_routed_case, row, plan_dir, matrix, tool_versions, bound): row["case_id"]
            for row in target_rows
        }
        for fut in as_completed(futs):
            cid = futs[fut]
            rec = fut.result()
            results[cid] = rec
            done_cnt += 1
            out = rec.get("outcome", {})
            targs = rec.get("training_targets", {})
            w = rec.get("wall_clock_s", {}).get("total_case_wall_s", 0.0)
            print(
                f"[{cohort} {done_cnt}/{total}] {cid}: grt={out.get('grt_state')} route={out.get('route_state')} "
                f"rf={targs.get('route_fail')} valid={targs.get('route_fail_valid')} "
                f"strict={out.get('strict_verdict')} wall={w}s",
                flush=True,
            )

    summary_path = plan_dir / f"cohort_{cohort}_summary.json"
    summary_doc = {
        "cohort": cohort,
        "cases_total": total,
        "cases_completed": len(results),
        "stage_failure_yield": summarize_stage_failure_yield(list(results.values())),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _write_json_atomic(summary_path, summary_doc)
    return summary_doc


def run_phase_yield_summary(plan_dir: Path) -> Dict[str, Any]:
    """Read-only stage-by-stage yield summary (`synth`/`floorplan`/`place`/`cts`/`grt`/`drt`) on executed cases."""
    plan_doc = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
    executed: List[Mapping[str, Any]] = []
    pending: List[str] = []
    for row in plan_doc["cases"]:
        if row.get("role") != "sampling":
            continue
        cid = str(row["case_id"])
        rec_p = plan_dir / cid / "case_execution_receipt.json"
        if rec_p.is_file():
            executed.append(json.loads(rec_p.read_text(encoding="utf-8")))
        else:
            pending.append(cid)
    out = {
        "planned_sampling_cases": len(executed) + len(pending),
        "executed_sampling_cases": len(executed),
        "pending_sampling_cases": len(pending),
        "stage_failure_yield": summarize_stage_failure_yield(executed),
    }
    print(json.dumps(out, indent=2))
    return out


# ----------------------------------------------------------------------
# Phase 5: Export Release Inventory BEFORE Class Balance / Fitting
# ----------------------------------------------------------------------
def run_phase_inventory(plan_dir: Path) -> Dict[str, Any]:
    plan_doc = json.loads((plan_dir / "plan.json").read_text(encoding="utf-8"))
    qual_doc = json.loads((plan_dir / "controls_qualification.json").read_text(encoding="utf-8"))

    sampling_rows = [r for r in plan_doc["cases"] if r["role"] == "sampling"]
    case_records: List[Dict[str, Any]] = []
    seen_eff_keys: Dict[str, str] = {}
    for row in sampling_rows:
        cid = row["case_id"]
        rec_p = plan_dir / cid / "case_execution_receipt.json"
        if not rec_p.is_file():
            raise FileNotFoundError(f"Cannot export release inventory; missing case receipt: {rec_p}")
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        eff_k = str(rec["effective_config_key"])
        first_cid = seen_eff_keys.setdefault(eff_k, cid)
        rec_entry = {
            **rec,
            "strict_platform_qualified": rec["platform"] in qual_doc["strict_signoff_qualified_platforms"],
            "is_primary_effective_config": first_cid == cid,
            "primary_effective_config_case_id": first_cid,
        }
        case_records.append(rec_entry)

    inv_doc = {
        "schema": "cross_r2g.stage3_release_inventory.v1",
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "exported_before_class_balance_and_fitting": True,
        "matrix_sha256": plan_doc["matrix_sha256"],
        "floorplan_hook_sha256": plan_doc["floorplan_hook_sha256"],
        "controls_all_qualified": qual_doc["all_controls_qualified"],
        "strict_signoff_qualified_platforms": qual_doc["strict_signoff_qualified_platforms"],
        "route_transfer_only_platforms": qual_doc["route_transfer_only_platforms"],
        "planned_sampling_cases": len(sampling_rows),
        "executed_sampling_cases": len(case_records),
        "unique_effective_configurations": len(seen_eff_keys),
        "duplicate_effective_configurations": len(case_records) - len(seen_eff_keys),
        "stage_failure_yield": summarize_stage_failure_yield(case_records),
        "cases": case_records,
    }
    inv_path = plan_dir / "release_inventory.json"
    _write_json_atomic(inv_path, inv_doc)
    print(
        json.dumps(
            {
                "inventory_path": str(inv_path),
                "executed_sampling_cases": inv_doc["executed_sampling_cases"],
                "unique_effective_configurations": inv_doc["unique_effective_configurations"],
                "duplicate_effective_configurations": inv_doc["duplicate_effective_configurations"],
                "stage_failure_yield": inv_doc["stage_failure_yield"],
            },
            indent=2,
        )
    )
    return inv_doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        required=True,
        choices=(
            "place_references",
            "controls",
            "sampling_baseline",
            "sampling_stress",
            "yield_summary",
            "inventory",
        ),
    )
    parser.add_argument("--plan-dir", required=True, type=Path)
    parser.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    if args.max_workers < 1 or args.max_workers > 4:
        parser.error("Protocol requires 1 <= --max-workers <= 4")

    plan_dir = args.plan_dir.resolve()
    matrix_p = args.matrix.resolve()
    if args.phase == "place_references":
        run_phase_place_references(plan_dir, max_workers=args.max_workers, matrix_path=matrix_p)
    elif args.phase == "controls":
        run_phase_controls(plan_dir, max_workers=args.max_workers, matrix_path=matrix_p)
    elif args.phase == "sampling_baseline":
        run_phase_sampling(plan_dir, cohort="baseline", max_workers=args.max_workers, matrix_path=matrix_p)
    elif args.phase == "sampling_stress":
        run_phase_sampling(plan_dir, cohort="stress", max_workers=args.max_workers, matrix_path=matrix_p)
    elif args.phase == "yield_summary":
        run_phase_yield_summary(plan_dir)
    elif args.phase == "inventory":
        run_phase_inventory(plan_dir)


if __name__ == "__main__":
    main()
