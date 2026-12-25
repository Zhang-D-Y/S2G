#!/usr/bin/env python3
"""Experiment B: Paired Real-Parent `MUX <-> Add/Sub` PnR (`shared` vs `duplicated`).

Measures the first 5 full-design `clk2fflogic`-proven `dyn3=True` parents (`C03281`, `C03365`,
`C03677`, `C01427`, `C01480`) PLUS the same-IP different-parent `jt12_pg_sum` pair (`C00354`,
`C01423`) => 7 parents x 2 actions = 14 real OpenROAD + OpenRCX + hold-repaired PnR runs.

Enforces:
- Exact same frozen parent `constraint.sdc` (zero constraint tampering!).
- Exact same `DIE_AREA` / `CORE_AREA` for both `shared` and `duplicated` of each parent.
- `repair_timing -setup -hold` before OpenRCX extraction & final STA.
- Fail-closed DRT check (`drt_status = "unmeasured"` if report missing).
- Full IP/provenance tracking (`repository_family_id`, `parent_design_id`, `module_logic_hash`,
  `region_semantic_hash`, `physical_context_id`, `proof_tier`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, require, run_checked_job, sha256_file, utc_stamp, write_json, yosys_quote
from cross_r2g.rewrites.mux_arithmetic import match_hierarchical_arithmetic_regions, replace_hierarchical_arithmetic_region
from cross_r2g.rewrites.mux_shifter_region import elaborate_to_rtlil_json

# 5 full-design proven `dyn3=True` parents + 2 same-IP different-parent `jt12_pg_sum` cases
TARGETS: List[Dict[str, str]] = [
    {"case_id": "C03281", "scope": "top", "proof_tier": "full_design_clk2fflogic", "note": "small_degenerate_15_cells"},
    {"case_id": "C03365", "scope": "top", "proof_tier": "full_design_clk2fflogic", "note": "tmdsencode_w5_add"},
    {"case_id": "C03677", "scope": "top", "proof_tier": "full_design_clk2fflogic", "note": "tidelink_fifo_ctrl_w14_add"},
    {"case_id": "C01427", "scope": "submodule", "proof_tier": "full_design_clk2fflogic", "note": "buart_sub_w39_add"},
    {"case_id": "C01480", "scope": "submodule", "proof_tier": "full_design_clk2fflogic", "note": "interpon_sub_w23_sub"},
    {"case_id": "C00354", "scope": "submodule", "proof_tier": "local_composite_sat_plus_structural", "note": "jt12_s32multi_same_ip"},
    {"case_id": "C01423", "scope": "submodule", "proof_tier": "local_composite_sat_plus_structural", "note": "jt12_neogeo_same_ip"},
]


def _sha256_text(txt: str) -> str:
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _run_parent_pnr(
    *,
    openroad: Path,
    ng: Path,
    mapped_v: Path,
    top: str,
    sdc_p: Path,
    die_side_um: int,
    work: Path,
    timeout_s: int,
    threads: int = 8,
    drt_iters: int = 15,
) -> Dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    lib = ng / "lib/NangateOpenCellLibrary_typical.lib"
    tlef = ng / "lef/NangateOpenCellLibrary.tech.lef"
    clef = ng / "lef/NangateOpenCellLibrary.macro.mod.lef"
    rc_tcl = ng / "setRC.tcl"
    rcx_rules = ng / "rcx_patterns.rules"
    spef_out = work / "6_final.spef"
    drc_rpt = work / "5_route_drc.rpt"
    metrics_j = work / "metrics.json"
    margin = 4
    is_large = die_side_um >= 220

    tcl = (
        f"read_lef {yosys_quote(tlef)}\n"
        f"read_lef {yosys_quote(clef)}\n"
        f"read_liberty {yosys_quote(lib)}\n"
        f"read_verilog {yosys_quote(mapped_v)}\n"
        f"link_design {yosys_quote(top)}\n"
        f"read_sdc {yosys_quote(sdc_p)}\n"
        f"initialize_floorplan -die_area {{0 0 {die_side_um} {die_side_um}}} "
        f"-core_area {{{margin} {margin} {die_side_um - margin} {die_side_um - margin}}} "
        "-site FreePDK45_38x28_10R_NP_162NW_34O\n"
        "make_tracks\n"
        "place_pins -hor_layers metal3 -ver_layers metal2\n"
        "tapcell -distance 120 -tapcell_master TAPCELL_X1 -endcap_master TAPCELL_X1\n"
        f"source {yosys_quote(rc_tcl)}\n"
        "global_placement -density 0.55 -routability_driven -timing_driven\n"
        "detailed_placement\n"
        "estimate_parasitics -placement\n"
        "set pl_ws [sta::time_sta_ui [sta::worst_slack_cmd max]]\n"
        "set pl_hws [sta::time_sta_ui [sta::worst_slack_cmd min]]\n"
        "repair_design\n"
        "if {[llength [all_clocks]] > 0 && [llength [get_ports -quiet -of_objects [all_clocks]]] > 0} {\n"
        "  clock_tree_synthesis -root_buf BUF_X4 -buf_list {BUF_X1 BUF_X2 BUF_X4 BUF_X8}\n"
        "  repair_clock_nets\n"
        "  detailed_placement\n"
        "  set_propagated_clock [all_clocks]\n"
        "}\n"
        "estimate_parasitics -placement\n"
        "repair_timing -setup -hold -setup_margin 0.0 -hold_margin 0.02\n"
        "detailed_placement\n"
        f"set_routing_layers -signal metal2-{'metal10' if is_large else 'metal6'} -clock metal4-{'metal10' if is_large else 'metal6'}\n"
        "global_route -congestion_iterations 40 -allow_congestion\n"
        "estimate_parasitics -global_routing\n"
        "repair_timing -hold -hold_margin 0.02\n"
        "detailed_placement\n"
        "global_route -congestion_iterations 40 -allow_congestion\n"
        f"detailed_route -output_drc {yosys_quote(drc_rpt)} -droute_end_iter {drt_iters} -verbose 0\n"
        "define_process_corner -ext_model_index 0 X\n"
        f"extract_parasitics -ext_model_file {yosys_quote(rcx_rules)}\n"
        f"write_spef {yosys_quote(spef_out)}\n"
        f"read_spef {yosys_quote(spef_out)}\n"
        "set rt_ws [sta::time_sta_ui [sta::worst_slack_cmd max]]\n"
        "set rt_hws [sta::time_sta_ui [sta::worst_slack_cmd min]]\n"
        "set rt_tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]\n"
        "set rt_htns [sta::time_sta_ui [sta::total_negative_slack_cmd min]]\n"
        "set drv_cap [sta::max_capacitance_violation_count]\n"
        "set drv_slew [sta::max_slew_violation_count]\n"
        "set drv_fo [sta::max_fanout_violation_count]\n"
        "set block [[[ord::get_db] getChip] getBlock]\n"
        "set dbu [expr {double([$block getDbUnitsPerMicron])}]\n"
        "set sc_area 0.0; set buf_cnt 0; set inst_cnt 0\n"
        "foreach inst [$block getInsts] {\n"
        "  set m [$inst getMaster]; set mt [$m getType]\n"
        '  if {$mt eq "CORE_SPACER" || $mt eq "ENDCAP" || [$m getName] eq "TAPCELL_X1"} { continue }\n'
        "  set bb [$inst getBBox]\n"
        "  set sc_area [expr {$sc_area + (([$bb xMax]-[$bb xMin])/$dbu)*(([$bb yMax]-[$bb yMin])/$dbu)}]\n"
        "  incr inst_cnt\n"
        '  if {[string match "BUF_*" [$m getName]] || [string match "CLKBUF_*" [$m getName]]} { incr buf_cnt }\n'
        "}\n"
        f"set mf [open {yosys_quote(metrics_j)} w]\n"
        'puts $mf "{\\"rc_mode\\":\\"openrcx_spef\\",\\"place_setup_wns_ns\\":$pl_ws,\\"place_hold_wns_ns\\":$pl_hws,\\"routed_setup_wns_ns\\":$rt_ws,\\"routed_hold_wns_ns\\":$rt_hws,\\"routed_setup_tns_ns\\":$rt_tns,\\"routed_hold_tns_ns\\":$rt_htns,\\"drv_cap\\":$drv_cap,\\"drv_slew\\":$drv_slew,\\"drv_fanout\\":$drv_fo,\\"stdcell_area_um2\\":$sc_area,\\"inst_count\\":$inst_cnt,\\"buffer_count\\":$buf_cnt}"\n'
        "close $mf\n"
        'puts "CR2G_PARENT_PAIR_DONE"\n'
        "exit 0\n"
    )
    tp = work / "pnr.tcl"
    tp.write_text(tcl, encoding="utf-8")
    t0 = time.monotonic()
    run_checked_job(
        [openroad, "-no_init", "-threads", str(threads), "-exit", tp],
        work,
        work / "pnr.log",
        timeout=timeout_s,
        evidence="CR2G_PARENT_PAIR_DONE",
    )
    m = read_json(metrics_j)
    if drc_rpt.is_file():
        drc_cnt = len(re.findall(r"violation type", drc_rpt.read_text(encoding="utf-8", errors="ignore"), flags=re.I))
        drt_status = "clean" if drc_cnt == 0 else "dirty"
    else:
        drc_cnt = None
        drt_status = "unmeasured"
    drv_tot = int(m["drv_cap"]) + int(m["drv_slew"]) + int(m["drv_fanout"])
    feasible = (
        drc_rpt.is_file()
        and drc_cnt == 0
        and drv_tot == 0
        and float(m["routed_setup_wns_ns"]) >= 0.0
        and float(m["routed_hold_wns_ns"]) >= 0.0
    )
    if spef_out.is_file():
        spef_out.unlink()
    m.update(drt_status=drt_status, drt_violations=drc_cnt, drv_total=drv_tot, feasible=feasible, pnr_wall_s=round(time.monotonic() - t0, 2))
    return m


def _run_one_parent(
    spec: Dict[str, str],
    yosys: Path,
    openroad: Path,
    ng: Path,
    work_root: Path,
    threads: int = 8,
    timeout_large: int = 1200,
) -> Dict[str, Any]:
    cid = spec["case_id"]
    corpus = spec.get("corpus") or "r2g_ng45_1000_v2"
    sdir = ROOT / "data/raw" / corpus / "samples" / cid
    sr = read_json(sdir / "sample_receipt.json")
    top = sr["case"]["top"]
    fam = sr["case"]["family"]
    gv = sdir / "generic.v"
    sdc = sdir / "constraints/constraint.sdc"
    lib = ng / "lib/NangateOpenCellLibrary_typical.lib"
    pdir = work_root / cid
    pdir.mkdir(parents=True, exist_ok=True)
    res: Dict[str, Any] = {
        "case_id": cid,
        "parent_design_id": f"{cid}:{top}",
        "repository_family_id": fam,
        "top": top,
        "scope": spec["scope"],
        "proof_tier": spec["proof_tier"],
        "note": spec["note"],
        "sdc_sha256": sha256_file(sdc),
    }
    try:
        doc = elaborate_to_rtlil_json(yosys, [gv], top, pdir / "in.json", pdir, timeout_s=60)
        hregs = match_hierarchical_arithmetic_regions(doc, top, include_top=(spec["scope"] == "top"))
        if spec["scope"] == "submodule":
            hregs = [hr for hr in hregs if hr.instance_path]
        # Prefer exact region_key from composite proof if supplied; else `$sub` for C01480 or first deterministic match.
        target_rk = spec.get("region_key")
        if target_rk:
            matched_rk = [hr for hr in hregs if hr.key == target_rk]
            require(bool(matched_rk), f"region_key not found in {cid}: {target_rk}")
            hr = matched_rk[0]
        elif cid == "C01480":
            sub_h = [hr for hr in hregs if hr.region.operation == "$sub"]
            hr = sub_h[0] if sub_h else hregs[0]
        else:
            hr = hregs[0]

        mod_hash = _sha256_text(json.dumps(doc["modules"][hr.module_name]["cells"], sort_keys=True))[:16]
        sem_hash = _sha256_text(f"{hr.region.operation}|{hr.region.width}|{hr.region.selected_port}")[:16]
        res.update(
            region_key=hr.key,
            module_name=hr.module_name,
            instance_path="/".join(hr.instance_path),
            module_logic_hash=mod_hash,
            region_semantic_hash=sem_hash,
            physical_context_id=f"{cid}:{top}:{hr.module_name}",
            operation=hr.region.operation,
            width=hr.region.width,
            native=hr.region.native,
        )

        # Synthesize BOTH `shared` and `duplicated` under identical ABC target (1200 ps, NO `(* keep *)`)
        mapped_paths: Dict[str, Path] = {}
        synth_areas: Dict[str, float] = {}
        for form in ("shared", "duplicated"):
            gate_doc, cone_v = replace_hierarchical_arithmetic_region(doc, top, hr, form)
            (pdir / f"cone_{form}.v").write_text(cone_v, encoding="utf-8")
            (pdir / f"parent_{form}.json").write_text(json.dumps(gate_doc), encoding="utf-8")
            fv = pdir / f"{form}.v"
            run_checked_job(
                [
                    yosys, "-q", "-p",
                    f"read_json parent_{form}.json; read_verilog -sv cone_{form}.v; hierarchy -check -top {top}; "
                    f"flatten; opt_clean; check -assert; write_verilog -noattr {form}.v",
                ],
                pdir, pdir / f"emit_{form}.log", timeout=60,
            )
            mv = pdir / f"1_2_yosys_{form}.v"
            run_checked_job(
                [
                    yosys, "-q", "-p",
                    f"read_verilog -sv {yosys_quote(fv)}\nsynth -top {top} -flatten\n"
                    f"dfflibmap -liberty {yosys_quote(lib)}\nabc -D 1200 -liberty {yosys_quote(lib)}\n"
                    "hilomap -singleton -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z\nopt_clean -purge\n"
                    f"read_liberty -lib {yosys_quote(lib)}\n"
                    f"tee -q -o stat_{form}.json stat -json -liberty {yosys_quote(lib)}\n"
                    f"write_verilog -noattr -noexpr {yosys_quote(mv)}\n",
                ],
                pdir, pdir / f"synth_{form}.log", timeout=120,
            )
            st = next(iter(read_json(pdir / f"stat_{form}.json")["modules"].values()))
            synth_areas[form] = round(float(st["area"]), 3)
            mapped_paths[form] = mv

        # Compute ONE shared `die_side_um` for BOTH actions (respecting I/O pin budget from original config.mk!)
        cfg_txt = (sdir / "constraints/config.mk").read_text()
        m_side = re.search(r"^export STAGE3_MIN_CORE_SIDE_UM = (\d+)", cfg_txt, flags=re.M)
        min_side = int(m_side.group(1)) if m_side else 36
        core_side = max(min_side, int(math.ceil(math.sqrt(max(synth_areas["shared"], 100.0) / 0.35))))
        die_side = core_side + 8
        res["shared_die_side_um"] = die_side
        res["synth_area_um2"] = synth_areas

        timeout_s = timeout_large if die_side >= 220 else 300
        for form in ("shared", "duplicated"):
            res[form] = _run_parent_pnr(
                openroad=openroad, ng=ng, mapped_v=mapped_paths[form], top=top, sdc_p=sdc,
                die_side_um=die_side, work=pdir / f"pnr_{form}", timeout_s=timeout_s, threads=threads,
            )

        dwns_ps = round((res["duplicated"]["routed_setup_wns_ns"] - res["shared"]["routed_setup_wns_ns"]) * 1000.0, 2)
        darea_pct = round(
            100.0 * (res["duplicated"]["stdcell_area_um2"] - res["shared"]["stdcell_area_um2"]) / res["shared"]["stdcell_area_um2"], 2
        )
        res.update(
            status="measured",
            dup_minus_shared_wns_ps=dwns_ps,
            dup_minus_shared_area_pct=darea_pct,
            winner="duplicated" if dwns_ps > 0 else "shared",
        )
    except Exception as exc:
        res.update(status="error", error=str(exc)[-400:])
    print(
        f"[PARENT {cid} {top:20s}] status={res['status']} op={res.get('operation')} "
        f"dwns={res.get('dup_minus_shared_wns_ps')}ps darea={res.get('dup_minus_shared_area_pct')}% "
        f"feas=({res.get('shared',{}).get('feasible')},{res.get('duplicated',{}).get('feasible')})",
        flush=True,
    )
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8, help="OpenROAD -threads per worker")
    ap.add_argument("--timeout-large", type=int, default=1200, help="Timeout (s) for die_side >= 220 um")
    ap.add_argument("--include-jt12", action="store_true", help="Include the two ~27k um^2 jt12_pg_sum same-IP parents")
    ap.add_argument("--from-composite", type=Path, default=None, help="Load distinct targets from parents_composite.json")
    ap.add_argument("--case-ids", type=str, default="", help="Comma-separated subset of case_ids to run")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/exp11_real_parent_pairs/report.json")
    ap.add_argument("--work-dir", type=Path, required=True)
    args = ap.parse_args()

    pins = BoundPaths.load().resolve_pinned_tools()
    yosys, openroad = Path(pins["YOSYS_EXE"]), Path(pins["OPENROAD_EXE"])
    ng = Path(pins["ORFS_ROOT"]) / "flow/platforms/nangate45"
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.from_composite is not None:
        comp = read_json(args.from_composite.resolve())
        pool_specs = [
            {
                "case_id": r["case_id"],
                "corpus": r.get("corpus") or "r2g_ng45_1000_v2",
                "scope": r["scope"],
                "proof_tier": (
                    "full_design_clk2fflogic"
                    if r.get("full_design_v2_status") == "distinct"
                    else r.get("proof_tier", "local_composite_sat_plus_structural")
                ),
                "region_key": r.get("region_key", ""),
                "note": f"composite_dyn3_{r['top']}_{r['operation']}_w{r['width']}",
            }
            for r in comp["results"]
            if r.get("status") == "distinct" and r.get("all_three_dynamic") is True
        ]
    else:
        pool_specs = TARGETS if args.include_jt12 else [t for t in TARGETS if t["case_id"] not in ("C00354", "C01423")]

    if args.case_ids.strip():
        wanted = {c.strip() for c in args.case_ids.split(",") if c.strip()}
        chosen = [t for t in pool_specs if t["case_id"] in wanted]
        missing = sorted(wanted - {t["case_id"] for t in chosen})
        require(not missing, f"Requested case_ids not found in target pool: {missing}")
    else:
        chosen = pool_specs

    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(chosen)))) as pool:
        futs = [
            pool.submit(_run_one_parent, sp, yosys, openroad, ng, work, args.threads, args.timeout_large)
            for sp in chosen
        ]
        for fut in as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: r["case_id"])

    out_doc = {
        "schema": "cross_r2g.exp11_real_parent_pairs.v1",
        "generated_at": utc_stamp(),
        "openroad_threads": args.threads,
        "timeout_large_s": args.timeout_large,
        "total_parents": len(rows),
        "measured_parents": sum(1 for r in rows if r["status"] == "measured"),
        "dup_wns_improved_count": sum(1 for r in rows if (r.get("dup_minus_shared_wns_ps") or 0) > 0),
        "shared_wns_better_count": sum(1 for r in rows if (r.get("dup_minus_shared_wns_ps") or 0) < 0),
        "results": rows,
    }
    write_json(args.out.resolve(), out_doc)
    print(f"\nSaved {args.out} | measured={out_doc['measured_parents']}/{out_doc['total_parents']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
