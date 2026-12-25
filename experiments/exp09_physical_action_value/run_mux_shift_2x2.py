#!/usr/bin/env python3
"""Controlled Physical-Context 2x2 Real-PnR Microbenchmark (`MUX <-> Shifter`, NO `(* keep *)`).

Directly tests Draft Questions 2 & 3 on real Nangate45 OpenROAD `synth -> floorplan -> place ->
cts -> grt -> drt -> OpenRCX (write_spef/read_spef) -> STA` across 5 physical contexts:

1. `balanced_sparse`:      equal arrivals (0.20 ns), util=40%, no extra load on `sh`
2. `late_sel_sparse`:      `sel` arrives +0.45 ns later, util=40%, no extra load on `sh`
3. `late_sh0_sparse`:      `sh[0]` arrives +0.45 ns later, util=40%, no extra load on `sh`
4. `late_sel_late_sh0`:    BOTH `sel` and `sh[0]` +0.40 ns later (tests AB 2x2 interaction!)
5. `late_sel_heavy_sh`:    `sel` arrives +0.20 ns later at synth, BUT `sh[0..S-1]` drive
                           48 spatially spread sink FFs across a 65% util core (tests whether
                           3_place wire/cap feedback protects against blind duplication `A`!)

For each context:
- Measures real `synth` & `3_place` local feedback on `base` using `local_feedback.py`
  with a common predeclared register `endpoint_pin`.
- Runs FULL real PnR + routed RC extraction on ALL 4 variants (`base`, `A`, `B`, `AB`).
- Verifies formal SAT equivalence (`miter -equiv` + `sat -verify`) for all 4 variants.
- Reports extracted post-route setup WNS (ns), final stdcell area (um^2), DRT violations,
  optimal winner flips, 2x2 interaction `WNS(AB)-WNS(A)-WNS(B)+WNS(base)`, and rule comparison.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, require, run_checked_job, utc_stamp, write_json, yosys_quote
from cross_r2g.rewrites.mux_shifter_region import render_mux_shift_cone_verilog, render_reference_cone_verilog
from cross_r2g.triage.local_feedback import (
    RegionBoundarySpec,
    extract_local_region_feedback,
    propose_mux_shift_action,
)
from cross_r2g.verify.combinational import prove_combinational_equiv

VARIANTS: Tuple[str, ...] = ("base", "A", "B", "AB")

# 5 controlled physical contexts designed around W=16, S=4 logical left-shift
CONTEXTS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "balanced_sparse",
        "period_ns": 1.60,
        "sel_delay_ns": 0.20,
        "sh0_delay_ns": 0.20,
        "sh_hi_delay_ns": 0.20,
        "data_delay_ns": 0.20,
        "extra_sh_sinks": 0,
        "util_pct": 40,
        "place_density": 0.50,
    },
    {
        "id": "late_sel_sparse",
        "period_ns": 1.60,
        "sel_delay_ns": 0.65,
        "sh0_delay_ns": 0.20,
        "sh_hi_delay_ns": 0.20,
        "data_delay_ns": 0.20,
        "extra_sh_sinks": 0,
        "util_pct": 40,
        "place_density": 0.50,
    },
    {
        "id": "late_sh0_sparse",
        "period_ns": 1.60,
        "sel_delay_ns": 0.20,
        "sh0_delay_ns": 0.65,
        "sh_hi_delay_ns": 0.20,
        "data_delay_ns": 0.20,
        "extra_sh_sinks": 0,
        "util_pct": 40,
        "place_density": 0.50,
    },
    {
        "id": "late_sel_late_sh0",
        "period_ns": 1.60,
        "sel_delay_ns": 0.60,
        "sh0_delay_ns": 0.60,
        "sh_hi_delay_ns": 0.20,
        "data_delay_ns": 0.20,
        "extra_sh_sinks": 0,
        "util_pct": 40,
        "place_density": 0.50,
    },
    {
        "id": "late_sel_heavy_sh_dense",
        "period_ns": 1.60,
        "sel_delay_ns": 0.42,
        "sh0_delay_ns": 0.20,
        "sh_hi_delay_ns": 0.20,
        "data_delay_ns": 0.20,
        "extra_sh_sinks": 48,
        "util_pct": 65,
        "place_density": 0.72,
    },
)


def _render_wrapper(width: int, shift_bits: int, variant: str, extra_sh_sinks: int) -> str:
    cone_v = render_mux_shift_cone_verilog("cone_ms", width, shift_bits, "shl", variant)
    lines = [
        cone_v,
        "module top(",
        "  input clk,",
        f"  input [{width - 1}:0] a,",
        f"  input [{width - 1}:0] b,",
        "  input sel,",
        f"  input [{shift_bits - 1}:0] sh,",
        f"  output reg [{width - 1}:0] y",
    ]
    if extra_sh_sinks > 0:
        lines[-1] += ","
        lines.append(f"  output reg [{extra_sh_sinks - 1}:0] sh_load_q")
    lines += [
        ");",
        f"  wire [{width - 1}:0] ms_y;",
        "  cone_ms u_ms(.a(a), .b(b), .sel(sel), .sh(sh), .y(ms_y));",
        "  always @(posedge clk) y <= ms_y;",
    ]
    if extra_sh_sinks > 0:
        # Spread sink registers across every shift bit so `sh` carries realistic control load
        assigns = [f"    sh_load_q[{i}] <= sh[{i % shift_bits}] ^ a[{i % width}];" for i in range(extra_sh_sinks)]
        lines.append("  always @(posedge clk) begin")
        lines.extend(assigns)
        lines.append("  end")
    lines.append("endmodule\n")
    return "\n".join(lines)


def _render_sdc(ctx: Dict[str, Any], shift_bits: int) -> str:
    hi_bits = " ".join(f"sh[{i}]" for i in range(1, shift_bits))
    return (
        f"create_clock -name core_clk -period {ctx['period_ns']:.3f} [get_ports clk]\n"
        f"set_input_delay -clock core_clk -max {ctx['data_delay_ns']:.3f} [get_ports {{a[*] b[*]}}]\n"
        f"set_input_delay -clock core_clk -max {ctx['sel_delay_ns']:.3f} [get_ports {{sel}}]\n"
        f"set_input_delay -clock core_clk -max {ctx['sh0_delay_ns']:.3f} [get_ports {{sh[0]}}]\n"
        f"set_input_delay -clock core_clk -max {ctx['sh_hi_delay_ns']:.3f} [get_ports {{{hi_bits}}}]\n"
        "set_input_delay -clock core_clk -min 0.02 [all_inputs]\n"
        "set_output_delay -clock core_clk -max 0.15 [all_outputs]\n"
        "set_output_delay -clock core_clk -min 0.02 [all_outputs]\n"
    )


def _run_openroad_pnr(
    *,
    yosys: Path,
    openroad: Path,
    ng: Path,
    v_path: Path,
    sdc_path: Path,
    work: Path,
    ctx: Dict[str, Any],
) -> Dict[str, Any]:
    """Run Yosys+ABC (NO `(* keep *)`) + OpenROAD place/CTS/GRT/DRT/RCX-parasitics + STA."""
    work.mkdir(parents=True, exist_ok=True)
    lib = ng / "lib/NangateOpenCellLibrary_typical.lib"
    tlef = ng / "lef/NangateOpenCellLibrary.tech.lef"
    clef = ng / "lef/NangateOpenCellLibrary.macro.mod.lef"
    rc_tcl = ng / "setRC.tcl"
    rcx_rules = ng / "rcx_patterns.rules"
    period_ps = int(round(ctx["period_ns"] * 1000))

    mapped_v = work / "1_2_yosys.v"
    ys = (
        f"read_verilog -sv {yosys_quote(v_path)}\n"
        "synth -top top -flatten\n"
        f"dfflibmap -liberty {yosys_quote(lib)}\n"
        f"abc -D {period_ps} -liberty {yosys_quote(lib)}\n"
        "hilomap -singleton -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z\n"
        "opt_clean -purge\n"
        f"write_verilog -noattr -noexpr {yosys_quote(mapped_v)}\n"
    )
    run_checked_job([yosys, "-q", "-p", ys], work, work / "synth.log", timeout=90)

    place_odb = work / "3_place.odb"
    spef_out = work / "6_final.spef"
    metrics_json = work / "metrics.json"
    drc_rpt = work / "5_route_drc.rpt"
    has_rcx = rcx_rules.is_file()

    rc_block = (
        f"define_process_corner -ext_model_index 0 X\n"
        f"extract_parasitics -ext_model_file {yosys_quote(rcx_rules)}\n"
        f"write_spef {yosys_quote(spef_out)}\n"
        f"read_spef {yosys_quote(spef_out)}\n"
        if has_rcx
        else "estimate_parasitics -global_routing\n"
    )

    tcl = (
        f"read_lef {yosys_quote(tlef)}\n"
        f"read_lef {yosys_quote(clef)}\n"
        f"read_liberty {yosys_quote(lib)}\n"
        f"read_verilog {yosys_quote(mapped_v)}\n"
        "link_design top\n"
        f"read_sdc {yosys_quote(sdc_path)}\n"
        f"initialize_floorplan -utilization {ctx['util_pct']} -aspect_ratio 1 -core_space 4 "
        "-site FreePDK45_38x28_10R_NP_162NW_34O\n"
        "make_tracks\n"
        "place_pins -hor_layers metal3 -ver_layers metal2\n"
        "tapcell -distance 120 -tapcell_master TAPCELL_X1 -endcap_master TAPCELL_X1\n"
        f"source {yosys_quote(rc_tcl)}\n"
        f"global_placement -density {ctx['place_density']:.2f} -routability_driven -timing_driven\n"
        "detailed_placement\n"
        "estimate_parasitics -placement\n"
        f"write_db {yosys_quote(place_odb)}\n"
        "set pl_ws [sta::time_sta_ui [sta::worst_slack_cmd max]]\n"
        "set pl_tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]\n"
        # CTS + GRT + DRT + parasitic extraction + post-route STA
        "repair_design\n"
        "clock_tree_synthesis -root_buf BUF_X4 -buf_list {BUF_X1 BUF_X2 BUF_X4 BUF_X8}\n"
        "repair_clock_nets\n"
        "detailed_placement\n"
        "set_propagated_clock [all_clocks]\n"
        "set_routing_layers -signal metal2-metal6 -clock metal4-metal6\n"
        "global_route -congestion_iterations 30 -allow_congestion\n"
        f"detailed_route -output_drc {yosys_quote(drc_rpt)} -droute_end_iter 20 -verbose 0\n"
        f"{rc_block}"
        "set rt_ws [sta::time_sta_ui [sta::worst_slack_cmd max]]\n"
        "set rt_hws [sta::time_sta_ui [sta::worst_slack_cmd min]]\n"
        "set rt_tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]\n"
        "set drv_cap [sta::max_capacitance_violation_count]\n"
        "set drv_slew [sta::max_slew_violation_count]\n"
        "set drv_fo [sta::max_fanout_violation_count]\n"
        # Compute standard-cell area (excluding spacer/tapcell)
        "set block [[[ord::get_db] getChip] getBlock]\n"
        "set dbu [expr {double([$block getDbUnitsPerMicron])}]\n"
        "set sc_area 0.0; set buf_cnt 0; set inst_cnt 0\n"
        "foreach inst [$block getInsts] {\n"
        "  set m [$inst getMaster]\n"
        "  set mt [$m getType]\n"
        "  if {$mt eq \"CORE_SPACER\" || $mt eq \"ENDCAP\" || [$m getName] eq \"TAPCELL_X1\"} { continue }\n"
        "  set bb [$inst getBBox]\n"
        "  set sc_area [expr {$sc_area + (([$bb xMax]-[$bb xMin])/$dbu)*(([$bb yMax]-[$bb yMin])/$dbu)}]\n"
        "  incr inst_cnt\n"
        "  if {[string match \"BUF_*\" [$m getName]] || [string match \"CLKBUF_*\" [$m getName]]} { incr buf_cnt }\n"
        "}\n"
        # Total routed wirelength (um) — sum exact dbWire segments via dbWireShapeItr / getLength
        "set total_wl 0.0\n"
        "foreach dn [$block getNets] {\n"
        "  set w [$dn getWire]\n"
        "  if {$w ne \"NULL\" && $w ne \"\"} {\n"
        "    if {![catch {set ln [$w length]}] && [string is integer -strict $ln]} {\n"
        "      set total_wl [expr {$total_wl + double($ln) / $dbu}]\n"
        "    } elseif {![catch {set ln [$w getLength]}] && [string is integer -strict $ln]} {\n"
        "      set total_wl [expr {$total_wl + double($ln) / $dbu}]\n"
        "    }\n"
        "  }\n"
        "}\n"
        f"set mf [open {yosys_quote(metrics_json)} w]\n"
        f"puts $mf \"{{\\\"rc_mode\\\":\\\"{'openrcx_spef' if has_rcx else 'grt_est'}\\\",\\\"place_setup_wns_ns\\\":$pl_ws,\\\"place_setup_tns_ns\\\":$pl_tns,\\\"routed_setup_wns_ns\\\":$rt_ws,\\\"routed_hold_wns_ns\\\":$rt_hws,\\\"routed_setup_tns_ns\\\":$rt_tns,\\\"drv_cap\\\":$drv_cap,\\\"drv_slew\\\":$drv_slew,\\\"drv_fanout\\\":$drv_fo,\\\"stdcell_area_um2\\\":$sc_area,\\\"inst_count\\\":$inst_cnt,\\\"buffer_count\\\":$buf_cnt,\\\"routed_wl_um\\\":$total_wl}}\"\n"
        "close $mf\n"
        "puts \"CR2G_EXP09_DONE\"\n"
        "exit 0\n"
    )
    tcl_p = work / "pnr.tcl"
    tcl_p.write_text(tcl, encoding="utf-8")
    t0 = time.monotonic()
    run_checked_job(
        [openroad, "-no_init", "-exit", tcl_p],
        work, work / "pnr.log", timeout=240, evidence="CR2G_EXP09_DONE",
    )
    metrics = read_json(metrics_json)
    drc_cnt = 0
    if drc_rpt.is_file():
        rtxt = drc_rpt.read_text(encoding="utf-8", errors="ignore")
        drc_cnt = len(re.findall(r"violation type", rtxt, flags=re.I))
    metrics["drt_violations"] = drc_cnt
    metrics["pnr_wall_s"] = round(time.monotonic() - t0, 2)
    metrics["mapped_v"] = str(mapped_v)
    metrics["place_odb"] = str(place_odb)
    return metrics


def _find_common_endpoint(openroad: Path, ng: Path, place_odb: Path, sdc_path: Path, work: Path) -> str | None:
    """Find the single worst `y_reg/D` endpoint reachable from `sel` for consistent synth vs 3_place comparison."""
    lib = ng / "lib/NangateOpenCellLibrary_typical.lib"
    tlef = ng / "lef/NangateOpenCellLibrary.tech.lef"
    clef = ng / "lef/NangateOpenCellLibrary.macro.mod.lef"
    out_j = work / "ep.json"
    tcl = (
        f"read_lef {yosys_quote(tlef)}\nread_lef {yosys_quote(clef)}\nread_liberty {yosys_quote(lib)}\n"
        f"read_db {yosys_quote(place_odb)}\nread_sdc {yosys_quote(sdc_path)}\n"
        "set paths [find_timing_paths -path_delay max -through [get_nets sel] -sort_by_slack -group_path_count 1]\n"
        "set ep \"\"\n"
        "if {[llength $paths] > 0} { set ep [get_full_name [get_property [lindex $paths 0] endpoint]] }\n"
        f"set f [open {yosys_quote(out_j)} w]; puts $f \"{{\\\"endpoint\\\":\\\"$ep\\\"}}\"; close $f\nexit 0\n"
    )
    tp = work / "ep.tcl"
    tp.write_text(tcl, encoding="utf-8")
    run_checked_job([openroad, "-no_init", "-exit", tp], work, work / "ep.log", timeout=30)
    ep = str(read_json(out_j).get("endpoint") or "").strip()
    return ep or None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--shift-bits", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/exp09_mux_shift_2x2_w16/report.json")
    ap.add_argument("--work-dir", type=Path, required=True)
    args = ap.parse_args()

    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    pins = BoundPaths.load().resolve_pinned_tools()
    yosys = Path(pins["YOSYS_EXE"])
    openroad = Path(pins["OPENROAD_EXE"])
    ng = Path(pins["ORFS_ROOT"]) / "flow/platforms/nangate45"
    lib = ng / "lib/NangateOpenCellLibrary_typical.lib"
    tlef = ng / "lef/NangateOpenCellLibrary.tech.lef"
    clef = ng / "lef/NangateOpenCellLibrary.macro.mod.lef"
    rc_tcl = ng / "setRC.tcl"

    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)

    # Verify cone SAT equivalence once across all 4 variants
    ref_v = work / "cone_ref.v"
    ref_v.write_text(render_reference_cone_verilog("cone_ms", args.width, args.shift_bits, "shl"), encoding="utf-8")
    eq_results = {}
    for var in VARIANTS:
        cv = work / f"cone_{var}.v"
        cv.write_text(render_mux_shift_cone_verilog("cone_ms", args.width, args.shift_bits, "shl", var), encoding="utf-8")
        eq_results[var] = prove_combinational_equiv(yosys, work, f"eq_{var}", ref_v, cv, "cone_ms", timeout_s=45)["status"]

    print(f"[EXP09 W={args.width}] Cone SAT equivalence: {eq_results}", flush=True)

    ctx_reports: List[Dict[str, Any]] = []
    winners_by_ctx: Dict[str, str] = {}
    for ctx in CONTEXTS:
        cid = ctx["id"]
        cdir = work / cid
        cdir.mkdir(parents=True, exist_ok=True)
        sdc_p = cdir / "constraint.sdc"
        sdc_p.write_text(_render_sdc(ctx, args.shift_bits), encoding="utf-8")

        var_metrics: Dict[str, Any] = {}
        for var in VARIANTS:
            vdir = cdir / var
            vdir.mkdir(parents=True, exist_ok=True)
            vfile = vdir / "top.v"
            vfile.write_text(_render_wrapper(args.width, args.shift_bits, var, ctx["extra_sh_sinks"]), encoding="utf-8")
            m = _run_openroad_pnr(yosys=yosys, openroad=openroad, ng=ng, v_path=vfile, sdc_path=sdc_p, work=vdir, ctx=ctx)
            var_metrics[var] = m

        # Measure real `synth` & `3_place` local feedback on `base` using a common endpoint
        base_dir = cdir / "base"
        common_ep = _find_common_endpoint(openroad, ng, Path(var_metrics["base"]["place_odb"]), sdc_p, base_dir)
        reg = RegionBoundarySpec(
            region_id=f"{cid}_ms",
            input_groups={
                "sel": ["sel"],
                "sh_0": ["sh[0]"],
                "sh_hi": [f"sh[{i}]" for i in range(1, args.shift_bits)],
                "a": [f"a[{i}]" for i in range(args.width)],
                "b": [f"b[{i}]" for i in range(args.width)],
            },
            output_nets=[f"u_ms_y[{i}]" for i in range(args.width)] if False else ["y[0]"],  # placeholder overridden below
            clock_name="core_clk",
            halo_um=8.0,
            endpoint_pin=common_ep,
        )
        # Resolve exact D-pin net feeding `common_ep` so `-through` stays strictly on the combinational cone
        ep_net_j = base_dir / "ep_net.json"
        ep_net_t = base_dir / "ep_net.tcl"
        ep_net_t.write_text(
            f"read_lef {yosys_quote(tlef)}\nread_lef {yosys_quote(clef)}\nread_liberty {yosys_quote(lib)}\n"
            f"read_db {yosys_quote(var_metrics['base']['place_odb'])}\n"
            f"set p [get_pins {yosys_quote(common_ep)}]\n"
            "set nm [get_name [lindex [get_nets -of_objects $p] 0]]\n"
            f"set f [open {yosys_quote(ep_net_j)} w]; puts $f \"{{\\\"net\\\":\\\"$nm\\\"}}\"; close $f\nexit 0\n",
            encoding="utf-8",
        )
        fb_synth = fb_place = prop_synth = prop_place = None
        if common_ep:
            run_checked_job([openroad, "-no_init", "-exit", ep_net_t], base_dir, base_dir / "ep_net.log", timeout=30)
            ep_net = str(read_json(ep_net_j)["net"])
            reg = RegionBoundarySpec(
                region_id=f"{cid}_ms",
                input_groups={
                    "sel": ["sel"],
                    "sh_0": ["sh[0]"],
                    "sh_hi": [f"sh[{i}]" for i in range(1, args.shift_bits)],
                    "a": [f"a[{i}]" for i in range(args.width)],
                    "b": [f"b[{i}]" for i in range(args.width)],
                },
                output_nets=[ep_net],
                clock_name="core_clk",
                halo_um=8.0,
                endpoint_pin=common_ep,
            )
            fb_synth = extract_local_region_feedback(
                openroad_exe=openroad, stage="synth", run_id=cid, top_module="top",
                tech_lef=tlef, cell_lefs=[clef], liberty_files=[lib], sdc_path=sdc_p,
                netlist_v=var_metrics["base"]["mapped_v"], region=reg, work_dir=base_dir / "fb_synth",
            )
            fb_place = extract_local_region_feedback(
                openroad_exe=openroad, stage="3_place", run_id=cid, top_module="top",
                tech_lef=tlef, cell_lefs=[clef], liberty_files=[lib], sdc_path=sdc_p,
                place_odb=var_metrics["base"]["place_odb"], rc_tcl=rc_tcl,
                region=reg, work_dir=base_dir / "fb_place",
            )
            prop_synth = propose_mux_shift_action(fb_synth)
            prop_place = propose_mux_shift_action(fb_place)

        wns = {v: round(float(var_metrics[v]["routed_setup_wns_ns"]), 4) for v in VARIANTS}
        interaction_ns = round(wns["AB"] - wns["A"] - wns["B"] + wns["base"], 4)
        winner = max(VARIANTS, key=lambda v: (wns[v], -var_metrics[v]["stdcell_area_um2"]))
        winners_by_ctx[cid] = winner

        clean_metrics = {
            v: {k: val for k, val in var_metrics[v].items() if k not in ("mapped_v", "place_odb")}
            for v in VARIANTS
        }
        ctx_reports.append({
            "context": ctx,
            "common_endpoint": common_ep,
            "routed_setup_wns_ns": wns,
            "oracle_winner": winner,
            "interaction_AB_ns": interaction_ns,
            "synth_proposal": prop_synth,
            "place_proposal": prop_place,
            "place_sh0_spatial": fb_place["groups"]["sh_0"]["spatial"] if fb_place else None,
            "place_sh0_cap_fF": fb_place["groups"]["sh_0"]["electrical"]["est_cap_fF"] if fb_place else None,
            "place_sel_net_delay_ratio": fb_place["groups"]["sel"]["timing"]["net_delay_ratio"] if fb_place else None,
            "place_halo_util": fb_place["halo"]["local_cell_utilization"] if (fb_place and fb_place["halo"]) else None,
            "variants": clean_metrics,
        })
        print(
            f"[CTX {cid:24s}] WNS={wns} winner={winner} AB_int={interaction_ns:+.4f}ns "
            f"rule(syn)={prop_synth['action'] if prop_synth else None} "
            f"rule(plc)={prop_place['action'] if prop_place else None}",
            flush=True,
        )

    out_doc = {
        "schema": "cross_r2g.exp09_mux_shift_2x2.v1",
        "generated_at": utc_stamp(),
        "width": args.width,
        "shift_bits": args.shift_bits,
        "cone_sat_equivalence": eq_results,
        "distinct_oracle_winners": sorted(set(winners_by_ctx.values())),
        "winners_by_context": winners_by_ctx,
        "contexts": ctx_reports,
    }
    write_json(args.out.resolve(), out_doc)
    print(f"\nSaved {args.out} | Distinct oracle winners: {out_doc['distinct_oracle_winners']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
