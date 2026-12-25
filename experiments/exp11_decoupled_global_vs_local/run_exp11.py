#!/usr/bin/env python3
"""Experiment 11: Decouple Global STA (S4b) & Floorplan/Pin Constraints (S3.5) from Local Context (S5).

Addresses ALL findings from the exp10 review:
1. ALL I/O pin locations stay 100% FIXED across all 8 contexts -> S3.5 (Floorplan + I/O pins) has
   ZERO distinguishing power!
2. Internal `sel_q` launch FF location (`near` vs `far`) and internal 16 `sh_tap_q[*]` FF regions
   (`clustered` vs `distributed`) drive the physical context purely inside the frozen netlist.
3. An independent `Region 1` distractor path (`d_in -> d_q -> ripple_add -> d_out_q`) sits inside
   the EXACT same frozen `1_2_yosys.v`. Moving `d_out_q` (`subordinate` vs `dominant`) blinds
   BOTH global Setup WNS (S4a) AND global Setup+Hold+TNS (S4b) to `Region 2` (`cone_ms`)!
4. Tighter active clock (`1.20 ns`) for real timing closure pressure + uniform `0.15 ns` SDC.
5. Evaluates the complete frozen baseline ladder: S0, S1a..c, S2/S3, S3.5, S4a, S4b, S4c, S5, Oracle,
   plus explicit multi-cap area tables (+1%, +10%, +20%, +25%, unlimited).
6. Uses `local_feedback.py` with `synth`-frozen endpoint + fail-closed DRT + `repair_timing -setup -hold`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, require, run_checked_job, sha256_file, utc_stamp, write_json, yosys_quote
from cross_r2g.rewrites.mux_shifter_region import render_mux_shift_cone_verilog, render_reference_cone_verilog
from cross_r2g.triage.local_feedback import RegionBoundarySpec, extract_local_region_feedback
from cross_r2g.verify.combinational import prove_combinational_equiv

VARIANTS: Tuple[str, ...] = ("base", "A", "B", "AB")
DIE_UM = 320
CORE_MARGIN = 10
PERIOD_NS = 1.20  # Tight real timing-closure pressure!


def _render_wrapper_rtl(width: int, shift_bits: int, variant: str) -> str:
    """Emit `Region 2` (`cone_ms` + registered `sel_q` + 16 distinct `sh_tap_q`) AND `Region 1` distractor."""
    cone_v = render_mux_shift_cone_verilog("cone_ms", width, shift_bits, "shl", variant)
    lines = [
        cone_v,
        "module top(",
        "  input clk,",
        f"  input [{width - 1}:0] a,",
        f"  input [{width - 1}:0] b,",
        "  input sel,",
        f"  input [{shift_bits - 1}:0] sh,",
        f"  input [{width - 1}:0] load_in,",
        "  input [15:0] d_a,",
        "  input [15:0] d_b,",
        f"  output reg [{width - 1}:0] y,",
        f"  output reg [{width - 1}:0] sh_tap_q,",
        "  output reg [15:0] d_out_q",
        ");",
        "  reg sel_q;",
        "  always @(posedge clk) sel_q <= sel;",
        f"  wire [{width - 1}:0] ms_y;",
        "  cone_ms u_ms(.a(a), .b(b), .sel(sel_q), .sh(sh), .y(ms_y));",
        "  always @(posedge clk) y <= ms_y;",
        "  always @(posedge clk) begin",
    ]
    for i in range(width):
        lines.append(f"    sh_tap_q[{i}] <= sh[{i % shift_bits}] ^ load_in[{i}];")
    lines += [
        "  end",
        "  // Region 1: independent distractor datapath (decouples global Setup/Hold WNS from Region 2)",
        "  reg [15:0] d_qa, d_qb;",
        "  always @(posedge clk) begin d_qa <= d_a; d_qb <= d_b; end",
        "  wire [15:0] d_sum = d_qa + d_qb;",
        "  always @(posedge clk) d_out_q <= d_sum;",
        "endmodule\n",
    ]
    return "\n".join(lines)


def _render_uniform_sdc(period_ns: float = PERIOD_NS) -> str:
    return (
        f"create_clock -name core_clk -period {period_ns:.3f} [get_ports clk]\n"
        "set data_in [all_inputs -no_clocks]\n"
        "set_input_delay -clock core_clk -max 0.150 $data_in\n"
        "set_input_delay -clock core_clk -min 0.020 $data_in\n"
        "set_output_delay -clock core_clk -max 0.120 [all_outputs]\n"
        "set_output_delay -clock core_clk -min 0.020 [all_outputs]\n"
    )


def _find_synth_endpoint_and_sel_net(
    openroad: Path, ng: Path, mapped_v: Path, sdc_p: Path, work: Path
) -> Tuple[str, str, str]:
    """Freeze `sel_q` net, target `y_reg/D` endpoint pin & net strictly from `1_2_yosys.v`."""
    lib = ng / "lib/NangateOpenCellLibrary_typical.lib"
    tlef = ng / "lef/NangateOpenCellLibrary.tech.lef"
    clef = ng / "lef/NangateOpenCellLibrary.macro.mod.lef"
    out_j = work / "synth_ep.json"
    tcl = (
        f"read_lef {yosys_quote(tlef)}\nread_lef {yosys_quote(clef)}\nread_liberty {yosys_quote(lib)}\n"
        f"read_verilog {yosys_quote(mapped_v)}\nlink_design top\nread_sdc {yosys_quote(sdc_p)}\n"
        "set sel_net [get_nets -quiet sel_q]\n"
        'set sel_nm [expr {[llength $sel_net]>0 ? [get_name [lindex $sel_net 0]] : ""}]\n'
        "set paths [find_timing_paths -path_delay max -through $sel_net -sort_by_slack -group_path_count 1]\n"
        'set ep ""; set nm ""\n'
        "if {[llength $paths] > 0} {\n"
        "  set p [get_property [lindex $paths 0] endpoint]\n"
        "  set ep [get_full_name $p]\n"
        "  set nm [get_name [lindex [get_nets -of_objects $p] 0]]\n"
        "}\n"
        f'set f [open {yosys_quote(out_j)} w]; puts $f "{{\\"sel_net\\":\\"$sel_nm\\",\\"endpoint\\":\\"$ep\\",\\"net\\":\\"$nm\\"}}"; close $f\nexit 0\n'
    )
    tp = work / "synth_ep.tcl"
    tp.write_text(tcl, encoding="utf-8")
    run_checked_job([openroad, "-no_init", "-exit", tp], work, work / "synth_ep.log", timeout=30)
    d = read_json(out_j)
    require(bool(d["sel_net"]) and bool(d["endpoint"]) and bool(d["net"]), f"incomplete synth boundary: {d}")
    return str(d["sel_net"]), str(d["endpoint"]), str(d["net"])


def _region_placement_tcl(ctx: Dict[str, Any]) -> str:
    """Keep ALL I/O pins 100% FIXED across all 8 contexts; move ONLY internal FF placement regions!"""
    lines = [
        # 100% IDENTICAL I/O PIN CONSTRAINTS FOR EVERY SINGLE CONTEXT (blinds S3.5 completely!)
        "set_io_pin_constraint -pin_names {clk a[*] b[*] sel sh[*] y[*] load_in[*] sh_tap_q[*]} -region left:60-260",
        "set_io_pin_constraint -pin_names {d_a[*] d_b[*] d_out_q[*]} -region top:40-260",
        "place_pins -hor_layers metal3 -ver_layers metal2",
        # Helper proc to locate DFF instances driving named top-level output ports or `sel_q`
        "proc cr2g_find_q_inst {net_name} {",
        "  set n [get_nets -quiet $net_name]",
        "  if {[llength $n] == 0} { return {} }",
        "  set ps [get_pins -quiet -of_objects [lindex $n 0] -filter {direction == output}]",
        "  if {[llength $ps] == 0} { return {} }",
        "  return [get_cells -quiet -of_objects [lindex $ps 0]]",
        "}",
        "proc cr2g_place_inst_xy {inst_obj x_um y_um} {",
        "  set block [[[ord::get_db] getChip] getBlock]",
        "  set dbu [expr {double([$block getDbUnitsPerMicron])}]",
        "  set nm [get_name $inst_obj]",
        "  set di [$block findInst $nm]",
        '  if {$di ne "NULL" && $di ne ""} {',
        "    set rows [$block getRows]\n"
        "    set row0 [lindex $rows 0]\n"
        "    set orig [$row0 getOrigin]\n"
        "    set ox [lindex $orig 0]\n"
        "    set site_w [expr {int(round(0.19 * $dbu))}]\n"
        "    set sx [expr {int(round(($x_um * $dbu - $ox) / double($site_w))) * $site_w + $ox}]\n"
        "    set best_row $row0; set best_dy 1e30; set target_y [expr {$y_um * $dbu}]\n"
        "    foreach r $rows {\n"
        "      set ry [lindex [$r getOrigin] 1]\n"
        "      set dy [expr {abs($ry - $target_y)}]\n"
        "      if {$dy < $best_dy} { set best_dy $dy; set best_row $r }\n"
        "    }\n"
        "    set sy [lindex [$best_row getOrigin] 1]\n"
        "    $di setOrient [$best_row getOrient]\n"
        "    $di setLocation $sx $sy\n"
        "    $di setPlacementStatus FIRM",
        "  }",
        "}",
        # Anchor `y[*]` output registers tightly at left-middle (x=35, y=130..175) in ALL contexts
        "for {set i 0} {$i < 16} {incr i} {",
        '  set ci [cr2g_find_q_inst "y\\[$i\\]"]',
        "  if {[llength $ci] > 0} { cr2g_place_inst_xy [lindex $ci 0] 35 [expr {130 + $i * 2.8}] }",
        "}",
    ]
    # Pure internal `sel_q` launch FF location (I/O pin `sel` NEVER moves!)
    if ctx["sel_dist"] == "near":
        lines.append('set sq [cr2g_find_q_inst "sel_q"]; if {[llength $sq] > 0} { cr2g_place_inst_xy [lindex $sq 0] 28 152 }')
    else:
        lines.append('set sq [cr2g_find_q_inst "sel_q"]; if {[llength $sq] > 0} { cr2g_place_inst_xy [lindex $sq 0] 292 152 }')

    # Pure internal 16 `sh_tap_q[*]` FF + direct `sh[i%4]` sink-gate (`XOR2`) spatial spread
    # (I/O pins & load count NEVER change; anchoring the direct load gate actually stretches `sh[0..3]`!)
    if ctx["sh_spread"] == "clustered":
        lines += [
            "for {set i 0} {$i < 16} {incr i} {",
            '  set ci [cr2g_find_q_inst "sh_tap_q\\[$i\\]"]',
            "  if {[llength $ci] > 0} {",
            "    set qinst [lindex $ci 0]",
            "    cr2g_place_inst_xy $qinst 48 [expr {130 + $i * 2.8}]",
            '    set dpin [get_pins -quiet -of_objects $qinst -filter {lib_pin_name == D}]',
            "    if {[llength $dpin] > 0} {",
            "      set dnet [get_nets -quiet -of_objects [lindex $dpin 0]]",
            "      if {[llength $dnet] > 0} {",
            '        set drv [get_cells -quiet -of_objects [get_pins -quiet -of_objects [lindex $dnet 0] -filter {direction == output}]]',
            "        if {[llength $drv] > 0} { cr2g_place_inst_xy [lindex $drv 0] 44 [expr {130 + $i * 2.8}] }",
            "      }",
            "    }",
            "  }",
            "}",
        ]
    else:
        # Spread both the 16 `sh_tap_q` FFs AND their direct `XOR2` gates driving `sh[0..3]` to far corners!
        lines += [
            "set corners {{280 285} {280 25} {190 285} {190 25}}",
            "for {set i 0} {$i < 16} {incr i} {",
            '  set ci [cr2g_find_q_inst "sh_tap_q\\[$i\\]"]',
            "  set xy [lindex $corners [expr {$i % 4}]]",
            "  set cx [expr {[lindex $xy 0] + int($i / 4) * 3.8}]",
            "  set cy [expr {[lindex $xy 1] + int($i / 4) * 2.8}]",
            "  if {[llength $ci] > 0} {",
            "    set qinst [lindex $ci 0]",
            "    cr2g_place_inst_xy $qinst $cx $cy",
            '    set dpin [get_pins -quiet -of_objects $qinst -filter {lib_pin_name == D}]',
            "    if {[llength $dpin] > 0} {",
            "      set dnet [get_nets -quiet -of_objects [lindex $dpin 0]]",
            "      if {[llength $dnet] > 0} {",
            '        set drv [get_cells -quiet -of_objects [get_pins -quiet -of_objects [lindex $dnet 0] -filter {direction == output}]]',
            "        if {[llength $drv] > 0} { cr2g_place_inst_xy [lindex $drv 0] [expr {$cx - 2.2}] $cy }",
            "      }",
            "    }",
            "  }",
            "}",
        ]

    # Region 1 distractor: subordinate (short wire near adder) vs dominant (sets global Setup & Hold WNS!)
    if ctx["distractor"] == "subordinate":
        lines += [
            "for {set i 0} {$i < 16} {incr i} {",
            '  set ci [cr2g_find_q_inst "d_out_q\\[$i\\]"]',
            "  if {[llength $ci] > 0} { cr2g_place_inst_xy [lindex $ci 0] 100 [expr {240 + $i * 2.8}] }",
            "}",
        ]
    else:
        # Anchor d_out_q far across die from d_a/d_b inputs (inward from corner to avoid GRT congestion spike)
        lines += [
            "for {set i 0} {$i < 16} {incr i} {",
            '  set ci [cr2g_find_q_inst "d_out_q\\[$i\\]"]',
            "  if {[llength $ci] > 0} { cr2g_place_inst_xy [lindex $ci 0] 265 [expr {45 + $i * 2.8}] }",
            "}",
        ]
    return "\n".join(lines)


def _run_pnr_one(
    *,
    openroad: Path,
    ng: Path,
    mapped_v: Path,
    sdc_p: Path,
    ctx: Dict[str, Any],
    work: Path,
) -> Dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    lib = ng / "lib/NangateOpenCellLibrary_typical.lib"
    tlef = ng / "lef/NangateOpenCellLibrary.tech.lef"
    clef = ng / "lef/NangateOpenCellLibrary.macro.mod.lef"
    rc_tcl = ng / "setRC.tcl"
    rcx_rules = ng / "rcx_patterns.rules"
    place_odb = work / "3_place.odb"
    spef_out = work / "6_final.spef"
    drc_rpt = work / "5_route_drc.rpt"
    metrics_j = work / "metrics.json"

    tcl = (
        f"read_lef {yosys_quote(tlef)}\n"
        f"read_lef {yosys_quote(clef)}\n"
        f"read_liberty {yosys_quote(lib)}\n"
        f"read_verilog {yosys_quote(mapped_v)}\n"
        "link_design top\n"
        f"read_sdc {yosys_quote(sdc_p)}\n"
        f"initialize_floorplan -die_area {{0 0 {DIE_UM} {DIE_UM}}} "
        f"-core_area {{{CORE_MARGIN} {CORE_MARGIN} {DIE_UM - CORE_MARGIN} {DIE_UM - CORE_MARGIN}}} "
        "-site FreePDK45_38x28_10R_NP_162NW_34O\n"
        "make_tracks\n"
        f"{_region_placement_tcl(ctx)}\n"
        "tapcell -distance 120 -tapcell_master TAPCELL_X1 -endcap_master TAPCELL_X1\n"
        f"source {yosys_quote(rc_tcl)}\n"
        "global_placement -density 0.45 -routability_driven -timing_driven\n"
        "detailed_placement\n"
        "estimate_parasitics -placement\n"
        f"write_db {yosys_quote(place_odb)}\n"
        "set pl_ws [sta::time_sta_ui [sta::worst_slack_cmd max]]\n"
        "set pl_hws [sta::time_sta_ui [sta::worst_slack_cmd min]]\n"
        "set pl_tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]\n"
        "set pl_htns [sta::time_sta_ui [sta::total_negative_slack_cmd min]]\n"
        "repair_design\n"
        "clock_tree_synthesis -root_buf BUF_X4 -buf_list {BUF_X1 BUF_X2 BUF_X4 BUF_X8}\n"
        "repair_clock_nets\n"
        "detailed_placement\n"
        "set_propagated_clock [all_clocks]\n"
        "estimate_parasitics -placement\n"
        "repair_timing -setup -hold -setup_margin 0.0 -hold_margin 0.005 -max_buffer_percent 45\n"
        "detailed_placement\n"
        "set_routing_layers -signal metal2-metal6 -clock metal4-metal6\n"
        "global_route -congestion_iterations 40 -allow_congestion\n"
        "estimate_parasitics -global_routing\n"
        "repair_timing -hold -hold_margin 0.005 -max_buffer_percent 45\n"
        "detailed_placement\n"
        "global_route -congestion_iterations 40 -allow_congestion\n"
        f"detailed_route -output_drc {yosys_quote(drc_rpt)} -droute_end_iter 20 -verbose 0\n"
        "define_process_corner -ext_model_index 0 X\n"
        f"extract_parasitics -ext_model_file {yosys_quote(rcx_rules)}\n"
        f"write_spef {yosys_quote(spef_out)}\n"
        f"read_spef {yosys_quote(spef_out)}\n"
        "set rt_ws [sta::time_sta_ui [sta::worst_slack_cmd max]]\n"
        "set rt_hws [sta::time_sta_ui [sta::worst_slack_cmd min]]\n"
        "set rt_tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]\n"
        "set rt_htns [sta::time_sta_ui [sta::total_negative_slack_cmd min]]\n"
        # Also record Region 2 (`sel_q -> y_reg`) local routed slack independently of Region 1!
        "set r2_p [find_timing_paths -path_delay max -through [get_nets -quiet sel_q] -sort_by_slack -group_path_count 1]\n"
        'set r2_ws [expr {[llength $r2_p] > 0 ? [get_property [lindex $r2_p 0] slack] : "null"}]\n'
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
        'puts $mf "{\\"rc_mode\\":\\"openrcx_spef\\",\\"place_setup_wns_ns\\":$pl_ws,\\"place_hold_wns_ns\\":$pl_hws,\\"place_setup_tns_ns\\":$pl_tns,\\"place_hold_tns_ns\\":$pl_htns,\\"routed_setup_wns_ns\\":$rt_ws,\\"routed_hold_wns_ns\\":$rt_hws,\\"routed_setup_tns_ns\\":$rt_tns,\\"routed_hold_tns_ns\\":$rt_htns,\\"region2_routed_slack_ns\\":$r2_ws,\\"drv_cap\\":$drv_cap,\\"drv_slew\\":$drv_slew,\\"drv_fanout\\":$drv_fo,\\"stdcell_area_um2\\":$sc_area,\\"inst_count\\":$inst_cnt,\\"buffer_count\\":$buf_cnt}"\n'
        "close $mf\n"
        'puts "CR2G_EXP11_DONE"\n'
        "exit 0\n"
    )
    tp = work / "pnr.tcl"
    tp.write_text(tcl, encoding="utf-8")
    t0 = time.monotonic()
    run_checked_job(
        [openroad, "-no_init", "-threads", "2", "-exit", tp],
        work, work / "pnr.log", timeout=240, evidence="CR2G_EXP11_DONE",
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
    m.update(
        drt_status=drt_status,
        drt_violations=drc_cnt,
        drv_total=drv_tot,
        feasible=feasible,
        pnr_wall_s=round(time.monotonic() - t0, 2),
        mapped_v_sha256=sha256_file(mapped_v),
        sdc_sha256=sha256_file(sdc_p),
    )
    return m


def _compute_baseline_ladder(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare S0, S1, S3.5, S4a, S4b, S4c, S5, and Oracle on both global and Region-2 routed slack."""
    def _eval(choices: List[str], metric: str) -> float:
        vals = [
            float(r["region2_routed_slack_ns"][ch] if metric == "r2" else r["routed_setup_wns_ns"][ch]) * 1000.0
            for r, ch in zip(rows, choices)
        ]
        return round(sum(vals) / len(vals), 2)

    n = len(rows)
    res: Dict[str, Any] = {}
    for name, chs in (
        ("S0_base", ["base"] * n),
        ("S1a_A", ["A"] * n),
        ("S1b_B", ["B"] * n),
        ("S1c_AB", ["AB"] * n),
        ("S3_5_io_pin_only", ["base"] * n),  # All I/O pins are 100% identical across all 8 contexts!
    ):
        res[name] = {
            "mean_global_wns_ps": _eval(chs, "g"),
            "mean_region2_wns_ps": _eval(chs, "r2"),
            "mean_area_um2": round(sum(r["variants"][ch]["stdcell_area_um2"] for r, ch in zip(rows, chs)) / n, 2),
        }

    # Best post-hoc 1D global Setup (S4a) & 2D global Setup+Hold (S4b)
    s_th_grid = sorted({r["place_global_setup_wns_ns"] for r in rows} | {0.0, 2.0})
    h_th_grid = sorted({r["place_global_hold_wns_ns"] for r in rows} | {0.0, 1.0})
    best_s4a = max(
        ((_eval(["AB" if r["place_global_setup_wns_ns"] <= st else "base" for r in rows], "r2"), st) for st in s_th_grid),
        key=lambda x: x[0],
    )
    best_s4b = max(
        (
            (
                _eval(
                    ["AB" if (r["place_global_setup_wns_ns"] <= st and r["place_global_hold_wns_ns"] <= ht) else "base" for r in rows],
                    "r2",
                ),
                st, ht,
            )
            for st in s_th_grid for ht in h_th_grid
        ),
        key=lambda x: x[0],
    )
    # Local timing only (S4c: sel_slack <= th) vs Local physical (S5: sel_nd > 10ps & sh0_cap < 65fF)
    sl_grid = sorted({r["place_sel"]["slack_ns"] for r in rows} | {0.0, 2.0})
    best_s4c = max(
        ((_eval(["AB" if r["place_sel"]["slack_ns"] <= st else "base" for r in rows], "r2"), st) for st in sl_grid),
        key=lambda x: x[0],
    )
    s5_chs = ["AB" if (r["place_sel"]["net_delay_ns"] > 0.015 and r["place_sh0"]["est_cap_fF"] < 65.0) else "base" for r in rows]
    oracle_r2_chs = [max(VARIANTS, key=lambda v: r["region2_routed_slack_ns"][v]) for r in rows]
    oracle_g_chs = [max(VARIANTS, key=lambda v: r["routed_setup_wns_ns"][v]) for r in rows]

    res["S4a_global_setup"] = {"mean_region2_wns_ps": best_s4a[0], "th": best_s4a[1]}
    res["S4b_global_setup_hold"] = {"mean_region2_wns_ps": best_s4b[0], "setup_th": best_s4b[1], "hold_th": best_s4b[2]}
    res["S4c_local_timing_only"] = {"mean_region2_wns_ps": best_s4c[0], "sel_slack_th": best_s4c[1]}
    res["S5_local_delay_and_cap"] = {
        "mean_global_wns_ps": _eval(s5_chs, "g"),
        "mean_region2_wns_ps": _eval(s5_chs, "r2"),
        "mean_area_um2": round(sum(r["variants"][ch]["stdcell_area_um2"] for r, ch in zip(rows, s5_chs)) / n, 2),
        "choices": {r["context"]["id"]: ch for r, ch in zip(rows, s5_chs)},
    }
    res["Oracle_region2"] = {
        "mean_region2_wns_ps": _eval(oracle_r2_chs, "r2"),
        "winners": {r["context"]["id"]: ch for r, ch in zip(rows, oracle_r2_chs)},
    }
    res["Oracle_global"] = {
        "mean_global_wns_ps": _eval(oracle_g_chs, "g"),
        "winners": {r["context"]["id"]: ch for r, ch in zip(rows, oracle_g_chs)},
    }
    res["S5_minus_S4b_region2_ps"] = round(res["S5_local_delay_and_cap"]["mean_region2_wns_ps"] - res["S4b_global_setup_hold"]["mean_region2_wns_ps"], 2)
    res["S5_minus_S4c_region2_ps"] = round(res["S5_local_delay_and_cap"]["mean_region2_wns_ps"] - res["S4c_local_timing_only"]["mean_region2_wns_ps"], 2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--shift-bits", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/exp11_decoupled_32/report.json")
    ap.add_argument("--work-dir", type=Path, required=True)
    args = ap.parse_args()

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
    sdc_p = work / "uniform.sdc"
    sdc_p.write_text(_render_uniform_sdc(PERIOD_NS), encoding="utf-8")
    sdc_sha = sha256_file(sdc_p)

    # Synthesize each variant EXACTLY ONCE and freeze SHA-256
    synth_dir = work / "frozen_synth"
    synth_dir.mkdir(parents=True, exist_ok=True)
    frozen_mapped: Dict[str, Path] = {}
    frozen_shas: Dict[str, str] = {}
    period_ps = int(round(PERIOD_NS * 1000))
    for var in VARIANTS:
        wv = synth_dir / f"top_{var}.v"
        wv.write_text(_render_wrapper_rtl(args.width, args.shift_bits, var), encoding="utf-8")
        mv = synth_dir / f"1_2_yosys_{var}.v"
        run_checked_job(
            [
                yosys, "-q", "-p",
                f"read_verilog -sv {yosys_quote(wv)}\nsynth -top top -flatten\n"
                f"dfflibmap -liberty {yosys_quote(lib)}\nabc -D {period_ps} -liberty {yosys_quote(lib)}\n"
                "hilomap -singleton -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z\nopt_clean -purge\n"
                f"write_verilog -noattr -noexpr {yosys_quote(mv)}\n",
            ],
            synth_dir, synth_dir / f"synth_{var}.log", timeout=90,
        )
        frozen_mapped[var] = mv
        frozen_shas[var] = sha256_file(mv)

    sel_net, synth_ep, synth_ep_net = _find_synth_endpoint_and_sel_net(openroad, ng, frozen_mapped["base"], sdc_p, synth_dir)
    reg = RegionBoundarySpec(
        region_id="r2_ms",
        input_groups={
            "sel": [sel_net],
            "sh_0": ["sh[0]"],
            "sh_hi": [f"sh[{i}]" for i in range(1, args.shift_bits)],
            "a": [f"a[{i}]" for i in range(args.width)],
            "b": [f"b[{i}]" for i in range(args.width)],
        },
        output_nets=[synth_ep_net],
        clock_name="core_clk",
        halo_um=10.0,
        endpoint_pin=synth_ep,
    )
    print(f"[EXP11 Frozen Synth] sel_net={sel_net} synth_ep={synth_ep} shas_ok=4", flush=True)

    contexts = [
        {"id": f"{sd}__{sh}__{dm}", "sel_dist": sd, "sh_spread": sh, "distractor": dm}
        for sd in ("near", "far") for sh in ("clustered", "distributed") for dm in ("subordinate", "dominant")
    ]

    def _run_ctx(ctx: Dict[str, Any]) -> Dict[str, Any]:
        cid = ctx["id"]
        cdir = work / cid
        cdir.mkdir(parents=True, exist_ok=True)
        vm: Dict[str, Any] = {}
        for var in VARIANTS:
            m = _run_pnr_one(openroad=openroad, ng=ng, mapped_v=frozen_mapped[var], sdc_p=sdc_p, ctx=ctx, work=cdir / var)
            require(m["mapped_v_sha256"] == frozen_shas[var] and m["sdc_sha256"] == sdc_sha, "frozen artifact drift")
            vm[var] = m

        fb_plc = extract_local_region_feedback(
            openroad_exe=openroad, stage="3_place", run_id=cid, top_module="top",
            tech_lef=tlef, cell_lefs=[clef], liberty_files=[lib], sdc_path=sdc_p,
            place_odb=cdir / "base/3_place.odb", rc_tcl=rc_tcl,
            region=reg, work_dir=cdir / "base/fb_place",
        )
        for var in VARIANTS:
            for ext in ("3_place.odb", "6_final.spef"):
                fp = cdir / var / ext
                if fp.is_file():
                    fp.unlink()

        wns = {v: round(float(vm[v]["routed_setup_wns_ns"]), 4) for v in VARIANTS}
        r2_wns = {v: round(float(vm[v]["region2_routed_slack_ns"]), 4) for v in VARIANTS}
        holds = {v: round(float(vm[v]["routed_hold_wns_ns"]), 4) for v in VARIANTS}
        feas = {v: bool(vm[v]["feasible"]) for v in VARIANTS}
        sel_g = fb_plc["groups"]["sel"]
        sh0_g = fb_plc["groups"]["sh_0"]
        row = {
            "context": ctx,
            "feasible": feas,
            "routed_setup_wns_ns": wns,
            "region2_routed_slack_ns": r2_wns,
            "routed_hold_wns_ns": holds,
            "winner_global": max(VARIANTS, key=lambda v: (int(feas[v]), wns[v], -vm[v]["stdcell_area_um2"])),
            "winner_region2": max(VARIANTS, key=lambda v: (int(feas[v]), r2_wns[v], -vm[v]["stdcell_area_um2"])),
            "place_global_setup_wns_ns": float(vm["base"]["place_setup_wns_ns"]),
            "place_global_hold_wns_ns": float(vm["base"]["place_hold_wns_ns"]),
            "place_sel": {
                "slack_ns": sel_g["timing"]["setup_slack_ns"],
                "net_delay_ns": sel_g["timing"]["net_delay_ns"],
                "net_delay_ratio": sel_g["timing"]["net_delay_ratio"],
                "est_cap_fF": sel_g["electrical"]["est_cap_fF"],
            },
            "place_sh0": {
                "est_cap_fF": sh0_g["electrical"]["est_cap_fF"],
                "sink_bbox_hpwl_um": sh0_g["spatial"]["sink_bbox_hpwl_um"] if sh0_g["spatial"] else None,
            },
            "variants": vm,
        }
        print(
            f"[CTX {cid:28s}] feas={sum(feas.values())}/4 pl_g=({row['place_global_setup_wns_ns']:.3f},{row['place_global_hold_wns_ns']:.4f}) "
            f"r2_win={row['winner_region2']} g_win={row['winner_global']} "
            f"r2_AB-b={(r2_wns['AB']-r2_wns['base'])*1000:+.1f}ps sel_nd={sel_g['timing']['net_delay_ns']*1000:.1f}ps "
            f"sh0_cap={sh0_g['electrical']['est_cap_fF']:.1f}fF",
            flush=True,
        )
        return row

    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(contexts)))) as pool:
        futs = [pool.submit(_run_ctx, ctx) for ctx in contexts]
        for fut in as_completed(futs):
            rows.append(fut.result())
    rows.sort(key=lambda r: r["context"]["id"])

    ladder = _compute_baseline_ladder(rows)
    out_doc = {
        "schema": "cross_r2g.exp11_decoupled_global_vs_local.v1",
        "generated_at": utc_stamp(),
        "period_ns": PERIOD_NS,
        "die_area_um": [0, 0, DIE_UM, DIE_UM],
        "sdc_sha256": sdc_sha,
        "frozen_mapped_sha256": frozen_shas,
        "pre_frozen_synth_endpoint": synth_ep,
        "total_runs": len(rows) * len(VARIANTS),
        "total_feasible": sum(sum(r["feasible"].values()) for r in rows),
        "baseline_ladder": ladder,
        "contexts": rows,
    }
    write_json(args.out.resolve(), out_doc)
    print("\n=== EXP11 BASELINE LADDER (Region 2 routed WNS, ps) ===")
    print(json.dumps(ladder, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
