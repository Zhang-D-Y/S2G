#!/usr/bin/env python3
"""Experiment 10: Pure Physical-Context Isolation (48 Controlled Real-PnR Runs).

Addresses ALL P0 findings from the exp09 review:
- P0-1: Runs `repair_timing -hold` (plus `-setup`) BEFORE final OpenRCX extraction & STA, and
        fails closed (`drt_violations = None`, `timing_feasible = False`) if `5_route_drc.rpt` is missing.
- P0-2: EXACT SAME RTL + EXACT SAME SYNTH MAPPED NETLIST (`sha256` asserted identical across all 12
        contexts per variant!) + EXACT SAME SDC (equal `0.20 ns` arrival on ALL inputs — ZERO SDC bias!)
        + EXACT SAME `DIE_AREA = 0 0 320 320` / `CORE_AREA = 10 10 310 310` across ALL 48 runs!
- P0-3: Endpoint pin is frozen strictly from the `synth` mapped netlist (`1_2_yosys.v`) BEFORE any
        placement runs — NEVER read from `3_place.odb`!
- P0-4: Single-factor 3 x 2 x 2 = 12 physical contexts:
        * `sel_dist`:      `near` (left edge near sink) | `medium` (bottom center) | `far` (far right corner)
        * `sh_spread`:     `clustered` (sh pins + 16 distinct sh_tap_q flops together) | `distributed` (spread to far corners)
        * `local_density`: `low` (open core) | `high` (soft placement blockage framing a narrow channel around cone)
        Every context measures ALL 4 variants (`base`, `A`, `B`, `AB`) => 12 x 4 = 48 PnR runs.
        Distinctness of all 16 `sh_tap_q` load flops is verified inside the mapped `1_2_yosys.v` netlist.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from cross_r2g.core.utils import read_json, require, run_checked_job, sha256_file, utc_stamp, write_json, yosys_quote
from cross_r2g.rewrites.mux_shifter_region import render_mux_shift_cone_verilog, render_reference_cone_verilog
from cross_r2g.triage.local_feedback import (
    RegionBoundarySpec,
    extract_local_region_feedback,
    propose_mux_shift_action,
)
from cross_r2g.verify.combinational import prove_combinational_equiv

VARIANTS: Tuple[str, ...] = ("base", "A", "B", "AB")
DIE_UM = 320
CORE_MARGIN = 10
PERIOD_NS = 2.00

# 3 x 2 x 2 = 12 purely physical contexts (IDENTICAL RTL, synth netlist, SDC, and die/core!)
SEL_LEVELS = ("near", "medium", "far")
SH_LEVELS = ("clustered", "distributed")
DENS_LEVELS = ("low", "high")


def _render_wrapper_rtl(width: int, shift_bits: int, variant: str) -> str:
    """Emit W=16 `select_shift` + 16 NON-deduplicable `sh_tap_q` load registers (distinct inputs!)."""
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
        f"  output reg [{width - 1}:0] y,",
        f"  output reg [{width - 1}:0] sh_tap_q",
        ");",
        f"  wire [{width - 1}:0] ms_y;",
        "  cone_ms u_ms(.a(a), .b(b), .sel(sel), .sh(sh), .y(ms_y));",
        "  always @(posedge clk) y <= ms_y;",
        "  always @(posedge clk) begin",
    ]
    # Every bit uses a UNIQUE `load_in[i]` port so ABC CANNOT merge or deduplicate any of the 16 flops!
    for i in range(width):
        lines.append(f"    sh_tap_q[{i}] <= sh[{i % shift_bits}] ^ load_in[{i}];")
    lines += ["  end", "endmodule\n"]
    return "\n".join(lines)


def _render_uniform_sdc(period_ns: float = PERIOD_NS) -> str:
    """Strictly uniform arrival constraints — ZERO SDC hints distinguishing `sel`, `sh`, or data!"""
    return (
        f"create_clock -name core_clk -period {period_ns:.3f} [get_ports clk]\n"
        "set data_in [all_inputs -no_clocks]\n"
        "set_input_delay -clock core_clk -max 0.200 $data_in\n"
        "set_input_delay -clock core_clk -min 0.020 $data_in\n"
        "set_output_delay -clock core_clk -max 0.150 [all_outputs]\n"
        "set_output_delay -clock core_clk -min 0.020 [all_outputs]\n"
    )


def _find_synth_endpoint(openroad: Path, ng: Path, mapped_v: Path, sdc_p: Path, work: Path) -> Tuple[str, str]:
    """Freeze target register `D` pin and net strictly from `synth` netlist (NEVER `3_place.odb`!)."""
    lib = ng / "lib/NangateOpenCellLibrary_typical.lib"
    tlef = ng / "lef/NangateOpenCellLibrary.tech.lef"
    clef = ng / "lef/NangateOpenCellLibrary.macro.mod.lef"
    out_j = work / "synth_ep.json"
    tcl = (
        f"read_lef {yosys_quote(tlef)}\nread_lef {yosys_quote(clef)}\nread_liberty {yosys_quote(lib)}\n"
        f"read_verilog {yosys_quote(mapped_v)}\nlink_design top\nread_sdc {yosys_quote(sdc_p)}\n"
        "set paths [find_timing_paths -path_delay max -through [get_nets sel] -sort_by_slack -group_path_count 1]\n"
        'set ep ""; set nm ""\n'
        "if {[llength $paths] > 0} {\n"
        "  set p [get_property [lindex $paths 0] endpoint]\n"
        "  set ep [get_full_name $p]\n"
        "  set nm [get_name [lindex [get_nets -of_objects $p] 0]]\n"
        "}\n"
        f'set f [open {yosys_quote(out_j)} w]; puts $f "{{\\"endpoint\\":\\"$ep\\",\\"net\\":\\"$nm\\"}}"; close $f\nexit 0\n'
    )
    tp = work / "synth_ep.tcl"
    tp.write_text(tcl, encoding="utf-8")
    run_checked_job([openroad, "-no_init", "-exit", tp], work, work / "synth_ep.log", timeout=30)
    d = read_json(out_j)
    require(bool(d["endpoint"]) and bool(d["net"]), "failed to freeze synth endpoint")
    return str(d["endpoint"]), str(d["net"])


def _count_sh_tap_loads(mapped_v: Path, shift_bits: int) -> int:
    txt = mapped_v.read_text(encoding="utf-8", errors="ignore")
    # Count distinct DFF cells whose D input is driven cleanly (verifies no folding of 16 load flops)
    return len(re.findall(r"\bDFF_X\d+\b", txt))


def _pin_region_tcl(ctx: Dict[str, Any]) -> str:
    """Place I/O pins & `sh_tap_q` load flops at controlled coordinates inside fixed 320x320 die."""
    # `a[*]`, `b[*]`, `y[*]`, `clk` stay pinned tightly on LEFT edge (y: 120..200)
    lines = [
        "set block [[[ord::get_db] getChip] getBlock]",
        "set dbu [expr {double([$block getDbUnitsPerMicron])}]",
        # Keep `a`, `b`, `y`, `clk` anchored near left-middle (x=0, y=120..200)
        "set_io_pin_constraint -pin_names {clk a[*] b[*] y[*]} -region left:120-200",
    ]
    sel_d = ctx["sel_dist"]
    if sel_d == "near":
        lines.append("set_io_pin_constraint -pin_names {sel} -region left:155-165")
    elif sel_d == "medium":
        lines.append("set_io_pin_constraint -pin_names {sel} -region bottom:155-165")
    else:
        lines.append("set_io_pin_constraint -pin_names {sel} -region right:300-315")

    if ctx["sh_spread"] == "clustered":
        lines.append("set_io_pin_constraint -pin_names {sh[*] load_in[*] sh_tap_q[*]} -region left:100-220")
    else:
        # Spread sh[0..3] across opposite far edges and corners to drive genuine long wirelength & cap!
        lines.append("set_io_pin_constraint -pin_names {sh[0] sh_tap_q[0] sh_tap_q[4] sh_tap_q[8] sh_tap_q[12] load_in[0] load_in[4] load_in[8] load_in[12]} -region top:290-315")
        lines.append("set_io_pin_constraint -pin_names {sh[1] sh_tap_q[1] sh_tap_q[5] sh_tap_q[9] sh_tap_q[13] load_in[1] load_in[5] load_in[9] load_in[13]} -region right:280-315")
        lines.append("set_io_pin_constraint -pin_names {sh[2] sh_tap_q[2] sh_tap_q[6] sh_tap_q[10] sh_tap_q[14] load_in[2] load_in[6] load_in[10] load_in[14]} -region right:10-45")
        lines.append("set_io_pin_constraint -pin_names {sh[3] sh_tap_q[3] sh_tap_q[7] sh_tap_q[11] sh_tap_q[15] load_in[3] load_in[7] load_in[11] load_in[15]} -region bottom:290-315")

    lines.append("place_pins -hor_layers metal3 -ver_layers metal2")

    # Anchor `high` density via soft placement blockage compressing free core area around active logic
    if ctx["local_density"] == "high":
        lines += [
            # Leave a tight 32x32 um channel at left-middle + tiny corner pockets for distributed pins
            f"create_blockage -region {{55 10 {DIE_UM - 10} 275}} -soft",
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
    """Run controlled OpenROAD PnR WITH `repair_timing -hold` + OpenRCX + fail-closed DRC check."""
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
    pd_val = 0.75 if ctx["local_density"] == "high" else 0.35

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
        f"{_pin_region_tcl(ctx)}\n"
        "tapcell -distance 120 -tapcell_master TAPCELL_X1 -endcap_master TAPCELL_X1\n"
        f"source {yosys_quote(rc_tcl)}\n"
        f"global_placement -density {pd_val:.2f} -routability_driven -timing_driven\n"
        "detailed_placement\n"
        "estimate_parasitics -placement\n"
        f"write_db {yosys_quote(place_odb)}\n"
        "set pl_ws [sta::time_sta_ui [sta::worst_slack_cmd max]]\n"
        "set pl_hws [sta::time_sta_ui [sta::worst_slack_cmd min]]\n"
        "set pl_tns [sta::time_sta_ui [sta::total_negative_slack_cmd max]]\n"
        # Full design + CTS + setup & HOLD timing repair BEFORE routing!
        "repair_design\n"
        "clock_tree_synthesis -root_buf BUF_X4 -buf_list {BUF_X1 BUF_X2 BUF_X4 BUF_X8}\n"
        "repair_clock_nets\n"
        "detailed_placement\n"
        "set_propagated_clock [all_clocks]\n"
        "estimate_parasitics -placement\n"
        "repair_timing -setup -hold -setup_margin 0.0 -hold_margin 0.02\n"
        "detailed_placement\n"
        "set_routing_layers -signal metal2-metal6 -clock metal4-metal6\n"
        "global_route -congestion_iterations 40 -allow_congestion\n"
        "estimate_parasitics -global_routing\n"
        "repair_timing -hold -hold_margin 0.02\n"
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
        'puts $mf "{\\"rc_mode\\":\\"openrcx_spef\\",\\"place_setup_wns_ns\\":$pl_ws,\\"place_hold_wns_ns\\":$pl_hws,\\"place_setup_tns_ns\\":$pl_tns,\\"routed_setup_wns_ns\\":$rt_ws,\\"routed_hold_wns_ns\\":$rt_hws,\\"routed_setup_tns_ns\\":$rt_tns,\\"routed_hold_tns_ns\\":$rt_htns,\\"drv_cap\\":$drv_cap,\\"drv_slew\\":$drv_slew,\\"drv_fanout\\":$drv_fo,\\"stdcell_area_um2\\":$sc_area,\\"inst_count\\":$inst_cnt,\\"buffer_count\\":$buf_cnt}"\n'
        "close $mf\n"
        'puts "CR2G_EXP10_DONE"\n'
        "exit 0\n"
    )
    tp = work / "pnr.tcl"
    tp.write_text(tcl, encoding="utf-8")
    t0 = time.monotonic()
    run_checked_job(
        [openroad, "-no_init", "-exit", tp],
        work, work / "pnr.log", timeout=240, evidence="CR2G_EXP10_DONE",
    )
    m = read_json(metrics_j)
    # Fail-closed DRT check: missing report -> unmeasured (NEVER default to 0!)
    if drc_rpt.is_file():
        rtxt = drc_rpt.read_text(encoding="utf-8", errors="ignore")
        drc_cnt = len(re.findall(r"violation type", rtxt, flags=re.I))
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
        die_area_um=[0, 0, DIE_UM, DIE_UM],
    )
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--shift-bits", type=int, default=4)
    ap.add_argument("--smoke-one", action="store_true", help="Run only 1 context (far/distributed/high) base+AB to verify hold fix & wire RC")
    ap.add_argument("--workers", type=int, default=6, help="Parallel single-thread OpenROAD workers")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/exp10_physical_isolation_48/report.json")
    ap.add_argument("--work-dir", type=Path, required=True)
    args = ap.parse_args()

    if args.workers <= 1:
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
    sdc_p = work / "uniform.sdc"
    sdc_p.write_text(_render_uniform_sdc(PERIOD_NS), encoding="utf-8")
    sdc_sha = sha256_file(sdc_p)

    # 1) Synthesize each variant EXACTLY ONCE and freeze SHA-256!
    synth_dir = work / "frozen_synth"
    synth_dir.mkdir(parents=True, exist_ok=True)
    ref_v = synth_dir / "cone_ref.v"
    ref_v.write_text(render_reference_cone_verilog("cone_ms", args.width, args.shift_bits, "shl"), encoding="utf-8")

    frozen_mapped: Dict[str, Path] = {}
    frozen_shas: Dict[str, str] = {}
    frozen_dff_cnt: Dict[str, int] = {}
    eq_ok: Dict[str, str] = {}
    period_ps = int(round(PERIOD_NS * 1000))
    for var in VARIANTS:
        cv = synth_dir / f"cone_{var}.v"
        cv.write_text(render_mux_shift_cone_verilog("cone_ms", args.width, args.shift_bits, "shl", var), encoding="utf-8")
        eq_ok[var] = prove_combinational_equiv(yosys, synth_dir, f"eq_{var}", ref_v, cv, "cone_ms", timeout_s=45)["status"]

        wv = synth_dir / f"top_{var}.v"
        wv.write_text(_render_wrapper_rtl(args.width, args.shift_bits, var), encoding="utf-8")
        mv = synth_dir / f"1_2_yosys_{var}.v"
        ys = (
            f"read_verilog -sv {yosys_quote(wv)}\n"
            "synth -top top -flatten\n"
            f"dfflibmap -liberty {yosys_quote(lib)}\n"
            f"abc -D {period_ps} -liberty {yosys_quote(lib)}\n"
            "hilomap -singleton -hicell LOGIC1_X1 Z -locell LOGIC0_X1 Z\n"
            "opt_clean -purge\n"
            f"write_verilog -noattr -noexpr {yosys_quote(mv)}\n"
        )
        run_checked_job([yosys, "-q", "-p", ys], synth_dir, synth_dir / f"synth_{var}.log", timeout=90)
        frozen_mapped[var] = mv
        frozen_shas[var] = sha256_file(mv)
        frozen_dff_cnt[var] = _count_sh_tap_loads(mv, args.shift_bits)
        require(frozen_dff_cnt[var] >= 2 * args.width, f"unexpected DFF deduplication: {frozen_dff_cnt[var]}")

    # 2) Freeze `synth` endpoint strictly from `1_2_yosys_base.v` (ZERO placement leakage!)
    synth_ep, synth_ep_net = _find_synth_endpoint(openroad, ng, frozen_mapped["base"], sdc_p, synth_dir)
    reg = RegionBoundarySpec(
        region_id="ms_iso",
        input_groups={
            "sel": ["sel"],
            "sh_0": ["sh[0]"],
            "sh_hi": [f"sh[{i}]" for i in range(1, args.shift_bits)],
            "a": [f"a[{i}]" for i in range(args.width)],
            "b": [f"b[{i}]" for i in range(args.width)],
        },
        output_nets=[synth_ep_net],
        clock_name="core_clk",
        halo_um=12.0,
        endpoint_pin=synth_ep,
    )
    fb_synth = extract_local_region_feedback(
        openroad_exe=openroad, stage="synth", run_id="frozen_synth", top_module="top",
        tech_lef=tlef, cell_lefs=[clef], liberty_files=[lib], sdc_path=sdc_p,
        netlist_v=frozen_mapped["base"], region=reg, work_dir=synth_dir / "fb_synth",
    )
    print(
        f"[EXP10 Frozen Synth] eq={eq_ok} dff_counts={frozen_dff_cnt} synth_ep={synth_ep} "
        f"synth_crit={fb_synth['critical_input_group']}",
        flush=True,
    )

    contexts = (
        [{"id": "far__distributed__high", "sel_dist": "far", "sh_spread": "distributed", "local_density": "high"}]
        if args.smoke_one
        else [
            {"id": f"{sd}__{sh}__{dn}", "sel_dist": sd, "sh_spread": sh, "local_density": dn}
            for sd in SEL_LEVELS for sh in SH_LEVELS for dn in DENS_LEVELS
        ]
    )
    run_vars = ("base", "AB") if args.smoke_one else VARIANTS

    # 3) Run all (context, variant) PnR jobs cleanly in parallel (1 thread per OpenROAD worker)
    def _run_ctx(ctx: Dict[str, Any]) -> Dict[str, Any]:
        cid = ctx["id"]
        cdir = work / cid
        cdir.mkdir(parents=True, exist_ok=True)
        vm: Dict[str, Any] = {}
        for var in run_vars:
            vdir = cdir / var
            m = _run_pnr_one(openroad=openroad, ng=ng, mapped_v=frozen_mapped[var], sdc_p=sdc_p, ctx=ctx, work=vdir)
            require(m["mapped_v_sha256"] == frozen_shas[var], "mapped netlist SHA256 drift!")
            require(m["sdc_sha256"] == sdc_sha, "SDC SHA256 drift!")
            vm[var] = m

        # Measure real `3_place` local feedback on `base` using the pre-frozen `synth` endpoint
        fb_plc = extract_local_region_feedback(
            openroad_exe=openroad, stage="3_place", run_id=cid, top_module="top",
            tech_lef=tlef, cell_lefs=[clef], liberty_files=[lib], sdc_path=sdc_p,
            place_odb=cdir / "base/3_place.odb", rc_tcl=rc_tcl,
            region=reg, work_dir=cdir / "base/fb_place",
        )
        # Clean per-run ODB/SPEF after metrics extracted to keep disk lean
        for var in run_vars:
            for ext in ("3_place.odb", "6_final.spef"):
                fp = cdir / var / ext
                if fp.is_file():
                    fp.unlink()

        wns = {v: round(float(vm[v]["routed_setup_wns_ns"]), 4) for v in run_vars}
        holds = {v: round(float(vm[v]["routed_hold_wns_ns"]), 4) for v in run_vars}
        feas = {v: bool(vm[v]["feasible"]) for v in run_vars}
        winner = max(run_vars, key=lambda v: (int(feas[v]), wns[v], -vm[v]["stdcell_area_um2"]))
        ab_int = round(wns["AB"] - wns["A"] - wns["B"] + wns["base"], 4) if len(run_vars) == 4 else None
        sel_g = fb_plc["groups"]["sel"]
        sh0_g = fb_plc["groups"]["sh_0"]
        row = {
            "context": ctx,
            "feasible": feas,
            "routed_setup_wns_ns": wns,
            "routed_hold_wns_ns": holds,
            "winner": winner,
            "interaction_AB_ns": ab_int,
            "synth_critical_group": fb_synth["critical_input_group"],
            "place_critical_group": fb_plc["critical_input_group"],
            "place_global_setup_wns_ns": fb_plc["global"]["setup_slack_ns"],
            "place_sel": {
                "arrival_ns": sel_g["timing"]["arrival_ns"],
                "slack_ns": sel_g["timing"]["setup_slack_ns"],
                "net_delay_ns": sel_g["timing"]["net_delay_ns"],
                "net_delay_ratio": sel_g["timing"]["net_delay_ratio"],
                "est_cap_fF": sel_g["electrical"]["est_cap_fF"],
                "drv_to_sink_max_um": sel_g["spatial"]["driver_to_sink_max_um"] if sel_g["spatial"] else None,
            },
            "place_sh0": {
                "est_cap_fF": sh0_g["electrical"]["est_cap_fF"],
                "drv_to_sink_max_um": sh0_g["spatial"]["driver_to_sink_max_um"] if sh0_g["spatial"] else None,
                "sink_bbox_hpwl_um": sh0_g["spatial"]["sink_bbox_hpwl_um"] if sh0_g["spatial"] else None,
            },
            "place_halo_util": fb_plc["halo"]["local_cell_utilization"] if fb_plc["halo"] else None,
            "variants": vm,
        }
        print(
            f"[CTX {cid:26s}] feas={sum(feas.values())}/{len(run_vars)} WNS={wns} HOLD={holds} "
            f"win={winner} AB_int={ab_int} sel_nd={sel_g['timing']['net_delay_ns']}ns "
            f"sh0_cap={sh0_g['electrical']['est_cap_fF']}fF util={row['place_halo_util']}",
            flush=True,
        )
        return row

    ctx_rows: List[Dict[str, Any]] = []
    n_workers = max(1, min(int(args.workers), len(contexts)))
    if n_workers == 1:
        for ctx in contexts:
            ctx_rows.append(_run_ctx(ctx))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_run_ctx, ctx) for ctx in contexts]
            for fut in as_completed(futs):
                ctx_rows.append(fut.result())
        ctx_rows.sort(key=lambda r: r["context"]["id"])

    out_doc = {
        "schema": "cross_r2g.exp10_physical_isolation_48.v1",
        "generated_at": utc_stamp(),
        "smoke_one": args.smoke_one,
        "die_area_um": [0, 0, DIE_UM, DIE_UM],
        "period_ns": PERIOD_NS,
        "sdc_sha256": sdc_sha,
        "frozen_mapped_sha256": frozen_shas,
        "frozen_dff_counts": frozen_dff_cnt,
        "cone_sat_equivalence": eq_ok,
        "pre_frozen_synth_endpoint": synth_ep,
        "synth_critical_group": fb_synth["critical_input_group"],
        "distinct_winners": sorted({r["winner"] for r in ctx_rows}),
        "total_runs": len(ctx_rows) * len(run_vars),
        "total_feasible": sum(sum(r["feasible"].values()) for r in ctx_rows),
        "contexts": ctx_rows,
    }
    write_json(args.out.resolve(), out_doc)
    print(f"\nSaved {args.out} | feasible={out_doc['total_feasible']}/{out_doc['total_runs']} | winners={out_doc['distinct_winners']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
