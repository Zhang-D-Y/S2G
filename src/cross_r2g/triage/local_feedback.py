"""Stage-cutoff-enforced local region feedback extractor for `synth` and `3_place`.

Implements Section 3 of `docs/RTL_ACTIONS_AND_FEEDBACK_DRAFT.md` without ever touching
post-placement artifacts (`4_cts*`, `5_route*`, `6_final*`, `*.spef`):

- `stage == "synth"`: reads mapped `1_2_yosys.v` + `constraint.sdc` + Liberty/LEF
  (`rc_source = "zero_wireload"`). Spatial fields are strictly `None`.
- `stage == "3_place"`: reads `3_place.odb` or `3_place.def` + `constraint.sdc` +
  Liberty/LEF + optional ORFS `setRC.tcl` (`rc_source = "placement_estimated"`).
  Runs `estimate_parasitics -placement` in a single OpenROAD batch invocation to extract:
  1. Per-input-group timing through shared `output_nets`: `arrival_ns`, `path_slack_ns`,
     `cell_delay_ns`, `net_delay_ns`, `net_delay_ratio`, `clock_group`, `endpoint`.
  2. Per-net electrical load: `fanout`, `est_cap_fF`, `lib_max_cap_fF`, `cap_ratio`.
  3. Per-net spatial spread (3_place only): `driver_to_sink_mean_um`,
     `driver_to_sink_max_um`, `sink_bbox_dx_um`, `sink_bbox_dy_um`,
     `sink_bbox_hpwl_um`, `sink_bbox_diag_um`.
  4. Region halo congestion context (3_place only): `local_cell_utilization`,
     `local_rudy`, `halo_area_um2`.
  5. Deterministic baseline action rule (`propose_mux_shift_action`) matching draft §4.4.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from ..core.utils import GateError, read_json, require, run_checked_job, sha256_file, tcl_quote, write_json
from .placement_sta import finite_slack

FEEDBACK_SCHEMA = "cross_r2g.local-region-feedback.v2"
FORBIDDEN_CUTOFF_TOKENS = ("4_cts", "5_route", "6_final", ".spef")


@dataclass(frozen=True)
class RegionBoundarySpec:
    """Explicit signal-group boundary contract for a rewritten/monitored RTL region."""

    region_id: str
    input_groups: Mapping[str, Sequence[str]]  # e.g. {"sel": ["sel"], "sh_0": ["sh[0]"], "a": [...], "b": [...]}
    output_nets: Sequence[str]  # e.g. ["y[0]", "y[1]", ...]
    internal_nets: Sequence[str] = ()
    clock_name: str | None = None
    halo_um: float = 10.0
    endpoint_pin: str | None = None  # Same predeclared register D pin at both cutoffs

    def validate(self) -> None:
        require(bool(self.region_id.strip()), "region_id must be non-empty")
        require(bool(self.input_groups) and all(bool(v) for v in self.input_groups.values()),
                "input_groups must contain non-empty net lists")
        require(bool(self.output_nets), "output_nets must be non-empty")
        require(math.isfinite(self.halo_um) and self.halo_um > 0.0, "halo_um must be positive finite")


_LIB_CELL_RE = re.compile(r'^\s*cell\s*\(\s*"?([^")\s]+)"?\s*\)')
_LIB_PIN_RE = re.compile(r'^\s*pin\s*\(\s*"?([^")\s]+)"?\s*\)')
_LIB_MAX_CAP_RE = re.compile(r'^\s*max_capacitance\s*:\s*([0-9.eE+-]+)\s*;')
_LIB_CAP_UNIT_RE = re.compile(r'^\s*capacitive_load_unit\s*\(\s*([0-9.eE+-]+)\s*,\s*([a-zA-Z]+)\s*\)')


def parse_liberty_max_capacitance_ff(liberty_files: Sequence[Path]) -> Dict[Tuple[str, str], float]:
    """Parse exact Liberty `(cell_name, pin_name) -> max_capacitance_fF` across all supplied `.lib` files."""
    out: Dict[Tuple[str, str], float] = {}
    for lpath in liberty_files:
        if not lpath.is_file():
            continue
        cap_scale_to_ff = 1.0
        cell: str | None = None
        pin: str | None = None
        depth = cdepth = pdepth = 0
        for line in lpath.read_text(encoding="utf-8", errors="replace").splitlines():
            if cell is None and (mu := _LIB_CAP_UNIT_RE.match(line)):
                val = float(mu.group(1))
                unit = mu.group(2).lower()
                mult = {"ff": 1.0, "pf": 1e3, "nf": 1e6}.get(unit, 1.0)
                cap_scale_to_ff = val * mult
            if cell is None and (m := _LIB_CELL_RE.match(line)):
                cell = m.group(1)
                cdepth = depth
            elif cell is not None and pin is None and (m := _LIB_PIN_RE.match(line)):
                pin = m.group(1)
                pdepth = depth
            elif cell is not None and pin is not None and (m := _LIB_MAX_CAP_RE.match(line)):
                out[(cell, pin)] = float(m.group(1)) * cap_scale_to_ff
            depth += line.count("{") - line.count("}")
            if pin is not None and depth <= pdepth:
                pin = None
            if cell is not None and depth <= cdepth:
                cell = None
    return out


def _assert_cutoff_legal_path(path: Path, stage: str) -> None:
    s = f"{path} {path.resolve()}".lower()
    if stage == "synth" and any(tok in s for tok in (".odb", ".def", "3_place")):
        raise GateError(f"Physical artifact in synthesis feedback: {path}")
    for tok in FORBIDDEN_CUTOFF_TOKENS:
        if tok in s:
            raise GateError(f"Forbidden post-cutoff artifact {tok!r} in {stage} local feedback input: {path}")


def _tcl_list(items: Sequence[str]) -> str:
    return " ".join(tcl_quote(x) for x in items)


def build_local_feedback_tcl(
    *,
    stage: str,
    top_module: str,
    tech_lef: Path,
    cell_lefs: Sequence[Path],
    liberty_files: Sequence[Path],
    sdc_path: Path,
    region: RegionBoundarySpec,
    out_json: Path,
    netlist_v: Path | None = None,
    place_odb: Path | None = None,
    place_def: Path | None = None,
    rc_tcl: Path | None = None,
    time_unit_ns: float = 1.0,
    cap_unit_ff: float = 1.0,  # OpenSTA UI capacitance unit is converted explicitly via `sta::capacitance_sta_ui`
) -> str:
    """Build a self-contained single-pass OpenROAD Tcl probe emitting structured JSON metrics."""
    region.validate()
    for path in (tech_lef, *cell_lefs, *liberty_files, sdc_path, netlist_v, place_odb, place_def, rc_tcl):
        if path is not None:
            _assert_cutoff_legal_path(Path(path), stage)
    require(stage in ("synth", "3_place"), f"unsupported stage: {stage!r}")
    if stage == "synth":
        require(place_odb is None and place_def is None and rc_tcl is None, "unexpected physical inputs at synthesis")
        require(netlist_v is not None, "netlist_v required for synth stage")
    else:
        require((place_odb is not None) ^ (place_def is not None), "exactly one of place_odb or place_def required for 3_place")

    lines: List[str] = [
        f"read_lef {tcl_quote(tech_lef)}",
    ]
    for clef in cell_lefs:
        lines.append(f"read_lef {tcl_quote(clef)}")
    for lib in liberty_files:
        lines.append(f"read_liberty {tcl_quote(lib)}")

    if stage == "synth":
        lines.append(f"read_verilog {tcl_quote(netlist_v)}")  # type: ignore[arg-type]
        lines.append(f"link_design {tcl_quote(top_module)}")
    elif place_odb is not None:
        lines.append(f"read_db {tcl_quote(place_odb)}")
    else:
        lines.append(f"read_def {tcl_quote(place_def)}")  # type: ignore[arg-type]

    lines.append(f"read_sdc {tcl_quote(sdc_path)}")
    if stage == "3_place":
        if rc_tcl is not None and rc_tcl.is_file():
            lines.append(f"source {tcl_quote(rc_tcl)}")
        lines.append("estimate_parasitics -placement")

    # Helper Tcl procs for JSON escaping and safe net/pin lookup
    is_place = "1" if stage == "3_place" else "0"
    lines += [
        "proc cr2g_jesc {s} {",
        '  regsub -all {\\\\} $s {\\\\\\\\} s',
        '  regsub -all {"} $s {\\"} s',
        '  regsub -all {\n} $s {\\n} s',
        '  regsub -all {\r} $s {\\r} s',
        '  regsub -all {\t} $s {\\t} s',
        '  return $s',
        "}",
        "proc cr2g_jnum {v} {",
        '  if {$v eq "" || [catch {expr {double($v)}} dv]} { return "null" }',
        '  if {$dv != $dv || abs($dv) >= 1e20} { return "null" }',
        '  return [format "%.9g" $dv]',
        "}",
        "proc cr2g_find_net_objs {names} {",
        "  set matched {}",
        "  foreach nm $names {",
        "    set n [get_nets -quiet $nm]",
        '    if {[llength $n] > 0} {',
        "      foreach x $n { lappend matched $x }",
        "    }",
        "  }",
        "  return $matched",
        "}",
        f"set cr2g_endpoint {tcl_quote(region.endpoint_pin or '')}",
        "proc cr2g_path_info {in_names out_names} {",
        "  global cr2g_endpoint",
        "  set restrict {}",
        '  if {$cr2g_endpoint ne ""} {',
        "    set dst [get_pins -quiet $cr2g_endpoint]",
        '    if {[llength $dst] != 1 || [get_full_name [lindex $dst 0]] ne $cr2g_endpoint} {error "Endpoint pin missing or ambiguous"}',
        "    set restrict [list -to $dst]",
        "  }",
        "  set in_nets [cr2g_find_net_objs $in_names]",
        "  set out_nets [cr2g_find_net_objs $out_names]",
        '  if {[llength $in_nets] != [llength $in_names] || [llength $out_nets] != [llength $out_names]} {',
        '    return "{\\"status\\":\\"unmapped\\",\\"path_count\\":0}"',
        "  }",
        "  set paths [find_timing_paths -path_delay max -through $in_nets -through $out_nets {*}$restrict -sort_by_slack -group_path_count 1 -endpoint_path_count 1]",
        "  if {[llength $paths] == 0} {",
        '    return "{\\"status\\":\\"no_path\\",\\"path_count\\":0}"',
        "  }",
        "  set p [lindex $paths 0]",
        "  set slack [get_property $p slack]",
        '  set sp_obj [get_property $p startpoint]',
        '  set ep_obj [get_property $p endpoint]',
        '  set sp [expr {[llength $sp_obj] > 0 ? [get_full_name $sp_obj] : ""}]',
        '  set ep [expr {[llength $ep_obj] > 0 ? [get_full_name $ep_obj] : ""}]',
        '  set clk_name ""',
        "  catch {",
        '    set clk_obj [get_property $p endpoint_clock]',
        '    if {[llength $clk_obj] > 0} { set clk_name [get_name $clk_obj] }',
        "  }",
        "  set cell_d 0.0",
        "  set net_d 0.0",
        '  set arr ""',
        '  set req ""',
        '  set prev_arr ""',
        "  set prev_is_wire_drv 0",
        "  set points {}",
        '  catch { set points [get_property $p points] }',
        "  set pidx 0",
        "  foreach pt $points {",
        '    set pa ""',
        '    catch { set pa [get_property $pt arrival] }',
        '    set pin_obj ""',
        '    catch { set pin_obj [get_property $pt pin] }',
        '    set pdir ""',
        "    set is_port 0",
        '    catch { set pdir [get_property $pin_obj direction] }',
        '    catch { set is_port [sta::Pin_is_top_level_port $pin_obj] }',
        '    if {$pa ne "" && $prev_arr ne "" && ![catch {set dt [expr {double($pa) - double($prev_arr)}]}]} {',
        "      if {$dt < 0.0} { set dt 0.0 }",
        "      if {$prev_is_wire_drv == 1} {",
        "        set net_d [expr {$net_d + $dt}]",
        "      } else {",
        "        set cell_d [expr {$cell_d + $dt}]",
        "      }",
        "    }",
        "    set prev_arr $pa",
        "    set arr $pa",
        '    set prev_is_wire_drv [expr {($pdir eq "output") || ($is_port == 1 && $pidx == 0) ? 1 : 0}]',
        "    incr pidx",
        "  }",
        '  if {$arr ne "" && $slack ne "" && ![catch {set req_calc [expr {double($arr) + double($slack)}]}]} {',
        "    set req $req_calc",
        "  }",
        "  set s_arr [cr2g_jnum $arr]",
        "  set s_req [cr2g_jnum $req]",
        "  set s_slk [cr2g_jnum $slack]",
        "  set s_cd [cr2g_jnum $cell_d]",
        "  set s_nd [cr2g_jnum $net_d]",
        '  return "{\\"status\\":\\"valid\\",\\"path_count\\":1,\\"slack_raw\\":$s_slk,\\"arrival_raw\\":$s_arr,\\"required_raw\\":$s_req,\\"cell_delay_raw\\":$s_cd,\\"net_delay_raw\\":$s_nd,\\"startpoint\\":\\"[cr2g_jesc $sp]\\",\\"endpoint\\":\\"[cr2g_jesc $ep]\\",\\"clock\\":\\"[cr2g_jesc $clk_name]\\"}"',
        "}",
        "proc cr2g_net_elec_geom {net_names is_place} {",
        "  set db [ord::get_db]",
        "  set block [[$db getChip] getBlock]",
        "  set dbu [expr {double([$block getDbUnitsPerMicron])}]",
        "  set sc [sta::cmd_scene]",
        "  set fo_sum 0",
        "  set cap_max 0.0",
        "  set wire_cap_max 0.0",
        "  set pin_cap_max 0.0",
        "  set cap_found 0",
        "  set lib_max_cap_min 1e30",
        "  set lib_max_found 0",
        "  set mapped_count 0",
        "  set drv_refs {}",
        "  set dist_max 0.0",
        "  set dist_sum 0.0",
        "  set dist_cnt 0",
        "  set bbox_hpwl_max 0.0",
        "  set bbox_diag_max 0.0",
        "  set bbox_dx_max 0.0",
        "  set bbox_dy_max 0.0",
        "  set min_inst_x 1e30; set min_inst_y 1e30; set max_inst_x -1e30; set max_inst_y -1e30",
        "  set any_xy 0",
        "  foreach nm $net_names {",
        "    set sta_nets [get_nets -quiet $nm]",
        '    if {[llength $sta_nets] != 1} { continue }',
        "    incr mapped_count",
        "    set sn [lindex $sta_nets 0]",
        "    set dpins [get_pins -quiet -of_objects $sn -filter {direction == output}]",
        "    set spins [get_pins -quiet -of_objects $sn -filter {direction == input}]",
        "    set sp_out [get_ports -quiet -of_objects $sn -filter {direction == output}]",
        "    set fo_sum [expr {$fo_sum + [llength $spins] + [llength $sp_out]}]",
        "    foreach dp $dpins {",
        '      if {![catch {set dinst [get_cells -quiet -of_objects $dp]}]} {',
        '        if {[llength $dinst] > 0} {',
        '          set dref [get_property [lindex $dinst 0] ref_name]',
        '          set dpn [get_property $dp lib_pin_name]',
        '          lappend drv_refs "\\"[cr2g_jesc $dref]:[cr2g_jesc $dpn]\\""',
        "        }",
        "      }",
        "    }",
        '    if {![catch {set cval_si [sta::Net_capacitance $sn $sc max]}]} {',
        "      set cval [sta::capacitance_sta_ui $cval_si]",
        "      if {$cval >= 0 && $cval < 1e20} {",
        "        if {$cval > $cap_max} { set cap_max $cval }",
        "        set cap_found 1",
        "      }",
        "    }",
        '    if {![catch {set wc_si [sta::Net_wire_capacitance $sn $sc max]}]} {',
        "      set wc [sta::capacitance_sta_ui $wc_si]",
        "      if {$wc >= 0 && $wc < 1e20 && $wc > $wire_cap_max} { set wire_cap_max $wc }",
        "    }",
        '    if {![catch {set pc_si [sta::Net_pin_capacitance $sn $sc max]}]} {',
        "      set pc [sta::capacitance_sta_ui $pc_si]",
        "      if {$pc >= 0 && $pc < 1e20 && $pc > $pin_cap_max} { set pin_cap_max $pc }",
        "    }",
        "    if {$is_place == 1} {",
        "      set dnet [$block findNet $nm]",
        '      if {$dnet ne "NULL" && $dnet ne ""} {',
        "        set dx 0.0; set dy 0.0; set has_drv 0",
        "        set sx_list {}; set sy_list {}",
        "        foreach it [$dnet getITerms] {",
        "          set inst [$it getInst]",
        '          set pstat [$inst getPlacementStatus]',
        '          if {$pstat eq "NONE" || $pstat eq "UNPLACED"} { continue }',
        "          set bb [$inst getBBox]",
        "          set cx [expr {0.5 * ([$bb xMin] + [$bb xMax]) / $dbu}]",
        "          set cy [expr {0.5 * ([$bb yMin] + [$bb yMax]) / $dbu}]",
        "          if {$cx < $min_inst_x} { set min_inst_x $cx }",
        "          if {$cy < $min_inst_y} { set min_inst_y $cy }",
        "          if {$cx > $max_inst_x} { set max_inst_x $cx }",
        "          if {$cy > $max_inst_y} { set max_inst_y $cy }",
        "          set any_xy 1",
        '          set io [$it getIoType]',
        '          if {$io eq "OUTPUT"} { set dx $cx; set dy $cy; set has_drv 1 } else { lappend sx_list $cx; lappend sy_list $cy }',
        "        }",
        "        foreach bt [$dnet getBTerms] {",
        '          if {[catch {set bb [$bt getBBox]}]} { continue }',
        "          set cx [expr {0.5 * ([$bb xMin] + [$bb xMax]) / $dbu}]",
        "          set cy [expr {0.5 * ([$bb yMin] + [$bb yMax]) / $dbu}]",
        '          set io [$bt getIoType]',
        '          if {$io eq "INPUT"} { set dx $cx; set dy $cy; set has_drv 1 } else { lappend sx_list $cx; lappend sy_list $cy }',
        "        }",
        "        if {[llength $sx_list] > 0} {",
        "          set sxmin 1e30; set symin 1e30; set sxmax -1e30; set symax -1e30",
        "          foreach sx $sx_list sy $sy_list {",
        "            if {$sx < $sxmin} { set sxmin $sx }",
        "            if {$sy < $symin} { set symin $sy }",
        "            if {$sx > $sxmax} { set sxmax $sx }",
        "            if {$sy > $symax} { set symax $sy }",
        "            if {$has_drv == 1} {",
        "              set dist [expr {abs($sx - $dx) + abs($sy - $dy)}]",
        "              set dist_sum [expr {$dist_sum + $dist}]",
        "              incr dist_cnt",
        "              if {$dist > $dist_max} { set dist_max $dist }",
        "            }",
        "          }",
        "          set wdx [expr {$sxmax - $sxmin}]",
        "          set wdy [expr {$symax - $symin}]",
        "          set hpwl [expr {$wdx + $wdy}]",
        "          set diag [expr {sqrt($wdx*$wdx + $wdy*$wdy)}]",
        "          if {$hpwl > $bbox_hpwl_max} { set bbox_hpwl_max $hpwl }",
        "          if {$diag > $bbox_diag_max} { set bbox_diag_max $diag }",
        "          if {$wdx > $bbox_dx_max} { set bbox_dx_max $wdx }",
        "          if {$wdy > $bbox_dy_max} { set bbox_dy_max $wdy }",
        "        }",
        "      }",
        "    }",
        "  }",
        '  set s_cap [expr {$cap_found ? [cr2g_jnum $cap_max] : "null"}]',
        '  set s_wcap [expr {$cap_found ? [cr2g_jnum $wire_cap_max] : "null"}]',
        '  set s_pcap [expr {$cap_found ? [cr2g_jnum $pin_cap_max] : "null"}]',
        '  set s_lmax [expr {$lib_max_found ? [cr2g_jnum $lib_max_cap_min] : "null"}]',
        '  set s_dmean [expr {$dist_cnt > 0 ? [cr2g_jnum [expr {$dist_sum / $dist_cnt}]] : "null"}]',
        '  set s_dmax [expr {$dist_cnt > 0 ? [cr2g_jnum $dist_max] : "null"}]',
        '  set s_dx [expr {$is_place && $any_xy ? [cr2g_jnum $bbox_dx_max] : "null"}]',
        '  set s_dy [expr {$is_place && $any_xy ? [cr2g_jnum $bbox_dy_max] : "null"}]',
        '  set s_hpwl [expr {$is_place && $any_xy ? [cr2g_jnum $bbox_hpwl_max] : "null"}]',
        '  set s_diag [expr {$is_place && $any_xy ? [cr2g_jnum $bbox_diag_max] : "null"}]',
        '  set s_bb [expr {$any_xy ? "\\[$min_inst_x,$min_inst_y,$max_inst_x,$max_inst_y\\]" : "null"}]',
        '  return "{\\"mapped_nets\\":$mapped_count,\\"total_nets\\":[llength $net_names],\\"fanout\\":$fo_sum,\\"est_cap_raw\\":$s_cap,\\"wire_cap_raw\\":$s_wcap,\\"pin_cap_raw\\":$s_pcap,\\"lib_max_cap_raw\\":$s_lmax,\\"driver_refs\\":\\[[join $drv_refs ","]\\],\\"driver_to_sink_mean_um\\":$s_dmean,\\"driver_to_sink_max_um\\":$s_dmax,\\"sink_bbox_dx_um\\":$s_dx,\\"sink_bbox_dy_um\\":$s_dy,\\"sink_bbox_hpwl_um\\":$s_hpwl,\\"sink_bbox_diag_um\\":$s_diag,\\"bbox_um\\":$s_bb}"',
        "}",
        # Global STA summary (explicitly convert SI seconds -> UI time units!)
        "set g_ws [cr2g_jnum [sta::time_sta_ui [sta::worst_slack_cmd max]]]",
        "set g_tns [cr2g_jnum [sta::time_sta_ui [sta::total_negative_slack_cmd max]]]",
        "set g_ep [llength [sta::endpoints]]",
        f'set out_nets [list {_tcl_list(region.output_nets)}]',
        "set group_json_items {}",
        f"set is_place {is_place}",
    ]

    for gname, gnets in region.input_groups.items():
        lines += [
            f'set g_nets [list {_tcl_list(gnets)}]',
            'set g_path [cr2g_path_info $g_nets $out_nets]',
            'set g_eg [cr2g_net_elec_geom $g_nets $is_place]',
            f'lappend group_json_items "\\"{gname}\\":{{\\"timing\\":$g_path,\\"metrics\\":$g_eg}}"',
        ]

    # Output boundary & optional region halo congestion
    all_reg_nets = list(region.output_nets) + list(region.internal_nets)
    for gnets in region.input_groups.values():
        all_reg_nets.extend(gnets)
    all_reg_nets = sorted(set(all_reg_nets))
    lines += [
        f'set all_reg_nets [list {_tcl_list(all_reg_nets)}]',
        f'set halo_um {region.halo_um:.4f}',
        'set halo_json "null"',
        "if {$is_place == 1} {",
        "  set db [ord::get_db]",
        "  set block [[$db getChip] getBlock]",
        "  set dbu [expr {double([$block getDbUnitsPerMicron])}]",
        "  set rxmin 1e30; set rymin 1e30; set rxmax -1e30; set rymax -1e30; set rany 0",
        "  foreach nm $all_reg_nets {",
        "    set dn [$block findNet $nm]",
        '    if {$dn eq "NULL" || $dn eq ""} { continue }',
        "    foreach it [$dn getITerms] {",
        "      set inst [$it getInst]",
        '      if {[$inst getPlacementStatus] eq "NONE" || [$inst getPlacementStatus] eq "UNPLACED"} { continue }',
        "      set bb [$inst getBBox]",
        "      set x0 [expr {[$bb xMin]/$dbu}]; set y0 [expr {[$bb yMin]/$dbu}]",
        "      set x1 [expr {[$bb xMax]/$dbu}]; set y1 [expr {[$bb yMax]/$dbu}]",
        "      if {$x0 < $rxmin} { set rxmin $x0 }; if {$y0 < $rymin} { set rymin $y0 }",
        "      if {$x1 > $rxmax} { set rxmax $x1 }; if {$y1 > $rymax} { set rymax $y1 }",
        "      set rany 1",
        "    }",
        "  }",
        "  if {$rany == 1} {",
        "    set hx0 [expr {$rxmin - $halo_um}]; set hy0 [expr {$rymin - $halo_um}]",
        "    set hx1 [expr {$rxmax + $halo_um}]; set hy1 [expr {$rymax + $halo_um}]",
        "    set harea [expr {max(1e-6, ($hx1 - $hx0) * ($hy1 - $hy0))}]",
        "    set cell_area 0.0; set cell_cnt 0",
        "    foreach inst [$block getInsts] {",
        '      if {[$inst getPlacementStatus] eq "NONE" || [$inst getPlacementStatus] eq "UNPLACED"} { continue }',
        "      set m [$inst getMaster]",
        '      set cls [$m getType]',
        '      if {$cls eq "CORE_SPACER" || $cls eq "ENDCAP"} { continue }',
        "      set bb [$inst getBBox]",
        "      set x0 [expr {[$bb xMin]/$dbu}]; set y0 [expr {[$bb yMin]/$dbu}]",
        "      set x1 [expr {[$bb xMax]/$dbu}]; set y1 [expr {[$bb yMax]/$dbu}]",
        "      if {$x1 > $hx0 && $x0 < $hx1 && $y1 > $hy0 && $y0 < $hy1} {",
        "        set ox [expr {min($x1, $hx1) - max($x0, $hx0)}]",
        "        set oy [expr {min($y1, $hy1) - max($y0, $hy0)}]",
        "        set cell_area [expr {$cell_area + $ox * $oy}]",
        "        incr cell_cnt",
        "      }",
        "    }",
        "    set rudy_sum 0.0; set net_cnt 0",
        "    foreach dn [$block getNets] {",
        '      set st [$dn getSigType]',
        '      if {$st eq "POWER" || $st eq "GROUND" || $st eq "CLOCK"} { continue }',
        "      set nxmin 1e30; set nymin 1e30; set nxmax -1e30; set nymax -1e30; set np 0",
        "      foreach it [$dn getITerms] {",
        "        set inst [$it getInst]",
        '        if {[$inst getPlacementStatus] eq "NONE" || [$inst getPlacementStatus] eq "UNPLACED"} { continue }',
        "        set bb [$inst getBBox]",
        "        set cx [expr {0.5 * ([$bb xMin] + [$bb xMax]) / $dbu}]",
        "        set cy [expr {0.5 * ([$bb yMin] + [$bb yMax]) / $dbu}]",
        "        if {$cx < $nxmin} { set nxmin $cx }; if {$cy < $nymin} { set nymin $cy }",
        "        if {$cx > $nxmax} { set nxmax $cx }; if {$cy > $nymax} { set nymax $cy }",
        "        incr np",
        "      }",
        "      if {$np >= 2 && $nxmax > $hx0 && $nxmin < $hx1 && $nymax > $hy0 && $nymin < $hy1} {",
        "        set bw [expr {max(0.28, $nxmax - $nxmin)}]",
        "        set bh [expr {max(0.28, $nymax - $nymin)}]",
        "        set hpwl [expr {$bw + $bh}]",
        "        set ox [expr {min($nxmax, $hx1) - max($nxmin, $hx0)}]",
        "        set oy [expr {min($nymax, $hy1) - max($nymin, $hy0)}]",
        "        set ov [expr {max(0.0, $ox * $oy)}]",
        "        set rudy_sum [expr {$rudy_sum + ($hpwl / ($bw * $bh)) * ($ov / $harea)}]",
        "        incr net_cnt",
        "      }",
        "    }",
        "    set util [expr {$cell_area / $harea}]",
        '    set halo_json "{\\"bbox_um\\":\\[$rxmin,$rymin,$rxmax,$rymax\\],\\"halo_bbox_um\\":\\[$hx0,$hy0,$hx1,$hy1\\],\\"halo_area_um2\\":[cr2g_jnum $harea],\\"cells_in_halo\\":$cell_cnt,\\"nets_in_halo\\":$net_cnt,\\"local_cell_utilization\\":[cr2g_jnum $util],\\"local_rudy_inv_um\\":[cr2g_jnum $rudy_sum]}"',
        "  }",
        "}",
        f'set out_file [open {tcl_quote(out_json)} "w"]',
        f'puts $out_file "{{\\"stage\\":\\"{stage}\\",\\"region_id\\":\\"{region.region_id}\\",\\"global\\":{{\\"setup_ws_raw\\":$g_ws,\\"setup_tns_raw\\":$g_tns,\\"endpoints\\":$g_ep}},\\"halo\\":$halo_json,\\"groups\\":{{[join $group_json_items ","]}}}}"',
        "close $out_file",
        'puts "CR2G_LOCAL_FEEDBACK_COMPLETE"',
        "exit 0",
        "",
    ]
    return "\n".join(lines)


def _scale_opt(value: Any, scale: float) -> float | None:
    if value is None or not finite_slack(value):
        return None
    return round(float(value) * scale, 6)


def normalize_local_feedback_payload(
    raw: Mapping[str, Any],
    *,
    stage: str,
    run_id: str,
    time_unit_ns: float,
    cap_unit_ff: float,
    sdc_sha256: str,
    design_artifact_sha256: str,
    expected_clock: str | None = None,
    lib_max_cap_ff_map: Mapping[Tuple[str, str], float] | None = None,
) -> Dict[str, Any]:
    """Normalize raw OpenROAD JSON units, enforce finite checks, and compute critical input group."""
    groups_out: Dict[str, Any] = {}
    clocks_seen: set[str] = set()
    endpoints_seen: set[str] = set()
    complete = True
    valid_group_slacks: List[Tuple[float, str]] = []

    for gname, gdata in raw.get("groups", {}).items():
        tinfo = gdata.get("timing", {})
        minfo = gdata.get("metrics", {})
        t_status = str(tinfo.get("status", "unavailable"))
        slk_ns = _scale_opt(tinfo.get("slack_raw"), time_unit_ns) if t_status == "valid" else None
        arr_ns = _scale_opt(tinfo.get("arrival_raw"), time_unit_ns) if t_status == "valid" else None
        req_ns = _scale_opt(tinfo.get("required_raw"), time_unit_ns) if t_status == "valid" else None
        cd_ns = _scale_opt(tinfo.get("cell_delay_raw"), time_unit_ns) if t_status == "valid" else None
        nd_ns = _scale_opt(tinfo.get("net_delay_raw"), time_unit_ns) if t_status == "valid" else None
        nd_ratio = None
        if cd_ns is not None and nd_ns is not None and (cd_ns + nd_ns) > 1e-12:
            nd_ratio = round(nd_ns / (cd_ns + nd_ns), 6)

        clk = str(tinfo.get("clock") or "").strip()
        if t_status == "valid" and clk:
            clocks_seen.add(clk)
        endpoint = str(tinfo.get("endpoint") or "").strip()
        if t_status == "valid" and slk_ns is not None and clk and endpoint:
            endpoints_seen.add(endpoint)
            valid_group_slacks.append((slk_ns, gname))
        else:
            complete = False
            if t_status == "valid":
                t_status = "unavailable"
        if "total_nets" in minfo and not (minfo.get("mapped_nets") == minfo["total_nets"] and minfo["total_nets"]):
            complete = False

        est_cap = _scale_opt(minfo.get("est_cap_raw"), cap_unit_ff)
        wire_cap = _scale_opt(minfo.get("wire_cap_raw"), cap_unit_ff)
        pin_cap = _scale_opt(minfo.get("pin_cap_raw"), cap_unit_ff)
        lib_max = _scale_opt(minfo.get("lib_max_cap_raw"), cap_unit_ff)
        # Never divide the maximum load of one bit by a different driver's limit.
        single_net = minfo.get("total_nets", 1) == 1
        if not single_net:
            lib_max = None
        if single_net and lib_max is None and lib_max_cap_ff_map:
            cand_limits: List[float] = []
            for dref in minfo.get("driver_refs") or ():
                if ":" in str(dref):
                    mname, pname = str(dref).split(":", 1)
                    if (mname, pname) in lib_max_cap_ff_map:
                        cand_limits.append(float(lib_max_cap_ff_map[(mname, pname)]))
            if cand_limits:
                lib_max = round(min(cand_limits), 6)
        cap_ratio = (
            round(est_cap / lib_max, 6)
            if (est_cap is not None and lib_max is not None and lib_max > 0.0)
            else None
        )
        groups_out[gname] = {
            "timing": {
                "status": "valid" if (t_status == "valid" and slk_ns is not None) else t_status,
                "setup_slack_ns": slk_ns,
                "arrival_ns": arr_ns,
                "required_ns": req_ns,
                "cell_delay_ns": cd_ns,
                "net_delay_ns": nd_ns,
                "net_delay_ratio": nd_ratio,
                "startpoint": tinfo.get("startpoint") or None,
                "endpoint": tinfo.get("endpoint") or None,
                "clock": clk or None,
            },
            "electrical": {
                "mapped_nets": int(minfo.get("mapped_nets") or 0),
                "total_nets": int(minfo.get("total_nets") or 0),
                "fanout": int(minfo.get("fanout") or 0),
                "est_cap_fF": est_cap,
                "wire_cap_fF": wire_cap,
                "pin_cap_fF": pin_cap,
                "lib_max_cap_fF": lib_max,
                "cap_ratio": cap_ratio,
            },
            "spatial": (
                {
                    "driver_to_sink_mean_um": minfo.get("driver_to_sink_mean_um"),
                    "driver_to_sink_max_um": minfo.get("driver_to_sink_max_um"),
                    "sink_bbox_dx_um": minfo.get("sink_bbox_dx_um"),
                    "sink_bbox_dy_um": minfo.get("sink_bbox_dy_um"),
                    "sink_bbox_hpwl_um": minfo.get("sink_bbox_hpwl_um"),
                    "sink_bbox_diag_um": minfo.get("sink_bbox_diag_um"),
                }
                if stage == "3_place"
                else None
            ),
        }

    clock_ambiguous = len(clocks_seen) > 1
    if expected_clock is not None and clocks_seen and clocks_seen != {expected_clock}:
        clock_ambiguous = True

    critical_group: str | None = None
    critical_tie = False
    if complete and not clock_ambiguous and len(endpoints_seen) == 1 and valid_group_slacks:
        valid_group_slacks.sort(key=lambda x: (x[0], x[1]))
        best_slack = valid_group_slacks[0][0]
        tied = [g for s, g in valid_group_slacks if abs(s - best_slack) <= 1e-6]
        critical_tie = len(tied) > 1
        critical_group = tied[0] if len(tied) == 1 else None

    g_raw = raw.get("global", {})
    g_ws = _scale_opt(g_raw.get("setup_ws_raw"), time_unit_ns)
    g_tns = _scale_opt(g_raw.get("setup_tns_raw"), time_unit_ns)
    overall_status = (
        "cross_clock_ambiguous"
        if clock_ambiguous
        else ("valid" if complete and valid_group_slacks else "unavailable")
    )

    return {
        "schema": FEEDBACK_SCHEMA,
        "source": "MEASURED",
        "stage": stage,
        "rc_source": "placement_estimated" if stage == "3_place" else "zero_wireload",
        "run_id": run_id,
        "status": overall_status,
        "clocks_seen": sorted(clocks_seen),
        "endpoints_seen": sorted(endpoints_seen),
        "comparable": overall_status == "valid" and len(endpoints_seen) == 1,
        "critical_input_group": critical_group,
        "critical_tie": critical_tie,
        "provenance": {
            "sdc_sha256": sdc_sha256,
            "design_artifact_sha256": design_artifact_sha256,
        },
        "global": {
            "setup_slack_ns": g_ws,
            "setup_tns_ns": g_tns,
            "endpoints": int(g_raw.get("endpoints") or 0),
        },
        "halo": raw.get("halo") if stage == "3_place" else None,
        "groups": groups_out,
    }


def extract_local_region_feedback(
    *,
    openroad_exe: str | Path,
    stage: str,
    run_id: str,
    top_module: str,
    tech_lef: str | Path,
    cell_lefs: Sequence[str | Path],
    liberty_files: Sequence[str | Path],
    sdc_path: str | Path,
    region: RegionBoundarySpec,
    work_dir: str | Path,
    netlist_v: str | Path | None = None,
    place_odb: str | Path | None = None,
    place_def: str | Path | None = None,
    rc_tcl: str | Path | None = None,
    time_unit_ns: float = 1.0,
    cap_unit_ff: float = 1.0,
    timeout_s: int = 180,
) -> Dict[str, Any]:
    """Run the cutoff-clean single-pass OpenROAD local feedback probe and return normalized metrics."""
    sdc_p = Path(sdc_path)
    _assert_cutoff_legal_path(sdc_p, stage)
    design_artifact: Path
    if stage == "synth":
        require(place_odb is None and place_def is None and rc_tcl is None, "unexpected physical inputs at synthesis")
        require(netlist_v is not None, "netlist_v required for synth stage")
        design_artifact = Path(netlist_v)  # type: ignore[arg-type]
    else:
        require((place_odb is not None) ^ (place_def is not None), "exactly one of place_odb or place_def required")
        design_artifact = Path(place_odb if place_odb is not None else place_def)  # type: ignore[arg-type]
    _assert_cutoff_legal_path(design_artifact, stage)

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    raw_json = work / f"local_fb_{stage}_{region.region_id}.raw.json"
    tcl_path = work / f"local_fb_{stage}_{region.region_id}.tcl"
    tcl_txt = build_local_feedback_tcl(
        stage=stage,
        top_module=top_module,
        tech_lef=Path(tech_lef),
        cell_lefs=[Path(p) for p in cell_lefs],
        liberty_files=[Path(p) for p in liberty_files],
        sdc_path=sdc_p,
        region=region,
        out_json=raw_json,
        netlist_v=Path(netlist_v) if netlist_v is not None else None,
        place_odb=Path(place_odb) if place_odb is not None else None,
        place_def=Path(place_def) if place_def is not None else None,
        rc_tcl=Path(rc_tcl) if rc_tcl is not None else None,
        time_unit_ns=time_unit_ns,
        cap_unit_ff=cap_unit_ff,
    )
    tcl_path.write_text(tcl_txt, encoding="utf-8")
    run_checked_job(
        [openroad_exe, "-no_init", "-exit", tcl_path],
        work,
        work / f"local_fb_{stage}_{region.region_id}.log",
        timeout=timeout_s,
        evidence="CR2G_LOCAL_FEEDBACK_COMPLETE",
    )
    raw = read_json(raw_json)
    lib_max_map = parse_liberty_max_capacitance_ff([Path(p) for p in liberty_files])
    norm = normalize_local_feedback_payload(
        raw,
        stage=stage,
        run_id=run_id,
        time_unit_ns=time_unit_ns,
        cap_unit_ff=cap_unit_ff,
        sdc_sha256=sha256_file(sdc_p),
        design_artifact_sha256=sha256_file(design_artifact),
        expected_clock=region.clock_name,
        lib_max_cap_ff_map=lib_max_map,
    )
    require(raw.get("region_id") == region.region_id and raw.get("stage") == stage, "probe identity mismatch")
    require(set(raw["groups"]) == set(region.input_groups), "probe groups mismatch")
    norm["region_id"] = region.region_id
    norm["endpoint_pin"] = region.endpoint_pin
    if region.endpoint_pin and norm["comparable"]:
        require(norm["endpoints_seen"] == [region.endpoint_pin], "probe endpoint mismatch")
    write_json(work / f"local_fb_{stage}_{region.region_id}.json", norm)
    return norm


def propose_mux_shift_action(
    feedback: Mapping[str, Any],
    *,
    sel_group: str = "sel",
    sh_lsb_group: str = "sh_0",
) -> Dict[str, Any]:
    """Deterministic draft §4.4 baseline rule over local timing feedback (identical rule for synth & 3_place).

    - Ambiguous clock, missing/unavailable paths, or slack tie -> retain `"base"`.
    - Worst path through shared outputs enters via `sel_group` -> propose `"A"` (late-select push).
    - Worst path through shared outputs enters via `sh_lsb_group` -> propose `"B"` (MSB-first order).
    - Otherwise -> retain `"base"`.
    """
    status = str(feedback.get("status", "unavailable"))
    crit = feedback.get("critical_input_group")
    tie = bool(feedback.get("critical_tie", False))
    if status == "valid" and not {sel_group, sh_lsb_group}.issubset(feedback.get("groups", {})):
        status = "missing_control_groups"
    if status == "valid" and not feedback.get("comparable"):
        status = "incomparable_endpoints"
    if status != "valid" or tie or crit is None:
        return {
            "action": "base",
            "reason": f"fallback_base:{status}" if status != "valid" else ("fallback_base:tie" if tie else "fallback_base:no_critical_group"),
            "critical_input_group": crit,
            "stage": feedback.get("stage"),
        }
    if crit == sel_group:
        return {"action": "A", "reason": "worst_path_from_sel", "critical_input_group": crit, "stage": feedback.get("stage")}
    if crit == sh_lsb_group:
        return {"action": "B", "reason": "worst_path_from_sh_lsb", "critical_input_group": crit, "stage": feedback.get("stage")}
    return {"action": "base", "reason": f"worst_path_from_{crit}", "critical_input_group": crit, "stage": feedback.get("stage")}
