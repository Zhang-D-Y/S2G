"""Unit and live-tool tests for Step 1 (`mux_shifter_region`) and Step 2 (`local_feedback`)."""
from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import unittest

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import GateError, run_checked_job
from cross_r2g.rewrites.mux_shifter_region import (
    elaborate_to_rtlil_json,
    match_mux_shifter_regions,
    render_mux_shift_cone_verilog,
    render_reference_cone_verilog,
    rewrite_parent_rtlil_inplace,
)
from cross_r2g.triage.local_feedback import (
    RegionBoundarySpec,
    extract_local_region_feedback,
    normalize_local_feedback_payload,
    propose_mux_shift_action,
)
from cross_r2g.verify.combinational import prove_combinational_equiv


class TestMuxShifterRegionAndLocalFeedback(unittest.TestCase):
    def setUp(self) -> None:
        self.bp = BoundPaths.load()
        self.pins = self.bp.resolve_pinned_tools()
        self.yosys = Path(self.pins["YOSYS_EXE"])
        self.openroad = Path(self.pins["OPENROAD_EXE"])
        self.orfs_ng = Path(self.pins["ORFS_ROOT"]) / "flow/platforms/nangate45"

    def test_bidirectional_match_and_nonpow2_equivalence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cr2g_ms_test_") as td:
            work = Path(td)
            # 1) Native `base` inside a sequential parent module (with non-power-of-2 width 12)
            v_base = work / "parent_base.v"
            v_base.write_text(
                "module parent_base(input clk, input [11:0] a, b, input sel, input [3:0] sh, output reg [11:0] q);\n"
                "  wire [11:0] m = sel ? b : a;\n"
                "  wire [11:0] s = m << sh;\n"
                "  always @(posedge clk) q <= s;\n"
                "endmodule\n",
                encoding="utf-8",
            )
            j_base = elaborate_to_rtlil_json(self.yosys, [v_base], "parent_base", work / "base.json", work)
            regs_base = match_mux_shifter_regions(j_base, "parent_base")
            self.assertEqual(len(regs_base), 1)
            self.assertEqual(regs_base[0].native_form, "base")
            self.assertEqual(regs_base[0].shift_op, "shl")
            self.assertEqual(regs_base[0].width, 12)
            self.assertEqual(regs_base[0].shift_bits, 4)

            # Rewrite parent in-place to variant `AB` and verify cone equivalence across all 4 variants
            rw = rewrite_parent_rtlil_inplace(
                j_base, regs_base[0], "AB", work / "parent_AB.v", work / "cone_AB.v", self.yosys, work
            )
            self.assertIn("cr2g_ms_", Path(rw["parent_verilog"]).read_text(encoding="utf-8"))
            self.assertNotIn("(* keep", Path(rw["parent_verilog"]).read_text(encoding="utf-8"))

            ref_v = work / "ref12.v"
            ref_v.write_text(render_reference_cone_verilog("c12", 12, 4, "shl"), encoding="utf-8")
            for var in ("base", "A", "B", "AB"):
                cv = work / f"c12_{var}.v"
                cv.write_text(render_mux_shift_cone_verilog("c12", 12, 4, "shl", var), encoding="utf-8")
                res = prove_combinational_equiv(self.yosys, work, f"eq12_{var}", ref_v, cv, "c12", timeout_s=30)
                self.assertEqual(res["status"], "PASS")

            # 2) Native `A` (`shr, shr -> mux` sharing identical `sh`)
            v_a = work / "parent_A.v"
            v_a.write_text(
                "module parent_A(input [15:0] a, b, input sel, input [3:0] sh, output [15:0] y);\n"
                "  wire [15:0] x0 = a >> sh;\n"
                "  wire [15:0] x1 = b >> sh;\n"
                "  assign y = sel ? x1 : x0;\n"
                "endmodule\n",
                encoding="utf-8",
            )
            j_a = elaborate_to_rtlil_json(self.yosys, [v_a], "parent_A", work / "a.json", work)
            regs_a = match_mux_shifter_regions(j_a, "parent_A")
            self.assertEqual(len(regs_a), 1)
            self.assertEqual(regs_a[0].native_form, "A")
            self.assertEqual(regs_a[0].shift_op, "shr")
            self.assertEqual(regs_a[0].width, 16)

            # 3) Safety rejection: internal mux output also feeds an external port -> MUST NOT match
            v_fanout = work / "parent_fanout.v"
            v_fanout.write_text(
                "module parent_fanout(input [7:0] a, b, input sel, input [2:0] sh, output [7:0] y, output [7:0] tap);\n"
                "  wire [7:0] m = sel ? b : a;\n"
                "  assign tap = m;\n"
                "  assign y = m << sh;\n"
                "endmodule\n",
                encoding="utf-8",
            )
            j_fo = elaborate_to_rtlil_json(self.yosys, [v_fanout], "parent_fanout", work / "fo.json", work)
            diag: dict[str, int] = {}
            regs_fo = match_mux_shifter_regions(j_fo, "parent_fanout", diagnostics=diag)
            self.assertEqual(regs_fo, [])
            self.assertEqual(diag.get("base_rejected_internal_fanout"), 1)

    def test_local_feedback_cutoff_guard_and_rule(self) -> None:
        reg = RegionBoundarySpec(
            region_id="r0",
            input_groups={"sel": ["sel"], "sh_0": ["sh[0]"], "a": ["a[0]"]},
            output_nets=["y[0]"],
        )
        # Reject forbidden post-placement artifacts
        with self.assertRaises(GateError):
            extract_local_region_feedback(
                openroad_exe=self.openroad,
                stage="3_place",
                run_id="t0",
                top_module="dummy",
                tech_lef=self.orfs_ng / "lef/NangateOpenCellLibrary.tech.lef",
                cell_lefs=[self.orfs_ng / "lef/NangateOpenCellLibrary.macro.mod.lef"],
                liberty_files=[self.orfs_ng / "lib/NangateOpenCellLibrary_typical.lib"],
                sdc_path="/tmp/dummy.sdc",
                place_odb="/tmp/6_final.spef",
                region=reg,
                work_dir="/tmp/never",
            )

        # Cross-clock ambiguity & sentinel rejection
        amb = normalize_local_feedback_payload(
            {
                "global": {"setup_ws_raw": 1e30, "setup_tns_raw": 0.0, "endpoints": 2},
                "groups": {
                    "sel": {"timing": {"status": "valid", "slack_raw": 0.1, "clock": "clkA"}, "metrics": {}},
                    "sh_0": {"timing": {"status": "valid", "slack_raw": 0.05, "clock": "clkB"}, "metrics": {}},
                },
            },
            stage="3_place",
            run_id="r1",
            time_unit_ns=1.0,
            cap_unit_ff=1.0,
            sdc_sha256="a" * 64,
            design_artifact_sha256="b" * 64,
        )
        self.assertEqual(amb["status"], "cross_clock_ambiguous")
        self.assertIsNone(amb["global"]["setup_slack_ns"])
        self.assertEqual(propose_mux_shift_action(amb)["action"], "base")

        # Valid selection from sel vs sh_0 vs tie
        for sel_slk, sh_slk, expected in ((0.10, 0.25, "A"), (0.30, 0.05, "B"), (0.20, 0.20, "base")):
            norm = normalize_local_feedback_payload(
                {
                    "global": {"setup_ws_raw": min(sel_slk, sh_slk), "setup_tns_raw": 0.0, "endpoints": 4},
                    "groups": {
                        "sel": {"timing": {"status": "valid", "slack_raw": sel_slk, "cell_delay_raw": 0.1, "net_delay_raw": 0.3, "clock": "core_clk", "endpoint": "u/D"}, "metrics": {"fanout": 4, "est_cap_raw": 12.0, "lib_max_cap_raw": 48.0}},
                        "sh_0": {"timing": {"status": "valid", "slack_raw": sh_slk, "cell_delay_raw": 0.2, "net_delay_raw": 0.1, "clock": "core_clk", "endpoint": "u/D"}, "metrics": {"fanout": 16, "est_cap_raw": 30.0, "lib_max_cap_raw": 48.0}},
                    },
                },
                stage="3_place",
                run_id="r2",
                time_unit_ns=1.0,
                cap_unit_ff=1.0,
                sdc_sha256="a" * 64,
                design_artifact_sha256="b" * 64,
            )
            self.assertEqual(norm["status"], "valid")
            self.assertAlmostEqual(norm["groups"]["sel"]["timing"]["net_delay_ratio"], 0.75, places=4)
            self.assertAlmostEqual(norm["groups"]["sh_0"]["electrical"]["cap_ratio"], 0.625, places=4)
            self.assertEqual(propose_mux_shift_action(norm)["action"], expected)

    def test_live_openroad_synth_and_3place_local_feedback_flip(self) -> None:
        """End-to-end OpenROAD check: verify units AND real synth vs 3_place feedback extraction."""
        with tempfile.TemporaryDirectory(prefix="cr2g_lfb_live_") as td:
            work = Path(td)
            # Add an internal stdcell-driven buffer/register boundary so `lib_max_cap_fF` & `cap_ratio` are verified
            v_src = work / "top.v"
            v_src.write_text(
                "module top(input clk, input [7:0] a, b, input sel, input [2:0] sh, output reg [7:0] y);\n"
                "  reg sel_q;\n"
                "  always @(posedge clk) sel_q <= sel;\n"
                "  wire [7:0] m = sel_q ? b : a;\n"
                "  wire [7:0] s = m << sh;\n"
                "  always @(posedge clk) y <= s;\n"
                "endmodule\n",
                encoding="utf-8",
            )
            sdc = work / "constraint.sdc"
            sdc.write_text(
                "create_clock -name core_clk -period 2.0 [get_ports clk]\n"
                "set_input_delay -clock core_clk -max 0.2 [get_ports {a[*] b[*] sel}]\n"
                "set_input_delay -clock core_clk -max 0.35 [get_ports {sh[*]}]\n"
                "set_output_delay -clock core_clk -max 0.2 [get_ports {y[*]}]\n",
                encoding="utf-8",
            )
            lib = self.orfs_ng / "lib/NangateOpenCellLibrary_typical.lib"
            tech_lef = self.orfs_ng / "lef/NangateOpenCellLibrary.tech.lef"
            cell_lef = self.orfs_ng / "lef/NangateOpenCellLibrary.macro.mod.lef"
            rc_tcl = self.orfs_ng / "setRC.tcl"

            # 1) Synthesize mapped netlist keeping named boundary ports
            mapped_v = work / "mapped.v"
            ys = (
                f"read_verilog -sv {v_src}\n"
                "synth -top top -flatten\n"
                f"dfflibmap -liberty {lib}\n"
                f"abc -D 2000 -liberty {lib}\n"
                "opt_clean -purge\n"
                f"write_verilog -noattr -noexpr {mapped_v}\n"
            )
            run_checked_job([self.yosys, "-q", "-p", ys], work, work / "synth.log", timeout=60)

            # 2) Run fast OpenROAD placement to produce a real `3_place.odb`
            place_odb = work / "3_place.odb"
            place_tcl = work / "place.tcl"
            place_tcl.write_text(
                f"read_lef {tech_lef}\nread_lef {cell_lef}\nread_liberty {lib}\n"
                f"read_verilog {mapped_v}\nlink_design top\nread_sdc {sdc}\n"
                "initialize_floorplan -utilization 45 -aspect_ratio 1 -core_space 4 -site FreePDK45_38x28_10R_NP_162NW_34O\n"
                "make_tracks\n"
                "place_pins -hor_layers metal3 -ver_layers metal2\n"
                "global_placement -density 0.6\n"
                "detailed_placement\n"
                f"write_db {place_odb}\n"
                "exit 0\n",
                encoding="utf-8",
            )
            run_checked_job([self.openroad, "-no_init", "-exit", place_tcl], work, work / "place.log", timeout=90)

            # Discover exact combinational output nets feeding `y_reg/D` via tiny OpenROAD query
            map_json = work / "cone_nets.json"
            map_tcl = work / "cone_nets.tcl"
            map_tcl.write_text(
                f"read_lef {tech_lef}\nread_lef {cell_lef}\nread_liberty {lib}\n"
                f"read_db {place_odb}\n"
                'set outn {}\nforeach p [get_pins -filter {lib_pin_name == D}] { '
                'set n [get_nets -quiet -of_objects $p]; if {[llength $n]>0} { '
                'set nm [get_name [lindex $n 0]]; if {$nm ne "sel"} { lappend outn "\\"$nm\\"" } } }\n'
                f'set f [open {map_json} w]; puts $f "{{\\"out\\":\\[[join [lsort -unique $outn] ,]\\]}}"; close $f\n'
                "exit 0\n",
                encoding="utf-8",
            )
            run_checked_job([self.openroad, "-no_init", "-exit", map_tcl], work, work / "cone_nets.log", timeout=30)
            import json as _json
            d_nets = _json.loads(map_json.read_text(encoding="utf-8"))["out"]

            reg = RegionBoundarySpec(
                region_id="top_ms",
                input_groups={
                    "sel": ["sel_q"],
                    "sh_0": ["sh[0]"],
                    "sh_1": ["sh[1]"],
                    "sh_2": ["sh[2]"],
                    "a": [f"a[{i}]" for i in range(8)],
                    "b": [f"b[{i}]" for i in range(8)],
                },
                output_nets=d_nets,
                clock_name="core_clk",
                halo_um=5.0,
            )
            fb_syn = extract_local_region_feedback(
                openroad_exe=self.openroad,
                stage="synth",
                run_id="live_test",
                top_module="top",
                tech_lef=tech_lef,
                cell_lefs=[cell_lef],
                liberty_files=[lib],
                sdc_path=sdc,
                netlist_v=mapped_v,
                region=reg,
                work_dir=work / "fb_synth",
            )
            fb_plc = extract_local_region_feedback(
                openroad_exe=self.openroad,
                stage="3_place",
                run_id="live_test",
                top_module="top",
                tech_lef=tech_lef,
                cell_lefs=[cell_lef],
                liberty_files=[lib],
                sdc_path=sdc,
                place_odb=place_odb,
                rc_tcl=rc_tcl,
                region=reg,
                work_dir=work / "fb_place",
            )
            # Check stage isolation & metric validity
            self.assertEqual(fb_syn["rc_source"], "zero_wireload")
            self.assertIsNone(fb_syn["halo"])
            self.assertIsNone(fb_syn["groups"]["sel"]["spatial"])
            self.assertEqual(fb_syn["status"], "valid")
            self.assertEqual(fb_plc["rc_source"], "placement_estimated")
            self.assertIsNotNone(fb_plc["halo"])
            self.assertGreater(fb_plc["halo"]["local_cell_utilization"], 0.0)
            self.assertIsNotNone(fb_plc["groups"]["sel"]["spatial"]["driver_to_sink_max_um"])
            self.assertGreater(fb_plc["groups"]["sel"]["electrical"]["est_cap_fF"], 0.0)
            self.assertEqual(fb_plc["status"], "valid")
            # Re-query both cutoffs at one fixed register pin, without selecting by routed QoR.
            from dataclasses import replace
            anchor = fb_syn["groups"]["sel"]["timing"]["endpoint"]
            for stage, inputs in (("synth", dict(netlist_v=mapped_v)),
                                  ("3_place", dict(place_odb=place_odb, rc_tcl=rc_tcl))):
                fixed = extract_local_region_feedback(
                    openroad_exe=self.openroad, stage=stage, run_id="fixed", top_module="top",
                    tech_lef=tech_lef, cell_lefs=[cell_lef], liberty_files=[lib], sdc_path=sdc,
                    region=replace(reg, endpoint_pin=anchor), work_dir=work / ("fixed_"+stage), **inputs)
                self.assertTrue(fixed["comparable"], fixed)
                self.assertEqual(fixed["endpoints_seen"], [anchor])
            # Print compact live summary for empirical unit audit
            print(
                f"\n[LIVE UNIT CHECK] synth global_ws={fb_syn['global']['setup_slack_ns']}ns "
                f"sel_arr={fb_syn['groups']['sel']['timing']['arrival_ns']}ns "
                f"sel_cap={fb_syn['groups']['sel']['electrical']['est_cap_fF']}fF "
                f"prop={propose_mux_shift_action(fb_syn)['action']}"
            )
            print(
                f"[LIVE UNIT CHECK] place global_ws={fb_plc['global']['setup_slack_ns']}ns "
                f"sel_arr={fb_plc['groups']['sel']['timing']['arrival_ns']}ns "
                f"sel_cap={fb_plc['groups']['sel']['electrical']['est_cap_fF']}fF "
                f"sel_net_ratio={fb_plc['groups']['sel']['timing']['net_delay_ratio']} "
                f"halo_util={fb_plc['halo']['local_cell_utilization']} "
                f"prop={propose_mux_shift_action(fb_plc)['action']}"
            )


if __name__ == "__main__":
    unittest.main()
