"""Regression checks for one-edit cones and decision evidence."""
from pathlib import Path
import tempfile
import unittest

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import GateError
from cross_r2g.rewrites.mux_arithmetic import (
    match_arithmetic_regions, replace_arithmetic_region, render_arithmetic_cone,
)
from cross_r2g.rewrites.mux_shifter_region import (
    elaborate_to_rtlil_json, render_mux_shift_cone_verilog, render_reference_cone_verilog,
)
from cross_r2g.triage.local_feedback import (
    normalize_local_feedback_payload, propose_mux_shift_action, _assert_cutoff_legal_path,
)
from cross_r2g.verify.combinational import prove_combinational_equiv


class ArithmeticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.yosys = BoundPaths.load().resolve_pinned_tools()["YOSYS_EXE"]

    def elaborate(self, tmp, text):
        v = tmp/"parent.v"
        v.write_text(text)
        return elaborate_to_rtlil_json(self.yosys, [v], "parent", tmp/"doc.json", tmp)

    def test_both_orders_and_forms(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for op in ("$add", "$sub"):
                for side in ("A", "B"):
                    for form in ("shared", "duplicated"):
                        text = render_arithmetic_cone("parent", 7, op, side, form)
                        doc = self.elaborate(tmp, text)
                        region, = match_arithmetic_regions(doc["modules"]["parent"])
                        self.assertEqual((region.native,region.selected_port), (form,side))
                        other = "shared" if form == "duplicated" else "duplicated"
                        changed, _ = replace_arithmetic_region(doc,"parent",region,other)
                        self.assertFalse(set(region.cells) & changed["modules"]["parent"]["cells"].keys())
                        with self.assertRaises(GateError):
                            replace_arithmetic_region(changed, "parent", region, form)
                        v = tmp/"alt.v"
                        v.write_text(render_arithmetic_cone("parent",7,op,side,other))
                        prove_combinational_equiv(self.yosys,tmp,"proof",tmp/"parent.v",v,"parent")

    def test_reject_false_neighbors(self):
        with tempfile.TemporaryDirectory() as td:
            for expr in ("assign y = sel ? (a-c) : (c-b);",
                         "assign y = sel ? (a+c) : (b-c);",
                         "wire [6:0] m = sel ? a : b; assign y = m+c; assign tap=m[0];",
                         "wire [6:0] m = sel ? a : b; assign y = {1'b0,m[5:0]}+c;"):
                text = ("module parent(input [6:0] a,b,c, input sel, output [6:0] y, output tap);"
                        +expr+" endmodule")
                self.assertEqual(match_arithmetic_regions(self.elaborate(Path(td),text)["modules"]["parent"]), [])

    def test_fold_non_power_of_two(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for op in ("shl","shr"):
                ref = tmp/"ref.v"
                ref.write_text(render_reference_cone_verilog("top", 11, 7, op))
                for form in ("base","A","B","AB"):
                    v = tmp/"alt.v"
                    v.write_text(render_mux_shift_cone_verilog("top",11,7,op,form,fold_overshift=True))
                    self.assertEqual(v.read_text().count("|sh[6:4]"), 1)
                    prove_combinational_equiv(self.yosys,tmp,"proof",ref,v,"top")


class FeedbackTest(unittest.TestCase):
    def test_no_action_on_partial_or_mismatched_data(self):
        for override in ({"endpoint":"other/D"},{"clock":""},{"slack_raw":1e30},{"status":"unmapped"}):
            timing = {"endpoint":"u/D","clock":"clk","slack_raw":1.0,"status":"valid"}
            raw = {"groups":{"sel":{"timing":dict(timing,slack_raw=-0.1)},
                             "sh_0":{"timing":{**timing,**override}}}}
            norm = normalize_local_feedback_payload(raw, stage="synth",run_id="regression",
                time_unit_ns=1,cap_unit_ff=1,sdc_sha256="a"*64,design_artifact_sha256="b"*64)
            self.assertFalse(norm["comparable"])
            self.assertEqual(propose_mux_shift_action(norm)["action"],"base")

    def test_cutoff_resolves_links(self):
        with tempfile.TemporaryDirectory() as td:
            alias = Path(td)/"local.odb"
            alias.symlink_to(Path(td)/"5_route.odb")
            with self.assertRaises(GateError):
                _assert_cutoff_legal_path(alias,"3_place")
