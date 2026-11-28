"""Unit tests for migrated RTL contract gates and deterministic structural rewrite operators."""
from __future__ import annotations

from pathlib import Path
import unittest

from cross_r2g.adapters import BoundPaths
from cross_r2g.core import RTL_POLICY_V2, check_rtl_policy_violation, read_json, validate_spec
from cross_r2g.rewrites import (
    SELECTION_SHIFT_CONFIGS,
    apply_alu_action,
    apply_arithmetic_rewrite,
    enumerate_alu_space,
    initial_arithmetic_state,
    load_alu_vocabulary,
    render_alu_verilog,
    render_pre_norm_shift_jam,
    render_selection_shift,
    selection_shift_oracle,
)


class TestRewritesAndContracts(unittest.TestCase):
    def setUp(self) -> None:
        self.paths = BoundPaths.load()

    def test_benchmark_specs_and_rtl_policy_guard(self) -> None:
        mul8_spec = read_json(self.paths.repo_root / "assets" / "benchmarks" / "mul8" / "spec.json")
        self.assertEqual(len(validate_spec(mul8_spec)), 64)

        good_v = "module top(input signed [7:0] a, output [7:0] y); assign y = $unsigned(a); endmodule"
        self.assertIsNone(check_rtl_policy_violation(good_v, "top", RTL_POLICY_V2))

        bad_attr = "(* keep *) module top(input a, output y); assign y = a; endmodule"
        self.assertIn("attribute", check_rtl_policy_violation(bad_attr, "top", RTL_POLICY_V2) or "")

        bad_sys = "module top(input a, output y); assign y = $random; endmodule"
        self.assertIn("system task", check_rtl_policy_violation(bad_sys, "top", RTL_POLICY_V2) or "")

    def test_arithmetic_trees_mul8_and_cla32(self) -> None:
        s0 = initial_arithmetic_state("mul8")
        s1, blk_mul = apply_arithmetic_rewrite(
            "mul8",
            s0,
            {"op": "sum_tree", "params": {"shape": "balanced", "order": [0, 1, 2, 3, 4, 5, 6, 7]}},
        )
        self.assertIn("always @*", blk_mul)
        self.assertEqual(s1["width"], 16)

        c0 = initial_arithmetic_state("cla32")
        _, blk_cla = apply_arithmetic_rewrite("cla32", c0, {"op": "carry_factor", "params": {"groups": [1, 2, 2, 4]}})
        self.assertIn("assign c4 =", blk_cla)

    def test_alu_datapath_space_and_render_policy_compliance(self) -> None:
        vocab = load_alu_vocabulary(self.paths.repo_root / "configs" / "alu_actions.json")
        ir = read_json(self.paths.repo_root / "assets" / "benchmarks" / "riscv_alu32" / "alu_ir.json")
        space = enumerate_alu_space(ir, vocab)
        self.assertEqual(len(space), 432)
        c0 = space[0]
        c1 = apply_alu_action(ir, vocab, c0, {"op": "set", "dimension": "shifter", "value": "right_merged"})
        rendered = render_alu_verilog(ir, c1)
        self.assertIsNone(check_rtl_policy_violation(rendered, ir["top"], RTL_POLICY_V2))

    def test_selection_shift_and_pre_norm_shift_jam(self) -> None:
        for cfg in SELECTION_SHIFT_CONFIGS.values():
            rtl, reg_doc = render_selection_shift(8, cfg)
            self.assertIsNone(check_rtl_policy_violation(rtl, "select_shift", RTL_POLICY_V2))
            self.assertEqual(len(reg_doc["regions"]), 1)
        self.assertEqual(selection_shift_oracle(3, 5, True, 2, 8), 20)

        # Synthetic minimal `pre_norm` skeleton matching the shift + 28-arm sticky pattern
        cases = "\n".join(f"  {i}: sticky = |adj_op_tmp;" for i in range(28))
        skeleton = (
            "module pre_norm(input clk, input [26:0] adj_op_tmp, input [4:0] exp_diff_sft, output [26:0] adj_op_out);\n"
            "reg sticky;\n"
            "wire [26:0] adj_op_out_sft;\n"
            "assign adj_op_out_sft = adj_op_tmp >> exp_diff_sft;\n"
            f"always @(exp_diff_sft or adj_op_tmp) case(exp_diff_sft)\n{cases}\nendcase\n"
            "assign adj_op_out = adj_op_out_sft | sticky;\nendmodule\n"
        )
        fused = render_pre_norm_shift_jam(skeleton, "jam_msb")
        self.assertIn("s2g_jam_0", fused)
        self.assertIn("wire sticky;", fused)
        self.assertIsNone(check_rtl_policy_violation(fused, "pre_norm", RTL_POLICY_V2))


if __name__ == "__main__":
    unittest.main()
