"""Cross-operator right-shift + sticky-bit fusion (`shiftRightJam`) inside FPU `pre_norm`."""
from __future__ import annotations

import re
from typing import Tuple

from ..core.utils import require

SHIFT_JAM_CHOICES: Tuple[str, ...] = ("base", "control_msb", "jam_lsb", "jam_msb")


def render_pre_norm_shift_jam(source_verilog: str, choice: str) -> str:
    """Rewrite alignment right-shift and sticky-case in `pre_norm` into fused staged shift-jam logic."""
    require(choice in SHIFT_JAM_CHOICES, f"unknown shift-jam choice: {choice}")
    require("module pre_norm(" in source_verilog, "unsupported parent source (expected module pre_norm)")
    shift_pat = r"assign\s+adj_op_out_sft\s*=\s*adj_op_tmp\s*>>\s*exp_diff_sft\s*;"
    sticky_pat = r"always\s*@\(exp_diff_sft or adj_op_tmp\).*?endcase"
    require(len(re.findall(shift_pat, source_verilog)) == 1, "shift source revision differs")
    block = re.search(sticky_pat, source_verilog, re.S)
    require(block is not None, "sticky case block missing")
    require(len(re.findall(r"\b\d+:\s*sticky\s*=", block.group(0))) == 28, "unexpected sticky case count")
    if choice == "base":
        return source_verilog

    lines = []
    value = "adj_op_tmp"
    jam = "1'b0"
    order = range(5) if choice == "jam_lsb" else reversed(range(5))
    for bit in order:
        amount = 1 << bit
        n = f"s2g_shift_{bit}"
        lines.append(f"wire [26:0] {n} = exp_diff_sft[{bit}] ? ({value} >> {amount}) : {value};")
        if choice.startswith("jam_"):
            j = f"s2g_jam_{bit}"
            lines.append(f"wire {j} = {jam} | (exp_diff_sft[{bit}] & (|{value}[{amount - 1}:0]));")
            jam = j
        value = n
    lines.append("assign adj_op_out_sft = " + value + ";")
    result = re.sub(shift_pat, "\n".join(lines), source_verilog, count=1)
    if choice.startswith("jam_"):
        result, cnt = re.subn(r"\breg\s+sticky\s*;", "wire sticky;", result, count=1)
        require(cnt == 1, "sticky declaration changed")
        result = re.sub(sticky_pat, "assign sticky = " + jam + ";", result, count=1, flags=re.S)
    return result
