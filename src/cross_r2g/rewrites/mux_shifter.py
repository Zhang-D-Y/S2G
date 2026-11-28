"""Late-select pushing x shifter stage-order rewrite family (`y = (sel ? b : a) << sh`)."""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

from ..core.utils import canonical_identity, require

REWRITE_VERSION = "cross_r2g.selection-shift.v1"
SELECTION_SHIFT_CONFIGS: Dict[str, Dict[str, str]] = {
    "base": {"selection": "before", "stage_order": "lsb_first"},
    "A": {"selection": "after", "stage_order": "lsb_first"},
    "B": {"selection": "before", "stage_order": "msb_first"},
    "AB": {"selection": "after", "stage_order": "msb_first"},
}


def _shape(width: int) -> Tuple[int, int]:
    require(type(width) is int and width in (4, 8, 16, 32), "width must be 4, 8, 16 or 32")
    return width, int(math.log2(width))


def selection_shift_oracle(a: int, b: int, select: int | bool, shift: int, width: int) -> int:
    width, _ = _shape(width)
    return ((b if select else a) << shift) & ((1 << width) - 1)


def render_selection_shift(width: int, config: Dict[str, str]) -> Tuple[str, Dict[str, Any]]:
    width, sw = _shape(width)
    require(config in SELECTION_SHIFT_CONFIGS.values(), "unsupported selection_shift configuration")
    lines = [
        f"module select_shift(input [{width - 1}:0] a, b,",
        f"  input sel, input [{sw - 1}:0] sh, output [{width - 1}:0] y);",
    ]
    first = len(lines) + 1
    order = list(range(sw))
    if config["stage_order"] == "msb_first":
        order.reverse()
    if config["selection"] == "before":
        lines += [f"wire [{width - 1}:0] selected;", "assign selected = sel ? b : a;"]
        branches = [("shared", "selected")]
    else:
        branches = [("left", "a"), ("right", "b")]

    for branch, previous in branches:
        for level, bit in enumerate(order):
            signal = f"{branch}_stage_{level}"
            lines += [
                f"wire [{width - 1}:0] {signal};",
                f"assign {signal} = sh[{bit}] ? ({previous} << {1 << bit}) : {previous};",
            ]
            previous = signal

    if config["selection"] == "before":
        lines.append(f"assign y = shared_stage_{sw - 1};")
    else:
        lines.append(f"assign y = sel ? right_stage_{sw - 1} : left_stage_{sw - 1};")
    last = len(lines)
    lines += ["endmodule", ""]
    region_doc = {
        "schema": REWRITE_VERSION + ".regions",
        "regions": [
            {
                "id": "select_shift_dataflow",
                "first_line": first,
                "last_line": last,
                "inputs": ["a", "b", "sel", "sh"],
                "outputs": ["y"],
                "semantic_identity": canonical_identity([REWRITE_VERSION, width, "y=(sel?b:a)<<sh modulo 2**width"]),
                "config": dict(config),
            }
        ],
    }
    return "\n".join(lines), region_doc


def render_selection_shift_reference(width: int) -> str:
    width, sw = _shape(width)
    return (
        f"module select_shift(input [{width - 1}:0] a, b, input sel, "
        f"input [{sw - 1}:0] sh, output [{width - 1}:0] y);\n"
        "assign y = (sel ? b : a) << sh;\nendmodule\n"
    )
