"""Typed structural datapath rewrite space for combinational integer ALUs (`s2g.alu-ir.v1`)."""
from __future__ import annotations

import itertools
from pathlib import Path
import re
from typing import Any, Dict, List

from ..core.utils import read_json, require

IR_SCHEMA = "s2g.alu-ir.v1"
OPS = ("ADD", "SUB", "AND", "OR", "XOR", "NOR", "ANDN", "SLL", "SRL", "SRA", "SLT", "SLTU", "PASS_A", "PASS_B")
ADDER_OPS = ("ADD", "SUB", "SLTU", "SLT")
SHIFT_OPS = ("SLL", "SRL", "SRA")
CLASSES = {
    "arith": ("ADD", "SUB"),
    "logic": ("AND", "OR", "XOR", "NOR", "ANDN", "PASS_A", "PASS_B"),
    "shift": SHIFT_OPS,
    "compare": ("SLT", "SLTU"),
}
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ZERO = "1'b0"


def load_alu_vocabulary(path: str | Path) -> Dict[str, Any]:
    vocab = read_json(path)
    require(vocab.get("schema") == "s2g.alu-actions.v1", "unknown ALU action vocabulary")
    return vocab


def validate_alu_ir(ir: Dict[str, Any]) -> Dict[str, Any]:
    require(ir.get("schema") == IR_SCHEMA, "ALU IR schema must be " + IR_SCHEMA)
    w = ir["width"]
    require(isinstance(w, int) and w >= 2 and (w & (w - 1)) == 0, "width must be a power of two")
    for p in ir["op_ports"] + [ir["a"], ir["b"], ir["y"], ir["top"]]:
        name = p["name"] if isinstance(p, dict) else p
        require(IDENT.fullmatch(name), f"unsafe identifier {name}")
    opw = sum(p["width"] for p in ir["op_ports"])
    seen: set[int] = set()
    for row in ir["ops"]:
        require(row["op"] in OPS, f"unknown op {row['op']}")
        for c in row["codes"]:
            require(0 <= c < 2**opw and c not in seen, f"bad or duplicate opcode {c}")
            seen.add(c)
    require(ir["default"] in OPS, "default must be an op")
    require(
        ir["shift_amount"]["operand"] in ("a", "b") and 2 ** ir["shift_amount"]["bits"] == w,
        "shift amount must be log2(width) bits of operand a or b",
    )
    return ir


def present_ops(ir: Dict[str, Any]) -> set[str]:
    return {row["op"] for row in ir["ops"]} | {ir["default"]}


def enumerate_alu_space(ir: Dict[str, Any], vocab: Dict[str, Any]) -> List[Dict[str, Any]]:
    ops = present_ops(ir)
    adders = [o for o in ADDER_OPS if o in ops]
    shares = [[]] + [list(c) for n in range(2, len(adders) + 1) for c in itertools.combinations(adders, n)]
    dims = vocab["dimensions"]
    shifters = dims["shifter"]["values"] if any(o in ops for o in SHIFT_OPS) else ["separate"]
    styles = dims["shift_style"]["values"] if any(o in ops for o in SHIFT_OPS) else ["native"]
    return [
        {"addsub_share": s, "shifter": sh, "shift_style": st, "select": se}
        for s in shares
        for sh in shifters
        for st in styles
        for se in dims["select"]["values"]
    ]


def alu_config_id(cfg: Dict[str, Any]) -> str:
    return "share-" + ("+".join(cfg["addsub_share"]) or "none") + f".{cfg['shifter']}.{cfg['shift_style']}.{cfg['select']}"


def apply_alu_action(ir: Dict[str, Any], vocab: Dict[str, Any], cfg: Dict[str, Any], action: Dict[str, Any]) -> Dict[str, Any]:
    require(
        isinstance(action, dict) and set(action) == {"op", "dimension", "value"} and action.get("op") == "set",
        "action must contain exactly op=set, dimension, value",
    )
    dim, val = action.get("dimension"), action.get("value")
    require(isinstance(dim, str) and dim in vocab["dimensions"], f"unknown dimension {dim}")
    if dim == "addsub_share":
        ops = present_ops(ir)
        require(isinstance(val, list), "addsub_share takes a list")
        require(
            all(isinstance(o, str) and o in ADDER_OPS and o in ops for o in val) and len(set(val)) == len(val),
            "unknown, absent or repeated adder-sharing member",
        )
        val = [o for o in ADDER_OPS if o in val]
    new_cfg = dict(cfg, **{dim: val})
    require(new_cfg in enumerate_alu_space(ir, vocab), f"{dim}={val} is not valid for this ALU")
    require(new_cfg != cfg, "action does not change the configuration")
    return new_cfg


def _bit_reverse(x: str, w: int) -> str:
    return "{" + ", ".join(f"{x}[{i}]" for i in range(w)) + "}"


def _emit_shift_stages(
    lines: List[str],
    name: str,
    x: str,
    amt: str,
    bits: int,
    w: int,
    left: bool,
    fill: str | None,
    msb_first: bool,
) -> str:
    order = range(bits - 1, -1, -1) if msb_first else range(bits)
    cur = x
    for n, k in enumerate(order):
        s = 1 << k
        nxt = f"{name}_s{n}"
        moved = f"{{{cur}[{w - 1 - s}:0], {s}'b0}}" if left else f"{{{{{s}{{{fill}}}}}, {cur}[{w - 1}:{s}]}}"
        lines.append(f"  wire [{w - 1}:0] {nxt} = {amt}[{k}] ? {moved} : {cur};")
        cur = nxt
    return cur


def render_alu_verilog(ir: Dict[str, Any], cfg: Dict[str, Any], preamble: str = "") -> str:
    validate_alu_ir(ir)
    w, top = ir["width"], ir["top"]
    a, b, y = ir["a"], ir["b"], ir["y"]
    bits = ir["shift_amount"]["bits"]
    ops = present_ops(ir)
    opw = sum(p["width"] for p in ir["op_ports"])
    lines: List[str] = []
    ports = [f"  input [{p['width'] - 1}:0] {p['name']}" for p in ir["op_ports"]]
    ports += [f"  input [{w - 1}:0] {a}", f"  input [{w - 1}:0] {b}", f"  output reg [{w - 1}:0] {y}"]
    lines.append(f"// Rendered by cross_r2g.rewrites.alu_datapath ({alu_config_id(cfg)}) from `{top}`.")
    lines.append(f"module {top}(\n" + ",\n".join(ports) + "\n);")
    opc = "{" + ", ".join(p["name"] for p in ir["op_ports"]) + "}" if len(ir["op_ports"]) > 1 else ir["op_ports"][0]["name"]
    lines.append(f"  wire [{opw - 1}:0] opc = {opc};")
    codes: Dict[str, List[int]] = {}
    for row in ir["ops"]:
        codes.setdefault(row["op"], []).extend(row["codes"])
    for op in OPS:
        if op in codes:
            lines.append(f"  wire is_{op} = " + " || ".join(f"(opc == {opw}'d{c})" for c in sorted(codes[op])) + ";")
    amt = f"{a if ir['shift_amount']['operand'] == 'a' else b}[{bits - 1}:0]"
    lines.append(f"  wire [{bits - 1}:0] sh = {amt};")

    res: Dict[str, str] = {}
    share = [o for o in cfg["addsub_share"] if o in ops]
    if share:
        subs = [o for o in share if o != "ADD"]
        sub_en = "1'b1" if "ADD" not in share else ("(" + " || ".join(f"is_{o}" for o in subs) + ")" if subs else ZERO)
        lines.append(f"  wire sub_en = {sub_en};")
        lines.append(f"  wire [{w}:0] sum = {{1'b0, {a}}} + {{1'b0, {b} ^ {{{w}{{sub_en}}}}}} + sub_en;")
        if "ADD" in share:
            res["ADD"] = f"sum[{w - 1}:0]"
        if "SUB" in share:
            res["SUB"] = f"sum[{w - 1}:0]"
        if "SLTU" in share:
            lines.append(f"  wire lt_u = ~sum[{w}];")
        if "SLT" in share:
            lines.append(f"  wire lt_s = ({a}[{w - 1}] != {b}[{w - 1}]) ? {a}[{w - 1}] : sum[{w - 1}];")
    if "ADD" in ops and "ADD" not in share:
        lines.append(f"  wire [{w - 1}:0] r_add = {a} + {b};")
        res["ADD"] = "r_add"
    if "SUB" in ops and "SUB" not in share:
        lines.append(f"  wire [{w - 1}:0] r_sub = {a} - {b};")
        res["SUB"] = "r_sub"
    if "SLTU" in ops and "SLTU" not in share:
        lines.append(f"  wire lt_u = {a} < {b};")
    if "SLT" in ops and "SLT" not in share:
        lines.append(f"  wire lt_s = $signed({a}) < $signed({b});")
    if "SLTU" in ops:
        res["SLTU"] = f"{{{w - 1}'b0, lt_u}}"
    if "SLT" in ops:
        res["SLT"] = f"{{{w - 1}'b0, lt_s}}"

    for op, expr in (
        ("AND", f"{a} & {b}"),
        ("OR", f"{a} | {b}"),
        ("XOR", f"{a} ^ {b}"),
        ("NOR", f"~({a} | {b})"),
        ("ANDN", f"~{a} & {b}"),
        ("PASS_A", a),
        ("PASS_B", b),
    ):
        if op in ops:
            res[op] = f"({expr})"

    style = cfg["shift_style"]
    staged, msb = style != "native", style == "stages_msb_first"

    def _right(name: str, x: str, fill_expr: str) -> str:
        if staged:
            return _emit_shift_stages(lines, name, x, "sh", bits, w, False, fill_expr, msb)
        lines.append(f"  wire [{w}:0] {name}_x = $signed({{{fill_expr}, {x}}}) >>> sh;")
        return f"{name}_x[{w - 1}:0]"

    def _left(name: str, x: str) -> str:
        if staged:
            return _emit_shift_stages(lines, name, x, "sh", bits, w, True, None, msb)
        lines.append(f"  wire [{w - 1}:0] {name}_x = {x} << sh;")
        return f"{name}_x"

    sops = [o for o in SHIFT_OPS if o in ops]
    org = cfg["shifter"] if sops else "separate"
    if org == "separate":
        if "SLL" in sops:
            res["SLL"] = _left("sll", a)
        if "SRL" in sops:
            res["SRL"] = _right("srl", a, ZERO)
        if "SRA" in sops:
            res["SRA"] = _right("sra", a, f"{a}[{w - 1}]")
    elif org == "right_merged":
        if "SLL" in sops:
            res["SLL"] = _left("sll", a)
        fill = f"is_SRA & {a}[{w - 1}]" if "SRA" in sops else ZERO
        lines.append(f"  wire fill = {fill};")
        r = _right("shr", a, "fill")
        for o in ("SRL", "SRA"):
            if o in sops:
                res[o] = r
    elif org == "reverse_right":
        fill = f"is_SRA & {a}[{w - 1}]" if "SRA" in sops else ZERO
        lines.append(f"  wire fill = {fill};")
        lines.append(f"  wire to_left = {'is_SLL' if 'SLL' in sops else ZERO};")
        lines.append(f"  wire [{w - 1}:0] shin = to_left ? {_bit_reverse(a, w)} : {a};")
        r = _right("shr", "shin", "fill")
        lines.append(f"  wire [{w - 1}:0] shres = {r};")
        lines.append(f"  wire [{w - 1}:0] shout = to_left ? {_bit_reverse('shres', w)} : shres;")
        for o in sops:
            res[o] = "shout"
    else:
        fill = f"is_SRA & {a}[{w - 1}]" if "SRA" in sops else ZERO
        lines.append(f"  wire fill = {fill};")
        rights = [f"is_{o}" for o in ("SRL", "SRA") if o in sops]
        lines.append(f"  wire to_right = {' || '.join(rights) if rights else ZERO};")
        lines.append(f"  wire [{w - 1}:0] shin = to_right ? {_bit_reverse(a, w)} : {a};")
        r = _left("shl", "shin")
        lines.append(f"  wire [{w - 1}:0] shmask = ~({{{w}{{1'b1}}}} << sh);")
        lines.append(f"  wire [{w - 1}:0] shres = {r} | ({{{w}{{fill}}}} & shmask);")
        lines.append(f"  wire [{w - 1}:0] shout = to_right ? {_bit_reverse('shres', w)} : shres;")
        for o in sops:
            res[o] = "shout"

    dflt = res.get(ir["default"]) or {"PASS_A": a, "PASS_B": b}.get(ir["default"])
    require(dflt is not None, "default op must be a pass-through or implemented op")

    groups: Dict[str, List[int]] = {}
    for row in ir["ops"]:
        groups.setdefault(res[row["op"]], []).extend(row["codes"])
    sel = cfg["select"]
    lines.append("  always @* begin")
    if sel == "case":
        lines.append("    case (opc)")
        for expr, cs in groups.items():
            lines.append("      " + ", ".join(f"{opw}'d{c}" for c in sorted(cs)) + f": {y} = {expr};")
        lines.append(f"      default: {y} = {dflt};")
        lines.append("    endcase")
    elif sel == "and_or":
        hit = " || ".join(f"is_{op}" for op in OPS if op in codes)
        terms = [
            f"({{{w}{{(" + " || ".join(f"is_{op}" for op in codes if res[op] == expr) + f")}}}} & {expr})"
            for expr in groups
        ]
        terms.append(f"({{{w}{{~({hit})}}}} & {dflt})")
        lines.append(f"    {y} = " + "\n      | ".join(terms) + ";")
    else:
        first = True
        for _, members in CLASSES.items():
            mine = [op for op in members if op in codes]
            if not mine:
                continue
            cond = " || ".join(f"is_{op}" for op in mine)
            inner: Dict[str, List[str]] = {}
            for op in mine:
                inner.setdefault(res[op], []).append(f"is_{op}")
            chain: str | None = None
            for expr, conds in reversed(list(inner.items())):
                chain = expr if chain is None else f"({' || '.join(conds)}) ? {expr} : {chain}"
            lines.append(f"    {'if' if first else 'else if'} ({cond}) {y} = {chain};")
            first = False
        lines.append(f"    else {y} = {dflt};")
    lines.append("  end")
    lines.append("endmodule")
    return preamble + "\n".join(lines) + "\n"
