"""ROVER-inspired typed arithmetic tree restructuring (`mul8`, `cla32`) with lexical guard."""
from __future__ import annotations

from copy import deepcopy
import re
from typing import Any, Dict, List, Tuple

_TOKEN_RE = re.compile(
    r"\s*(\d+'[bBdDhHoO][0-9a-fA-F_]+|'[01]|[A-Za-z_][A-Za-z0-9_]*|\d+"
    r"|===|!==|==|!=|<=|>=|<<|>>|&&|\|\||[()\[\]{}?:;,@*~!&|^=<>+\-/])"
)


def tree_leaves(tree: Any) -> List[int]:
    if type(tree) is int:
        return [tree]
    if not isinstance(tree, list) or len(tree) != 2:
        raise ValueError("sum tree nodes must be two-element lists or integer leaves")
    return tree_leaves(tree[0]) + tree_leaves(tree[1])


def build_sum_tree(order: List[int], shape: str) -> Any:
    if len(order) == 1:
        return order[0]
    k = {"balanced": len(order) // 2, "left": len(order) - 1, "right": 1}[shape]
    return [build_sum_tree(order[:k], shape), build_sum_tree(order[k:], shape)]


def initial_arithmetic_state(design: str) -> Dict[str, Any]:
    if design == "mul8":
        return {"tree": build_sum_tree(list(range(8)), "left"), "width": 16}
    if design == "cla32":
        return {"groups": [1, 2, 3, 4], "width": 1}
    raise ValueError(f"unsupported arithmetic design: {design}")


def apply_arithmetic_rewrite(design: str, parent_state: Dict[str, Any], action: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    if not isinstance(action, dict) or set(action) != {"op", "params"}:
        raise ValueError("expected exactly op and params")
    op, p = action["op"], action["params"]
    if not isinstance(p, dict):
        raise ValueError("params must be an object")

    if design == "mul8":
        if op == "sum_tree" and set(p) == {"shape", "order"}:
            order = p["order"]
            if (
                p["shape"] not in ("balanced", "left", "right")
                or not isinstance(order, list)
                or any(type(x) is not int for x in order)
                or sorted(order) != list(range(8))
            ):
                raise ValueError("invalid shape or partial-product permutation")
            tree = build_sum_tree(order, p["shape"])
        elif op == "rotate" and set(p) == {"path", "direction"}:
            path = p["path"]
            if (
                not isinstance(path, list)
                or len(path) > 6
                or any(type(x) is not int or x not in (0, 1) for x in path)
                or p["direction"] not in ("left", "right")
            ):
                raise ValueError("invalid rotation")
            tree = deepcopy(parent_state["tree"])
            node = tree
            for edge in path:
                if not isinstance(node, list):
                    raise ValueError("rotation path leaves tree")
                node = node[edge]
            if not isinstance(node, list):
                raise ValueError("rotation target is a leaf")
            a, b = node
            if p["direction"] == "left" and isinstance(b, list):
                node[:] = [[a, b[0]], b[1]]
            elif p["direction"] == "right" and isinstance(a, list):
                node[:] = [a[0], [a[1], b]]
            else:
                raise ValueError("rotation pivot is a leaf")
        else:
            raise ValueError("unsupported sum-tree action")

        if sorted(tree_leaves(tree)) != list(range(8)):
            raise ValueError("partial products must occur exactly once")
        state = {"tree": tree, "width": 16}

        def _emit(t: Any) -> str:
            if type(t) is int:
                return f"((B[{t}] === 1'b1) ? ({{8'b0,multiplicand}} << (shift_count + 4'd{t})) : 16'b0)"
            return f"({_emit(t[0])} + {_emit(t[1])})"

        block = f"always @* begin multiplicand=A; shift_count=0; product={_emit(tree)}; shift_count=8; end"
        ok, why = check_arithmetic_block_guard(design, block)
        if not ok:
            raise ValueError(f"arithmetic guard rejected block: {why}")
        return state, block

    if design == "cla32" and op == "carry_factor" and set(p) == {"groups"}:
        groups = p["groups"]
        if (
            not isinstance(groups, list)
            or len(groups) != 4
            or any(type(g) is not int or not 1 <= g <= i for i, g in enumerate(groups, 1))
        ):
            raise ValueError("invalid carry grouping")

        def _carry(n: int, group: int) -> str:
            if n == 0:
                return "c0"
            k = min(n, group)
            terms = ["(" + " & ".join([f"p{i}" for i in range(n, n - j, -1)] + [f"g{n - j}"]) + ")" for j in range(k)]
            terms.append("(" + " & ".join([f"p{i}" for i in range(n, n - k, -1)] + [_carry(n - k, group)]) + ")")
            return "(" + " ^ ".join(terms) + ")"

        block = "\n".join(f"assign c{i} = {_carry(i, g)};" for i, g in enumerate(groups, 1))
        state = {"groups": groups, "width": 1}
        ok, why = check_arithmetic_block_guard(design, block)
        if not ok:
            raise ValueError(f"arithmetic guard rejected block: {why}")
        return state, block

    raise ValueError(f"unsupported action/design: {design}/{op}")


def check_arithmetic_block_guard(design: str, text: str) -> Tuple[bool, str]:
    """Lexical guard ensuring emitted block modifies only allowed target signals without directives/state."""
    try:
        if len(text.encode("utf-8")) > 6000 or any(s in text for s in ("`", "//", "/*", "$")):
            raise ValueError("forbidden text/oversize")
        if re.search(r"\(\*\s*[A-Za-z_]", text):
            raise ValueError("attributes forbidden")
        ts: List[str] = []
        i = 0
        stripped = text.strip()
        while i < len(stripped):
            m = _TOKEN_RE.match(stripped, i)
            if not m:
                raise ValueError("unsupported token")
            ts.append(m.group(1))
            i = m.end()
        clean = " ".join(ts)
        if design == "cla32":
            allowed = {"assign", "c0", "c1", "c2", "c3", "c4", *[f"{x}{n}" for x in ("p", "g") for n in range(1, 5)]}
            if any(t[0].isalpha() and t not in allowed for t in ts):
                raise ValueError("undeclared or forbidden identifier")
            targets: List[str] = []
            for chunk in clean.split(";"):
                if not chunk.strip():
                    continue
                if not chunk.strip().startswith("assign "):
                    raise ValueError("continuous assignments only")
                for part in chunk.strip()[7:].split(","):
                    m = re.fullmatch(r"(c[1-4])\s*=\s*(.+)", part.strip())
                    if not m or "=" in m.group(2):
                        raise ValueError("carry target/expression")
                    targets.append(m.group(1))
            if sorted(targets) != ["c1", "c2", "c3", "c4"]:
                raise ValueError("assign each carry c1..c4 exactly once")
        else:
            if not re.match(r"always\s+@\s*(\*|\(\s*\*\s*\))", clean):
                raise ValueError("one always @* block required")
            allowed = {"always", "begin", "end", "if", "else", "for", "int", "i", "A", "B", "product", "multiplicand", "shift_count"}
            if any(t[0].isalpha() and t not in allowed for t in ts):
                raise ValueError("forbidden identifier or statement")
            if ts.count("always") != 1 or ts.count("for") > 1:
                raise ValueError("one block; at most one fixed loop")
            if "<=" in ts:
                raise ValueError("nonblocking assignment not allowed")
        return True, clean
    except (ValueError, IndexError) as exc:
        return False, str(exc)
