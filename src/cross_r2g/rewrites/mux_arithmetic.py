"""One-region RTLIL edits for a shared versus duplicated fixed-width add/sub.

The selected operand may be either side. In particular, c-(s?b:a) must
remain s?(c-b):(c-a). All operations truncate modulo 2**W. Regions may
overlap and are independent choices on the unmodified parent.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

from .mux_shifter_region import _index_drivers_and_sinks
from ..core.utils import require


@dataclass(frozen=True)
class ArithmeticRegion:
    native: str
    operation: str
    selected_port: str
    cells: tuple[str, ...]
    a: tuple
    b: tuple
    common: tuple
    sel: int
    y: tuple

    @property
    def width(self):
        return len(self.y)

    @property
    def key(self):
        return hashlib.sha256(repr(self).encode()).hexdigest()[:20]


def match_arithmetic_regions(mod):
    """Conservative top-module matches. Reject partial buses and shared intermediates."""
    cells = mod["cells"]
    if not any(c["type"] in ("$add", "$sub") for c in cells.values()):
        return []
    drivers, sinks = _index_drivers_and_sinks(mod)
    result = []

    def producer(bus, sink, port):
        if len(set(bus)) != len(bus) or not isinstance(bus[0], int):
            return None
        sources = drivers.get(bus[0], [])
        if len(sources) != 1:
            return None
        name, pin = sources[0]
        if pin != "Y" or name not in cells or cells[name]["connections"]["Y"] != bus:
            return None
        if all(drivers.get(bit) == sources and sinks.get(bit) == [(sink, port)] for bit in bus):
            return name
        return None

    def add(native, op, side, names, a, b, common, sel, y):
        if len(sel) != 1 or type(sel[0]) is not int or a == b:
            return
        if any(len(v) != len(y) for v in (a, b, common)):
            return
        boundary = a + b + common + sel
        if any(bit in ("x", "z") for bit in boundary):
            return
        if len(set(names)) != len(names) or len(set(y)) != len(y):
            return
        internal = {bit for name in names for bit in cells[name]["connections"]["Y"]}
        if internal.intersection(boundary) or any(drivers.get(bit) != [(names[-1], "Y")] for bit in y):
            return
        result.append(ArithmeticRegion(native, op, side, names, tuple(a), tuple(b),
                                       tuple(common), sel[0], tuple(y)))

    for name, cell in sorted(cells.items()):
        op = cell["type"]
        if op not in ("$add", "$sub", "$mux"):
            continue
        p = cell["connections"]
        y = p["Y"]
        if len(y) < 4 or len(p["A"]) != len(y) or len(p["B"]) != len(y):
            continue
        if op != "$mux":
            for side, other in (("A", "B"), ("B", "A")):
                m = producer(p[side], name, side)
                if m and cells[m]["type"] == "$mux":
                    mux = cells[m]["connections"]
                    add("shared", op, side, (m, name), mux["A"], mux["B"], p[other], mux["S"], y)
            continue
        first, second = (producer(p[port], name, port) for port in ("A", "B"))
        if not first or not second:
            continue
        lhs, rhs = cells[first], cells[second]
        kind = lhs["type"]
        if kind not in ("$add", "$sub") or rhs["type"] != kind:
            continue
        l, r = lhs["connections"], rhs["connections"]
        for side, other in (("A", "B"), ("B", "A")):
            right_side = side
            if l[other] != r[other]:
                if kind != "$add" or l[other] != r[side]:
                    continue
                right_side = other
            add("duplicated", kind, side, (first, second, name), l[side],
                r[right_side], l[other], p["S"], y)
            break
    return result


def render_arithmetic_cone(module, width, operation, selected_port, form):
    require(width >= 4 and operation in ("$add", "$sub"), "unsupported arithmetic")
    require(selected_port in ("A", "B") and form in ("shared", "duplicated"), "bad action")
    op = "+" if operation == "$add" else "-"

    def expr(operand):
        return f"({operand} {op} c)" if selected_port == "A" else f"(c {op} {operand})"

    rhs = expr("(sel ? b : a)") if form == "shared" else f"sel ? {expr('b')} : {expr('a')}"
    return (f"module {module}(input [{width-1}:0] a,b,c, input sel, output [{width-1}:0] y);\n"
            f"  assign y = {rhs};\nendmodule\n")


def replace_arithmetic_region(doc, top, region, form):
    """Return a new parent RTLIL JSON and its Verilog cone. Read both before hierarchy."""
    mod = doc["modules"][top]
    require(region in match_arithmetic_regions(mod), "stale region")
    module = f"cr2g_arith_{region.key}"
    instance = f"u_{module}"
    require(module not in doc["modules"] and instance not in mod["cells"], "name collision")
    cone = render_arithmetic_cone(module, region.width, region.operation, region.selected_port, form)
    cells = dict(mod["cells"])
    for name in region.cells:
        del cells[name]
    cells[instance] = dict(hide_name=0, type=module, parameters={}, attributes={},
                           port_directions=dict(a="input", b="input", c="input", sel="input", y="output"),
                           connections=dict(a=list(region.a), b=list(region.b), c=list(region.common),
                                            sel=[region.sel], y=list(region.y)))
    return dict(doc, modules={**doc["modules"], top: dict(mod, cells=cells)}), cone


@dataclass(frozen=True)
class HierarchicalArithmeticRegion:
    """One verified `MUX <-> Add/Sub` region anchored at a specific module & instance path."""

    top_module: str
    module_name: str
    instance_path: Tuple[str, ...]  # e.g. () for top module, or ("u_alu", "u_add") for nested instance
    parent_chain: Tuple[str, ...]   # module names along instance_path, starting with top_module
    module_inst_count: int          # total times `module_name` is instantiated under `top_module`
    region: ArithmeticRegion

    @property
    def key(self) -> str:
        payload = f"{self.top_module}|{'/'.join(self.instance_path)}|{self.module_name}|{self.region.key}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]

    def to_metadata(self) -> dict:
        return {
            "key": self.key,
            "top_module": self.top_module,
            "module_name": self.module_name,
            "instance_path": "/".join(self.instance_path),
            "module_inst_count": self.module_inst_count,
            "in_submodule": bool(self.instance_path),
            "native": self.region.native,
            "operation": self.region.operation,
            "selected_port": self.region.selected_port,
            "width": self.region.width,
            "cells": list(self.region.cells),
            "dynamic_common": any(type(x) is int for x in self.region.common),
            "dynamic_choices": all(any(type(x) is int for x in v) for v in (self.region.a, self.region.b)),
        }


def _resolve_mod_key(mods: dict, name: str) -> str | None:
    if name in mods:
        return name
    if ("\\" + name) in mods:
        return "\\" + name
    stripped = name.lstrip("\\")
    if stripped in mods:
        return stripped
    return None


def match_hierarchical_arithmetic_regions(
    doc: dict,
    top: str,
    *,
    max_depth: int = 8,
    max_regions_per_module: int = 64,
    include_top: bool = True,
) -> list[HierarchicalArithmeticRegion]:
    """Recursively discover strict `MUX <-> Add/Sub` regions across all reachable submodules.

    Avoids mutating unrelated sibling instances by recording the exact `instance_path` so
    `replace_hierarchical_arithmetic_region` specializes only the targeted instance chain.
    """
    mods = doc.get("modules", {})
    top_key = _resolve_mod_key(mods, top)
    if top_key is None:
        return []

    # Cache per-module local matches & count reachable instantiations per module
    local_cache: dict[str, list[ArithmeticRegion]] = {}
    inst_counts: dict[str, int] = {top_key: 1}
    instances: list[tuple[tuple[str, ...], tuple[str, ...], str]] = []

    def _walk(mkey: str, path: tuple[str, ...], chain: tuple[str, ...], depth: int) -> None:
        if depth > max_depth or len(instances) >= 2048:
            return
        instances.append((path, chain, mkey))
        mod = mods[mkey]
        for cname, cell in sorted(mod.get("cells", {}).items()):
            ckey = _resolve_mod_key(mods, cell.get("type", ""))
            if ckey is not None and ckey not in chain:
                inst_counts[ckey] = inst_counts.get(ckey, 0) + 1
                _walk(ckey, (*path, cname), (*chain, ckey), depth + 1)

    _walk(top_key, (), (top_key,), 0)

    out: list[HierarchicalArithmeticRegion] = []
    for path, chain, mkey in instances:
        if not include_top and not path:
            continue
        if mkey not in local_cache:
            local_cache[mkey] = match_arithmetic_regions(mods[mkey])[:max_regions_per_module]
        for reg in local_cache[mkey]:
            out.append(
                HierarchicalArithmeticRegion(
                    top_module=top_key,
                    module_name=mkey,
                    instance_path=path,
                    parent_chain=chain,
                    module_inst_count=inst_counts.get(mkey, 1),
                    region=reg,
                )
            )
    return out


def replace_hierarchical_arithmetic_region(
    doc: dict,
    top: str,
    hregion: HierarchicalArithmeticRegion,
    form: str,
) -> tuple[dict, str]:
    """Replace one region in either `top` or a nested submodule instance (copy-on-write specialization)."""
    mods = doc["modules"]
    top_key = _resolve_mod_key(mods, top)
    require(top_key == hregion.top_module, "hierarchical region top mismatch")
    if not hregion.instance_path:
        return replace_arithmetic_region(doc, top_key, hregion.region, form)

    new_mods = dict(mods)
    target_mkey = hregion.module_name
    edited_sub, cone = replace_arithmetic_region(
        {"modules": {target_mkey: mods[target_mkey]}}, target_mkey, hregion.region, form
    )
    # Give the edited submodule chain unique specialized names so sibling instances stay untouched
    cur_mkey = f"{target_mkey.lstrip(chr(92))}__cr2g_{hregion.key[:12]}"
    require(cur_mkey not in new_mods, f"module name collision: {cur_mkey}")
    new_mods[cur_mkey] = edited_sub["modules"][target_mkey]

    # Walk bottom-up along `parent_chain` re-pointing only the single instance along `instance_path`
    for level in range(len(hregion.instance_path) - 1, -1, -1):
        parent_mkey = hregion.parent_chain[level]
        inst_name = hregion.instance_path[level]
        parent_mod = mods[parent_mkey]
        new_cells = dict(parent_mod["cells"])
        require(inst_name in new_cells, f"instance {inst_name!r} missing in {parent_mkey!r}")
        new_cells[inst_name] = {**new_cells[inst_name], "type": cur_mkey}
        updated_parent = {**parent_mod, "cells": new_cells}
        if level == 0:
            new_mods[parent_mkey] = updated_parent
        else:
            next_mkey = f"{parent_mkey.lstrip(chr(92))}__cr2g_{hregion.key[:12]}_{level}"
            require(next_mkey not in new_mods, f"module name collision: {next_mkey}")
            new_mods[next_mkey] = updated_parent
            cur_mkey = next_mkey

    return {**doc, "modules": new_mods}, cone
