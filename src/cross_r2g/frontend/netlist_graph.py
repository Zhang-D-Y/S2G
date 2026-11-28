"""Mapped and coarse Yosys netlist analysis: WL structural deduplication, logic depth, and `src` cones."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple

from ..core.utils import require

_CELL_RE = re.compile(r'^\s*cell\s*\(\s*"?([^")\s]+)"?\s*\)')
_PIN_RE = re.compile(r'^\s*pin\s*\(\s*"?([^")\s]+)"?\s*\)')
_DIR_RE = re.compile(r'^\s*direction\s*:\s*"?(\w+)"?')
_AREA_RE = re.compile(r'^\s*area\s*:\s*([0-9.eE+-]+)')
_SEQ_RE = re.compile(r'^\s*(ff|latch|statetable)\s*\(')

CONST_BITS = {"0", "1", "x", "z"}
COARSE_STATE_TYPES = (
    "$dff", "$adff", "$sdff", "$dffe", "$adffe", "$sdffe", "$sdffce", "$dffsr",
    "$dffsre", "$aldff", "$aldffe", "$dlatch", "$adlatch", "$dlatchsr", "$mem", "$mem_v2",
)
COARSE_STRUCTURAL_OPS = {
    "$add", "$sub", "$alu", "$macc", "$macc_v2", "$mul", "$neg", "$mux", "$pmux",
    "$shl", "$shr", "$sshl", "$sshr", "$shift", "$shiftx", "$eq", "$ne", "$lt",
    "$le", "$gt", "$ge", "$lcu", "$div", "$mod", "$reduce_and", "$reduce_or",
    "$reduce_xor", "$logic_not", "$logic_and", "$logic_or",
}


def parse_liberty_cells(path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Lightweight brace-depth Liberty reader extracting cell area, sequential kind, and pin directions."""
    cells: Dict[str, Dict[str, Any]] = {}
    cell: Dict[str, Any] | None = None
    pin: str | None = None
    depth = cdepth = pdepth = 0
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if cell is None and (m := _CELL_RE.match(line)):
            cell = cells.setdefault(m.group(1), {"area": None, "seq": None, "pins": {}})
            cdepth = depth
        elif cell is not None and pin is None and (m := _PIN_RE.match(line)):
            pin, pdepth = m.group(1), depth
        elif cell is not None and pin is not None and (m := _DIR_RE.match(line)):
            cell["pins"][pin] = m.group(1)
        elif cell is not None and pin is None and (m := _AREA_RE.match(line)):
            cell["area"] = float(m.group(1))
        elif cell is not None and pin is None and (m := _SEQ_RE.match(line)):
            cell["seq"] = cell["seq"] or m.group(1)
        depth += line.count("{") - line.count("}")
        if pin is not None and depth <= pdepth:
            pin = None
        if cell is not None and depth <= cdepth:
            cell = None
    return cells


def infer_area_unit(lib_cells: Dict[str, Dict[str, Any]], lef_sizes: Dict[str, Tuple[float, float]]) -> Dict[str, Any]:
    """Verify whether Liberty area equals LEF width*height (um^2)."""
    both = [(c, v["area"]) for c, v in lib_cells.items() if v["area"] is not None and lef_sizes.get(c)]
    if not both:
        return {"unit": None, "basis": "no cells with both Liberty area and LEF size"}
    bad = [c for c, a in both if abs(a - lef_sizes[c][0] * lef_sizes[c][1]) > 1e-3 * max(a, 1e-9)]
    if bad:
        return {"unit": None, "basis": f"{len(bad)}/{len(both)} cells disagree with LEF width*height"}
    return {"unit": "um^2", "basis": f"Liberty area equals LEF width*height (um) for {len(both)}/{len(both)} cells"}


def _short_hash(*parts: Any) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:24]


def get_top_module(netjson: Dict[str, Any], top: str) -> Dict[str, Any]:
    mods = netjson["modules"]
    mod = mods.get(top) or mods.get("\\" + top)
    require(mod is not None, f"top module {top} missing from netlist JSON")
    return mod


class MappedNetlist:
    """Bit-level view of a flattened technology-mapped top module (`mapped.json`)."""

    def __init__(self, netjson: Dict[str, Any], top: str, lib_cells: Dict[str, Dict[str, Any]]) -> None:
        self.lib = lib_cells
        self.mod = get_top_module(netjson, top)
        self.cells: Dict[str, Dict[str, Any]] = self.mod.get("cells", {})
        self.driver: Dict[Any, Tuple[str, str]] = {}
        self.sinks: Dict[Any, List[Tuple[str, str]]] = defaultdict(list)
        self.unknown: Counter[str] = Counter()

        for pname, p in self.mod.get("ports", {}).items():
            for i, b in enumerate(p["bits"]):
                node = f"port:{p['direction']}:{pname}[{i}]"
                if p["direction"] == "input":
                    self.driver[b] = (node, "")
                else:
                    self.sinks[b].append((node, ""))

        for name, c in self.cells.items():
            pins = self._pins(name)
            if pins is None:
                self.unknown[c["type"]] += 1
                pins = {}
            for pin, bits in c["connections"].items():
                for b in bits:
                    if pins.get(pin) == "output":
                        self.driver[b] = (name, pin)
                    else:
                        self.sinks[b].append((name, pin))

        self.netname: Dict[int, Tuple[str, int, int]] = {}
        for n, w in sorted(self.mod.get("netnames", {}).items(), key=lambda kv: kv[1].get("hide_name", 0)):
            for i, b in enumerate(w["bits"]):
                if isinstance(b, int) and b not in self.netname:
                    self.netname[b] = (n, i, w.get("hide_name", 0))

    def _pins(self, name: str) -> Dict[str, str] | None:
        c = self.cells[name]
        info = self.lib.get(c["type"])
        return info["pins"] if info else (c.get("port_directions") or None)

    def seq_kind(self, name: str) -> str | None:
        info = self.lib.get(self.cells[name]["type"])
        return info["seq"] if info else None

    def input_pins(self, name: str) -> List[Tuple[str, List[Any]]]:
        pins = self._pins(name) or {}
        return [(p, bits) for p, bits in sorted(self.cells[name]["connections"].items()) if pins.get(p) != "output"]

    def counts(self) -> Dict[str, Any]:
        out: Counter[str] = Counter()
        for name, c in self.cells.items():
            out["sequential_cells"] += self.seq_kind(name) == "ff"
            out["latch_cells"] += self.seq_kind(name) == "latch"
            for bits in c["connections"].values():
                out["const_pin_bits"] += sum(b in ("0", "1") for b in bits)
                out["undefined_pin_bits"] += sum(b in ("x", "z") for b in bits)
        undriven = sum(1 for b in self.sinks if isinstance(b, int) and b not in self.driver)
        return {**dict(out), "undriven_bits": undriven, "unknown_cell_types": dict(self.unknown)}

    def logic_depth(self) -> int:
        memo: Dict[str, int] = {}
        stack: set[str] = set()

        def _depth(name: str) -> int:
            if name in memo:
                return memo[name]
            require(name not in stack, f"combinational loop through {name}")
            stack.add(name)
            best = 0
            for _, bits in self.input_pins(name):
                for b in bits:
                    d = self.driver.get(b)
                    if d and not d[0].startswith("port:") and self.seq_kind(d[0]) is None:
                        best = max(best, _depth(d[0]))
            stack.discard(name)
            memo[name] = best + (1 if self.input_pins(name) else 0)
            return memo[name]

        return max((_depth(n) for n in self.cells if self.seq_kind(n) is None), default=0)

    def fingerprint(self, rounds: int = 6) -> str:
        """Name-insensitive Weisfeiler-Lehman hash over mapped cells + top ports (detects synthesis erasure)."""
        label = {c: _short_hash("cell", v["type"]) for c, v in self.cells.items()}

        def _src(b: Any, lab: Dict[str, str]) -> str:
            if b in CONST_BITS:
                return "const:" + str(b)
            d = self.driver.get(b)
            return "undriven" if d is None else (d[0] if d[0].startswith("port:") else _short_hash(lab[d[0]], d[1]))

        for _ in range(rounds):
            fanout: Dict[str, List[str]] = defaultdict(list)
            for c in self.cells:
                for pin, bits in self.input_pins(c):
                    for b in bits:
                        d = self.driver.get(b)
                        if d and not d[0].startswith("port:"):
                            fanout[d[0]].append(_short_hash(d[1], pin, label[c]))
            label = {
                c: _short_hash(
                    label[c],
                    *[_short_hash(p, i, _src(b, label)) for p, bits in self.input_pins(c) for i, b in enumerate(bits)],
                    "|fo",
                    *sorted(fanout[c]),
                )
                for c in self.cells
            }
        outs = [
            _short_hash(n, i, _src(b, label))
            for n, p in sorted(self.mod.get("ports", {}).items())
            if p["direction"] != "input"
            for i, b in enumerate(p["bits"])
        ]
        return _short_hash(*sorted(label.values()), "|po", *outs)


def extract_src_basenames(cell: Dict[str, Any]) -> List[str]:
    return [Path(x).name for x in cell.get("attributes", {}).get("src", "").split("|") if x]


class CoarseNetlist:
    """Coarse Yosys netlist (`synth -run begin:fine`) retaining `src` provenance attributes."""

    def __init__(self, netjson: Dict[str, Any], top: str) -> None:
        self.mod = get_top_module(netjson, top)
        self.cells: Dict[str, Dict[str, Any]] = self.mod.get("cells", {})
        self.driver: Dict[Any, str] = {}
        for name, c in self.cells.items():
            for pin, bits in c["connections"].items():
                if c.get("port_directions", {}).get(pin) == "output":
                    for b in bits:
                        self.driver[b] = name
        self.bits: Dict[str, List[Any]] = {n.lstrip("\\"): w["bits"] for n, w in self.mod.get("netnames", {}).items()}

    def state_cell_count(self) -> int:
        return sum(c["type"] in COARSE_STATE_TYPES for c in self.cells.values())

    def cone_sources(self, signal: str, max_hops: int = 4) -> Dict[str, Any]:
        bits = self.bits.get(signal)
        if not bits:
            return {
                "src": [],
                "mapping_status": "unresolved",
                "confidence": "none",
                "basis": f"signal {signal} not present in coarse netlist",
            }
        frontier = {self.driver.get(b) for b in bits} - {None}
        seen: set[str] = set()
        locs: List[str] = []
        for _ in range(max_hops + 1):
            nxt: set[str] = set()
            for name in sorted(x for x in frontier if x is not None and x not in seen):
                seen.add(name)
                c = self.cells[name]
                locs.extend(f"{c['type']}@{s}" for s in extract_src_basenames(c))
                if c["type"] not in COARSE_STRUCTURAL_OPS and c["type"] not in COARSE_STATE_TYPES:
                    for pin, bs in c["connections"].items():
                        if c.get("port_directions", {}).get(pin) == "input":
                            nxt |= {d for b in bs if (d := self.driver.get(b)) is not None}
            frontier = nxt
            if not frontier:
                break
        locs = sorted(set(locs))
        lines = {re.sub(r"\.\d+-.*$", "", loc.split("@", 1)[1]) for loc in locs}
        conf = "high" if len(lines) == 1 else ("medium" if 1 < len(lines) <= 3 else ("low" if lines else "none"))
        return {
            "src": locs,
            "mapping_status": "partial" if locs else "unresolved",
            "confidence": conf,
            "basis": f"endpoint signal -> coarse driver cone (<= {max_hops} glue hops) -> Yosys src attributes",
        }
