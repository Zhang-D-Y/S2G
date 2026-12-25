"""Bidirectional RTLIL matcher & in-place region rewriter for `MUX <-> Shifter` cones.

Extends `mux_shifter.py` from standalone synthetic modules to real parent RTL designs
(both combinational and sequential). Works at the Yosys RTLIL JSON level (post-`proc`,
pre-`techmap`/`abc`, ZERO `(* keep *)` attributes):

- Native `base` (`mux_before_shift`):
    `y = (sel ? b : a) << sh`  or  `y = (sel ? b : a) >> sh`
- Native `A` (`shift_before_mux`):
    `y = sel ? (b << sh) : (a << sh)`  or  `y = sel ? (b >> sh) : (a >> sh)`

Semantics enforced:
- Unsigned zero-fill logical shift (`$shl` / `$shr` with `A_SIGNED == 0`, `B_SIGNED == 0`)
- Equal input/output width `W >= 4` (`Y_WIDTH == A_WIDTH == MUX_WIDTH`)
- Non-constant shift amount `sh` of width `S >= 2` (so LSB-first vs MSB-first stage order differs)
- Arbitrary `W` and `S` supported accurately: stages with `(1 << k) >= W` zero-fill cleanly
- Intermediate wire(s) strictly single-consumer inside the matched cone (no external fanout)
  so in-place replacement preserves exact parent functionality without extra dangling logic.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from ..core.utils import read_json, require, run_checked_job, sha256_file, write_json, yosys_quote
from .mux_shifter import SELECTION_SHIFT_CONFIGS

REGION_SCHEMA = "cross_r2g.mux-shifter-region.v1"
_CONST_BITS = {"0", "1", "x", "z"}
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class MatchedMuxShiftRegion:
    """One verified bidirectional `MUX <-> Shifter` cone found in an elaborated RTLIL module."""

    region_id: str
    top_module: str
    native_form: str  # "base" (mux_before_shift) | "A" (shift_before_mux)
    shift_op: str  # "shl" | "shr"
    width: int
    shift_bits: int
    mux_cell: str
    shift_cells: Tuple[str, ...]
    internal_cells: Tuple[str, ...]
    a_bits: Tuple[Any, ...]
    b_bits: Tuple[Any, ...]
    sel_bit: Any
    sh_bits: Tuple[Any, ...]
    y_bits: Tuple[Any, ...]
    src_hint: str

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "schema": REGION_SCHEMA,
            "region_id": self.region_id,
            "top_module": self.top_module,
            "native_form": self.native_form,
            "shift_op": self.shift_op,
            "width": self.width,
            "shift_bits": self.shift_bits,
            "mux_cell": self.mux_cell,
            "shift_cells": list(self.shift_cells),
            "internal_cells": list(self.internal_cells),
            "src_hint": self.src_hint,
        }


def _is_const_bit(bit: Any) -> bool:
    return isinstance(bit, str) and bit in _CONST_BITS


def _is_nonconst_bus(bits: Sequence[Any]) -> bool:
    return any(isinstance(b, int) for b in bits)


def _int_param(params: Mapping[str, Any], key: str, default: int = 0) -> int:
    val = params.get(key, default)
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default
        if all(ch in "01" for ch in s):
            return int(s, 2)
        return int(s, 0)
    return int(val)


def _safe_verilog_ident(name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.lstrip("\\"))
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"{fallback}_{cleaned}"
    return cleaned if _IDENT_RE.fullmatch(cleaned) else fallback


def _index_drivers_and_sinks(mod: Mapping[str, Any]) -> Tuple[Dict[int, List[Tuple[str, str]]], Dict[int, List[Tuple[str, str]]]]:
    """Map each integer RTLIL net bit to its driving (cell, port) and sink (cell, port) lists."""
    drivers: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
    sinks: Dict[int, List[Tuple[str, str]]] = defaultdict(list)

    for pname, p in mod.get("ports", {}).items():
        pdir = p.get("direction", "")
        for b in p.get("bits", []):
            if not isinstance(b, int):
                continue
            if pdir == "input":
                drivers[b].append((f"port:{pname}", "in"))
            elif pdir == "output":
                sinks[b].append((f"port:{pname}", "out"))
            else:
                drivers[b].append((f"port:{pname}", pdir))
                sinks[b].append((f"port:{pname}", pdir))

    for cname, cell in mod.get("cells", {}).items():
        pdirs = cell.get("port_directions", {})
        for port, bits in cell.get("connections", {}).items():
            direction = pdirs.get(port, "input")
            for b in bits:
                if not isinstance(b, int):
                    continue
                if direction == "output":
                    drivers[b].append((cname, port))
                elif direction == "input":
                    sinks[b].append((cname, port))
                else:
                    drivers[b].append((cname, port))
                    sinks[b].append((cname, port))
    return drivers, sinks


def _bits_driven_exclusively_by(
    bits: Sequence[Any],
    expected_cell: str,
    expected_port: str,
    drivers: Mapping[int, List[Tuple[str, str]]],
) -> bool:
    if not bits:
        return False
    for b in bits:
        if not isinstance(b, int):
            return False
        ds = drivers.get(b, [])
        if len(ds) != 1 or ds[0] != (expected_cell, expected_port):
            return False
    return True


def _bits_consumed_only_by(
    bits: Sequence[Any],
    allowed_cells: set[str],
    sinks: Mapping[int, List[Tuple[str, str]]],
) -> bool:
    for b in bits:
        if not isinstance(b, int):
            return False
        for cname, _ in sinks.get(b, []):
            if cname not in allowed_cells:
                return False
    return True


def _is_valid_logical_shift(cell: Mapping[str, Any], *, min_width: int, min_shift_bits: int) -> str | None:
    ctype = cell.get("type", "")
    if ctype not in ("$shl", "$shr"):
        return None
    params = cell.get("parameters", {})
    if _int_param(params, "A_SIGNED", 0) != 0 or _int_param(params, "B_SIGNED", 0) != 0:
        return None
    conns = cell.get("connections", {})
    a_bits = conns.get("A", [])
    b_bits = conns.get("B", [])
    y_bits = conns.get("Y", [])
    if len(y_bits) != len(a_bits) or len(a_bits) < min_width:
        return None
    if len(b_bits) < min_shift_bits or not _is_nonconst_bus(b_bits):
        return None
    # Count non-constant shift bits: if <= 1 non-constant bit, LSB-first and MSB-first collapse identically
    if sum(1 for b in b_bits if isinstance(b, int)) < 2:
        return None
    # Also ensure at least 2 distinct shift bits have (1 << k) < width
    active_stages = sum(1 for k, b in enumerate(b_bits) if isinstance(b, int) and (1 << k) < len(a_bits))
    if active_stages < 2:
        return None
    return "shl" if ctype == "$shl" else "shr"


def match_mux_shifter_regions(
    rtlil_json: Mapping[str, Any],
    top_module: str,
    *,
    min_width: int = 4,
    min_shift_bits: int = 2,
    diagnostics: Dict[str, int] | None = None,
) -> List[MatchedMuxShiftRegion]:
    """Scan an elaborated RTLIL JSON module and return all safe bidirectional `MUX <-> Shifter` regions."""
    mods = rtlil_json.get("modules", {})
    mod = mods.get(top_module) or mods.get("\\" + top_module)
    require(mod is not None, f"top module {top_module!r} missing from RTLIL JSON")

    cells: Mapping[str, Mapping[str, Any]] = mod.get("cells", {})
    drivers, sinks = _index_drivers_and_sinks(mod)
    diag = diagnostics if diagnostics is not None else {}

    def _bump(key: str) -> None:
        diag[key] = diag.get(key, 0) + 1

    # Also build reverse index from output bit -> cell name for exact bus checks
    out_cell_of_bit: Dict[int, Tuple[str, str]] = {}
    for cname, cell in cells.items():
        pdirs = cell.get("port_directions", {})
        for port, bits in cell.get("connections", {}).items():
            if pdirs.get(port) == "output":
                for b in bits:
                    if isinstance(b, int):
                        out_cell_of_bit[b] = (cname, port)

    regions: List[MatchedMuxShiftRegion] = []
    consumed_cells: set[str] = set()

    # Pass 1: Native `base` (`$mux -> $shl / $shr`)
    for sh_name, sh_cell in sorted(cells.items()):
        shift_op = _is_valid_logical_shift(sh_cell, min_width=min_width, min_shift_bits=min_shift_bits)
        if shift_op is None:
            if sh_cell.get("type") in ("$shl", "$shr"):
                _bump("shift_rejected_shape_or_const")
            continue
        _bump("valid_var_shift_cells")
        conns = sh_cell["connections"]
        a_bus = conns["A"]
        b_bus = conns["B"]
        y_bus = conns["Y"]

        # Check if all bits of `a_bus` come from the exact same `$mux` output `Y`
        src_candidates = {out_cell_of_bit.get(b) for b in a_bus if isinstance(b, int)}
        if len(src_candidates) != 1 or None in src_candidates or any(_is_const_bit(b) for b in a_bus):
            continue
        mux_name, mux_port = next(iter(src_candidates))  # type: ignore[misc]
        mux_cell = cells.get(mux_name)
        if mux_cell is None or mux_cell.get("type") != "$mux" or mux_port != "Y":
            continue
        if mux_name in consumed_cells or sh_name in consumed_cells:
            continue
        m_conns = mux_cell["connections"]
        if m_conns["Y"] != a_bus or len(m_conns["S"]) != 1 or not isinstance(m_conns["S"][0], int):
            _bump("base_rejected_mux_wiring")
            continue
        if not _bits_driven_exclusively_by(a_bus, mux_name, "Y", drivers):
            _bump("base_rejected_multi_driver")
            continue
        if not _bits_consumed_only_by(a_bus, {sh_name}, sinks):
            _bump("base_rejected_internal_fanout")
            continue

        sig_id = hashlib.sha256(
            f"{top_module}|base|{shift_op}|{mux_name}|{sh_name}".encode("utf-8")
        ).hexdigest()[:10]
        src_hint = str(
            sh_cell.get("attributes", {}).get("src")
            or mux_cell.get("attributes", {}).get("src")
            or ""
        )
        regions.append(
            MatchedMuxShiftRegion(
                region_id=f"ms_{sig_id}",
                top_module=top_module,
                native_form="base",
                shift_op=shift_op,
                width=len(y_bus),
                shift_bits=len(b_bus),
                mux_cell=mux_name,
                shift_cells=(sh_name,),
                internal_cells=(mux_name, sh_name),
                a_bits=tuple(m_conns["A"]),
                b_bits=tuple(m_conns["B"]),
                sel_bit=m_conns["S"][0],
                sh_bits=tuple(b_bus),
                y_bits=tuple(y_bus),
                src_hint=src_hint,
            )
        )
        consumed_cells.update((mux_name, sh_name))
        _bump("matched_native_base")

    # Pass 2: Native `A` (`$shl, $shl -> $mux` or `$shr, $shr -> $mux` sharing identical `sh`)
    for mux_name, mux_cell in sorted(cells.items()):
        if mux_cell.get("type") != "$mux" or mux_name in consumed_cells:
            continue
        m_conns = mux_cell["connections"]
        ma, mb, ms, my = m_conns["A"], m_conns["B"], m_conns["S"], m_conns["Y"]
        if len(my) < min_width or len(ms) != 1 or not isinstance(ms[0], int):
            continue
        if any(_is_const_bit(b) for b in ma) or any(_is_const_bit(b) for b in mb):
            continue
        ca_set = {out_cell_of_bit.get(b) for b in ma if isinstance(b, int)}
        cb_set = {out_cell_of_bit.get(b) for b in mb if isinstance(b, int)}
        if len(ca_set) != 1 or len(cb_set) != 1 or None in ca_set or None in cb_set:
            continue
        sa_name, sa_port = next(iter(ca_set))  # type: ignore[misc]
        sb_name, sb_port = next(iter(cb_set))  # type: ignore[misc]
        if sa_name == sb_name or sa_port != "Y" or sb_port != "Y":
            continue
        if sa_name in consumed_cells or sb_name in consumed_cells:
            continue
        sa_cell, sb_cell = cells.get(sa_name), cells.get(sb_name)
        if sa_cell is None or sb_cell is None:
            continue
        op_a = _is_valid_logical_shift(sa_cell, min_width=min_width, min_shift_bits=min_shift_bits)
        op_b = _is_valid_logical_shift(sb_cell, min_width=min_width, min_shift_bits=min_shift_bits)
        if op_a is None or op_b is None or op_a != op_b:
            continue
        if sa_cell["connections"]["Y"] != ma or sb_cell["connections"]["Y"] != mb:
            continue
        if sa_cell["connections"]["B"] != sb_cell["connections"]["B"]:
            _bump("A_rejected_diff_shift_amt")
            continue
        if not (
            _bits_driven_exclusively_by(ma, sa_name, "Y", drivers)
            and _bits_driven_exclusively_by(mb, sb_name, "Y", drivers)
        ):
            _bump("A_rejected_multi_driver")
            continue
        if not (
            _bits_consumed_only_by(ma, {mux_name}, sinks)
            and _bits_consumed_only_by(mb, {mux_name}, sinks)
        ):
            _bump("A_rejected_internal_fanout")
            continue

        b_bus = sa_cell["connections"]["B"]
        sig_id = hashlib.sha256(
            f"{top_module}|A|{op_a}|{mux_name}|{sa_name}|{sb_name}".encode("utf-8")
        ).hexdigest()[:10]
        src_hint = str(
            mux_cell.get("attributes", {}).get("src")
            or sa_cell.get("attributes", {}).get("src")
            or ""
        )
        regions.append(
            MatchedMuxShiftRegion(
                region_id=f"ms_{sig_id}",
                top_module=top_module,
                native_form="A",
                shift_op=op_a,
                width=len(my),
                shift_bits=len(b_bus),
                mux_cell=mux_name,
                shift_cells=(sa_name, sb_name),
                internal_cells=(mux_name, sa_name, sb_name),
                a_bits=tuple(sa_cell["connections"]["A"]),
                b_bits=tuple(sb_cell["connections"]["A"]),
                sel_bit=ms[0],
                sh_bits=tuple(b_bus),
                y_bits=tuple(my),
                src_hint=src_hint,
            )
        )
        consumed_cells.update((mux_name, sa_name, sb_name))
        _bump("matched_native_A")

    return regions


def render_mux_shift_cone_verilog(
    module_name: str,
    width: int,
    shift_bits: int,
    shift_op: str,
    variant: str,
    *,
    const_sh_mask: Sequence[str | None] | None = None,
    fold_overshift: bool = False,
) -> str:
    """Emit a pure standard-Verilog staged `MUX <-> Shifter` module with zero `(* keep *)` attributes.

    Handles arbitrary `width >= 2`, `shift_bits >= 2`, and both `"shl"` (`<<`) and `"shr"` (`>>`).
    Stages whose shift amount `(1 << k) >= width` cleanly zero-fill to match Verilog unsigned shifts.
    """
    require(variant in SELECTION_SHIFT_CONFIGS, f"unknown variant: {variant!r}")
    require(shift_op in ("shl", "shr"), f"unsupported shift_op: {shift_op!r}")
    require(width >= 2 and shift_bits >= 2, "width and shift_bits must both be >= 2")
    cfg = SELECTION_SHIFT_CONFIGS[variant]
    op_tok = "<<" if shift_op == "shl" else ">>"

    # Keep the v1 generator reproducible. For the folded form, zero the
    # result with one shared mask when any individually overshifting bit is set.
    levels = min(shift_bits, (width - 1).bit_length()) if fold_overshift else shift_bits
    if const_sh_mask is not None:
        require(len(const_sh_mask) == shift_bits, "shift mask width mismatch")
    order = list(range(levels))
    if cfg["stage_order"] == "msb_first":
        order.reverse()

    lines = [
        f"module {module_name}(",
        f"  input  [{width - 1}:0] a,",
        f"  input  [{width - 1}:0] b,",
        "  input  sel,",
        f"  input  [{shift_bits - 1}:0] sh,",
        f"  output [{width - 1}:0] y",
        ");",
    ]
    if cfg["selection"] == "before":
        lines.append(f"  wire [{width - 1}:0] selected = sel ? b : a;")
        branches = [("shared", "selected")]
    else:
        branches = [("left", "a"), ("right", "b")]

    for branch, prev in branches:
        for level, bit in enumerate(order):
            amt = 1 << bit
            sig = f"{branch}_s{level}"
            if const_sh_mask is not None and const_sh_mask[bit] == "0":
                lines.append(f"  wire [{width - 1}:0] {sig} = {prev};")
            elif amt >= width:
                if const_sh_mask is not None and const_sh_mask[bit] == "1":
                    lines.append(f"  wire [{width - 1}:0] {sig} = {width}'b0;")
                else:
                    lines.append(f"  wire [{width - 1}:0] {sig} = sh[{bit}] ? {width}'b0 : {prev};")
            else:
                shifted = f"({prev} {op_tok} {amt})"
                if const_sh_mask is not None and const_sh_mask[bit] == "1":
                    lines.append(f"  wire [{width - 1}:0] {sig} = {shifted};")
                else:
                    lines.append(f"  wire [{width - 1}:0] {sig} = sh[{bit}] ? {shifted} : {prev};")
            prev = sig

    result = (f"shared_s{levels - 1}" if cfg["selection"] == "before" else
              f"sel ? right_s{levels - 1} : left_s{levels - 1}")
    if levels < shift_bits:
        if const_sh_mask is None:
            high = f"|sh[{shift_bits-1}:{levels}]"
        else:
            high = " | ".join(f"1'b{const_sh_mask[i]}" if const_sh_mask[i] in ("0","1")
                              else f"sh[{i}]" for i in range(levels, shift_bits))
        result = f"({high}) ? {width}'b0 : ({result})"
    lines.append(f"  assign y = {result};")
    lines.append("endmodule\n")
    return "\n".join(lines)


def render_reference_cone_verilog(module_name: str, width: int, shift_bits: int, shift_op: str) -> str:
    """Emit the canonical single-expression reference module for equivalence checking."""
    op_tok = "<<" if shift_op == "shl" else ">>"
    return (
        f"module {module_name}(\n"
        f"  input  [{width - 1}:0] a,\n"
        f"  input  [{width - 1}:0] b,\n"
        "  input  sel,\n"
        f"  input  [{shift_bits - 1}:0] sh,\n"
        f"  output [{width - 1}:0] y\n"
        ");\n"
        f"  assign y = (sel ? b : a) {op_tok} sh;\n"
        "endmodule\n"
    )


def elaborate_to_rtlil_json(
    yosys_exe: str | Path,
    verilog_files: Sequence[str | Path],
    top_module: str,
    out_json: str | Path,
    work_dir: str | Path,
    *,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Elaborate Verilog sources to RTLIL JSON after `proc; opt_expr -keepdc; opt_clean` (pre-techmap)."""
    out_p = Path(out_json)
    reads = "\n".join(f"read_verilog -sv {yosys_quote(v)}" for v in verilog_files)
    script = (
        f"{reads}\n"
        f"hierarchy -check -top {top_module}\n"
        "proc\n"
        "opt_expr -keepdc\n"
        "opt_clean\n"
        f"write_json {yosys_quote(out_p)}\n"
    )
    run_checked_job(
        [yosys_exe, "-q", "-p", script],
        work_dir,
        Path(work_dir) / f"elab_{top_module}.log",
        timeout=timeout_s,
    )
    return read_json(out_p)


def rewrite_parent_rtlil_inplace(
    rtlil_json: Mapping[str, Any],
    region: MatchedMuxShiftRegion,
    variant: str,
    out_parent_verilog: str | Path,
    out_cone_verilog: str | Path,
    yosys_exe: str | Path,
    work_dir: str | Path,
    *,
    timeout_s: int = 120,
    fold_overshift: bool = False,
) -> Dict[str, Any]:
    """Replace `region.internal_cells` inside the parent RTLIL module with a clean submodule instance.

    Returns exact emitted boundary metadata (`submodule_name`, `instance_name`, `variant`, etc.)
    with ZERO `(* keep *)` attributes so downstream Yosys/ABC synthesis optimizes freely.
    """
    require(variant in SELECTION_SHIFT_CONFIGS, f"unknown variant: {variant!r}")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    submod_name = f"cr2g_ms_{region.region_id}_{variant}"
    inst_name = f"u_cr2g_{region.region_id}"

    cone_txt = render_mux_shift_cone_verilog(
        submod_name, region.width, region.shift_bits, region.shift_op, variant,
        fold_overshift=fold_overshift,
    )
    cone_path = Path(out_cone_verilog)
    cone_path.parent.mkdir(parents=True, exist_ok=True)
    cone_path.write_text(cone_txt, encoding="utf-8")

    # Deep copy only the top module cells dict to avoid mutating caller state
    edited = json.loads(json.dumps(rtlil_json))
    mods = edited["modules"]
    top_key = region.top_module if region.top_module in mods else "\\" + region.top_module
    top_mod = mods[top_key]
    top_cells = top_mod["cells"]
    for cname in region.internal_cells:
        require(cname in top_cells, f"expected internal cell {cname!r} missing from RTLIL JSON")
        del top_cells[cname]

    top_cells[inst_name] = {
        "hide_name": 0,
        "type": submod_name,
        "parameters": {},
        "attributes": {"cr2g_region_id": region.region_id, "cr2g_variant": variant},
        "port_directions": {
            "a": "input",
            "b": "input",
            "sel": "input",
            "sh": "input",
            "y": "output",
        },
        "connections": {
            "a": list(region.a_bits),
            "b": list(region.b_bits),
            "sel": [region.sel_bit],
            "sh": list(region.sh_bits),
            "y": list(region.y_bits),
        },
    }

    edited_json = work / f"edited_{region.region_id}_{variant}.json"
    write_json(edited_json, edited)

    out_v = Path(out_parent_verilog)
    out_v.parent.mkdir(parents=True, exist_ok=True)
    script = (
        f"read_json {yosys_quote(edited_json)}\n"
        f"read_verilog -sv {yosys_quote(cone_path)}\n"
        f"hierarchy -check -top {region.top_module}\n"
        "rename -hide\n"
        f"write_verilog -noattr {yosys_quote(out_v)}\n"
    )
    run_checked_job(
        [yosys_exe, "-q", "-p", script],
        work,
        work / f"emit_{region.region_id}_{variant}.log",
        timeout=timeout_s,
    )
    return {
        "region_id": region.region_id,
        "variant": variant,
        "fold_overshift": fold_overshift,
        "submodule_name": submod_name,
        "instance_name": inst_name,
        "cone_verilog": str(cone_path),
        "parent_verilog": str(out_v),
        "parent_sha256": sha256_file(out_v),
    }


def scan_corpus_mux_shift_summary(
    corpus_samples: Sequence[Tuple[str, str, str, Path]],
    yosys_exe: str | Path,
    work_dir: str | Path,
    *,
    min_width: int = 4,
    min_shift_bits: int = 2,
    timeout_s: int = 45,
) -> Dict[str, Any]:
    """Quick RTLIL census helper across `(case_id, family, top_module, verilog_path)` entries."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    all_regions: List[Dict[str, Any]] = []
    agg_diag: Counter[str] = Counter()
    failures = 0
    for cid, fam, top, vpath in corpus_samples:
        out_j = work / f"{cid}.json"
        try:
            doc = elaborate_to_rtlil_json(yosys_exe, [vpath], top, out_j, work, timeout_s=timeout_s)
            diag: Dict[str, int] = {}
            found = match_mux_shifter_regions(
                doc, top, min_width=min_width, min_shift_bits=min_shift_bits, diagnostics=diag
            )
            agg_diag.update(diag)
            for reg in found:
                all_regions.append({"case_id": cid, "family": fam, "verilog": str(vpath), **reg.to_metadata()})
        except Exception:
            failures += 1
        finally:
            if out_j.is_file():
                out_j.unlink()
    return {
        "scanned_designs": len(corpus_samples),
        "elaborate_failures": failures,
        "matched_regions": all_regions,
        "matched_families": len({r["family"] for r in all_regions}),
        "diagnostics": dict(agg_diag),
    }
