"""Automatic extraction of PDK physical anchors (A_INV1, C_INV1, GCell pitch, layer count) from LEF/Liberty."""
from __future__ import annotations

import gzip
from pathlib import Path
import re
from typing import Dict, Iterable

from .normalizer import DEFAULT_APPROX_ANCHORS, PDKAnchor

_CAP_UNIT_RE = re.compile(r'^\s*capacitive_load_unit\s*\(\s*([0-9.eE+-]+)\s*,\s*"?([a-zA-Z]+)"?\s*\)')
_TIME_UNIT_RE = re.compile(r'^\s*time_unit\s*:\s*"?([0-9.eE+-]+)\s*([a-zA-Z]+)"?')
_VOLT_RE = re.compile(r'^\s*nom_voltage\s*:\s*([0-9.eE+-]+)')
_CELL_RE = re.compile(r'^\s*cell\s*\(\s*"?([^")\s]+)"?\s*\)')
_AREA_RE = re.compile(r'^\s*area\s*:\s*([0-9.eE+-]+)')
_PIN_RE = re.compile(r'^\s*pin\s*\(\s*"?([^")\s]+)"?\s*\)')
_DIR_RE = re.compile(r'^\s*direction\s*:\s*"?(\w+)"?')
_CAP_RE = re.compile(r'^\s*capacitance\s*:\s*([0-9.eE+-]+)')


def _read_text_maybe_gz(path: str | Path) -> str:
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            return f.read()
    return p.read_text(encoding="utf-8", errors="replace")


def parse_tech_lef_routing_pitches_um(tech_lef_path: str | Path) -> Dict[str, float]:
    """Extract ordered routing-layer pitches (in um) from a technology LEF."""
    text = _read_text_maybe_gz(tech_lef_path)
    pitches: Dict[str, float] = {}
    layer: str | None = None
    is_routing = False
    pitch_val: float | None = None
    for line in text.splitlines():
        m = re.match(r"^\s*LAYER\s+(\S+)", line)
        if m:
            layer, is_routing, pitch_val = m.group(1), False, None
            continue
        if layer is None:
            continue
        if re.search(r"^\s*TYPE\s+ROUTING\b", line):
            is_routing = True
        mp = re.search(r"^\s*PITCH\s+([0-9.eE+-]+)", line)
        if mp and pitch_val is None:
            pitch_val = float(mp.group(1))
        if re.match(rf"^\s*END\s+{re.escape(layer)}\b", line):
            if is_routing and pitch_val and pitch_val > 0:
                pitches[layer] = pitch_val
            layer = None
    return pitches


def extract_pdk_anchor_from_collateral(
    platform: str,
    liberty_path: str | Path,
    tech_lef_path: str | Path,
    inv_candidates: Iterable[str] = (),
    tracks_per_gcell: int = 15,
) -> PDKAnchor:
    """Derive a physics-grounded PDKAnchor from actual Liberty + TechLEF files (with fallback priors)."""
    fallback = DEFAULT_APPROX_ANCHORS.get(platform.lower())
    pitches = parse_tech_lef_routing_pitches_um(tech_lef_path)
    num_layers = len(pitches) if len(pitches) >= 2 else (fallback.num_routing_layers if fallback else 6)
    # R2G2.0 convention: reference routing track pitch (typically 2nd or 3rd routing layer, e.g. M2/M3) * 15 tracks
    pitch_list = list(pitches.values())
    ref_track_pitch = pitch_list[min(2, len(pitch_list) - 1)] if pitch_list else (
        (fallback.gcell_pitch_um / tracks_per_gcell) if fallback else 0.2
    )
    # ASAP7 tech LEF stores dimensions in um, though sub-10nm pitches are ~0.036-0.054 um -> ~0.54-0.81 um GCell
    gcell_pitch_um = round(ref_track_pitch * tracks_per_gcell, 6)

    lib_text = _read_text_maybe_gz(liberty_path)
    cap_scale_ff = 1.0
    vdd = fallback.vdd_v if fallback else 1.0
    cells: Dict[str, Dict[str, float]] = {}
    cur_cell: str | None = None
    cur_pin: str | None = None
    cur_dir: str | None = None
    depth = cdepth = pdepth = 0

    cand_upper = {c.upper() for c in inv_candidates}
    for line in lib_text.splitlines():
        if cur_cell is None:
            if m := _CAP_UNIT_RE.match(line):
                mult, unit = float(m.group(1)), m.group(2).lower()
                cap_scale_ff = mult * (1000.0 if unit == "pf" else (1.0 if unit == "ff" else 1.0))
            elif m := _VOLT_RE.match(line):
                vdd = float(m.group(1))
            elif m := _CELL_RE.match(line):
                name = m.group(1)
                if name.upper() in cand_upper or "INV" in name.upper():
                    cur_cell = name
                    cells[cur_cell] = {"area": 0.0, "in_cap": 0.0}
                    cdepth = depth
        else:
            if cur_pin is None and (m := _AREA_RE.match(line)):
                cells[cur_cell]["area"] = float(m.group(1))
            elif cur_pin is None and (m := _PIN_RE.match(line)):
                cur_pin, cur_dir, pdepth = m.group(1), None, depth
            elif cur_pin is not None and (m := _DIR_RE.match(line)):
                cur_dir = m.group(1).lower()
            elif cur_pin is not None and cur_dir == "input" and (m := _CAP_RE.match(line)):
                if cells[cur_cell]["in_cap"] == 0.0:
                    cells[cur_cell]["in_cap"] = float(m.group(1)) * cap_scale_ff
        depth += line.count("{") - line.count("}")
        if cur_pin is not None and depth <= pdepth:
            cur_pin = None
        if cur_cell is not None and depth <= cdepth:
            cur_cell = None

    chosen = None
    for c in inv_candidates:
        if c in cells and cells[c]["area"] > 0 and cells[c]["in_cap"] > 0:
            chosen = cells[c]
            break
    if chosen is None:
        valid_invs = [v for v in cells.values() if v["area"] > 0 and v["in_cap"] > 0]
        if valid_invs:
            chosen = min(valid_invs, key=lambda v: v["area"])

    inv_area = chosen["area"] if chosen else (fallback.inv1_area_um2 if fallback else 1.0)
    inv_cap = chosen["in_cap"] if chosen else (fallback.inv1_input_cap_ff if fallback else 1.0)
    fo4_ns = fallback.fo4_delay_ns if fallback else 0.05
    wire_rc_ns = fallback.wire_rc_per_pitch_ns if fallback else 0.0005

    return PDKAnchor(
        platform=platform.lower(),
        vdd_v=vdd,
        inv1_area_um2=inv_area,
        gcell_pitch_um=gcell_pitch_um,
        inv1_input_cap_ff=inv_cap,
        fo4_delay_ns=fo4_ns,
        num_routing_layers=num_layers,
        wire_rc_per_pitch_ns=wire_rc_ns,
    )
