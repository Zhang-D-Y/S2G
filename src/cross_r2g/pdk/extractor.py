"""Automatic extraction and per-run PVT corner/digest binding of PDK physical anchors.

Resolves Audit P1-6:
- Disables silent fallback to approximate priors by default (`strict=True`): missing reference
  inverters, missing NLDM tables, or missing TechLEF routing pitches raise `ValueError`.
- Resolves per-run active PVT corners (`CORNER=BC/TC/WC`, `LIB_FILES`, `TECH_LEF`, `SUPPLY_VOLTAGE`)
  via `def-graph`'s `resolve_platform_paths.sh` so e.g. GF180 BC 5.5V vs TC 5.0V never mismatch,
  and records Liberty/TechLEF/RC SHA256 digests + native units in `CollateralBinding`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from .normalizer import DEFAULT_APPROX_ANCHORS, PDKAnchor

_LIB_HEADER_RE = re.compile(r'^\s*library\s*\(\s*"?([^")\s]+)"?\s*\)')
_CAP_UNIT_RE = re.compile(r'^\s*capacitive_load_unit\s*\(\s*([0-9.eE+-]+)\s*,\s*"?([a-zA-Z]+)"?\s*\)')
_TIME_UNIT_RE = re.compile(r'^\s*time_unit\s*:\s*"?([0-9.eE+-]+)\s*([a-zA-Z]+)"?')
_VOLT_RE = re.compile(r'^\s*(?:nom_voltage|voltage)\s*:\s*([0-9.eE+-]+)')
_TEMP_RE = re.compile(r'^\s*(?:nom_temperature|temperature)\s*:\s*([0-9.eE+-]+)')
_PROC_RE = re.compile(r'^\s*nom_process\s*:\s*([0-9.eE+-]+)')
_CELL_RE = re.compile(r'^\s*cell\s*\(\s*"?([^")\s]+)"?\s*\)')
_AREA_RE = re.compile(r'^\s*area\s*:\s*([0-9.eE+-]+)')
_PIN_RE = re.compile(r'^\s*pin\s*\(\s*"?([^")\s]+)"?\s*\)')
_DIR_RE = re.compile(r'^\s*direction\s*:\s*"?(\w+)"?')
_CAP_RE = re.compile(r'^\s*capacitance\s*:\s*([0-9.eE+-]+)')
_NUMS_RE = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')


def _is_valid_sha256(val: Any) -> bool:
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(c in "0123456789abcdefABCDEF" for c in val)
    )


@dataclass(frozen=True)
class CollateralBinding:
    """Cryptographic and unit provenance binding one run/sample to its exact PDK collateral."""

    platform: str
    liberty_paths: Tuple[str, ...]
    liberty_sha256s: Tuple[str, ...]
    tech_lef_path: str
    tech_lef_sha256: str
    set_rc_path: str
    set_rc_sha256: str
    time_unit_ns_scale: float
    cap_unit_ff_scale: float
    resolved_supply_voltage_v: float
    nom_temperature_c: float | None = None
    nom_process: float | None = None
    corner_label: str = ""
    cell_lef_paths: Tuple[str, ...] = ()
    cell_lef_sha256s: Tuple[str, ...] = ()
    config_mk_sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["liberty_paths"] = list(self.liberty_paths)
        raw["liberty_sha256s"] = list(self.liberty_sha256s)
        raw["cell_lef_paths"] = list(self.cell_lef_paths)
        raw["cell_lef_sha256s"] = list(self.cell_lef_sha256s)
        return raw

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CollateralBinding":
        temp_raw = raw.get("nom_temperature_c")
        proc_raw = raw.get("nom_process")
        return cls(
            platform=str(raw["platform"]).lower(),
            liberty_paths=tuple(str(x) for x in raw.get("liberty_paths", ())),
            liberty_sha256s=tuple(str(x).lower() for x in raw.get("liberty_sha256s", ())),
            tech_lef_path=str(raw["tech_lef_path"]),
            tech_lef_sha256=str(raw["tech_lef_sha256"]).lower(),
            set_rc_path=str(raw.get("set_rc_path", "")),
            set_rc_sha256=str(raw.get("set_rc_sha256", "")).lower(),
            time_unit_ns_scale=float(raw["time_unit_ns_scale"]),
            cap_unit_ff_scale=float(raw["cap_unit_ff_scale"]),
            resolved_supply_voltage_v=float(raw["resolved_supply_voltage_v"]),
            nom_temperature_c=float(temp_raw) if temp_raw is not None else None,
            nom_process=float(proc_raw) if proc_raw is not None else None,
            corner_label=str(raw.get("corner_label", "")),
            cell_lef_paths=tuple(str(x) for x in raw.get("cell_lef_paths", ())),
            cell_lef_sha256s=tuple(str(x).lower() for x in raw.get("cell_lef_sha256s", ())),
            config_mk_sha256=str(raw.get("config_mk_sha256", "")).lower(),
        )


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_text_maybe_gz(path: str | Path) -> str:
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
            return f.read()
    return p.read_text(encoding="utf-8", errors="replace")


def parse_tech_lef_routing_pitches_um(tech_lef_path: str | Path) -> Dict[str, float]:
    """Extract ordered signal routing-layer pitches (in um) from a technology LEF."""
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
            if is_routing and pitch_val and pitch_val > 0 and layer.lower() != "pad":
                pitches[layer] = pitch_val
            layer = None
    return pitches


def _bilinear_interp(xs: List[float], ys: List[float], grid: List[List[float]], x: float, y: float) -> float:
    if not xs or not ys or not grid:
        return 0.0

    def _bracket(arr: List[float], val: float) -> Tuple[int, int, float]:
        if len(arr) == 1 or val <= arr[0]:
            return 0, 0, 0.0
        if val >= arr[-1]:
            n = len(arr) - 1
            return n, n, 0.0
        for i in range(len(arr) - 1):
            if arr[i] <= val <= arr[i + 1]:
                denom = arr[i + 1] - arr[i]
                t = (val - arr[i]) / denom if denom > 0 else 0.0
                return i, i + 1, t
        return 0, 0, 0.0

    i0, i1, tx = _bracket(xs, x)
    j0, j1, ty = _bracket(ys, y)
    v0 = grid[i0][j0] * (1.0 - ty) + grid[i0][j1] * ty
    v1 = grid[i1][j0] * (1.0 - ty) + grid[i1][j1] * ty
    return v0 * (1.0 - tx) + v1 * tx


def _extract_nldm_tables_from_cell_block(cell_text: str) -> Dict[str, Tuple[List[float], List[float], List[List[float]]]]:
    tables: Dict[str, Tuple[List[float], List[float], List[List[float]]]] = {}
    for kind in ("cell_rise", "cell_fall", "rise_transition", "fall_transition"):
        m = re.search(rf"\b{kind}\s*\([^)]*\)\s*\{{", cell_text)
        if not m:
            continue
        start = m.end()
        depth = 1
        pos = start
        while pos < len(cell_text) and depth > 0:
            if cell_text[pos] == "{":
                depth += 1
            elif cell_text[pos] == "}":
                depth -= 1
            pos += 1
        body = cell_text[start : max(start, pos - 1)]
        m1 = re.search(r"index_1\s*\((.*?)\)\s*;", body, flags=re.S)
        m2 = re.search(r"index_2\s*\((.*?)\)\s*;", body, flags=re.S)
        mv = re.search(r"values\s*\((.*?)\)\s*;", body, flags=re.S)
        if not (m1 and m2 and mv):
            continue
        idx1 = [float(x) for x in _NUMS_RE.findall(m1.group(1))]
        idx2 = [float(x) for x in _NUMS_RE.findall(m2.group(1))]
        vals = [float(x) for x in _NUMS_RE.findall(mv.group(1))]
        if idx1 and idx2 and len(vals) == len(idx1) * len(idx2):
            grid = [vals[r * len(idx2) : (r + 1) * len(idx2)] for r in range(len(idx1))]
            tables[kind] = (idx1, idx2, grid)
    return tables


def _compute_fo4_delay_ns(
    cell_text: str,
    in_cap_native: float,
    time_scale_ns: float,
    *,
    strict: bool,
    fallback_ns: float | None,
) -> float:
    tables = _extract_nldm_tables_from_cell_block(cell_text)
    if "cell_rise" not in tables or "cell_fall" not in tables:
        if strict or fallback_ns is None:
            raise ValueError("Missing NLDM cell_rise/cell_fall tables on reference inverter under strict=True")
        return fallback_ns
    load_fo4 = 4.0 * in_cap_native
    r_i1, r_i2, r_grid = tables["cell_rise"]
    f_i1, f_i2, f_grid = tables["cell_fall"]
    slew_r = (r_i1[0] * r_i1[-1]) ** 0.5
    slew_f = (f_i1[0] * f_i1[-1]) ** 0.5
    if "rise_transition" in tables and "fall_transition" in tables:
        tr_i1, tr_i2, tr_grid = tables["rise_transition"]
        tf_i1, tf_i2, tf_grid = tables["fall_transition"]
        for _ in range(4):
            next_r = _bilinear_interp(tr_i1, tr_i2, tr_grid, slew_f, load_fo4)
            next_f = _bilinear_interp(tf_i1, tf_i2, tf_grid, slew_r, load_fo4)
            slew_r, slew_f = next_r, next_f
    d_rise = _bilinear_interp(r_i1, r_i2, r_grid, slew_f, load_fo4)
    d_fall = _bilinear_interp(f_i1, f_i2, f_grid, slew_r, load_fo4)
    delay_ns = 0.5 * (d_rise + d_fall) * time_scale_ns
    if delay_ns <= 0:
        if strict or fallback_ns is None:
            raise ValueError(f"Non-positive FO4 delay computed ({delay_ns})")
        return fallback_ns
    return round(delay_ns, 6)


def parse_setrc_wire_rc_per_pitch_ns(
    set_rc_path: str | Path | None,
    *,
    cap_scale_ff: float,
    gcell_pitch_um: float,
    strict: bool = False,
    fallback_ns: float | None = None,
) -> float:
    if set_rc_path is None or not Path(set_rc_path).is_file():
        if strict or fallback_ns is None:
            raise ValueError(f"Missing setRC.tcl file for wire RC extraction: {set_rc_path!r}")
        return fallback_ns
    text = _read_text_maybe_gz(set_rc_path)

    m_direct = re.search(
        r"set_wire_rc\s+-signal\s+-resistance\s+([0-9.eE+-]+)\s+-capacitance\s+([0-9.eE+-]+)",
        text,
    )
    if m_direct:
        r_kohm_um = float(m_direct.group(1))
        c_ff_um = float(m_direct.group(2)) * cap_scale_ff
        rc_ns = r_kohm_um * c_ff_um * (gcell_pitch_um ** 2) * 1e-3
        if rc_ns > 0:
            return round(rc_ns, 10)

    layer_rc: Dict[str, Tuple[float, float]] = {}
    for line in text.splitlines():
        ml = re.search(r"set_layer_rc\s+-layer\s+(\S+)", line)
        if not ml:
            continue
        mr = re.search(r"-resistance\s+([0-9.eE+-]+)", line)
        mc = re.search(r"-capacitance\s+([0-9.eE+-]+)", line)
        if mr and mc:
            layer_rc[ml.group(1)] = (float(mr.group(1)), float(mc.group(1)) * cap_scale_ff)

    sig_layer = None
    ms = re.search(r"set_wire_rc\s+-signal\s+-layer\s+(\S+)", text)
    if ms and ms.group(1) in layer_rc:
        sig_layer = ms.group(1)
    elif layer_rc:
        keys = list(layer_rc.keys())
        sig_layer = keys[min(1, len(keys) - 1)]

    if sig_layer is not None:
        r_kohm_um, c_ff_um = layer_rc[sig_layer]
        rc_ns = r_kohm_um * c_ff_um * (gcell_pitch_um ** 2) * 1e-3
        if rc_ns > 0:
            return round(rc_ns, 10)

    if strict or fallback_ns is None:
        raise ValueError(f"Failed to parse signal wire RC from {set_rc_path}")
    return fallback_ns


def extract_pdk_anchor_with_provenance(
    platform: str,
    liberty_paths: str | Path | Sequence[str | Path],
    tech_lef_path: str | Path,
    inv_candidates: Iterable[str] = (),
    tracks_per_gcell: int = 15,
    set_rc_path: str | Path | None = None,
    *,
    strict: bool = True,
    override_vdd_v: float | None = None,
    cell_lef_paths: Sequence[str | Path] = (),
    config_mk_sha256: str = "",
) -> Tuple[PDKAnchor, CollateralBinding]:
    """Extract `PDKAnchor` and cryptographic `CollateralBinding` from explicit Liberty/LEF files.

    When `strict=True` (default), refuses to fall back to `DEFAULT_APPROX_ANCHORS` on missing
    routing layers, missing inverter cells, or missing timing tables.
    """
    lib_list = (
        [Path(liberty_paths)]
        if isinstance(liberty_paths, (str, Path))
        else [Path(p) for p in liberty_paths]
    )
    if not lib_list:
        raise ValueError(f"No Liberty files supplied for platform {platform!r}")
    tech_lef_p = Path(tech_lef_path)
    cell_lefs = [Path(p) for p in cell_lef_paths if Path(p).is_file()]

    fallback = DEFAULT_APPROX_ANCHORS.get(platform.lower()) if not strict else None
    pitches = parse_tech_lef_routing_pitches_um(tech_lef_p)
    if len(pitches) < 2:
        if strict or fallback is None:
            raise ValueError(f"TechLEF {tech_lef_p} yielded < 2 signal routing layers: {pitches}")
        num_layers = fallback.num_routing_layers
        gcell_pitch_um = fallback.gcell_pitch_um
    else:
        num_layers = len(pitches)
        pitch_list = list(pitches.values())
        ref_track_pitch = pitch_list[min(2, len(pitch_list) - 1)]
        gcell_pitch_um = round(ref_track_pitch * tracks_per_gcell, 6)

    cand_list = list(inv_candidates)
    cand_upper = {c.upper() for c in cand_list}
    cells: Dict[str, Dict[str, object]] = {}
    cap_scale_ff: float | None = None
    time_scale_ns: float | None = None
    vdd: float | None = override_vdd_v
    nom_temp_c: float | None = None
    nom_proc: float | None = None
    corner_label = ""

    for lib_p in lib_list:
        lib_text = _read_text_maybe_gz(lib_p)
        local_cap_scale = 1.0
        local_time_scale = 1.0
        cur_cell: str | None = None
        cur_cell_lines: List[str] = []
        cur_pin: str | None = None
        cur_dir: str | None = None
        cur_pin_cap: float | None = None
        depth = cdepth = pdepth = 0

        for line in lib_text.splitlines():
            if cur_cell is None:
                if not corner_label and (m := _LIB_HEADER_RE.match(line)):
                    corner_label = m.group(1)
                elif m := _CAP_UNIT_RE.match(line):
                    mult, unit = float(m.group(1)), m.group(2).lower()
                    if unit not in ("pf", "ff"):
                        raise ValueError(f"Unsupported Liberty cap unit {unit!r} in {lib_p}")
                    local_cap_scale = mult * (1000.0 if unit == "pf" else 1.0)
                    if cap_scale_ff is None:
                        cap_scale_ff = local_cap_scale
                elif m := _TIME_UNIT_RE.match(line):
                    mult, unit = float(m.group(1)), m.group(2).lower()
                    if unit not in ("ps", "ns"):
                        raise ValueError(f"Unsupported Liberty time unit {unit!r} in {lib_p}")
                    local_time_scale = mult * (0.001 if unit == "ps" else 1.0)
                    if time_scale_ns is None:
                        time_scale_ns = local_time_scale
                elif vdd is None and (m := _VOLT_RE.match(line)):
                    val = float(m.group(1))
                    if val > 0.2:
                        vdd = val
                elif nom_temp_c is None and (m := _TEMP_RE.match(line)):
                    nom_temp_c = float(m.group(1))
                elif nom_proc is None and (m := _PROC_RE.match(line)):
                    nom_proc = float(m.group(1))
                elif m := _CELL_RE.match(line):
                    name = m.group(1)
                    if name.upper() in cand_upper or "INV" in name.upper():
                        cur_cell = name
                        cur_cell_lines = [line]
                        cells[cur_cell] = {
                            "area": 0.0,
                            "in_cap_native": 0.0,
                            "cap_scale_ff": local_cap_scale,
                            "time_scale_ns": local_time_scale,
                            "text": "",
                        }
                        cdepth = depth
                        depth += line.count("{") - line.count("}")
                        continue
            else:
                cur_cell_lines.append(line)
                if cur_pin is None and (m := _AREA_RE.match(line)):
                    cells[cur_cell]["area"] = float(m.group(1))
                elif cur_pin is None and (m := _PIN_RE.match(line)):
                    cur_pin, cur_dir, cur_pin_cap, pdepth = m.group(1), None, None, depth
                elif cur_pin is not None and (m := _DIR_RE.match(line)):
                    cur_dir = m.group(1).lower()
                elif cur_pin is not None and (m := _CAP_RE.match(line)):
                    if cur_pin_cap is None:
                        cur_pin_cap = float(m.group(1))
            depth += line.count("{") - line.count("}")
            if cur_pin is not None and depth <= pdepth:
                if cur_dir == "input" and cur_pin_cap is not None and float(cells[cur_cell]["in_cap_native"]) == 0.0:
                    cells[cur_cell]["in_cap_native"] = cur_pin_cap
                cur_pin = cur_dir = cur_pin_cap = None
            if cur_cell is not None and depth <= cdepth:
                cells[cur_cell]["text"] = "\n".join(cur_cell_lines)
                cur_cell = None
                cur_cell_lines = []

    chosen_name = ""
    chosen: Dict[str, object] | None = None
    for c in cand_list:
        if c in cells and float(cells[c]["area"]) > 0 and float(cells[c]["in_cap_native"]) > 0:
            chosen_name, chosen = c, cells[c]
            break
    if chosen is None:
        valid_invs = [
            (k, v) for k, v in cells.items() if float(v["area"]) > 0 and float(v["in_cap_native"]) > 0
        ]
        if valid_invs:
            chosen_name, chosen = min(valid_invs, key=lambda kv: float(kv[1]["area"]))

    if chosen is None:
        if strict or fallback is None:
            raise ValueError(
                f"Failed to extract reference inverter from {[str(p) for p in lib_list]} for platform={platform!r}"
            )
        inv_area = fallback.inv1_area_um2
        inv_cap_ff = fallback.inv1_input_cap_ff
        fo4_ns = fallback.fo4_delay_ns
        chosen_name = fallback.reference_cell
        eff_cap_scale = cap_scale_ff or 1.0
        eff_time_scale = time_scale_ns or 1.0
    else:
        eff_cap_scale = float(chosen["cap_scale_ff"])
        eff_time_scale = float(chosen["time_scale_ns"])
        inv_area = round(float(chosen["area"]), 6)
        in_cap_native = float(chosen["in_cap_native"])
        inv_cap_ff = round(in_cap_native * eff_cap_scale, 6)
        fo4_ns = _compute_fo4_delay_ns(
            str(chosen["text"]),
            in_cap_native=in_cap_native,
            time_scale_ns=eff_time_scale,
            strict=strict,
            fallback_ns=(fallback.fo4_delay_ns if fallback else None),
        )

    if vdd is None:
        if strict or fallback is None:
            raise ValueError(f"Failed to determine nominal voltage for platform={platform!r}")
        vdd = fallback.vdd_v

    wire_rc_ns = parse_setrc_wire_rc_per_pitch_ns(
        set_rc_path,
        cap_scale_ff=eff_cap_scale,
        gcell_pitch_um=gcell_pitch_um,
        strict=(strict and set_rc_path is not None),
        fallback_ns=(fallback.wire_rc_per_pitch_ns if fallback else 2.0e-6),
    )

    anchor = PDKAnchor(
        platform=platform.lower(),
        vdd_v=round(float(vdd), 4),
        inv1_area_um2=inv_area,
        gcell_pitch_um=gcell_pitch_um,
        inv1_input_cap_ff=inv_cap_ff,
        fo4_delay_ns=fo4_ns,
        num_routing_layers=num_layers,
        wire_rc_per_pitch_ns=wire_rc_ns,
        reference_cell=chosen_name,
    )
    binding = CollateralBinding(
        platform=platform.lower(),
        liberty_paths=tuple(str(p.resolve()) for p in lib_list),
        liberty_sha256s=tuple(_sha256_file(p) for p in lib_list),
        tech_lef_path=str(tech_lef_p.resolve()),
        tech_lef_sha256=_sha256_file(tech_lef_p),
        set_rc_path=str(Path(set_rc_path).resolve()) if set_rc_path and Path(set_rc_path).is_file() else "",
        set_rc_sha256=_sha256_file(set_rc_path) if set_rc_path and Path(set_rc_path).is_file() else "",
        time_unit_ns_scale=eff_time_scale,
        cap_unit_ff_scale=eff_cap_scale,
        resolved_supply_voltage_v=round(float(vdd), 4),
        nom_temperature_c=round(float(nom_temp_c), 3) if nom_temp_c is not None else None,
        nom_process=round(float(nom_proc), 4) if nom_proc is not None else None,
        corner_label=corner_label or lib_list[0].stem,
        cell_lef_paths=tuple(str(p.resolve()) for p in cell_lefs),
        cell_lef_sha256s=tuple(_sha256_file(p) for p in cell_lefs),
        config_mk_sha256=config_mk_sha256.lower(),
    )
    return anchor, binding


def extract_pdk_anchor_from_collateral(
    platform: str,
    liberty_path: str | Path | Sequence[str | Path],
    tech_lef_path: str | Path,
    inv_candidates: Iterable[str] = (),
    tracks_per_gcell: int = 15,
    set_rc_path: str | Path | None = None,
    *,
    strict: bool = False,
) -> PDKAnchor:
    """Extract `PDKAnchor` (set `strict=True` for production/experiment runs to forbid fallback)."""
    anchor, _ = extract_pdk_anchor_with_provenance(
        platform=platform,
        liberty_paths=liberty_path,
        tech_lef_path=tech_lef_path,
        inv_candidates=inv_candidates,
        tracks_per_gcell=tracks_per_gcell,
        set_rc_path=set_rc_path,
        strict=strict,
    )
    return anchor


def extract_run_bound_pdk_anchor(
    platform: str,
    *,
    config_mk: str | Path | None,
    def_graph_skill_dir: str | Path,
    orfs_root: str | Path,
    inv_candidates: Iterable[str] = (),
) -> Tuple[PDKAnchor, CollateralBinding]:
    """Resolve the EXACT active PVT corner (`LIB_FILES`, `TECH_LEF`, `SUPPLY_VOLTAGE`) for a run via ORFS Make."""
    resolver_sh = Path(def_graph_skill_dir) / "scripts" / "flow" / "resolve_platform_paths.sh"
    if not resolver_sh.is_file():
        raise FileNotFoundError(f"Missing R2G platform resolver: {resolver_sh}")

    env = dict(os.environ)
    env["ORFS_ROOT"] = str(Path(orfs_root).resolve())
    env["FLOW_DIR"] = str((Path(orfs_root) / "flow").resolve())

    import tempfile
    tmp_cfg_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=f"orfs_{platform}_", suffix=".mk")
        os.close(fd)
        tmp_cfg_path = Path(tmp_name)
        if config_mk and Path(config_mk).is_file():
            orig_txt = Path(config_mk).read_text(encoding="utf-8", errors="replace")
            if "DESIGN_NAME" not in orig_txt:
                orig_txt = "export DESIGN_NAME ?= __anchor_probe\n" + orig_txt
            tmp_cfg_path.write_text(orig_txt, encoding="utf-8")
        else:
            # ORFS Makefile requires both PLATFORM and DESIGN_NAME to expand corner LIB_FILES
            tmp_cfg_path.write_text(
                f"export DESIGN_NAME = __anchor_probe\nexport PLATFORM = {platform}\n",
                encoding="utf-8",
            )
        cfg_arg = str(tmp_cfg_path)

        proc = subprocess.run(
            ["bash", str(resolver_sh), cfg_arg, platform],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            check=False,
        )
    finally:
        if tmp_cfg_path is not None:
            tmp_cfg_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"resolve_platform_paths.sh failed for {platform}: {proc.stderr or proc.stdout}")

    kv: Dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line and not line.startswith(" "):
            k, _, v = line.partition("=")
            if k.strip().isupper():
                kv[k.strip()] = v.strip()

    libs = [Path(t) for t in kv.get("LIB_FILES", "").split() if t.strip() and Path(t).is_file()]
    tech_lefs = [Path(t) for t in kv.get("TECH_LEF", "").split() if t.strip() and Path(t).is_file()]
    cell_lefs = [Path(t) for t in kv.get("SC_LEF", "").split() if t.strip() and Path(t).is_file()]
    if not libs or not tech_lefs:
        raise ValueError(f"ORFS resolver produced empty LIB_FILES or TECH_LEF for {platform}: {kv}")

    vdd_override = float(kv["SUPPLY_VOLTAGE"]) if kv.get("SUPPLY_VOLTAGE") else None
    rc_path = Path(orfs_root) / "flow" / "platforms" / platform.lower() / "setRC.tcl"
    cfg_sha = _sha256_file(config_mk) if (config_mk and Path(config_mk).is_file()) else ""

    return extract_pdk_anchor_with_provenance(
        platform=platform,
        liberty_paths=libs,
        tech_lef_path=tech_lefs[0],
        inv_candidates=inv_candidates,
        set_rc_path=rc_path if rc_path.is_file() else None,
        strict=True,
        override_vdd_v=vdd_override,
        cell_lef_paths=cell_lefs,
        config_mk_sha256=cfg_sha,
    )


def save_sample_pdk_binding(
    sample_dir: str | Path,
    anchor: PDKAnchor,
    binding: CollateralBinding,
) -> Path:
    """Persist `<sample_dir>/pdk_binding.json` at sample ingestion / stage-cutoff export time."""
    sdir = Path(sample_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    out_p = sdir / "pdk_binding.json"
    doc = {
        "schema": "cross_r2g.sample_pdk_binding.v1",
        "platform": anchor.platform,
        "anchor": anchor.to_dict(),
        "collateral": binding.to_dict(),
    }
    tmp = out_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_p)
    return out_p


def load_and_verify_sample_pdk_binding(
    sample_dir: str | Path,
    *,
    verify_on_disk_files: bool = True,
) -> Tuple[PDKAnchor, CollateralBinding]:
    """Load `<sample_dir>/pdk_binding.json` and fail-closed verify hashes, corner, and `config.mk`."""
    sdir = Path(sample_dir)
    p = sdir / "pdk_binding.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing sample PDK binding record: {p}")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != "cross_r2g.sample_pdk_binding.v1":
        raise ValueError(f"Unsupported sample PDK binding schema in {p}: {doc.get('schema')!r}")

    anchor = PDKAnchor.from_dict(doc["anchor"])
    binding = CollateralBinding.from_dict(doc["collateral"])

    if anchor.platform != binding.platform:
        raise ValueError(
            f"Platform mismatch in {p}: anchor.platform={anchor.platform!r} vs collateral.platform={binding.platform!r}"
        )
    if abs(anchor.vdd_v - binding.resolved_supply_voltage_v) > 1e-3:
        raise ValueError(
            f"Supply voltage mismatch in {p}: anchor.vdd_v={anchor.vdd_v} vs collateral={binding.resolved_supply_voltage_v}"
        )
    if not binding.liberty_sha256s or any(not _is_valid_sha256(h) for h in binding.liberty_sha256s):
        raise ValueError(f"Missing or invalid Liberty SHA256 digest(s) in {p}")
    if len(binding.liberty_paths) != len(binding.liberty_sha256s):
        raise ValueError(f"Liberty path/digest count mismatch in {p}")
    if not _is_valid_sha256(binding.tech_lef_sha256):
        raise ValueError(f"Missing or invalid TechLEF SHA256 digest in {p}")
    if binding.set_rc_path and not _is_valid_sha256(binding.set_rc_sha256):
        raise ValueError(f"Missing or invalid setRC.tcl SHA256 digest in {p}")
    if len(binding.cell_lef_paths) != len(binding.cell_lef_sha256s) or any(
        not _is_valid_sha256(h) for h in binding.cell_lef_sha256s
    ):
        raise ValueError(f"Invalid cell LEF SHA256 digest(s) in {p}")

    # Verify against the sample's `constraints/config.mk` if present
    cfg_mk = sdir / "constraints" / "config.mk"
    if cfg_mk.is_file() and binding.config_mk_sha256:
        actual_cfg_sha = _sha256_file(cfg_mk)
        if actual_cfg_sha != binding.config_mk_sha256:
            raise ValueError(
                f"Sample config.mk SHA256 mismatch in {sdir}: recorded {binding.config_mk_sha256} vs actual {actual_cfg_sha}"
            )

    if verify_on_disk_files:
        for lp_str, lsha in zip(binding.liberty_paths, binding.liberty_sha256s):
            lp = Path(lp_str)
            if lp.is_file() and _sha256_file(lp) != lsha:
                raise ValueError(f"On-disk Liberty digest mismatch for {lp}: expected {lsha}")
        tlp = Path(binding.tech_lef_path)
        if tlp.is_file() and _sha256_file(tlp) != binding.tech_lef_sha256:
            raise ValueError(f"On-disk TechLEF digest mismatch for {tlp}: expected {binding.tech_lef_sha256}")
        if binding.set_rc_path:
            rcp = Path(binding.set_rc_path)
            if rcp.is_file() and _sha256_file(rcp) != binding.set_rc_sha256:
                raise ValueError(f"On-disk setRC.tcl digest mismatch for {rcp}: expected {binding.set_rc_sha256}")
        for clp_str, clsha in zip(binding.cell_lef_paths, binding.cell_lef_sha256s):
            clp = Path(clp_str)
            if clp.is_file() and _sha256_file(clp) != clsha:
                raise ValueError(f"On-disk cell LEF digest mismatch for {clp}: expected {clsha}")

    return anchor, binding


def discover_orfs_platform_collateral(orfs_platforms_dir: str | Path, platform: str) -> Dict[str, Path]:
    """Locate default ORFS reference Liberty, TechLEF, and setRC.tcl for static anchor table generation."""
    base = Path(orfs_platforms_dir) / platform.lower()
    if not base.is_dir():
        raise FileNotFoundError(f"ORFS platform directory not found: {base}")

    mapping: Dict[str, Tuple[str, str]] = {
        "nangate45": ("lib/NangateOpenCellLibrary_typical.lib", "lef/NangateOpenCellLibrary.tech.lef"),
        "sky130hd": ("lib/sky130_fd_sc_hd__tt_025C_1v80.lib", "lef/sky130_fd_sc_hd.tlef"),
        "sky130hs": ("lib/sky130_fd_sc_hs__tt_025C_1v80.lib", "lef/sky130_fd_sc_hs.tlef"),
        # Note: ORFS gf180 defaults CORNER ?= BC (5.5V); per-run extraction resolves exact CORNER dynamically!
        "gf180": ("lib/gf180mcu_fd_sc_mcu7t5v0__tt_025C_5v00.lib.gz", "lef/gf180mcu_5LM_1TM_9K_7t_tech.lef"),
        "asap7": ("lib/NLDM/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz", "lef/asap7_tech_1x_201209.lef"),
    }
    key = platform.lower()
    if key not in mapping:
        raise KeyError(f"No built-in ORFS collateral locator for platform {platform!r}")
    lib_rel, lef_rel = mapping[key]
    out: Dict[str, Path] = {
        "liberty": base / lib_rel,
        "tech_lef": base / lef_rel,
    }
    rc = base / "setRC.tcl"
    if rc.is_file():
        out["set_rc"] = rc
    for req_key in ("liberty", "tech_lef"):
        if not out[req_key].is_file():
            raise FileNotFoundError(f"Missing {req_key} for {platform}: {out[req_key]}")
    return out
