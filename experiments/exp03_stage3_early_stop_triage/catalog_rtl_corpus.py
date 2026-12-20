#!/usr/bin/env python3
"""Candidate-screening inventory & top-module clock/lineage analyzer for `/data1/zhangdy/RTL`.

IMPORTANT AUDIT BOUNDARY:
- Unique RTL SHA256 digests do NOT equate to independent design families (e.g., CEC equivalence
  pairs `in1`/`in2`, rewritten netlists, parameterized variants `*_2`, and multi-module IP repos
  such as `wb2axip`, `verilog-axi`, `verilog-ethernet`, `OPDB`, or `VTR`).
- Clock extraction is strictly scoped to the resolved `top` module declaration (ANSI header or
  non-ANSI body `input`/`inout` ports). Multi-clock top modules (`len(top_clock_candidates) > 1`)
  and zero-clock/combinational top modules (`len == 0`) are excluded from single-clock screening.
- This catalog is a **candidate-screening index only**; admission to the 59-family Clopper-Pearson
  deployment audit requires manual upstream lineage verification and per-design OpenSTA endpoint
  coverage verification.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
MATRIX_PATH = Path(__file__).with_name("matrix.v1.json")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cross_r2g.orchestrator import hash_rtl_sources

_SAFE_PATH_RE = re.compile(r"[A-Za-z0-9_./-]+")
_MODULE_DECL_RE = re.compile(
    r"^\s*module\s+(?:(?:automatic|static)\s+)?([A-Za-z_][A-Za-z0-9_$]*)\b",
    re.M,
)
_PORT_KEYWORDS = frozenset(
    {
        "wire",
        "reg",
        "logic",
        "signed",
        "unsigned",
        "bit",
        "byte",
        "shortint",
        "int",
        "longint",
        "integer",
        "tri",
        "supply0",
        "supply1",
    }
)
_CLOCK_NAME_RE = re.compile(r"(?:clk|clock)|^(?:ck|gclk|phi1|phi2)$", re.I)
_NON_CLOCK_CTRL_RE = re.compile(
    r"(?:clk_en|clken|clock_en|clock_enable|clk_enable|clk_gate|clkgate|clk_div|clk_sel|clksel|clk_ ratio|clk_prescale)",
    re.I,
)

# Lineages already represented in `matrix.v1.json` (must be excluded from new-family counts)
_PILOT_V1_LINEAGES = frozenset(
    {
        "repo:matrix_multiplication",
        "repo:qspiflash",
        "repo:zipcpu",
        "repo:serv",
        "repo:verilog_axis",
        "repo:spi_master",
        "repo:wb2axip",
        "suite:vtr_odin_ii",
    }
)


def _strip_verilog_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return text


def _split_top_level_commas(text: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    dp_br = 0
    dp_pr = 0
    for ch in text:
        if ch == "[":
            dp_br += 1
        elif ch == "]":
            dp_br = max(0, dp_br - 1)
        elif ch == "(":
            dp_pr += 1
        elif ch == ")":
            dp_pr = max(0, dp_pr - 1)
        if ch == "," and dp_br == 0 and dp_pr == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def _extract_module_inputs_and_size(clean_mod_tail: str) -> Tuple[List[str], Dict[str, int]]:
    """Extract `input`/`inout` port names and structural size proxies from a single module block."""
    end_m = re.search(r"\bendmodule\b", clean_mod_tail)
    blk = clean_mod_tail[: end_m.start()] if end_m else clean_mod_tail

    pos = 0
    while pos < len(blk) and blk[pos].isspace():
        pos += 1
    # Skip optional `#( ... )` parameter list
    if pos < len(blk) and blk[pos] == "#":
        pos += 1
        while pos < len(blk) and blk[pos] != "(":
            pos += 1
        if pos < len(blk) and blk[pos] == "(":
            dp = 1
            pos += 1
            while pos < len(blk) and dp > 0:
                if blk[pos] == "(":
                    dp += 1
                elif blk[pos] == ")":
                    dp -= 1
                pos += 1
    while pos < len(blk) and blk[pos].isspace():
        pos += 1

    hdr_ports = ""
    if pos < len(blk) and blk[pos] == "(":
        dp = 1
        p0 = pos + 1
        pos += 1
        while pos < len(blk) and dp > 0:
            if blk[pos] == "(":
                dp += 1
            elif blk[pos] == ")":
                dp -= 1
            pos += 1
        hdr_ports = blk[p0 : pos - 1]

    semi = blk.find(";", pos)
    body = blk[semi + 1 :] if semi != -1 else blk[pos:]

    inputs: List[str] = []
    if re.search(r"\b(?:input|output|inout)\b", hdr_ports):
        cur_dir: str | None = None
        for item in _split_top_level_commas(hdr_ports):
            lhs = item.split("=", 1)[0].strip()
            if not lhs:
                continue
            dm = re.match(r"^(input|output|inout)\b(.*)$", lhs, flags=re.S)
            if dm:
                cur_dir = dm.group(1)
                rest = dm.group(2)
            else:
                rest = lhs
            if cur_dir in ("input", "inout"):
                rest = re.sub(r"\[[^\]]*\]", " ", rest)
                ids = [
                    x
                    for x in re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", rest)
                    if x.lower() not in _PORT_KEYWORDS
                ]
                if ids:
                    inputs.append(ids[-1])
    else:
        hdr_port_Order = set(re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", hdr_ports))
        for im in re.finditer(r"^\s*(?:input|inout)\b([^;]*);", body, flags=re.M):
            decl = re.sub(r"\[[^\]]*\]", " ", im.group(1))
            for tok in _split_top_level_commas(decl):
                ids = [
                    x
                    for x in re.findall(r"[A-Za-z_][A-Za-z0-9_$]*", tok.split("=", 1)[0])
                    if x.lower() not in _PORT_KEYWORDS
                ]
                if ids:
                    pname = ids[-1]
                    if not hdr_port_Order or pname in hdr_port_Order:
                        inputs.append(pname)

    dedup_inputs: List[str] = []
    for p in inputs:
        if p not in dedup_inputs:
            dedup_inputs.append(p)

    stats = {
        "top_body_lines": len(body.splitlines()),
        "top_always_or_assign_count": len(re.findall(r"\b(?:always|always_ff|always_comb|assign)\b", body)),
    }
    return dedup_inputs, stats


def inspect_verilog_design(v_files: Sequence[Path], explicit_top: str = "") -> Dict[str, Any]:
    """Resolve `top` module and extract clock candidates strictly from the `top` module ports."""
    declared_modules: List[str] = []
    module_tails: Dict[str, str] = {}
    clean_texts: List[str] = []
    total_verilog_bytes = 0
    total_always_assign = 0

    for p in v_files:
        try:
            st_size = p.stat().st_size
            total_verilog_bytes += st_size
            raw = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        clean = _strip_verilog_comments(raw)
        clean_texts.append(clean)
        total_always_assign += len(re.findall(r"\b(?:always|always_ff|always_comb|assign)\b", clean))
        for m in _MODULE_DECL_RE.finditer(clean):
            mod = m.group(1)
            if mod not in declared_modules:
                declared_modules.append(mod)
            if mod not in module_tails:
                module_tails[mod] = clean[m.end() :]

    instantiated: set[str] = set()
    if not explicit_top and len(declared_modules) > 1:
        mod_set = set(declared_modules[:64])
        for clean in clean_texts:
            for cand in mod_set:
                if re.search(rf"(?<!module\s)\b{re.escape(cand)}\s+(?:#\s*\(|[A-Za-z_][A-Za-z0-9_]*\s*\()", clean):
                    instantiated.add(cand)

    root_tops = [m for m in declared_modules if m not in instantiated]
    resolved_top = explicit_top.strip() or (
        root_tops[0] if root_tops else (declared_modules[0] if declared_modules else "")
    )
    top_found = bool(resolved_top and resolved_top in module_tails)

    top_inputs: List[str] = []
    top_stats = {"top_body_lines": 0, "top_always_or_assign_count": 0}
    if top_found:
        top_inputs, top_stats = _extract_module_inputs_and_size(module_tails[resolved_top])

    top_clocks = [
        p
        for p in top_inputs
        if _CLOCK_NAME_RE.search(p) and not _NON_CLOCK_CTRL_RE.search(p)
    ]

    # Also inspect submodule clock ports purely for diagnostic contrast (never used for readiness!)
    submod_clocks: List[str] = []
    for mod_name, m_tail in module_tails.items():
        if mod_name == resolved_top:
            continue
        sub_ins, _ = _extract_module_inputs_and_size(m_tail)
        for p in sub_ins:
            if _CLOCK_NAME_RE.search(p) and not _NON_CLOCK_CTRL_RE.search(p) and p not in submod_clocks:
                submod_clocks.append(p)

    if not top_found:
        clk_status = "top_module_not_found"
    elif len(top_clocks) == 1:
        clk_status = "single_top_clock"
    elif len(top_clocks) > 1:
        clk_status = "multi_clock_top_excluded"
    else:
        clk_status = "no_top_clock_excluded"

    return {
        "module_count": len(declared_modules),
        "resolved_top": resolved_top,
        "top_module_found": top_found,
        "root_modules": root_tops[:5],
        "top_input_port_count": len(top_inputs),
        "top_clock_candidates": top_clocks,
        "submodule_only_clock_signals": [c for c in submod_clocks if c not in top_clocks][:5],
        "clock_screening_status": clk_status,
        "single_top_clock_ready": bool(top_found and len(top_clocks) == 1),
        "total_verilog_bytes": total_verilog_bytes,
        "total_always_or_assign_count": total_always_assign,
        **top_stats,
    }


def infer_corpus_family_lineage(design_dir_name: str, design_meta: Mapping[str, Any] | None = None) -> str:
    """Map a corpus design to a conservative upstream repository / benchmark-suite lineage key."""
    meta = design_meta or {}
    notes = str(meta.get("notes", ""))
    orig_files = [str(x) for x in (meta.get("rtl_files") or [])]
    p0 = orig_files[0] if orig_files else ""
    dlow = design_dir_name.lower()

    # 1. Explicit `repo=<name>` tag in `design_meta.json`
    m_repo = re.search(r"repo=([A-Za-z0-9_.-]+)", notes)
    if m_repo:
        raw_repo = m_repo.group(1).lower().replace("-", "_")
        if raw_repo.startswith("ultraembedded"):
            return "repo:ultraembedded"
        if raw_repo in ("core_usb_cdc", "ulixxe_usb_cdc"):
            return f"repo:{raw_repo}"
        return f"repo:{raw_repo}"

    # 2. Upstream benchmark-suite path provenance in `design_meta.json`
    p0_low = p0.lower()
    if "odin_ii" in p0_low or dlow.startswith("vtr_verilog_to_routing_min_odin_ii"):
        return "suite:vtr_odin_ii"
    if "vtr-verilog-to-routing-min" in p0_low or dlow.startswith("vtr_"):
        return "suite:vtr_flow_benchmarks"
    if "iccad-2015" in p0_low or dlow.startswith("iccad2015_"):
        return "suite:iccad2015"
    if "iccad-2017" in p0_low or dlow.startswith("iccad2017_"):
        return "suite:iccad2017"
    if "iscas89" in p0_low or dlow.startswith("iscas89_") or "iscas89_" in dlow:
        return "suite:iscas89"
    if "iscas85" in p0_low or dlow.startswith("iscas85_") or "iscas85_" in dlow:
        return "suite:iscas85"
    if "/opdb/" in p0_low or dlow.startswith("opdb_"):
        return "suite:opdb_openpiton"
    if "/koios/" in p0_low or dlow.startswith("koios_"):
        return "suite:koios"
    if "/wb2axip/" in p0_low or dlow.startswith("wb2axip_"):
        return "repo:wb2axip"
    if "hdl-benchmarks-min" in p0_low or dlow.startswith("hdl_benchmarks_"):
        return "suite:hdl_benchmarks_misc"

    m_dl = re.search(r"/_downloads/([^/]+)/", p0)
    if m_dl:
        dl_repo = m_dl.group(1).lower().replace("-", "_")
        return f"repo:{dl_repo}"

    # 3. Conservative directory-prefix & variant-suffix normalization (for synthetic or metadata-free dirs)
    for pref, lin in (
        ("verilog_axis_", "repo:verilog_axis"),
        ("verilog_axi_", "repo:verilog_axi"),
        ("verilog_ethernet_", "repo:verilog_ethernet"),
        ("verilog_wishbone_", "repo:verilog_wishbone"),
        ("verilog_i2c_", "repo:verilog_i2c"),
        ("wb2axip_", "repo:wb2axip"),
        ("qspiflash_", "repo:qspiflash"),
        ("serv_", "repo:serv"),
        ("spi_master", "repo:spi_master"),
        ("matmul", "repo:matrix_multiplication"),
        ("ultraembedded_", "repo:ultraembedded"),
        ("picorv32", "repo:picorv32"),
        ("usbcorev", "repo:usbcorev"),
        ("wbscope", "repo:wbscope"),
    ):
        if dlow.startswith(pref):
            return lin

    stem = re.sub(r"(?:_in[12]|_[fg]|_v\d+|_alt|_copy|_\d+)$", "", dlow)
    return f"design:{stem}"


def catalog_rtl_root(rtl_root: Path, out_json: Path) -> Dict[str, Any]:
    matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    pilot_shas = {d["rtl_sha256"]: d["family"] for d in matrix["designs"]}
    pilot_sources = {d["source"] for d in matrix["designs"]}

    collections_summary: Dict[str, Any] = {}
    expand_entries: List[Dict[str, Any]] = []

    # 1. Primary Verilog/SV collection: `external_benchmarks_nangate45_expand_success_rtl_2026-04-12`
    expand_dir = rtl_root / "external_benchmarks_nangate45_expand_success_rtl_2026-04-12"
    if expand_dir.is_dir():
        for ddir in sorted(p for p in expand_dir.iterdir() if p.is_dir()):
            v_files = sorted(list(ddir.rglob("*.v")) + list(ddir.rglob("*.sv")))
            if not v_files:
                continue
            rtl_sha = hash_rtl_sources(v_files)
            dmeta_p = ddir / "design_meta.json"
            fallback_meta_p = ddir / "metadata.json"
            if dmeta_p.is_file():
                meta = json.loads(dmeta_p.read_text(encoding="utf-8"))
            elif fallback_meta_p.is_file():
                meta = json.loads(fallback_meta_p.read_text(encoding="utf-8"))
            else:
                meta = {}

            explicit_top = str(meta.get("top") or "").strip()
            v_info = inspect_verilog_design(v_files, explicit_top=explicit_top)
            lineage = infer_corpus_family_lineage(ddir.name, meta)
            path_safe = all(_SAFE_PATH_RE.fullmatch(str(p)) is not None for p in v_files)
            uniq_basenames = len({p.name for p in v_files}) == len(v_files)
            exact_in_pilot = (rtl_sha in pilot_shas) or (ddir.name in pilot_sources)
            overlaps_v1_lineage = exact_in_pilot or (lineage in _PILOT_V1_LINEAGES)

            expand_entries.append(
                {
                    "design_dir_name": ddir.name,
                    "path": str(ddir),
                    "top": v_info["resolved_top"],
                    "top_module_found": v_info["top_module_found"],
                    "module_count": v_info["module_count"],
                    "top_input_port_count": v_info["top_input_port_count"],
                    "top_clock_candidates": v_info["top_clock_candidates"],
                    "submodule_only_clock_signals": v_info["submodule_only_clock_signals"],
                    "clock_screening_status": v_info["clock_screening_status"],
                    "single_top_clock_ready": v_info["single_top_clock_ready"],
                    "conservative_lineage_group": lineage,
                    "verilog_file_count": len(v_files),
                    "total_verilog_bytes": v_info["total_verilog_bytes"],
                    "total_always_or_assign_count": v_info["total_always_or_assign_count"],
                    "unique_basenames": uniq_basenames,
                    "orfs_path_safe": path_safe,
                    "rtl_sha256": rtl_sha,
                    "already_in_pilot_matrix_v1": exact_in_pilot,
                    "overlaps_pilot_matrix_v1_lineage": overlaps_v1_lineage,
                    "pilot_family_if_present": pilot_shas.get(rtl_sha),
                    "upstream_notes": str(meta.get("notes", "")),
                }
            )

    # 2. Additional suite directories under `/data1/zhangdy/RTL`
    for sub in sorted(p for p in rtl_root.iterdir() if p.is_dir()):
        v_cnt = len(list(sub.rglob("*.v"))) + len(list(sub.rglob("*.sv")))
        vhdl_cnt = len(list(sub.rglob("*.vhd"))) + len(list(sub.rglob("*.vhdl")))
        scala_cnt = len(list(sub.rglob("*.scala")))
        path_safe = _SAFE_PATH_RE.fullmatch(str(sub)) is not None
        collections_summary[sub.name] = {
            "path": str(sub),
            "orfs_path_safe_directly": path_safe,
            "staging_required_for_orfs": not path_safe,
            "verilog_sv_files": v_cnt,
            "vhdl_files": vhdl_cnt,
            "chisel_scala_files": scala_cnt,
        }

    screened_new = [
        e
        for e in expand_entries
        if not e["overlaps_pilot_matrix_v1_lineage"]
        and e["orfs_path_safe"]
        and e["unique_basenames"]
        and e["single_top_clock_ready"]
    ]
    unique_sha_new = len({e["rtl_sha256"] for e in screened_new})
    lineage_counts = Counter(e["conservative_lineage_group"] for e in screened_new)

    status_counts = Counter(e["clock_screening_status"] for e in expand_entries)

    doc = {
        "schema": "cross_r2g.rtl_expansion_catalog.v2",
        "catalog_role": "candidate_screening_index_only_requires_manual_lineage_top_clock_and_sdc_verification",
        "rtl_root": str(rtl_root),
        "audit_graduation_requirement": {
            "min_independent_clean_families_at_zero_misses": 59,
            "one_sided_confidence": 0.95,
            "max_missed_clean_family_rate": 0.05,
            "audit_admission_warning": (
                "Unique RTL SHA256 count does NOT equal independent design families. "
                "CEC pairs (in1/in2, F/G), rewritten netlists, parameterized variants (*_2), "
                "and multi-design IP repositories share upstream lineage and cannot be counted "
                "as independent families without manual lineage and OpenSTA SDC coverage verification."
            ),
        },
        "collections_summary": collections_summary,
        "expand_2026_04_12_summary": {
            "total_design_dirs": len(expand_entries),
            "top_module_found_count": sum(1 for e in expand_entries if e["top_module_found"]),
            "top_module_missing_count": status_counts.get("top_module_not_found", 0),
            "single_top_clock_total": status_counts.get("single_top_clock", 0),
            "multi_clock_top_excluded": status_counts.get("multi_clock_top_excluded", 0),
            "no_top_clock_excluded": status_counts.get("no_top_clock_excluded", 0),
            "exact_in_matrix_v1": sum(1 for e in expand_entries if e["already_in_pilot_matrix_v1"]),
            "overlaps_matrix_v1_lineage": sum(
                1 for e in expand_entries if e["overlaps_pilot_matrix_v1_lineage"]
            ),
            "screened_single_top_clock_non_v1_designs": len(screened_new),
            "screened_unique_rtl_sha256_count": unique_sha_new,
            "conservative_non_v1_lineage_group_count": len(lineage_counts),
            "conservative_non_v1_lineage_breakdown": dict(sorted(lineage_counts.items())),
        },
        "screened_single_top_clock_candidates": screened_new,
        "all_expand_2026_04_12_designs": expand_entries,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(doc["expand_2026_04_12_summary"], indent=2))
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtl-root", type=Path, default=Path("/data1/zhangdy/RTL"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    catalog_rtl_root(args.rtl_root.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
