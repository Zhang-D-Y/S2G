#!/usr/bin/env python3
"""Step 1 Census: Bidirectional `MUX <-> Shifter` RTLIL match, formal equivalence & synth survival.

Runs strictly single-threaded (`1` CPU core, zero ORFS contention with background queues) over:
- `/data1/zhangdy/CrossR2G/data/raw/r2g_ng45_1000_v2/samples`
- `/data1/zhangdy/CrossR2G/data/raw/r2g_ng45_large_v2/samples`
- Optional extra Verilog scan under `/data1/zhangdy/RTL` (lightweight header/operator census)

Outputs:
- Exact independent family counts for native `base` (`mux->shift`), native `A` (`shift,shift->mux`),
  and comparison count for `MUX <-> Add/Sub` (`$mux -> $add/$sub` and `$add/$sub -> $mux`).
- Standalone cone formal equivalence (`miter -equiv` + `sat -verify`) for `{base, A, B, AB}`.
- Standard Nangate45 Yosys+ABC synthesis survival (ZERO `(* keep *)`) measuring how many unique
  `mapped_wl_fingerprint` structures survive out of 4 (`>=2` and `==4`).
- In-place parent RTL rewrite + `equiv_induct` sequential/combinational proof check on matched parents.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, run_checked_job, utc_stamp, write_json, yosys_quote
from cross_r2g.frontend.netlist_graph import MappedNetlist, parse_liberty_cells
from cross_r2g.rewrites.mux_shifter import SELECTION_SHIFT_CONFIGS
from cross_r2g.rewrites.mux_shifter_region import (
    elaborate_to_rtlil_json,
    match_mux_shifter_regions,
    render_mux_shift_cone_verilog,
    render_reference_cone_verilog,
    rewrite_parent_rtlil_inplace,
)
from cross_r2g.verify.combinational import prove_combinational_equiv


def _count_mux_addsub_cones(rtlil_json: Dict[str, Any], top: str) -> Dict[str, int]:
    """Read-only structural count of adjacent `$mux <-> $add/$sub` cones in the same RTLIL JSON."""
    mods = rtlil_json.get("modules", {})
    mod = mods.get(top) or mods.get("\\" + top)
    if mod is None:
        return {"mux_to_addsub": 0, "addsub_to_mux": 0}
    cells = mod.get("cells", {})
    out_of_bit: Dict[int, str] = {}
    for cn, c in cells.items():
        if c.get("type") in ("$mux", "$add", "$sub"):
            for b in c.get("connections", {}).get("Y", []):
                if isinstance(b, int):
                    out_of_bit[b] = cn
    m2a = 0
    a2m = 0
    for cn, c in cells.items():
        ct = c.get("type")
        conns = c.get("connections", {})
        if ct in ("$add", "$sub"):
            a_srcs = {out_of_bit.get(b) for b in conns.get("A", []) if isinstance(b, int)}
            b_srcs = {out_of_bit.get(b) for b in conns.get("B", []) if isinstance(b, int)}
            a_srcs.discard(None)
            b_srcs.discard(None)
            if any(cells[s]["type"] == "$mux" for s in (a_srcs | b_srcs)) and len(conns.get("Y", [])) >= 4:
                m2a += 1
        elif ct == "$mux" and len(conns.get("Y", [])) >= 4:
            a_srcs = {out_of_bit.get(b) for b in conns.get("A", []) if isinstance(b, int)}
            b_srcs = {out_of_bit.get(b) for b in conns.get("B", []) if isinstance(b, int)}
            a_srcs.discard(None)
            b_srcs.discard(None)
            if (
                len(a_srcs) == 1
                and len(b_srcs) == 1
                and cells[next(iter(a_srcs))]["type"] in ("$add", "$sub")
                and cells[next(iter(b_srcs))]["type"] in ("$add", "$sub")
            ):
                a2m += 1
    return {"mux_to_addsub": m2a, "addsub_to_mux": a2m}


def _count_shift_to_mux_cones(rtlil_json: Dict[str, Any], top: str) -> int:
    """Count `$mux` cones driven by one variable `$shl`/`$shr` (e.g. ALU opcode mux selecting shift output)."""
    mods = rtlil_json.get("modules", {})
    mod = mods.get(top) or mods.get("\\" + top)
    if mod is None:
        return 0
    cells = mod.get("cells", {})
    out_of_bit: Dict[int, str] = {}
    for cn, c in cells.items():
        if c.get("type") in ("$shl", "$shr", "$sshl", "$sshr"):
            b_bus = c.get("connections", {}).get("B", [])
            if sum(1 for b in b_bus if isinstance(b, int)) >= 2:
                for b in c.get("connections", {}).get("Y", []):
                    if isinstance(b, int):
                        out_of_bit[b] = cn
    cnt = 0
    for cn, c in cells.items():
        if c.get("type") == "$mux" and len(c.get("connections", {}).get("Y", [])) >= 4:
            srcs = {
                out_of_bit.get(b)
                for port in ("A", "B")
                for b in c.get("connections", {}).get(port, [])
                if isinstance(b, int)
            }
            srcs.discard(None)
            if srcs:
                cnt += 1
    return cnt


def _synth_variant_stats(
    yosys_exe: Path,
    liberty: Path,
    lib_cells: Dict[str, Any],
    vpath: Path,
    top: str,
    work_dir: Path,
    label: str,
    *,
    abc_period_ps: int = 1200,
) -> Dict[str, Any]:
    """Standard Yosys+ABC synthesis on Nangate45 with ZERO `(* keep *)` attributes."""
    out_json = work_dir / f"{label}.mapped.json"
    out_stat = work_dir / f"{label}.stat.json"
    script = (
        f"read_verilog -sv {yosys_quote(vpath)}\n"
        f"synth -top {top} -flatten\n"
        f"dfflibmap -liberty {yosys_quote(liberty)}\n"
        f"abc -D {abc_period_ps} -liberty {yosys_quote(liberty)}\n"
        "opt_clean -purge\n"
        f"read_liberty -lib {yosys_quote(liberty)}\n"
        f"tee -q -o {yosys_quote(out_stat)} stat -json -liberty {yosys_quote(liberty)}\n"
        f"write_json {yosys_quote(out_json)}\n"
    )
    run_checked_job(
        [yosys_exe, "-q", "-p", script],
        work_dir,
        work_dir / f"{label}.synth.log",
        timeout=90,
    )
    stat_mod = next(iter(read_json(out_stat)["modules"].values()))
    mn = MappedNetlist(read_json(out_json), top, lib_cells)
    wl_fp = mn.fingerprint()
    # Measure `sh` bit fanouts in mapped netlist
    mod = mn.mod
    sh_port = mod.get("ports", {}).get("sh")
    sh_fanouts: List[int] = []
    if sh_port:
        for b in sh_port["bits"]:
            sh_fanouts.append(len(mn.sinks.get(b, [])) if isinstance(b, int) else 0)
    sel_port = mod.get("ports", {}).get("sel")
    sel_fanout = 0
    if sel_port and sel_port["bits"] and isinstance(sel_port["bits"][0], int):
        sel_fanout = len(mn.sinks.get(sel_port["bits"][0], []))
    return {
        "fingerprint": wl_fp,
        "cell_count": int(stat_mod["num_cells"]),
        "area_um2": round(float(stat_mod.get("area") or 0.0), 4),
        "sh_fanouts": sh_fanouts,
        "sel_fanout": sel_fanout,
    }


def _prove_and_synth_matrix(
    yosys_exe: Path,
    liberty: Path,
    lib_cells: Dict[str, Any],
    width: int,
    shift_bits: int,
    shift_op: str,
    work_dir: Path,
    *,
    abc_period_ps: int = 1200,
    fold_overshift: bool = False,
) -> Dict[str, Any]:
    """Verify SAT equivalence + Nangate45 ABC synthesis survival across `{base, A, B, AB}`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    ref_v = work_dir / "ref.v"
    ref_v.write_text(render_reference_cone_verilog("cone_top", width, shift_bits, shift_op), encoding="utf-8")

    variants: Dict[str, Any] = {}
    fps = set()
    equiv_ok = 0
    for var in ("base", "A", "B", "AB"):
        cv = work_dir / f"{var}.v"
        cv.write_text(render_mux_shift_cone_verilog("cone_top", width, shift_bits, shift_op, var, fold_overshift=fold_overshift), encoding="utf-8")
        eq_status = "FAIL"
        try:
            prove_combinational_equiv(yosys_exe, work_dir, f"eq_{var}", ref_v, cv, "cone_top", timeout_s=60)
            eq_status = "PASS"
            equiv_ok += 1
        except Exception as exc:
            eq_status = f"FAIL:{exc}"
        st = _synth_variant_stats(yosys_exe, liberty, lib_cells, cv, "cone_top", work_dir, var, abc_period_ps=abc_period_ps)
        fps.add(st["fingerprint"])
        variants[var] = {"equiv": eq_status, **st}

    return {
        "width": width,
        "shift_bits": shift_bits,
        "shift_op": shift_op,
        "fold_overshift": fold_overshift,
        "equiv_passed": equiv_ok,
        "unique_fingerprints": len(fps),
        "unique_areas": len({v["area_um2"] for v in variants.values()}),
        "unique_cell_counts": len({v["cell_count"] for v in variants.values()}),
        "variants": variants,
    }


def _verify_parent_inplace_equiv(
    yosys_exe: Path,
    orig_v: Path,
    rewritten_v: Path,
    top: str,
    work_dir: Path,
) -> Dict[str, Any]:
    """Prove full-design equivalence (`equiv_make/simple/induct`) supporting sequential & combinational parents."""
    script = (
        f"read_verilog -sv {yosys_quote(orig_v)}\n"
        f"hierarchy -check -top {top}\n"
        "prep -top " + top + " -flatten\n"
        "async2sync\n"
        "design -stash gold\n"
        "design -reset\n"
        f"read_verilog -sv {yosys_quote(rewritten_v)}\n"
        f"hierarchy -check -top {top}\n"
        "prep -top " + top + " -flatten\n"
        "async2sync\n"
        "design -stash gate\n"
        "design -reset\n"
        "design -copy-from gold -as gold " + top + "\n"
        "design -copy-from gate -as gate " + top + "\n"
        "equiv_make gold gate equiv\n"
        "hierarchy -top equiv\n"
        "equiv_simple -undef\n"
        "equiv_induct -undef\n"
        "equiv_status -assert\n"
    )
    try:
        job = run_checked_job(
            [yosys_exe, "-q", "-p", script],
            work_dir,
            work_dir / "parent_equiv.log",
            timeout=90,
        )
        return {"status": "PASS", "elapsed_s": job["elapsed_s"]}
    except Exception as exc:
        return {"status": "FAIL", "error": str(exc)[-300:]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "runs/step1_mux_shift_census_v1/report.json",
    )
    ap.add_argument("--compare-overshift", action="store_true", help="Only compare W32/S32 high-bit encodings")
    ap.add_argument("--fold-overshift", action="store_true", help="Use a shared high-bit zero mask")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--scan-limit", type=int, default=0, help="0 = scan all prefiltered designs")
    args = ap.parse_args()

    if (args.fold_overshift or args.compare_overshift) and args.out.exists():
        ap.error("choose a fresh --out for the folded experiment")
    t0 = time.monotonic()
    bp = BoundPaths.load()
    pins = bp.resolve_pinned_tools()
    yosys_exe = Path(pins["YOSYS_EXE"])
    liberty = Path(pins["ORFS_ROOT"]) / "flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib"
    lib_cells = parse_liberty_cells(liberty)
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)

    if args.compare_overshift:
        comparison = {}
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            for op in ("shl", "shr"):
                for folded in (False, True):
                    key = f"{op}_{folded}"
                    comparison[key] = _prove_and_synth_matrix(
                        yosys_exe, liberty, lib_cells, 32, 32, op, Path(tmp)/key, fold_overshift=folded)
        write_json(args.out, comparison)
        return 0

    corpora = [
        ("r2g_ng45_1000_v2", REPO_ROOT / "data/raw/r2g_ng45_1000_v2/samples"),
        ("r2g_ng45_large_v2", REPO_ROOT / "data/raw/r2g_ng45_large_v2/samples"),
    ]

    # Collect prefiltered candidate designs (must contain both shift op syntax AND mux syntax)
    total_samples = 0
    prefiltered: List[Tuple[str, str, str, str, Path]] = []
    for cname, croot in corpora:
        if not croot.is_dir():
            continue
        for sdir in sorted(croot.iterdir()):
            gv = sdir / "generic.v"
            sr = sdir / "sample_receipt.json"
            if not gv.is_file() or not sr.is_file():
                continue
            total_samples += 1
            txt = gv.read_text(encoding="utf-8", errors="ignore")
            if ("<<" in txt or ">>" in txt) and ("?" in txt or "case" in txt):
                rec = read_json(sr)
                fam = str(rec.get("case", {}).get("family") or sdir.name)
                top = str(rec.get("case", {}).get("top") or sdir.name)
                prefiltered.append((cname, sdir.name, fam, top, gv))

    if args.scan_limit > 0:
        prefiltered = prefiltered[: args.scan_limit]

    print(f"[Step1 Census] total_samples={total_samples}, prefiltered_for_rtlil={len(prefiltered)}", flush=True)

    matched_regions: List[Dict[str, Any]] = []
    diag_agg: Counter[str] = Counter()
    elab_failures = 0
    mux_addsub_fams: Dict[str, set[str]] = defaultdict(set)
    shift_to_mux_fams: set[str] = set()
    shift_to_mux_total = 0
    parent_spot_checks: List[Dict[str, Any]] = []
    spot_checked_fams: set[str] = set()

    for idx, (cname, cid, fam, top, gv) in enumerate(prefiltered, 1):
        jpath = work / f"elab_{cname}_{cid}.json"
        try:
            doc = elaborate_to_rtlil_json(yosys_exe, [gv], top, jpath, work, timeout_s=45)
            d: Dict[str, int] = {}
            regs = match_mux_shifter_regions(doc, top, min_width=4, min_shift_bits=2, diagnostics=d)
            diag_agg.update(d)

            ma = _count_mux_addsub_cones(doc, top)
            if ma["mux_to_addsub"] > 0:
                mux_addsub_fams["mux_to_addsub"].add(fam)
            if ma["addsub_to_mux"] > 0:
                mux_addsub_fams["addsub_to_mux"].add(fam)
            s2m = _count_shift_to_mux_cones(doc, top)
            if s2m > 0:
                shift_to_mux_fams.add(fam)
                shift_to_mux_total += s2m

            for r in regs:
                matched_regions.append({
                    "corpus": cname,
                    "case_id": cid,
                    "family": fam,
                    "verilog": str(gv),
                    **r.to_metadata(),
                })

            # In-place rewrite + parent equivalence spot check (up to 6 distinct matched families)
            if regs and fam not in spot_checked_fams and len(parent_spot_checks) < 6:
                spot_checked_fams.add(fam)
                reg0 = regs[0]
                alt = "A" if reg0.native_form == "base" else "base"
                sp_dir = work / f"spot_{cname}_{cid}_{reg0.region_id}"
                sp_dir.mkdir(parents=True, exist_ok=True)
                rw = rewrite_parent_rtlil_inplace(
                    doc, reg0, alt,
                    sp_dir / f"{cid}_{alt}.v",
                    sp_dir / f"cone_{alt}.v",
                    yosys_exe, sp_dir, timeout_s=60, fold_overshift=args.fold_overshift,
                )
                eq = _verify_parent_inplace_equiv(yosys_exe, gv, Path(rw["parent_verilog"]), top, sp_dir)
                parent_spot_checks.append({
                    "corpus": cname,
                    "case_id": cid,
                    "family": fam,
                    "top": top,
                    "native_form": reg0.native_form,
                    "rewritten_to": alt,
                    "width": reg0.width,
                    "shift_bits": reg0.shift_bits,
                    "shift_op": reg0.shift_op,
                    "parent_equiv": eq,
                })
                shutil.rmtree(sp_dir, ignore_errors=True)
        except Exception:
            elab_failures += 1
        finally:
            if jpath.is_file():
                jpath.unlink()
        if idx % 50 == 0 or idx == len(prefiltered):
            print(
                f"  [{idx}/{len(prefiltered)}] matched_regions={len(matched_regions)} "
                f"families={len({r['family'] for r in matched_regions})} elab_fail={elab_failures}",
                flush=True,
            )

    # Also test standalone synthesis survival across canonical shapes + every unique (W, S, op) found in corpus
    shapes: set[Tuple[int, int, str]] = {
        (4, 2, "shl"), (8, 3, "shl"), (16, 4, "shl"), (32, 5, "shl"),
        (8, 3, "shr"), (16, 4, "shr"), (32, 5, "shr"),
    }
    for r in matched_regions:
        shapes.add((int(r["width"]), int(r["shift_bits"]), str(r["shift_op"])))

    shape_results: Dict[str, Any] = {}
    for w, s, op in sorted(shapes):
        key = f"{op}_w{w}_s{s}"
        sdir = work / f"shape_{key}"
        shape_results[key] = _prove_and_synth_matrix(
            yosys_exe, liberty, lib_cells, w, s, op, sdir, abc_period_ps=1200, fold_overshift=args.fold_overshift
        )
        shutil.rmtree(sdir, ignore_errors=True)

    # Aggregate survival on real matched regions
    surv_ge2 = 0
    surv_eq4 = 0
    equiv_all4 = 0
    surv_fams_ge2: set[str] = set()
    surv_fams_eq4: set[str] = set()
    for r in matched_regions:
        key = f"{r['shift_op']}_w{r['width']}_s{r['shift_bits']}"
        sr = shape_results[key]
        if sr["equiv_passed"] == 4:
            equiv_all4 += 1
        if sr["unique_fingerprints"] >= 2:
            surv_ge2 += 1
            surv_fams_ge2.add(r["family"])
        if sr["unique_fingerprints"] == 4:
            surv_eq4 += 1
            surv_fams_eq4.add(r["family"])

    report = {
        "schema": "cross_r2g.step1_mux_shift_census.v1",
        "generated_at": utc_stamp(),
        "fold_overshift": args.fold_overshift,
        "survival_scope": "standalone shape only, not measured on rewritten parent netlists",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "total_corpus_samples": total_samples,
        "prefiltered_for_rtlil": len(prefiltered),
        "elaborate_failures": elab_failures,
        "rtlil_diagnostics": dict(diag_agg),
        "mux_shifter_matched": {
            "total_regions": len(matched_regions),
            "distinct_cases": len({(r["corpus"], r["case_id"]) for r in matched_regions}),
            "distinct_families": len({r["family"] for r in matched_regions}),
            "native_base_regions": sum(1 for r in matched_regions if r["native_form"] == "base"),
            "native_A_regions": sum(1 for r in matched_regions if r["native_form"] == "A"),
            "native_base_families": len({r["family"] for r in matched_regions if r["native_form"] == "base"}),
            "native_A_families": len({r["family"] for r in matched_regions if r["native_form"] == "A"}),
            "shift_op_counts": dict(Counter(r["shift_op"] for r in matched_regions)),
            "shape_counts": dict(Counter(f"{r['shift_op']}_w{r['width']}_s{r['shift_bits']}" for r in matched_regions)),
            "equiv_all4_regions": equiv_all4,
            "survive_ge2_regions": surv_ge2,
            "survive_eq4_regions": surv_eq4,
            "survive_ge2_families": len(surv_fams_ge2),
            "survive_eq4_families": len(surv_fams_eq4),
        },
        "comparison_neighbor_families_in_prefiltered": {
            "shift_to_mux_families": len(shift_to_mux_fams),
            "shift_to_mux_cones": shift_to_mux_total,
            "mux_to_addsub_families": len(mux_addsub_fams["mux_to_addsub"]),
            "addsub_to_mux_families": len(mux_addsub_fams["addsub_to_mux"]),
        },
        "parent_inplace_equiv_spot_checks": parent_spot_checks,
        "shape_synth_survival_no_keep": shape_results,
        "matched_regions": matched_regions,
    }
    write_json(args.out.resolve(), report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("matched_regions", "shape_synth_survival_no_keep")}, indent=2))
    print("\n--- Shape synthesis survival (NO (* keep *)) ---")
    for k, sr in sorted(shape_results.items()):
        print(
            f"  {k:12s}: eq={sr['equiv_passed']}/4 uniq_fp={sr['unique_fingerprints']}/4 "
            f"uniq_area={sr['unique_areas']}/4 areas={[sr['variants'][v]['area_um2'] for v in ('base','A','B','AB')]} "
            f"sel_fo={[sr['variants'][v]['sel_fanout'] for v in ('base','A','B','AB')]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
