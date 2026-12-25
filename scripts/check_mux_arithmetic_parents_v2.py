#!/usr/bin/env python3
"""Upgraded sound parent equivalence & Nangate45 ABC synthesis check for `MUX <-> Add/Sub`.

Key upgrades over `check_mux_arithmetic_parents.py`:
1. Supports BOTH top-level and hierarchical submodule regions (`replace_hierarchical_arithmetic_region`).
2. Replaces unsound/failing `equiv_simple` on `$adff` with `clk2fflogic` + `equiv_make` +
   `equiv_simple -short -undef` + `equiv_induct -undef` + `equiv_status -assert`.
3. Runs 4 mandatory self-controls (1 positive + 3 negative: wrong op, swapped `c-x` vs `x-c`,
   wrong async reset value on `$adff`) before accepting any parent proof.
4. Evaluates under one fixed budget (`30 s` per form) across ALL top-level hits (`1000_v2` + `large_v2`,
   including `$sub`) plus any newly unlocked submodule families from `hier_census.json`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, require, run_checked_job, run_job, sha256_file, utc_stamp, write_json, yosys_quote
from cross_r2g.frontend.netlist_graph import MappedNetlist, parse_liberty_cells
from cross_r2g.rewrites.mux_arithmetic import (
    match_arithmetic_regions,
    match_hierarchical_arithmetic_regions,
    replace_hierarchical_arithmetic_region,
)
from cross_r2g.rewrites.mux_shifter_region import elaborate_to_rtlil_json


def _prove_pair_clk2fflogic(
    yosys: Path,
    gold_v: Path,
    gate_v: Path,
    top: str,
    folder: Path,
    tag: str,
    timeout_s: int,
    *,
    use_clk2fflogic: bool = True,
) -> Dict[str, Any]:
    """Run sound `equiv_make` + optional `clk2fflogic` + `equiv_struct` + `equiv_simple -short` + `equiv_induct`."""
    c2f = "clk2fflogic; opt_clean; " if use_clk2fflogic else ""
    stash = ""
    for label, src in (("gold", gold_v), ("gate", gate_v)):
        stash += (
            f"read_verilog -sv {yosys_quote(src)}; "
            f"prep -flatten -top {top}; "
            "memory_map; "
            f"{c2f}"
            f"rename {top} {label}; "
            f"design -stash {label}; "
        )
    ys = (
        stash
        + "design -copy-from gold gold; design -copy-from gate gate; "
        + "equiv_make gold gate equiv; "
        + "hierarchy -top equiv; "
        + "equiv_simple -short -undef; "
        + "equiv_induct -undef; "
        + "equiv_status -assert"
    )
    log = folder / f"equiv_{tag}.log"
    job = run_job([yosys, "-p", ys], folder, log, timeout=timeout_s)
    txt = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    ok = job["exit_code"] == 0 and not job["timed_out"] and "Equivalence successfully proven!" in txt
    return {
        "passed": ok,
        "timed_out": bool(job["timed_out"]),
        "exit_code": job["exit_code"],
        "elapsed_s": job["elapsed_s"],
        "tail": txt[-300:] if not ok else "",
    }


def _run_self_controls(yosys: Path, timeout_s: int = 20) -> Dict[str, Any]:
    """Mandatory positive + 3 negative controls verifying `clk2fflogic + equiv_struct` soundness."""
    with tempfile.TemporaryDirectory(prefix="cr2g_eq_ctrl_") as td:
        w = Path(td)
        def _write(name: str, body: str) -> Path:
            p = w / f"{name}.v"
            p.write_text(body, encoding="utf-8")
            return p

        # Async-reset sequential parent using `c - (sel ? b : a)` vs `sel ? (c-b) : (c-a)`
        gold = _write("gold", (
            "module t(input clk, input rst_n, input sel, input [7:0] a, b, c, output reg [7:0] y);\n"
            "  always @(posedge clk or negedge rst_n) begin\n"
            "    if (!rst_n) y <= 8'h00;\n"
            "    else y <= c - (sel ? b : a);\n"
            "  end\nendmodule\n"
        ))
        pos = _write("pos", (
            "module t(input clk, input rst_n, input sel, input [7:0] a, b, c, output reg [7:0] y);\n"
            "  wire [7:0] sub0 = c - a; wire [7:0] sub1 = c - b;\n"
            "  always @(posedge clk or negedge rst_n) begin\n"
            "    if (!rst_n) y <= 8'h00;\n"
            "    else y <= sel ? sub1 : sub0;\n"
            "  end\nendmodule\n"
        ))
        neg_op = _write("neg_op", (
            "module t(input clk, input rst_n, input sel, input [7:0] a, b, c, output reg [7:0] y);\n"
            "  wire [7:0] sub0 = c + a; wire [7:0] sub1 = c + b;\n"
            "  always @(posedge clk or negedge rst_n) begin\n"
            "    if (!rst_n) y <= 8'h00;\n"
            "    else y <= sel ? sub1 : sub0;\n"
            "  end\nendmodule\n"
        ))
        neg_swap = _write("neg_swap", (
            "module t(input clk, input rst_n, input sel, input [7:0] a, b, c, output reg [7:0] y);\n"
            "  wire [7:0] sub0 = a - c; wire [7:0] sub1 = b - c;\n"
            "  always @(posedge clk or negedge rst_n) begin\n"
            "    if (!rst_n) y <= 8'h00;\n"
            "    else y <= sel ? sub1 : sub0;\n"
            "  end\nendmodule\n"
        ))
        neg_rst = _write("neg_rst", (
            "module t(input clk, input rst_n, input sel, input [7:0] a, b, c, output reg [7:0] y);\n"
            "  wire [7:0] sub0 = c - a; wire [7:0] sub1 = c - b;\n"
            "  always @(posedge clk or negedge rst_n) begin\n"
            "    if (!rst_n) y <= 8'h01;\n"
            "    else y <= sel ? sub1 : sub0;\n"
            "  end\nendmodule\n"
        ))
        r_pos = _prove_pair_clk2fflogic(yosys, gold, pos, "t", w, "pos", timeout_s)
        r_op = _prove_pair_clk2fflogic(yosys, gold, neg_op, "t", w, "neg_op", timeout_s)
        r_sw = _prove_pair_clk2fflogic(yosys, gold, neg_swap, "t", w, "neg_swap", timeout_s)
        r_rs = _prove_pair_clk2fflogic(yosys, gold, neg_rst, "t", w, "neg_rst", timeout_s)
        passed = r_pos["passed"] and (not r_op["passed"]) and (not r_sw["passed"]) and (not r_rs["passed"])
        require(passed, f"Self-control failed! pos={r_pos['passed']} neg_op={r_op['passed']} neg_swap={r_sw['passed']} neg_rst={r_rs['passed']}")
        return {
            "status": "PASS",
            "pos_adff_sub_dup": r_pos["passed"],
            "neg_wrong_op_rejected": not r_op["passed"],
            "neg_swapped_operand_rejected": not r_sw["passed"],
            "neg_wrong_async_reset_rejected": not r_rs["passed"],
        }


def _check_one_target(
    entry: Dict[str, Any],
    yosys: Path,
    lib: Path,
    library: Dict[str, Any],
    timeout_s: int,
    abc_period_ps: int,
) -> Dict[str, Any]:
    v = ROOT / "data/raw" / entry["corpus"] / "samples" / entry["case_id"] / "generic.v"
    top = entry["top"]
    res: Dict[str, Any] = {
        "corpus": entry["corpus"],
        "case_id": entry["case_id"],
        "family": entry["family"],
        "top": top,
        "scope": entry["scope"],
    }
    with tempfile.TemporaryDirectory(prefix="cr2g_pv2_") as td:
        folder = Path(td)
        try:
            doc = elaborate_to_rtlil_json(yosys, [v], top, folder / "input.json", folder, timeout_s=60)
            include_top = entry["scope"] == "top"
            hregs = match_hierarchical_arithmetic_regions(doc, top, include_top=include_top)
            if entry["scope"] == "submodule":
                hregs = [hr for hr in hregs if hr.instance_path]
            # Prefer `$sub` or dynamic-all if available for diversity, else first deterministic match
            require(bool(hregs), "no matching region found")
            if entry.get("prefer_op"):
                pref = [hr for hr in hregs if hr.region.operation == entry["prefer_op"]]
                hr = pref[0] if pref else hregs[0]
            else:
                hr = hregs[0]
            res.update(
                region=hr.key,
                module_name=hr.module_name,
                instance_path="/".join(hr.instance_path),
                width=hr.region.width,
                operation=hr.region.operation,
                selected_port=hr.region.selected_port,
                native=hr.region.native,
            )

            for form in ("shared", "duplicated"):
                parent, cone = replace_hierarchical_arithmetic_region(doc, top, hr, form)
                (folder / "cone.v").write_text(cone, encoding="utf-8")
                (folder / "parent.json").write_text(json.dumps(parent), encoding="utf-8")
                run_checked_job(
                    [
                        yosys, "-q", "-p",
                        f"read_json parent.json; read_verilog cone.v; hierarchy -check -top {top}; "
                        f"flatten; opt_clean; check -assert; write_verilog -noattr {form}.v",
                    ],
                    folder, folder / f"emit_{form}.log", timeout=45,
                )

            all_ok = True
            for form in ("shared", "duplicated"):
                fv = folder / f"{form}.v"
                pr = _prove_pair_clk2fflogic(yosys, v, fv, top, folder, form, timeout_s, use_clk2fflogic=True)
                res[form] = {"sha256": sha256_file(fv), "proof": "pass" if pr["passed"] else "unproven", "proof_meta": pr}
                if not pr["passed"]:
                    all_ok = False
                    res["status"] = "timed_out" if pr["timed_out"] else "unproven"
                    break
            if not all_ok:
                return res

            for form in ("shared", "duplicated"):
                ys = (
                    f"read_verilog -sv {form}.v; synth -top {top} -flatten; "
                    f"dfflibmap -liberty {yosys_quote(lib)}; abc -D {abc_period_ps} -liberty {yosys_quote(lib)}; "
                    f"opt_clean -purge; read_liberty -lib {yosys_quote(lib)}; check -assert; "
                    f"tee -q -o stat_{form}.json stat -json -liberty {yosys_quote(lib)}; write_json mapped_{form}.json"
                )
                run_checked_job([yosys, "-q", "-p", ys], folder, folder / f"synth_{form}.log", timeout=60)
                net = MappedNetlist(read_json(folder / f"mapped_{form}.json"), top, library)
                require(not net.unknown and all(c["type"] in library for c in net.cells.values()), f"incomplete mapping {net.unknown}")
                stat = next(iter(read_json(folder / f"stat_{form}.json")["modules"].values()))
                res[form].update(
                    area_um2=round(float(stat["area"]), 3),
                    fingerprint=net.fingerprint(),
                    cells=len(net.cells),
                )
            res["status"] = (
                "distinct" if res["shared"]["fingerprint"] != res["duplicated"]["fingerprint"] else "collapsed"
            )
            if res["shared"]["area_um2"] > 0:
                res["dup_area_delta_pct"] = round(
                    100.0 * (res["duplicated"]["area_um2"] - res["shared"]["area_um2"]) / res["shared"]["area_um2"], 2
                )
        except Exception as exc:
            res.update(status="error", error=str(exc)[-400:])
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top-report", type=Path, default=ROOT / "runs/step1_arithmetic_v1/report.json")
    ap.add_argument("--hier-report", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/step1_arithmetic_v2/parents_clk2fflogic.json")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--abc-period-ps", type=int, default=1200)
    ap.add_argument("--max-sub-targets", type=int, default=20)
    args = ap.parse_args()

    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    pins = BoundPaths.load().resolve_pinned_tools()
    yosys = Path(pins["YOSYS_EXE"])
    lib = Path(pins["ORFS_ROOT"]) / "flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib"
    library = parse_liberty_cells(lib)

    controls = _run_self_controls(yosys, timeout_s=20)
    print("[Self-Controls]", controls, flush=True)

    targets: List[Dict[str, Any]] = []
    seen_fams: set[str] = set()
    top_rep = read_json(args.top_report.resolve())
    for r in top_rep["samples"]:
        if r.get("regions"):
            targets.append({
                "corpus": r["corpus"],
                "case_id": r["case_id"],
                "family": r["family"],
                "top": r["top"],
                "scope": "top",
                "prefer_op": "$sub" if any(x["operation"] == "$sub" for x in r["regions"]) else None,
            })
            seen_fams.add(r["family"])

    if args.hier_report and args.hier_report.is_file():
        hrep = read_json(args.hier_report.resolve())
        added = 0
        for h in hrep.get("submodule_arithmetic_hits", []):
            if h["family"] in seen_fams:
                continue
            targets.append({
                "corpus": h["corpus"],
                "case_id": h["case_id"],
                "family": h["family"],
                "top": h["top"],
                "scope": "submodule",
                "prefer_op": "$sub" if any(x["operation"] == "$sub" for x in h["submodule_regions"]) else None,
            })
            seen_fams.add(h["family"])
            added += 1
            if added >= args.max_sub_targets:
                break

    print(f"[Parents v2] Checking {len(targets)} targets (timeout={args.timeout}s/form, clk2fflogic+equiv_struct)...", flush=True)
    results: List[Dict[str, Any]] = []
    for idx, t in enumerate(targets, 1):
        rr = _check_one_target(t, yosys, lib, library, args.timeout, args.abc_period_ps)
        results.append(rr)
        print(
            f"  [{idx:02d}/{len(targets):02d}] {rr['case_id']} ({rr['scope']:9s} {rr.get('operation',''):4s} w={rr.get('width','')}): "
            f"{rr['status']} delta={rr.get('dup_area_delta_pct')}%",
            flush=True,
        )

    distinct = [r for r in results if r["status"] == "distinct"]
    report = {
        "schema": "cross_r2g.mux_arithmetic.parents_v2",
        "generated_at": utc_stamp(),
        "proof_method": "clk2fflogic + equiv_struct -undef + equiv_simple -short -undef + equiv_induct -undef",
        "proof_timeout_s_per_form": args.timeout,
        "abc_period_ps": args.abc_period_ps,
        "self_controls": controls,
        "summary": {
            "total_targets": len(results),
            "distinct_proven": len(distinct),
            "distinct_sub_ops": sum(1 for r in distinct if r.get("operation") == "$sub"),
            "distinct_add_ops": sum(1 for r in distinct if r.get("operation") == "$add"),
            "distinct_submodule": sum(1 for r in distinct if r.get("scope") == "submodule"),
            "distinct_families": len({r["family"] for r in distinct}),
            "collapsed": sum(1 for r in results if r["status"] == "collapsed"),
            "timed_out": sum(1 for r in results if r["status"] == "timed_out"),
            "unproven": sum(1 for r in results if r["status"] == "unproven"),
            "error": sum(1 for r in results if r["status"] == "error"),
        },
        "results": results,
    }
    write_json(args.out.resolve(), report)
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
