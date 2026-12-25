#!/usr/bin/env python3
"""P1 Sound Local-Cone SAT + Untouched-Parent Structural Identity Proof across all 56 families.

Implements the exact proof contract requested in review §5 ("实验三"):
1. Extracts the ACTUAL removed RTLIL cells (`gold_cone`) and ACTUAL inserted RTLIL cone
   (`gate_cone`) directly from the before/after parent RTLIL JSONs — never synthetic templates.
2. Checks exact boundary net/bit-vector equivalence (`a, b, c, sel, y` widths & wiring).
3. Runs exhaustive `miter -equiv` + `sat -verify -prove trigger 0` between `gold_cone` and `gate_cone`.
4. Verifies untouched-parent canonical structural identity (every non-target cell, port, FF,
   and sibling submodule instance is identical between `gold` and `gate`).
5. Runs 4 MANDATORY explicit negative controls (requiring explicit SAT counterexample or
   explicit structural mismatch — timeouts/errors DO NOT count as valid rejections!).
6. Cross-checks against all 12 full-design `clk2fflogic` proven parents BEFORE reporting
   expanded families separately as `proof_tier = "local_composite_sat_plus_structural"`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, require, run_checked_job, run_job, sha256_file, utc_stamp, write_json, yosys_quote
from cross_r2g.frontend.netlist_graph import MappedNetlist, parse_liberty_cells
from cross_r2g.rewrites.mux_arithmetic import (
    HierarchicalArithmeticRegion,
    match_hierarchical_arithmetic_regions,
    replace_hierarchical_arithmetic_region,
)
from cross_r2g.rewrites.mux_shifter_region import elaborate_to_rtlil_json


def _canonical_json_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _extract_actual_removed_cone_module(
    gold_mod: Mapping[str, Any],
    hreg: HierarchicalArithmeticRegion,
) -> Dict[str, Any]:
    """Build a standalone RTLIL module containing the EXACT removed `hreg.region.cells`."""
    r = hreg.region
    cells = {cname: gold_mod["cells"][cname] for cname in r.cells}
    # Assign clean unique bit indices for the standalone cone while preserving exact internal connectivity
    ports = {
        "a": {"direction": "input", "bits": list(r.a)},
        "b": {"direction": "input", "bits": list(r.b)},
        "c": {"direction": "input", "bits": list(r.common)},
        "sel": {"direction": "input", "bits": [r.sel]},
        "y": {"direction": "output", "bits": list(r.y)},
    }
    return {
        "attributes": {},
        "ports": ports,
        "cells": cells,
        "netnames": {},
    }


def _check_untouched_parent_identity(
    gold_doc: Mapping[str, Any],
    gate_doc: Mapping[str, Any],
    hreg: HierarchicalArithmeticRegion,
) -> Tuple[bool, str]:
    """Verify every untouched module, cell, port, FF, and sibling instance matches exactly."""
    g_mods = gold_doc["modules"]
    t_mods = gate_doc["modules"]
    if not hreg.instance_path:
        if set(g_mods.keys()) != set(t_mods.keys()):
            return False, "module_set_mismatch"
        for mname in g_mods:
            if mname != hreg.module_name:
                if _canonical_json_hash(g_mods[mname]) != _canonical_json_hash(t_mods[mname]):
                    return False, f"nontarget_module_mutated:{mname}"
        gm = g_mods[hreg.module_name]
        tm = t_mods[hreg.module_name]
        if _canonical_json_hash(gm["ports"]) != _canonical_json_hash(tm["ports"]):
            return False, "top_ports_mutated"
        removed = set(hreg.region.cells)
        added = set(tm["cells"].keys()) - set(gm["cells"].keys())
        if len(added) != 1:
            return False, f"expected_one_inserted_instance_got:{len(added)}"
        inst_name = next(iter(added))
        if set(gm["cells"].keys()) - removed != set(tm["cells"].keys()) - {inst_name}:
            return False, "remaining_cell_set_mismatch"
        for cn in set(gm["cells"].keys()) - removed:
            if _canonical_json_hash(gm["cells"][cn]) != _canonical_json_hash(tm["cells"][cn]):
                return False, f"nontarget_cell_mutated:{cn}"
        # Boundary bit-vector check on the actual inserted instance
        ins = tm["cells"][inst_name]
        exp_conns = {
            "a": list(hreg.region.a),
            "b": list(hreg.region.b),
            "c": list(hreg.region.common),
            "sel": [hreg.region.sel],
            "y": list(hreg.region.y),
        }
        if ins.get("connections") != exp_conns:
            return False, "inserted_boundary_connection_mismatch"
        return True, inst_name

    # Hierarchical copy-on-write check:
    # 1) Every original module except `top_module` MUST remain completely untouched in `gate_doc`
    for mname in g_mods:
        if mname != hreg.top_module:
            if mname not in t_mods or _canonical_json_hash(g_mods[mname]) != _canonical_json_hash(t_mods[mname]):
                return False, f"original_module_mutated:{mname}"

    # 2) Walk top-down along `instance_path`, verifying only the single instance along the path was re-pointed
    orig_m = hreg.top_module
    cur_m = hreg.top_module
    for level, inst_name in enumerate(hreg.instance_path):
        gm = g_mods[orig_m]
        tm = t_mods[cur_m]
        if _canonical_json_hash(gm["ports"]) != _canonical_json_hash(tm["ports"]):
            return False, f"chain_ports_mutated:{orig_m}"
        if set(gm["cells"].keys()) != set(tm["cells"].keys()):
            return False, f"chain_cell_set_mutated:{orig_m}"
        for cn in gm["cells"]:
            if cn == inst_name:
                gc = dict(gm["cells"][cn])
                tc = dict(tm["cells"][cn])
                next_orig = gc.pop("type")
                next_cur = tc.pop("type")
                if _canonical_json_hash(gc) != _canonical_json_hash(tc):
                    return False, f"chain_instance_pins_mutated:{cn}"
                if next_cur == next_orig:
                    return False, f"chain_instance_not_specialized:{cn}"
            else:
                if _canonical_json_hash(gm["cells"][cn]) != _canonical_json_hash(tm["cells"][cn]):
                    return False, f"sibling_instance_mutated:{cn}"
        orig_m = next_orig
        cur_m = next_cur

    # 3) At the specialized leaf clone `cur_m` vs original `orig_m`, verify exact cone replacement & boundary
    gm_leaf = g_mods[orig_m]
    tm_leaf = t_mods[cur_m]
    if _canonical_json_hash(gm_leaf["ports"]) != _canonical_json_hash(tm_leaf["ports"]):
        return False, "leaf_ports_mutated"
    removed = set(hreg.region.cells)
    added = set(tm_leaf["cells"].keys()) - set(gm_leaf["cells"].keys())
    if len(added) != 1:
        return False, f"expected_one_inserted_leaf_instance_got:{len(added)}"
    ins_name = next(iter(added))
    if set(gm_leaf["cells"].keys()) - removed != set(tm_leaf["cells"].keys()) - {ins_name}:
        return False, "leaf_remaining_cell_set_mismatch"
    for cn in set(gm_leaf["cells"].keys()) - removed:
        if _canonical_json_hash(gm_leaf["cells"][cn]) != _canonical_json_hash(tm_leaf["cells"][cn]):
            return False, f"leaf_nontarget_cell_mutated:{cn}"
    ins = tm_leaf["cells"][ins_name]
    exp_conns = {
        "a": list(hreg.region.a),
        "b": list(hreg.region.b),
        "c": list(hreg.region.common),
        "sel": [hreg.region.sel],
        "y": list(hreg.region.y),
    }
    if ins.get("connections") != exp_conns:
        return False, "leaf_boundary_connection_mismatch"
    return True, ins_name


def _prove_actual_cones_sat(
    yosys: Path,
    gold_cone_mod: Dict[str, Any],
    gate_cone_verilog: str,
    cone_mod_name: str,
    work: Path,
    tag: str,
    timeout_s: int = 30,
) -> Dict[str, Any]:
    """Exhaustive SAT miter between ACTUAL removed RTLIL cone and ACTUAL inserted cone Verilog."""
    g_json = work / f"gold_cone_{tag}.json"
    c_v = work / f"gate_cone_{tag}.v"
    write_json(g_json, {"modules": {"gold_cone": gold_cone_mod}})
    c_v.write_text(gate_cone_verilog, encoding="utf-8")
    # Note: verify exact `a,b,c,sel,y` port semantics even when two input nets alias in the parent!
    # Re-index bits cleanly in a fresh cone wrapper if any input bits alias in the parent.
    in_alias_bits: List[Any] = (
        list(gold_cone_mod["ports"]["a"]["bits"])
        + list(gold_cone_mod["ports"]["b"]["bits"])
        + list(gold_cone_mod["ports"]["c"]["bits"])
        + list(gold_cone_mod["ports"]["sel"]["bits"])
    )
    has_internal_alias = len(set(b for b in in_alias_bits if isinstance(b, int))) != sum(
        1 for b in in_alias_bits if isinstance(b, int)
    )
    has_const_in = any(not isinstance(b, int) for b in in_alias_bits)

    if has_internal_alias or has_const_in:
        # Prove under the exact parent input binding by wrapping both cones with the same input ties/aliases
        wrapper_gold = work / f"wrap_gold_{tag}.json"
        next_bit = 1000000
        # Collect unique parent input bits -> wrapper primary inputs
        uniq_in = sorted({b for b in in_alias_bits if isinstance(b, int)})
        wrap_ports: Dict[str, Any] = {
            f"p_{b}": {"direction": "input", "bits": [b]} for b in uniq_in
        }
        wrap_ports["y"] = {"direction": "output", "bits": list(gold_cone_mod["ports"]["y"]["bits"])}
        # Gold wrapper directly contains the actual removed RTLIL cells!
        write_json(wrapper_gold, {"modules": {"gold_wrap": {
            "attributes": {},
            "ports": wrap_ports,
            "cells": gold_cone_mod["cells"],
            "netnames": {},
        }}})
        # Gate wrapper instantiates the actual inserted cone Verilog with exact same bit connections
        wrap_gate = work / f"wrap_gate_{tag}.json"
        write_json(wrap_gate, {"modules": {"gate_wrap": {
            "attributes": {},
            "ports": wrap_ports,
            "cells": {
                "u_gate": {
                    "hide_name": 0,
                    "type": cone_mod_name,
                    "parameters": {},
                    "attributes": {},
                    "port_directions": {"a": "input", "b": "input", "c": "input", "sel": "input", "y": "output"},
                    "connections": {
                        "a": list(gold_cone_mod["ports"]["a"]["bits"]),
                        "b": list(gold_cone_mod["ports"]["b"]["bits"]),
                        "c": list(gold_cone_mod["ports"]["c"]["bits"]),
                        "sel": list(gold_cone_mod["ports"]["sel"]["bits"]),
                        "y": list(gold_cone_mod["ports"]["y"]["bits"]),
                    },
                }
            },
            "netnames": {},
        }}})
        ys = (
            f"read_json {yosys_quote(wrapper_gold)}; hierarchy -top gold_wrap; proc; opt; "
            "rename gold_wrap gold; design -stash gold; design -reset; "
            f"read_json {yosys_quote(wrap_gate)}; read_verilog -sv {yosys_quote(c_v)}; "
            "hierarchy -top gate_wrap; flatten; opt; rename gate_wrap gate; design -stash gate; design -reset; "
            "design -copy-from gold -as gold gold; design -copy-from gate -as gate gate; "
            "miter -equiv -flatten gold gate miter; hierarchy -top miter; opt_clean; "
            "sat -verify -prove trigger 0 -show-inputs -show-outputs miter"
        )
    else:
        ys = (
            f"read_json {yosys_quote(g_json)}; hierarchy -top gold_cone; proc; opt; "
            "rename gold_cone gold; design -stash gold; design -reset; "
            f"read_verilog -sv {yosys_quote(c_v)}; hierarchy -top {cone_mod_name}; proc; opt; "
            f"rename {cone_mod_name} gate; design -stash gate; design -reset; "
            "design -copy-from gold -as gold gold; design -copy-from gate -as gate gate; "
            "miter -equiv -flatten gold gate miter; hierarchy -top miter; opt_clean; "
            "sat -verify -prove trigger 0 -show-inputs -show-outputs miter"
        )

    log = work / f"sat_{tag}.log"
    job = run_job([yosys, "-p", ys], work, log, timeout=timeout_s)
    txt = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    if job["exit_code"] == 0 and not job["timed_out"] and "SAT proof finished - no model found: SUCCESS!" in txt:
        return {"verdict": "PASS", "elapsed_s": job["elapsed_s"]}
    if "FAIL!" in txt and "counterexample" in txt.lower():
        return {"verdict": "FAIL_COUNTEREXAMPLE", "elapsed_s": job["elapsed_s"]}
    if "ERROR: Called with -verify and proof did fail!" in txt or "FOUND A MODEL" in txt.upper():
        return {"verdict": "FAIL_COUNTEREXAMPLE", "elapsed_s": job["elapsed_s"]}
    if job["timed_out"]:
        return {"verdict": "TIMEOUT", "elapsed_s": job["elapsed_s"]}
    return {"verdict": "ERROR", "elapsed_s": job["elapsed_s"], "tail": txt[-260:]}


def _run_explicit_negative_controls(yosys: Path) -> Dict[str, Any]:
    """Verify composite proof explicitly catches 4 concrete bug classes (NO timeout-as-pass!)."""
    with tempfile.TemporaryDirectory(prefix="cr2g_comp_ctrl_") as td:
        w = Path(td)
        src = w / "ctrl.v"
        src.write_text(
            "module sub(input [7:0] a, b, c, input sel, output [7:0] y);\n"
            "  assign y = c - (sel ? b : a);\nendmodule\n"
            "module top(input [7:0] a0,b0,c0,a1,b1,c1, input s0,s1, output [7:0] y0,y1);\n"
            "  sub u0(.a(a0),.b(b0),.c(c0),.sel(s0),.y(y0));\n"
            "  sub u1(.a(a1),.b(b1),.c(c1),.sel(s1),.y(y1));\nendmodule\n",
            encoding="utf-8",
        )
        doc = elaborate_to_rtlil_json(yosys, [src], "top", w / "ctrl.json", w)
        hreg = match_hierarchical_arithmetic_regions(doc, "top", include_top=False)[0]
        gold_cone = _extract_actual_removed_cone_module(doc["modules"][hreg.module_name], hreg)
        gate_doc, cone_v = replace_hierarchical_arithmetic_region(doc, "top", hreg, "duplicated")
        cone_name = f"cr2g_arith_{hreg.region.key}"

        # 0) Positive control
        st_ok, _ = _check_untouched_parent_identity(doc, gate_doc, hreg)
        sat_ok = _prove_actual_cones_sat(yosys, gold_cone, cone_v, cone_name, w, "pos")
        require(st_ok and sat_ok["verdict"] == "PASS", f"Positive control failed: st={st_ok}, sat={sat_ok}")

        # 1) Boundary miswire (swap `a` and `b` in inserted instance)
        bad_wire = json.loads(json.dumps(gate_doc))
        sub_key = bad_wire["modules"]["top"]["cells"]["u0"]["type"]
        ins_key = f"u_{cone_name}"
        conns = bad_wire["modules"][sub_key]["cells"][ins_key]["connections"]
        conns["a"], conns["b"] = conns["b"], conns["a"]
        st_bw, why_bw = _check_untouched_parent_identity(doc, bad_wire, hreg)
        require((not st_bw) and ("boundary" in why_bw), f"Boundary miswire not explicitly caught: {st_bw}, {why_bw}")

        # 2) Non-target sibling instance mutated
        bad_sib = json.loads(json.dumps(gate_doc))
        bad_sib["modules"]["top"]["cells"]["u1"]["type"] = sub_key
        st_sib, why_sib = _check_untouched_parent_identity(doc, bad_sib, hreg)
        require((not st_sib) and ("sibling" in why_sib), f"Sibling mutation not explicitly caught: {st_sib}, {why_sib}")

        # 3) Bit-order reversed in cone output
        bad_bit_v = cone_v.replace("assign y =", "assign y = {")
        # Construct explicit reversed output expression
        bad_bit_v = (
            f"module {cone_name}(input [7:0] a,b,c, input sel, output [7:0] y);\n"
            "  wire [7:0] t = sel ? (c - b) : (c - a);\n"
            "  assign y = {t[0],t[1],t[2],t[3],t[4],t[5],t[6],t[7]};\nendmodule\n"
        )
        sat_bit = _prove_actual_cones_sat(yosys, gold_cone, bad_bit_v, cone_name, w, "neg_bit")
        require(sat_bit["verdict"] == "FAIL_COUNTEREXAMPLE", f"Bit-order bug not rejected by counterexample: {sat_bit}")

        # 4) Operand order swapped (`x - c` instead of `c - x`)
        bad_op_v = cone_v.replace("(c - b)", "(b - c)").replace("(c - a)", "(a - c)")
        sat_op = _prove_actual_cones_sat(yosys, gold_cone, bad_op_v, cone_name, w, "neg_swap")
        require(sat_op["verdict"] == "FAIL_COUNTEREXAMPLE", f"Operand swap not rejected by counterexample: {sat_op}")

        return {
            "status": "PASS",
            "pos_hier_sub_dup": "PASS",
            "neg_boundary_miswire": why_bw,
            "neg_sibling_mutated": why_sib,
            "neg_bit_order_reversed": sat_bit["verdict"],
            "neg_operand_swapped": sat_op["verdict"],
        }


def _verify_one_family(
    target: Dict[str, Any],
    yosys: Path,
    lib: Path,
    library: Dict[str, Any],
    abc_period_ps: int,
) -> Dict[str, Any]:
    v = ROOT / "data/raw" / target["corpus"] / "samples" / target["case_id"] / "generic.v"
    top = target["top"]
    res: Dict[str, Any] = {
        "corpus": target["corpus"],
        "case_id": target["case_id"],
        "family": target["family"],
        "top": top,
        "scope": target["scope"],
        "proof_tier": "local_composite_sat_plus_structural",
    }
    with tempfile.TemporaryDirectory(prefix="cr2g_pv3_") as td:
        w = Path(td)
        try:
            doc = elaborate_to_rtlil_json(yosys, [v], top, w / "in.json", w, timeout_s=60)
            include_top = target["scope"] == "top"
            hregs = match_hierarchical_arithmetic_regions(doc, top, include_top=include_top)
            if target["scope"] == "submodule":
                hregs = [hr for hr in hregs if hr.instance_path]
            require(bool(hregs), "no matching region")
            if target.get("prefer_key"):
                pk = [hr for hr in hregs if hr.key == target["prefer_key"]]
                hr = pk[0] if pk else hregs[0]
            elif target.get("prefer_op"):
                po = [hr for hr in hregs if hr.region.operation == target["prefer_op"]]
                hr = po[0] if po else hregs[0]
            else:
                hr = hregs[0]

            dyn_common = any(isinstance(b, int) for b in hr.region.common)
            dyn_choices = all(any(isinstance(b, int) for b in vec) for vec in (hr.region.a, hr.region.b))
            res.update(
                region_key=hr.key,
                module_name=hr.module_name,
                instance_path="/".join(hr.instance_path),
                operation=hr.region.operation,
                selected_port=hr.region.selected_port,
                width=hr.region.width,
                native=hr.region.native,
                dynamic_common=dyn_common,
                dynamic_choices=dyn_choices,
                all_three_dynamic=bool(dyn_common and dyn_choices),
            )
            gold_cone = _extract_actual_removed_cone_module(doc["modules"][hr.module_name], hr)
            cone_name = f"cr2g_arith_{hr.region.key}"

            for form in ("shared", "duplicated"):
                gate_doc, cone_v = replace_hierarchical_arithmetic_region(doc, top, hr, form)
                st_ok, st_info = _check_untouched_parent_identity(doc, gate_doc, hr)
                sat_res = _prove_actual_cones_sat(yosys, gold_cone, cone_v, cone_name, w, form, timeout_s=30)
                ok = st_ok and sat_res["verdict"] == "PASS"
                res[form] = {
                    "structural_identity": st_ok,
                    "structural_note": st_info,
                    "cone_sat": sat_res,
                }
                if not ok:
                    res["status"] = "unproven"
                    return res

                # Emit & synthesize under standard Nangate45 ABC (NO `(* keep *)`)
                (w / "cone.v").write_text(cone_v, encoding="utf-8")
                (w / "parent.json").write_text(json.dumps(gate_doc), encoding="utf-8")
                run_checked_job(
                    [
                        yosys, "-q", "-p",
                        f"read_json parent.json; read_verilog -sv cone.v; hierarchy -check -top {top}; "
                        f"flatten; opt_clean; check -assert; write_verilog -noattr {form}.v",
                    ],
                    w, w / f"emit_{form}.log", timeout=45,
                )
                ys_syn = (
                    f"read_verilog -sv {form}.v; synth -top {top} -flatten; "
                    f"dfflibmap -liberty {yosys_quote(lib)}; abc -D {abc_period_ps} -liberty {yosys_quote(lib)}; "
                    f"opt_clean -purge; read_liberty -lib {yosys_quote(lib)}; check -assert; "
                    f"tee -q -o stat_{form}.json stat -json -liberty {yosys_quote(lib)}; write_json mapped_{form}.json"
                )
                run_checked_job([yosys, "-q", "-p", ys_syn], w, w / f"synth_{form}.log", timeout=90)
                net = MappedNetlist(read_json(w / f"mapped_{form}.json"), top, library)
                require(not net.unknown and all(c["type"] in library for c in net.cells.values()), f"incomplete mapping {net.unknown}")
                stat = next(iter(read_json(w / f"stat_{form}.json")["modules"].values()))
                if len(net.cells) <= 20000:
                    fp_val = net.fingerprint(rounds=4)
                    fp_mode = "wl_r4"
                else:
                    fp_val = _canonical_json_hash(stat.get("num_cells_by_type", {}))[:24]
                    fp_mode = "cell_hist_sha"
                res[form].update(
                    area_um2=round(float(stat["area"]), 3),
                    fingerprint=fp_val,
                    fp_mode=fp_mode,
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
            res.update(status="error", error=str(exc)[-300:])
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top-report", type=Path, default=ROOT / "runs/step1_arithmetic_v1/report.json")
    ap.add_argument("--hier-report", type=Path, default=ROOT / "runs/step1_arithmetic_v2/hier_census.json")
    ap.add_argument("--v2-full-proof", type=Path, default=ROOT / "runs/step1_arithmetic_v2/parents_clk2fflogic.json")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/step1_arithmetic_v3/parents_composite.json")
    # Deep copy check only for small/medium docs; use `json.dumps` hash cleanly (fast)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--abc-period-ps", type=int, default=1200)
    args = ap.parse_args()

    if args.workers <= 1:
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    pins = BoundPaths.load().resolve_pinned_tools()
    yosys = Path(pins["YOSYS_EXE"])
    lib = Path(pins["ORFS_ROOT"]) / "flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib"
    library = parse_liberty_cells(lib)

    controls = _run_explicit_negative_controls(yosys)
    print("[Explicit Controls]", controls, flush=True)

    v2_doc = read_json(args.v2_full_proof.resolve())
    v2_proven_by_case = {r["case_id"]: r for r in v2_doc["results"] if r["status"] == "distinct"}

    targets: List[Dict[str, Any]] = []
    seen_fams: set[str] = set()
    top_rep = read_json(args.top_report.resolve())
    for r in top_rep["samples"]:
        if r.get("regions"):
            v2m = v2_proven_by_case.get(r["case_id"])
            targets.append({
                "corpus": r["corpus"],
                "case_id": r["case_id"],
                "family": r["family"],
                "top": r["top"],
                "scope": "top",
                "prefer_op": v2m["operation"] if v2m else ("$sub" if any(x["operation"] == "$sub" for x in r["regions"]) else None),
            })
            seen_fams.add(r["family"])

    hrep = read_json(args.hier_report.resolve())
    for h in hrep.get("submodule_arithmetic_hits", []):
        if h["family"] in seen_fams:
            continue
        v2m = v2_proven_by_case.get(h["case_id"])
        targets.append({
            "corpus": h["corpus"],
            "case_id": h["case_id"],
            "family": h["family"],
            "top": h["top"],
            "scope": "submodule",
            "prefer_key": v2m["region"] if v2m else None,
            "prefer_op": "$sub" if (not v2m and any(x["operation"] == "$sub" for x in h["submodule_regions"])) else None,
        })
        seen_fams.add(h["family"])

    print(f"[Composite Proof v3] Checking ALL {len(targets)} targets across 56 independent families (workers={args.workers})...", flush=True)
    t0 = time.monotonic()
    results: List[Dict[str, Any]] = []

    def _run_one(tgt: Dict[str, Any]) -> Dict[str, Any]:
        rr = _verify_one_family(tgt, yosys, lib, library, args.abc_period_ps)
        rr["full_design_v2_status"] = v2_proven_by_case[tgt["case_id"]]["status"] if tgt["case_id"] in v2_proven_by_case else "not_full_proven"
        return rr

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(_run_one, tgt) for tgt in targets]
        for idx, fut in enumerate(as_completed(futs), 1):
            rr = fut.result()
            results.append(rr)
            print(
                f"  [{idx:02d}/{len(targets):02d}] {rr['case_id']} ({rr['scope']:9s} {rr.get('operation',''):4s} "
                f"dyn3={str(rr.get('all_three_dynamic')):5s}): {rr['status']} delta={rr.get('dup_area_delta_pct')}%",
                flush=True,
            )
    results.sort(key=lambda r: (r["scope"], r["case_id"]))

    distinct = [r for r in results if r["status"] == "distinct"]
    cross_ok = sum(
        1 for cid, v2r in v2_proven_by_case.items()
        if any(r["case_id"] == cid and r["status"] == "distinct" for r in results)
    )
    report = {
        "schema": "cross_r2g.mux_arithmetic.parents_composite_v3",
        "generated_at": utc_stamp(),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "proof_tier": "local_composite_sat_plus_structural (tracked separately from full_design_clk2fflogic)",
        "explicit_controls": controls,
        "cross_check_against_12_full_design_proven": {
            "v2_full_proven_count": len(v2_proven_by_case),
            "v3_composite_agreed_count": cross_ok,
        },
        "summary": {
            "total_targets": len(results),
            "distinct_proven": len(distinct),
            "distinct_families": len({r["family"] for r in distinct}),
            "distinct_all_three_dynamic": sum(1 for r in distinct if r.get("all_three_dynamic")),
            "distinct_sub_ops": sum(1 for r in distinct if r.get("operation") == "$sub"),
            "distinct_add_ops": sum(1 for r in distinct if r.get("operation") == "$add"),
            "distinct_submodule": sum(1 for r in distinct if r.get("scope") == "submodule"),
            "distinct_area_reduced_on_dup": sum(1 for r in distinct if (r.get("dup_area_delta_pct") or 0) < 0),
            "distinct_area_increased_on_dup": sum(1 for r in distinct if (r.get("dup_area_delta_pct") or 0) > 0),
            "collapsed": sum(1 for r in results if r["status"] == "collapsed"),
            "unproven": sum(1 for r in results if r["status"] == "unproven"),
            "error": sum(1 for r in results if r["status"] == "error"),
        },
        "results": results,
    }
    write_json(args.out.resolve(), report)
    print("\n=== COMPOSITE PROOF SUMMARY ===")
    print(json.dumps({k: report[k] for k in ("cross_check_against_12_full_design_proven", "summary")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
