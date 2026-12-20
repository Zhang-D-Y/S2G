#!/usr/bin/env python3
"""Reprove retained RTL-to-mapped equivalence and independently verify closure."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import fcntl
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import (
    GateError, clean_tool_env, files_manifest, read_json, require, run_job, sha256_file,
    verify_manifest, write_json, yosys_quote,
)
from cross_r2g.orchestrator.ledger import derive_run_signoff_attestation, hash_rtl_sources


def eqy_config(gold, mapped, liberty, top, *, monolithic=False):
    require(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", top), f"unsupported top: {top}")
    if monolithic:
        prepare = (
            f"hierarchy -simcheck -top {top}\nprep -top {top} -flatten\n"
            "memory_map\nclk2fflogic\nrename -hide\nopt_clean\ncheck -assert"
        )
        tail = "[collect *]\njoin *\n\n[strategy pdr]\nuse sby\nengine abc pdr\n"
    else:
        prepare = (
            f"hierarchy -simcheck -top {top}\nprep -top {top} -flatten\n"
            "memory_map\nclk2fflogic\n"
            "setattr -unset hdlname w:*_[0-9]*_* c:*_[0-9]*_*\n"
            "rename -hide r:(^|\\.|\\\\)_[0-9]+_($|\\[|\\$|_)\n"
            "opt_clean\ncheck -assert"
        )
        tail = "[strategy pdr]\nuse sby\nengine abc pdr\n"
    return (
        f"[gold]\nread_verilog -sv {yosys_quote(gold)}\n{prepare}\n\n"
        f"[gate]\nread_liberty -ignore_miss_func {yosys_quote(liberty)}\n"
        f"read_verilog {yosys_quote(mapped)}\n{prepare}\n\n"
        f"{tail}"
    )


def verify_controls(out, liberty, eqy):
    controls = out / "controls"
    controls.mkdir(exist_ok=True)
    text = ("module top(input clk, rst_n, d, output reg q);\n"
            "always @(posedge clk or negedge rst_n) if (!rst_n) q <= 1'b0; else q <= d;\nendmodule\n")
    gold = controls / "gold.v"
    gold.write_text(text)
    cases = {
        "same": text,
        "wrong_reset": text.replace("1'b0", "1'b1"),
        "wrong_data": text.replace("<= d", "<= ~d"),
        "wrong_clk": text.replace("posedge clk", "negedge clk"),
    }
    expected = {"same": "pass", "wrong_reset": "fail", "wrong_data": "fail", "wrong_clk": "fail"}
    results = {}
    for mode_tag, mono in (("part", False), ("mono", True)):
        mode_res = {}
        for name, rtl in cases.items():
            gate = controls / f"{name}.v"
            gate.write_text(rtl)
            cfg = controls / f"{mode_tag}_{name}.eqy"
            cfg.write_text(eqy_config(gold, gate, liberty, "top", monolithic=mono))
            with TemporaryDirectory(prefix=f"eqy-control-{mode_tag}-", dir=controls) as temp:
                work = Path(temp) / "work"
                job = run_job([eqy, "-j", "1", "-d", work, cfg], controls, controls / f"{mode_tag}_{name}.log", timeout=40)
                status = ("pass" if job["exit_code"] == 0 and (work / "PASS").is_file() else
                          "fail" if job["exit_code"] == 2 and (work / "FAIL").is_file() else "unknown")
                mode_res[name] = {"status": status, "job": job}
        require({k: v["status"] for k, v in mode_res.items()} == expected,
                f"sequential proof strategy ({mode_tag}) failed the controls: {mode_res}")
        results[mode_tag] = mode_res
    write_json(controls / "results.json", results)


def prove_combinational_abc(gold, mapped, top, liberty, eqy, work, dest, budget):
    """Lower two state-free designs to AIGs and check exact input/output correspondence."""
    require(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", top), f"unsupported top: {top}")
    port_maps = []
    for name, rtl in (("gold", gold), ("mapped", mapped)):
        js, aig, port_map = (work / f"{name}.{suffix}" for suffix in ("json", "aig", "map"))
        script = work / f"{name}_aig.ys"
        read_lib = f"read_liberty -ignore_miss_func {yosys_quote(liberty)}\n" if name == "mapped" else ""
        script.write_text(
            f"{read_lib}read_verilog -sv {yosys_quote(rtl)}\nhierarchy -simcheck -top {top}\n"
            f"prep -top {top} -flatten\nmemory_map\nopt\ntechmap\nopt\naigmap\ncheck -assert\n"
            f"write_json {yosys_quote(js)}\nwrite_aiger -symbols -map {port_map.name} {aig.name}\n"
        )
        job = run_job([eqy.with_name("yosys"), "-s", script], work, work / f"{name}_aig.log", timeout=budget)
        if job["exit_code"] != 0:
            return None
        module = read_json(js)["modules"][top]
        port_values = [p["bits"] for p in module["ports"].values()]
        cell_values = [bits for c in module["cells"].values() for bits in c["connections"].values()]
        if any(bit in ("x", "z") for bits in port_values + cell_values for bit in bits):
            return None
        with aig.open("rb") as stream:
            _, _, n_inputs, latches, n_outputs, _, *properties = stream.readline().decode("ascii").split()
        if int(latches) or any(map(int, properties)):
            return None
        ports = sorted(line for line in port_map.read_text().splitlines() if line.startswith(("input ", "output ")))
        for direction, size in (("input", n_inputs), ("output", n_outputs)):
            indices = {int(line.split()[1]) for line in ports if line.startswith(direction + " ")}
            if indices != set(range(int(size))):
                return None
        port_maps.append(ports)
    if not port_maps[0] or port_maps[0] != port_maps[1]:
        return None
    cmd = f'cec -n -T {budget} "{work / "gold.aig"}" "{work / "mapped.aig"}"'
    log = work / "cec.log"
    job = run_job([eqy.with_name("yosys-abc"), "-c", cmd], work, log, timeout=budget)
    if job["exit_code"] != 0 or not re.search(r"^Networks are equivalent[. ]", log.read_text(), re.M):
        return None
    shutil.copy2(log, dest / "proof.log")
    return {**job, "log": str(dest / "proof.log"), "log_sha256": sha256_file(dest / "proof.log")}


def run_formal_equivalence_cascade(gold, mapped, top, liberty, eqy, dest, budget, *, seq_count=None, inst_count=None):
    """Run sound 3-tier equivalence cascade (ABC CEC -> partitioned clk2fflogic -> monolithic PDR)."""
    dest.mkdir(parents=True, exist_ok=True)
    log = dest / "proof.log"
    with TemporaryDirectory(prefix="eqy-", dir=dest) as temp:
        tpath = Path(temp)
        if seq_count in (0, None):
            job = prove_combinational_abc(gold, mapped, top, liberty, eqy, tpath, dest, budget)
            if job is not None:
                return True, "abc_cec_state_free_port_matched", "proven", None, job

        cfg_part = tpath / "part.eqy"
        cfg_part.write_text(eqy_config(gold, mapped, liberty, top, monolithic=False))
        work_part = tpath / "work_part"
        part_log = tpath / "part.log"
        job = run_job([eqy, "-j", "4", "-d", work_part, cfg_part], tpath, part_log, timeout=budget, env=clean_tool_env())
        count = sum(1 for p in (work_part / "partitions").glob("*.json") if p.is_file())
        if job["exit_code"] == 0 and (work_part / "PASS").is_file() and count > 0:
            shutil.copy2(part_log, log)
            job = {**job, "log": str(log), "log_sha256": sha256_file(log)}
            return True, "eqy_clk2fflogic_partitioned_sat_pdr", "proven", count, job

        if inst_count is None or inst_count <= 4000:
            cfg_mono = tpath / "mono.eqy"
            cfg_mono.write_text(eqy_config(gold, mapped, liberty, top, monolithic=True))
            work_mono = tpath / "work_mono"
            mono_log = tpath / "mono.log"
            mono_budget = min(budget, 45)
            job_m = run_job([eqy, "-j", "1", "-d", work_mono, cfg_mono], tpath, mono_log, timeout=mono_budget, env=clean_tool_env())
            count_m = sum(1 for p in (work_mono / "partitions").glob("*.json") if p.is_file())
            if job_m["exit_code"] == 0 and (work_mono / "PASS").is_file() and count_m > 0:
                shutil.copy2(mono_log, log)
                job_m = {**job_m, "log": str(log), "log_sha256": sha256_file(log)}
                return True, "eqy_clk2fflogic_monolithic_pdr", "proven", count_m, job_m

        # Retain only compact tail summary on failure so disk stays tiny
        tail_lines = part_log.read_text(errors="replace").splitlines()[-40:] if part_log.is_file() else []
        log.write_text("\n".join(tail_lines) + "\n")
        job = {**job, "log": str(log), "log_sha256": sha256_file(log)}
        status = ("timeout" if job["timed_out"] else
                  "partition_failed" if (work_part / "FAIL").is_file() else "tool_error_or_unknown")
        return False, "eqy_clk2fflogic_partitioned_sat_pdr", status, count, job


def prove(case, out, liberty, eqy, budget):
    raw = read_json(case / "sample_receipt.json")
    cid, top = case.name, raw["case"]["top"]
    dest = out / "cases" / cid
    receipt = dest / "receipt.json"
    run = case / "backend" / raw["run_id"]
    mapped = run / "results/1_2_yosys.v"
    gold = case / "generic.v"
    sdc = case / "constraints/constraint.sdc"
    reports = case / "cutoff/generated/reports"
    sources = [gold, mapped, sdc, *reports.glob("*.json")]
    verify_manifest({str(p): raw["artifacts_sha256"][str(p.relative_to(case))] for p in sources})
    inputs = files_manifest([*sources, liberty, eqy, eqy.with_name("yosys"), eqy.with_name("yosys-abc"), __file__])
    if receipt.is_file():
        old = read_json(receipt)
        require(old["inputs"] == inputs and old["proof_budget_s"] == budget, f"{cid}: proof contract changed")
        if old["proof_status"] == "proven":
            verify_manifest({str(dest / "proof.log"): old["job"]["log_sha256"]})
        return old
    dest.mkdir(parents=True, exist_ok=True)
    prior = read_json(reports / "equivalence_proof.json")
    shape = read_json(reports / "ppa.json")["geometry"]
    passed, method, proof_status, count, job = run_formal_equivalence_cascade(
        gold, mapped, top, liberty, eqy, dest, budget,
        seq_count=shape.get("sequential_count"),
        inst_count=shape.get("instance_count"),
    )
    log = dest / "proof.log"
    result = {"case_id": cid, "top": top, "run_id": run.name, "inputs": inputs,
              "proof_budget_s": budget, "job": job, "partition_count": count,
              "proof_status": proof_status, "method": method, "prior_physical_verdict": raw["outcome"]["strict_verdict"],
              "prior_equivalence_status": prior["status"], "strict_pass": False}
    if passed:
        with TemporaryDirectory(prefix="att-view-", dir=dest) as temp:
            view = Path(temp) / "project"
            (view / "reports").mkdir(parents=True)
            (view / "constraints").symlink_to(case / "constraints", target_is_directory=True)
            for p in reports.glob("*.json"):
                if p.name != "equivalence_proof.json":
                    (view / "reports" / p.name).symlink_to(p)
            eq_record = {
                "status": "PASS", "proven": True, "method": method,
                "reference_rtl_sha256": hash_rtl_sources([gold]),
                "candidate_rtl_sha256": hash_rtl_sources([gold]),
                "verified_netlist_sha256": sha256_file(mapped),
                "proof_log_path": str(log), "proof_artifact_sha256": sha256_file(log),
            }
            write_json(view / "reports/equivalence_proof.json", eq_record)
            attestation = derive_run_signoff_attestation(project_dir=view, run_dir=run,
                frozen_parent_rtl_files=[gold], candidate_rtl_files=[gold], frozen_sdc_path=sdc)
            ok, reasons = attestation.verify_strict_closure()
            result.update(strict_pass=ok, strict_reasons=reasons)
            write_json(dest / "equivalence_proof.json", eq_record)
            if ok:
                write_json(dest / "strict_attestation.json", asdict(attestation))
    write_json(receipt, result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--eqy", type=Path, required=True)
    cli.add_argument("--case", action="append", default=[])
    cli.add_argument("--skip-proven-from", type=Path, action="append", default=[])
    cli.add_argument("--include-dirty", action="store_true", help="Also retry failed proofs for physical failures")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--timeout", type=int, default=180)
    args = cli.parse_args()
    require(args.workers > 0 and args.timeout > 0, "positive timeout and worker count required")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    bound = BoundPaths.load()
    flow = Path(bound.resolve_pinned_tools()["ORFS_ROOT"]) / "flow"
    liberty = flow / "platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib"
    already_proven = set()
    for prior_dir in args.skip_proven_from:
        for rcp in (prior_dir.resolve() / "cases").glob("C*/receipt.json"):
            if read_json(rcp).get("strict_pass") is True:
                already_proven.add(rcp.parent.name)
    cases = []
    for p in sorted((args.dataset.resolve() / "samples").iterdir()):
        if p.name in already_proven and not args.case:
            continue
        raw = read_json(p / "sample_receipt.json")
        reports = p / "cutoff/generated/reports"
        eq = read_json(reports / "equivalence_proof.json")
        retry = not eq["proven"] and (args.include_dirty or raw["outcome"]["strict_verdict"] == "strict_pass")
        if not raw["original_attestation"] and (p.name in args.case if args.case else retry):
            cases.append(p)
    require(cases and (not args.case or {p.name for p in cases} == set(args.case)), "requested case not eligible")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = {"cases": [p.name for p in cases], "dataset": str(args.dataset.resolve()),
                "timeout_s": args.timeout, "tool_inputs": files_manifest([__file__, liberty, args.eqy,
                        args.eqy.with_name("yosys"), args.eqy.with_name("yosys-abc")])}
        plan_file = out / "plan.json"
        if plan_file.is_file():
            require(read_json(plan_file) == plan, "proof plan changed")
        else:
            write_json(plan_file, plan)
        verify_controls(out, liberty, args.eqy.resolve())
        counts = Counter()
        strict = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(prove, p, out, liberty, args.eqy.resolve(), args.timeout): p.name for p in cases}
            for job in as_completed(futures):
                cid = futures[job]
                try:
                    result = job.result()
                    counts[result["proof_status"]] += 1
                    strict += int(result["strict_pass"])
                    print(cid, result["proof_status"], result["strict_pass"], flush=True)
                except (GateError, OSError, ValueError, KeyError) as exc:
                    counts["infrastructure_error"] += 1
                    print(cid, "infrastructure_error", exc, flush=True)
                write_json(out / "progress.json", {"total": len(cases), "completed": sum(counts.values()),
                    "counts": dict(counts), "strict_recovered": strict})


if __name__ == "__main__":
    main()
