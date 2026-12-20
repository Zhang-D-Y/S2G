#!/usr/bin/env python3
"""Diagnose a frozen training layout or measure a hold-margin repair under its original SDC."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
import re
import shutil
import sys
import time
from xml.etree import ElementTree

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch

torch.set_num_threads(1)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cross_r2g.adapters.online_stage_probe import _build_pinned_env
from cross_r2g.adapters.signoff_harness import _run_platform_drc, execute_staged_orfs_and_backfill
from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import GateError, read_json, require, run_checked_job, sha256_file, verify_manifest, write_json
from cross_r2g.orchestrator.ledger import FlowCostLedger, derive_run_signoff_attestation, hash_rtl_sources


def diagnose(case, sample, run, out, args, bound, pins):
    original_drc = read_json(case / "cutoff/generated/reports/drc.json")
    flow = Path(pins["ORFS_ROOT"]) / "flow"
    sl = bound.signoff_loop_skill / "scripts"
    deck = flow / "platforms/nangate45/drc/FreePDK45.lydrc"
    require(sha256_file(deck) == original_drc["deck_sha256"], "DRC deck changed")
    gds = run / "results/6_final.gds"
    verify_manifest({str(gds): sample["artifacts_sha256"][str(gds.relative_to(case))]})
    _run_platform_drc(proj_dir=out, run_dir=run, top_module=sample["case"]["top"], platform="nangate45",
                      flow_dir=flow, pins=pins, sl_scripts=sl, sl_extract=sl / "extract",
                      env=_build_pinned_env(bound, pins, out / "_tmp"), drc_timeout_s=args.drc_timeout)
    rpt = read_json(out / "reports/drc.json")
    categories = Counter()
    marker = out / "drc/6_drc.lyrdb"
    if marker.is_file() and rpt["status"] in ("clean", "dirty"):
        db = ElementTree.parse(marker).getroot()
        categories.update((item.findtext("category") or "").strip("'") for item in db.findall("./items/item"))
    return {"status": "diagnosed", "drc": rpt, "rule_counts": dict(categories),
            "original_drc_count": original_drc.get("total_violations"), "strict_pass": False}


def antenna_hook(case, sample, diagnosed, marker, out, bound):
    marker = marker.resolve(strict=True)
    original_run = case / "backend" / sample["run_id"]
    final_def = original_run / "results/6_final.def"
    final_gds = original_run / "results/6_final.gds"
    verify_manifest({str(p): sample["artifacts_sha256"][str(p.relative_to(case))] for p in (final_def, final_gds)})
    report = diagnosed["drc"]
    require(report["run_tag"] == original_run.name and report["gds_sha256"] == sha256_file(final_gds)
            and report["deck_sha256"] == sample["outcome"]["drc_deck_sha256"],
            "diagnosed layout does not bind to the original run")
    rules = diagnosed["rule_counts"]
    require(rules and all(rule.endswith("_ANTENNA") for rule in rules), "requires antenna-only DRC diagnostics")
    markers = Counter((n.findtext("category") or "").strip("'") for n in ElementTree.parse(marker).findall("./items/item"))
    require(dict(markers) == rules, "DRC marker categories differ from the diagnosis")

    scripts = bound.signoff_loop_skill / "scripts"
    support = out / "signoff_fix"
    support.mkdir()
    mapped = support / "antenna_nets.json"
    run_checked_job([sys.executable, "-I", scripts / "extract/map_antenna_nets.py",
                     "--lyrdb", marker, "--def", final_def, "--json-out", mapped],
                    out, support / "map_antenna_nets.log", timeout=900)
    nets = read_json(mapped)["nets"]
    require(nets and all(re.fullmatch(r"\S+", net) for net in nets), "no valid antenna nets mapped")
    (support / "antenna_nets.txt").write_text("\n".join(nets) + "\n")
    hook = support / "deck_antenna_diodes.tcl"
    shutil.copy2(scripts / "flow/orfs_hooks/deck_antenna_diodes.tcl", hook)
    write_json(support / "inputs.json", {"marker_sha256": sha256_file(marker), "def_sha256": sha256_file(final_def),
                                        "gds_sha256": report["gds_sha256"], "hook_sha256": sha256_file(hook)})
    return hook


def certify_repair(result, out, rtl, sdc, top, proof_tool, liberty):
    if result.ledger_accepted or proof_tool is None or result.backfill.outcome.strict_verdict.value != "strict_pass":
        return result.ledger_accepted, result.ledger_reasons, result.attestation

    from reprove_training_signoff import run_formal_equivalence_cascade

    proofs = out / "reports" / "reproof"
    mapped = result.run_dir / "results/1_2_yosys.v"
    shape = read_json(out / "reports/ppa.json")["geometry"]
    passed, method, status, partitions, job = run_formal_equivalence_cascade(
        rtl, mapped, top, liberty, proof_tool, proofs, 120,
        seq_count=shape.get("sequential_count"), inst_count=shape.get("instance_count"),
    )
    write_json(proofs / "receipt.json", {"status": status, "method": method, "partitions": partitions, "job": job})
    if not passed:
        return False, result.ledger_reasons, result.attestation
    proof_record = out / "reports/equivalence_proof.json"
    if proof_record.is_file():
        shutil.copy2(proof_record, proofs / "initial_equivalence_proof.json")
    rtl_hash = hash_rtl_sources([rtl])
    log = proofs / "proof.log"
    write_json(proof_record, {
        "status": "PASS", "proven": True, "method": method, "reference_rtl_sha256": rtl_hash,
        "candidate_rtl_sha256": rtl_hash, "verified_netlist_sha256": sha256_file(mapped),
        "proof_log_path": str(log), "proof_artifact_sha256": sha256_file(log),
    })
    attestation = derive_run_signoff_attestation(project_dir=out, run_dir=result.run_dir,
        frozen_parent_rtl_files=[rtl], candidate_rtl_files=[rtl], frozen_sdc_path=sdc)
    ok, reasons = attestation.verify_strict_closure()
    return ok, reasons, attestation


def repair(case, sample, out, args, bound, liberty):
    original = sample["outcome"]
    if args.mode == "hold-margin":
        require(original["drc_state"] == original["lvs_state"] == "clean"
                and original["hold_wns_ns"] < 0 <= original["setup_wns_ns"] and original["drv_violations"] == 0,
                "case is outside the hold-only repair cohort")
        margin = round(min(0.12, max(0.02, -original["hold_wns_ns"] + 0.02)), 6)
        knobs = {"HOLD_SLACK_MARGIN": margin}
    else:
        diagnosis = args.diagnosis / case.name
        diagnosed = read_json(diagnosis / "receipt.json")
        require(diagnosed["original_receipt_sha256"] == sha256_file(case / "sample_receipt.json")
                and diagnosed["drc"]["status"] == "dirty", "case lacks matching DRC diagnostics")
        if args.mode == "antenna-diode":
            hook = antenna_hook(case, sample, diagnosed, diagnosis / "drc/6_drc.lyrdb", out, bound)
            knobs = {"PRE_GLOBAL_ROUTE_TCL": str(hook)}
        elif args.mode == "spacing-padding":
            require(set(diagnosed["rule_counts"]) == {"METAL1.5"}, "requires metal-1 spacing diagnostics")
            knobs = {"CELL_PAD_IN_SITES_GLOBAL_PLACEMENT": 1, "CELL_PAD_IN_SITES_DETAIL_PLACEMENT": 1}
        else:
            require(set(diagnosed["rule_counts"]) == {"METAL1.5"}, "requires metal-1 spacing diagnostics")
            pins = bound.resolve_pinned_tools()
            platform_mk = Path(pins["ORFS_ROOT"]) / "flow/platforms/nangate45/config.mk"
            default = re.search(r"^export DONT_USE_CELLS = (.+)$", platform_mk.read_text(), flags=re.M)
            require(default and re.fullmatch(r"[A-Za-z_0-9 ]+", default[1]), "unexpected Nangate45 cell policy")
            knobs = {"DONT_USE_CELLS": f"{default[1]} {args.ban_master}"}
    cfg = case / "constraints/config.mk"
    sdc_orig = case / "constraints/constraint.sdc"
    rtl_orig = case / "generic.v"
    verify_manifest({str(p): sample["artifacts_sha256"][str(p.relative_to(case))]
                     for p in (cfg, sdc_orig, rtl_orig)})
    rtl = out / "generic.v"
    (out / "constraints").mkdir()
    sdc = out / "constraints/constraint.sdc"
    shutil.copy2(rtl_orig, rtl)
    shutil.copy2(sdc_orig, sdc)
    config = cfg.read_text()
    for name, target in (("VERILOG_FILES", rtl), ("SDC_FILE", sdc)):
        config, n = re.subn(rf"^export {name} = .*", lambda _: f"export {name} = {target}", config, flags=re.M)
        require(n == 1, f"expected one {name} assignment")
    require(all(name not in config for name in knobs), "repair settings already customized")
    prefix = "override export" if args.mode == "spacing-cell-avoidance" else "export"
    (out / "constraints/config.mk").write_text(config + "".join(f"{prefix} {k} = {v}\n" for k, v in knobs.items()))
    top, family = (sample["case"][k] for k in ("top", "family"))
    ledger = FlowCostLedger(top, "nangate45", hash_rtl_sources([rtl]), sha256_file(sdc))
    result = execute_staged_orfs_and_backfill(
        project_dir=out, out_bundle_dir=out / "cutoff", platform="nangate45",
        design_name=top, flow_variant=args.mode, frozen_parent_rtl_files=[rtl],
        candidate_rtl_files=[rtl], frozen_sdc_path=sdc, ledger=ledger, design_family=family,
        case_id=case.name, pre_cutoff_timeout_s=1800.0, cleanup_work_home=True, bound_paths=bound,
    )
    observed = result.backfill.outcome
    if args.mode == "antenna-diode" and observed.route_entered:
        route_logs = list((result.run_dir / "logs").rglob("5_1_grt.log"))
        require(any(re.search(r"R2G_DIODE: added [1-9]\d* skipped", p.read_text(errors="replace"))
                    for p in route_logs), "no inserted antenna diode reported")
    if args.mode == "spacing-cell-avoidance":
        mapped = result.run_dir / "results/1_2_yosys.v"
        if mapped.is_file():
            require(not re.search(rf"^[ \t]*{re.escape(args.ban_master)}\s", mapped.read_text(), flags=re.M),
                    "excluded master still occurs in mapped netlist")
    strict, reasons, attestation = certify_repair(result, out, rtl, sdc, top, args.proof_eqy, liberty)
    if strict:
        write_json(out / "reports/strict_attestation.json", asdict(attestation))
    return {"status": "routed", "original_hold_wns_ns": original["hold_wns_ns"],
            "original_drc_count": original["drc_total_violations"], "repair_knobs": knobs,
            "sdc_sha256": sha256_file(sdc), "run_id": result.run_id,
            "outcome": observed.to_dict(), "strict_pass": strict,
            "strict_reasons": reasons, "report_dir": str(out / "reports")}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--mode", choices=["drc-diagnose", "hold-margin", "spacing-padding", "spacing-cell-avoidance",
                                      "antenna-diode"],
                     required=True)
    cli.add_argument("--diagnosis", type=Path)
    cli.add_argument("--ban-master")
    cli.add_argument("--proof-eqy", type=Path)
    candidates = cli.add_mutually_exclusive_group(required=True)
    candidates.add_argument("--case", action="append")
    candidates.add_argument("--case-file", type=Path, help="JSON array of case IDs")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--drc-timeout", type=int, default=3600)
    cli.add_argument("--resume", action="store_true", help="Continue an existing DRC diagnosis batch")
    args = cli.parse_args()
    case_ids = args.case if args.case is not None else read_json(args.case_file)
    out = args.out.resolve()
    runner_sha256 = sha256_file(__file__)
    bound = BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    root = args.dataset.resolve() / "samples"
    require(not (args.mode.startswith("spacing-") or args.mode == "antenna-diode") or args.diagnosis,
            "--diagnosis is required for this repair")
    require(args.mode != "spacing-cell-avoidance" or re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", args.ban_master or ""),
            "valid --ban-master is required")
    max_workers = 12
    require(1 <= args.workers <= max_workers and args.drc_timeout > 0, "invalid worker or timeout budget")
    require(isinstance(case_ids, list) and case_ids and all(re.fullmatch(r"C\d+", c) for c in case_ids)
            and len(set(case_ids)) == len(case_ids),
            "invalid case identifiers")
    plan = {"dataset": str(root), "mode": args.mode, "cases": case_ids, "ban_master": args.ban_master,
            "drc_timeout_s": args.drc_timeout}
    if args.resume:
        original_plan = read_json(out / "plan.json")
        require(all(original_plan.get(k) == v for k, v in plan.items()), "resume plan differs")
    else:
        out.mkdir(parents=True)
        write_json(out / "plan.json", {**plan, "runner_sha256": runner_sha256})
    liberty = Path(pins["ORFS_ROOT"]) / "flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib"
    if args.proof_eqy:
        from reprove_training_signoff import verify_controls

        args.proof_eqy = args.proof_eqy.resolve()
        verify_controls(out, liberty, args.proof_eqy)

    def job(cid):
        folder = out / cid
        folder.mkdir()
        case = root / cid
        sample = read_json(case / "sample_receipt.json")
        require(not sample["original_attestation"], "original case already passed strict signoff")
        run = case / "backend" / sample["run_id"]
        require(shutil.disk_usage(out).free >= 40 * 2**30, "less than 40 GiB free")
        result = (diagnose(case, sample, run, folder, args, bound, pins) if args.mode == "drc-diagnose"
                  else repair(case, sample, folder, args, bound, liberty))
        doc = {"case_id": cid, "original_receipt_sha256": sha256_file(case / "sample_receipt.json"), **result}
        write_json(folder / "receipt.json", doc)
        return doc

    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        docs = {}
        progress = out / "progress.json"
        def _is_complete_doc(row):
            if args.mode == "drc-diagnose":
                return row.get("status") == "diagnosed"
            return row.get("status") == "routed" and bool(row.get("outcome", {}).get("orfs_complete"))

        if args.resume:
            if progress.is_file():
                prior = read_json(progress)
                docs = {
                    row["case_id"]: row
                    for row in prior["cases"]
                    if _is_complete_doc(row)
                }
                require(docs.keys() <= set(case_ids), "invalid recorded progress")
            interrupted = out / "interrupted" / str(time.time_ns())
            for cid in case_ids:
                folder = out / cid
                receipt = folder / "receipt.json"
                if receipt.is_file():
                    doc = read_json(receipt)
                    if _is_complete_doc(doc):
                        require(doc["case_id"] == cid
                                and doc["original_receipt_sha256"] == sha256_file(root / cid / "sample_receipt.json"),
                                f"invalid retained receipt: {cid}")
                        docs[cid] = doc
                    else:
                        require(not folder.is_symlink(), f"unexpected symlink for {cid}")
                        interrupted.mkdir(parents=True, exist_ok=True)
                        folder.rename(interrupted / cid)
                elif cid not in docs and folder.is_dir():
                    require(not folder.is_symlink(), f"unexpected symlink for {cid}")
                    interrupted.mkdir(parents=True, exist_ok=True)
                    folder.rename(interrupted / cid)

        def save_progress():
            write_json(progress, {"planned": len(case_ids), "completed": len(docs), "cases": list(docs.values()),
                                  "workers": args.workers, "runner_sha256": runner_sha256})

        save_progress()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(job, cid): cid for cid in case_ids if cid not in docs}
            for future in as_completed(futures):
                cid = futures[future]
                try:
                    doc = future.result()
                except (GateError, RuntimeError, OSError, ValueError, KeyError, ElementTree.ParseError) as exc:
                    doc = {"case_id": cid, "status": "error", "reason": str(exc)}
                docs[cid] = doc
                print(cid, doc["status"], doc.get("rule_counts", doc.get("strict_pass")), flush=True)
                save_progress()


if __name__ == "__main__":
    main()
