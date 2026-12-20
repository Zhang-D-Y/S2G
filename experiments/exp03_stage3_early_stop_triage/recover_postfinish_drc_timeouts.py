#!/usr/bin/env python3
"""Recover Stage 3 graph samples from recorded post-finish KLayout timeouts."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from cross_r2g.adapters.online_stage_probe import _build_pinned_env, backfill_post_route_labels
from cross_r2g.adapters.signoff_harness import (
    _run_dynamic_endpoint_and_equiv_checks,
    _write_checker_timeout,
)
from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, require, sha256_file, write_json
from cross_r2g.data.report_outcomes import CheckState, StrictSignoffVerdict, parse_reports_directory
from cross_r2g.data.stage_dataset import discover_four_stage_samples
from cross_r2g.orchestrator.ledger import hash_rtl_sources
from run_stage3_pilot import summarize_stage_failure_yield


def recover(source, case_root, row, original, command, timeout_s, bound, pins):
    case_id = row["case_id"]
    source_case = source / case_id
    receipt = source_case / "case_execution_receipt.json"
    require(all(row[key] == original[key] for key in (
        "case_id", "platform", "profile", "family", "split", "top",
        "rtl_sha256", "sdc_sha256", "config_mk_sha256",
    )), f"{case_id}: receipt disagrees with plan")
    source_cutoff = source_case / "cutoff/generated"
    run_id = read_json(source_cutoff / "metadata.json")["run_id"]
    run = source_case / "backend" / run_id
    gds = str(run / "results/6_final.gds")
    deck = Path(pins["ORFS_ROOT"]) / "flow/platforms/nangate45/drc/FreePDK45.lydrc"
    require(command[0] == pins["KLAYOUT_CMD"] and f"in_gds={gds}" in command
            and command[-2:] == ["-r", str(deck)], f"{case_id}: foreign timeout command")
    substages = [json.loads(line) for line in (run / "substage_log.jsonl").read_text().splitlines()]
    require(all(s["run_id"] == run_id for s in substages), f"{case_id}: foreign substage evidence")
    finish = [s for s in substages if s["substage"] == "finish"]
    require(len(finish) == 1 and finish[0]["status"] == 0 and not finish[0]["timed_out"],
            f"{case_id}: successful finish evidence missing")
    original_outcome = parse_reports_directory(source_case / "reports", run_dir=run)
    require(original_outcome.drc_state == CheckState.MISSING and original_outcome.final_measurements_valid,
            f"{case_id}: expected valid DRT/RCX and missing DRC report")

    rtl = [Path(p) for p in row["rtl_files"]]
    require(hash_rtl_sources(rtl) == row["rtl_sha256"]
            and sha256_file(source / row["sdc"]) == row["sdc_sha256"]
            and sha256_file(source / row["config_mk"]) == row["config_mk_sha256"],
            f"{case_id}: frozen inputs changed")

    cwd = case_root / case_id
    cwd.mkdir()
    for folder in ("constraints", "reports"):
        shutil.copytree(source_case / folder, cwd / folder)
    (cwd / "backend").symlink_to(source_case / "backend", target_is_directory=True)
    shutil.copytree(source_cutoff, cwd / "cutoff/generated")
    shutil.copy2(source_case / ".signoff_record.json", cwd)
    _write_checker_timeout(
        cwd, run, "drc", "klayout_direct", timeout_s, rule=deck,
        evidence={"source": "original_case_execution_receipt", "path": str(receipt),
                  "sha256": sha256_file(receipt), "command": command},
    )

    cutoff_config = read_json(source_case / "cutoff" / f"{row['top']}.online_cutoff.json")
    libs = [Path(p) for p in cutoff_config["lib"]]
    require(libs and all(p.is_file() for p in libs), f"{case_id}: missing STA libraries")
    env = _build_pinned_env(bound, pins, cwd / "_tmp")
    _run_dynamic_endpoint_and_equiv_checks(
        proj_dir=cwd, run_dir=run, top_module=row["top"], liberty_files=libs,
        frozen_parent_rtl_files=rtl, candidate_rtl_files=rtl, pins=pins, env=env,
    )
    result = backfill_post_route_labels(
        project_dir=cwd, run_dir=run, out_dir=cwd / "cutoff", platform=row["platform"],
        cutoff_bundle_dir=cwd / "cutoff", expected_run_id=run_id, bound_paths=bound,
    )
    outcome = result.outcome
    targets = result.training_targets
    require(outcome.drc_state == CheckState.TIMEOUT and outcome.strict_verdict == StrictSignoffVerdict.DIRTY,
            f"{case_id}: timeout verdict not preserved")
    require(targets["route_fail_valid"] and all(
        targets[key] == original_outcome.to_training_targets()[key]
        for key in ("route_fail", "route_fail_valid", "route_timeout", "route_timeout_valid")
    ), f"{case_id}: DRT label changed")
    stages = ("floorplan", "placement", "cts", "route")
    graph_hashes = {
        stage: sha256_file(result.sample_dir / "stages" / stage / "heterograph.pt") for stage in stages
    }
    meta_path = result.sample_dir / "metadata.json"
    meta = read_json(meta_path)
    meta.update(case_id=case_id, substage_timings_s={s["substage"]: s["elapsed_s"] for s in substages})
    write_json(meta_path, meta)
    records = discover_four_stage_samples([cwd], require_pdk_binding=True)
    require(len(records) == 1 and records[0].graph_targets == targets, f"{case_id}: recovery is not loadable")
    doc = {key: row[key] for key in (
        "case_id", "role", "platform", "profile", "family", "split", "top",
        "rtl_sha256", "sdc_sha256", "config_mk_sha256",
    )}
    doc.update(execution_complete=True, pre_cutoff_failed=False, run_id=run_id,
               run_dir=str(run), sample_dir=str(result.sample_dir), label_tier=result.label_tier,
               outcome=outcome.to_dict(), training_targets=targets, graph_hashes=graph_hashes,
               substage_records=substages, original_receipt=str(receipt),
               original_receipt_sha256=sha256_file(receipt))
    write_json(cwd / "case_recovery_receipt.json", doc)
    print(f"{case_id} recovered {outcome.route_state.value} DRT, {len(graph_hashes)} graphs", flush=True)
    return doc


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan-dir", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    require(args.workers > 0, "workers must be positive")
    src, out = args.plan_dir.resolve(), args.out.resolve()
    rows = {row["case_id"]: row for row in read_json(src / "plan.json")["cases"] if row["role"] == "sampling"}
    originals = {key: read_json(src / key / "case_execution_receipt.json") for key in rows}
    jobs = []
    for key, original in originals.items():
        if original.get("platform") != "nangate45" or not original.get("pre_cutoff_failed"):
            continue
        match = re.fullmatch(r"Command '(\[.*\])' timed out after (\d+(?:\.\d+)?) seconds",
                             original.get("error", ""))
        if match:
            command = ast.literal_eval(match[1])
            if command[-1].endswith(".lydrc"):
                jobs.append((key, command, float(match[2])))
    require(jobs, "no Nangate45 post-finish DRC timeout receipts matched")
    out.mkdir(parents=True)
    bound = BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    recovered, errors = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {
            key: pool.submit(recover, src, out, rows[key], originals[key], command, budget, bound, pins)
            for key, command, budget in jobs
        }
        for key, job in pending.items():
            try:
                recovered[key] = job.result()
            except Exception as exc:
                errors[key] = f"{type(exc).__name__}: {exc}"
                print(f"{key} recovery failed: {errors[key]}", flush=True)
    stage_yield = summarize_stage_failure_yield(list({**originals, **recovered}.values()))
    write_json(out / "summary.json", {
        "source_plan": str(src / "plan.json"), "source_plan_sha256": sha256_file(src / "plan.json"),
        "candidates": len(jobs), "recovered": sorted(recovered), "errors": errors,
        "stage_failure_yield": stage_yield,
    })
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
