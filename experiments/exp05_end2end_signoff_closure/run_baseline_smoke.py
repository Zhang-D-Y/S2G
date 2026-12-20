#!/usr/bin/env python3
"""Run the matched mul8 timing challenge with three baselines and optional CrossR2G."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import re
import shutil
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp04_distilled_rewrite_funnel"))
from run_mul8 import (
    AREA_CAP_UM2, BoundPaths, build_projects, measure_synthesis, run_physical, score_student, synthesis_context,
)
from benchmark import ARMS, summarize
from cross_r2g.core.utils import (
    GateError, canonical_identity, clean_tool_env, files_manifest, read_json, require, run_checked_job,
    sha256_file, verify_manifest, write_json,
)
from cross_r2g.orchestrator.closure_loop import PlacementObserver


PERIOD_PS = 5400
UTILIZATION = 32
MAX_LAUNCHES = 2


def feasible(result):
    area = result.get("routed_area_um2")
    return result.get("strict_pass") is True and area is not None and area <= AREA_CAP_UM2


def prepare_repair(arm, golden, retry, bound):
    """Ask the native recipe policy using only this arm's completed backend reports."""
    diag = bound.signoff_loop_skill / "scripts" / "reports" / "diagnose_signoff_fix.py"
    env = clean_tool_env({"R2G_JOURNAL_DB": str(arm / "recipe_journal.sqlite")})
    stage = arm / "recipe_input"
    shutil.copytree(golden / "constraints", stage / "constraints")
    shutil.copytree(golden / "reports", stage / "reports")
    args = [sys.executable, diag, stage, "--check", "timing", "--exclude", "period_relax"]
    choices_path = arm / "native_recipes.log"
    run_checked_job([*args, "--list"], arm, choices_path, timeout=60, env=env)
    strategies = json.loads(choices_path.read_text())["strategies"]
    step_path = arm / "native_next.log"
    run_checked_job([*args, "--next"], arm, step_path, timeout=60, env=env)
    recipe = step_path.read_text().strip().split("\t")[0]
    if recipe == "STOP":
        return {"status": "no_auto_recipe", "native_response": step_path.read_text().strip()}
    entry = next(row for row in strategies if row["id"] == recipe)
    if entry.get("sdc_edits") or not entry.get("config_edits"):
        return {"status": "recipe_outside_fixed_contract", "recipe": recipe}
    original_sdc = sha256_file(stage / "constraints" / "constraint.sdc")
    run_checked_job([*args, "--apply", recipe], arm, arm / "native_apply.log", timeout=60, env=env)
    require(sha256_file(stage / "constraints" / "constraint.sdc") == original_sdc, "recipe changed SDC")
    cfg = stage / "constraints" / "config.mk"
    rendered = cfg.read_text().replace(str(golden), str(retry))
    require(f"export VERILOG_FILES = {retry / 'candidate.v'}" in rendered, "recipe changed RTL path")
    (retry / "constraints" / "config.mk").write_text(rendered)
    return {"status": "materialized", "recipe": recipe, "config_edits": entry["config_edits"]}


def direct_action(observation):
    """Local typed action for a routed setup failure on the multiplier's output cone."""
    slack = observation.get("setup_slack_ns")
    if slack is None or slack >= 0 or observation.get("route_state") != "clean":
        return {"status": "no_covered_routed_setup_failure"}
    report = Path(observation["run_dir"]) / "reports_orfs" / "6_finish.rpt"
    match = re.search(r"^finish report_checks -path_delay max\s*\n[-]+\n"
                      r"Startpoint: (\S+)[^\n]*\nEndpoint: (product\[\d+\])(?:\s|$)",
                      report.read_text(), re.M)
    if not match:
        return {"status": "unlocalized_routed_setup_failure", "report": str(report)}
    return {
        "status": "materialized", "candidate_id": "balanced", "observed_setup_slack_ns": slack,
        "startpoint": match[1], "endpoint": match[2], "report_sha256": sha256_file(report),
    }


def run_arm(name, arm, inputs, projects, bound, context, checkpoint_dir=None, calibration=None):
    start = time.monotonic()
    attempts, probes = [], []
    decision = {"status": "no_selection"}

    def submit(candidate, project, mapped_hash=None, *, cutoff=None):
        require(len(attempts) < MAX_LAUNCHES, f"{name}: launch budget exhausted")
        result = run_physical(candidate, project, inputs, mapped_hash, bound, on_place_cutoff=cutoff)
        attempts.append(result)
        write_json(arm / "attempts.json", attempts)
        return result

    def probe_pool(candidate_ids):
        seen, mapped_paths = set(), {}
        for candidate in candidate_ids:
            probe_started = time.monotonic()
            try:
                record, mapped = measure_synthesis(candidate, projects[candidate], inputs, bound, *context)
            except GateError as exc:
                probes.append({"candidate_id": candidate, "failure": str(exc),
                               "elapsed_s": time.monotonic() - probe_started})
                continue
            fingerprint = record["mapped_wl_fingerprint"]
            record["mapped_duplicate"] = fingerprint in seen
            seen.add(fingerprint)
            probes.append(record)
            mapped_paths[candidate] = mapped
        write_json(arm / "synthesis_probes.json", probes)
        return mapped_paths

    if name == "synth_guided":
        probe_pool(projects)
        eligible = [p for p in probes if not p.get("failure") and not p["mapped_duplicate"]
                    and p["synthesis_area_um2"] <= AREA_CAP_UM2]
        if eligible:
            selected = min(eligible, key=lambda p: (-p["setup_slack_ns"], p["synthesis_area_um2"], p["candidate_id"]))
            candidate = selected["candidate_id"]
            decision = {"status": "materialized", "candidate_id": candidate}
            write_json(arm / "decision.json", decision)
            submit(candidate, projects[candidate], selected["mapped_sha256"])
    else:
        observer = (PlacementObserver(checkpoint_dir, calibration, arm / "stage3_decision.json",
                                      backend_root=projects["golden"] / "backend")
                    if name == "crossr2g" else None)
        parent = submit("golden", projects["golden"], cutoff=observer)
        if feasible(parent):
            decision = {"status": "parent_closed"}
        elif parent.get("status") != "completed":
            decision = {"status": "parent_execution_error"}
        elif name == "reactive_backend":
            if parent.get("route_state") == "clean" and (parent.get("setup_slack_ns") or 0) < 0:
                golden = projects["golden"]
                retry = arm / "cases" / "backend_retry"
                retry.mkdir()
                (retry / "constraints").mkdir()
                shutil.copy2(golden / "candidate.v", retry / "candidate.v")
                shutil.copy2(inputs / "constraints.sdc", retry / "constraints" / "constraint.sdc")
                decision = prepare_repair(arm, golden, retry, bound)
                write_json(arm / "decision.json", decision)
                if decision["status"] == "materialized":
                    require(sha256_file(retry / "candidate.v") == sha256_file(inputs / "golden.v"), "recipe changed RTL")
                    submit("golden", retry)
            else:
                decision = {"status": "no_covered_routed_setup_failure"}
        elif name == "direct_pnr_to_rtl":
            decision = direct_action(parent)
            write_json(arm / "decision.json", decision)
            if decision["status"] == "materialized":
                candidate = decision["candidate_id"]
                if probe_pool([candidate]):
                    submit(candidate, projects[candidate], probes[0]["mapped_sha256"])
        else:
            diagnosis = direct_action(parent)
            if diagnosis["status"] == "materialized":
                mapped_paths = probe_pool(projects)
                unique = [p for p in probes if mapped_paths.get(p["candidate_id"])
                          and not p["mapped_duplicate"] and p["candidate_id"] != "golden"]
                selection, predictions, _, elapsed = score_student(
                    unique, mapped_paths, projects, inputs, checkpoint_dir / "student.pt", bound,
                ) if unique and "golden" in mapped_paths else (None, [], None, 0.0)
                selected = selection.selected[0] if selection and selection.selected else None
                decision = {
                    "status": selection.status if selection else "no_verified_rewrite_pool",
                    "diagnosis": {k: v for k, v in diagnosis.items() if k != "candidate_id"},
                    "source": "PREDICTED",
                    "student_route_risk_cap": 1.0,
                    "student_elapsed_s": elapsed,
                    "predictions": [asdict(p) for p in predictions if p.is_finite_valid()],
                    "invalid_prediction_ids": [p.candidate_id for p in predictions if not p.is_finite_valid()],
                    "candidate_id": selected.candidate_id if selected else None,
                }
                write_json(arm / "decision.json", decision)
                if selected:
                    candidate = selected.candidate_id
                    record = next(p for p in unique if p["candidate_id"] == candidate)
                    submit(candidate, projects[candidate], record["mapped_sha256"])
            else:
                decision = diagnosis

    if not (arm / "decision.json").is_file():
        write_json(arm / "decision.json", decision)
    result = {
        "arm": name, "decision": decision, "attempts": attempts, "synthesis_probes": probes,
        "flow_launches": len(attempts), "drt_entries": sum(a.get("drt_entered", False) for a in attempts),
        "verified_outcome": next((a for a in reversed(attempts) if feasible(a)), None),
        "wall_s": time.monotonic() - start,
    }
    write_json(arm / "result.json", result)
    print(f"{name}: {result['flow_launches']} launches, decision={decision}, closure={result['verified_outcome'] is not None}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, help="Enable the fourth arm with a Teacher/Student pair")
    parser.add_argument("--calibration-report", type=Path, help="Stage-3 replay report for the observation arm")
    args = parser.parse_args()
    out = args.out.resolve()
    require(bool(args.checkpoint_dir) == bool(args.calibration_report),
            "the fourth arm needs both checkpoints and a calibration report")
    checkpoint_dir = args.checkpoint_dir.resolve() if args.checkpoint_dir else None
    calibration = args.calibration_report.resolve() if args.calibration_report else None
    model_files = []
    if checkpoint_dir:
        model_files = [checkpoint_dir / "teacher.pt", checkpoint_dir / "student.pt", calibration]
        require(all(p.is_file() for p in model_files), "missing checkpoints or calibration report")
        require(read_json(calibration)["operating_mode"] == "observation_mode",
                "this pilot uses observation-mode calibration")
    names = ARMS if checkpoint_dir else ARMS[:-1]
    torch.set_num_threads(4)
    require(re.fullmatch(r"[A-Za-z0-9_./-]+", str(out)), "ORFS workspace must be path-safe")
    out.mkdir(parents=True, exist_ok=False)
    bound = BoundPaths.load()
    context = synthesis_context(bound)
    inputs_by_arm = {}
    for name in names:
        arm = out / name
        arm.mkdir()
        inputs_by_arm[name] = (arm, *build_projects(arm, period_ps=PERIOD_PS, utilization=UTILIZATION))
    diag = bound.signoff_loop_skill / "scripts" / "reports" / "diagnose_signoff_fix.py"
    pins, flow = context[:2]
    platform_files = files_manifest([
        flow / "Makefile", *(flow / "scripts").rglob("*"), *(flow / "platforms" / "nangate45").rglob("*"),
        *(Path(pins[k]) for k in ("OPENROAD_EXE", "YOSYS_EXE", "IVERILOG_EXE", "VVP_EXE", "KLAYOUT_CMD")),
        *(bound.repo_root / "assets" / "platforms" / "nangate45").rglob("*"),
    ])
    manifest = {**platform_files, **files_manifest([
        diag, *context[2:5], *model_files, __file__,
        *(bound.signoff_loop_skill / "scripts").rglob("*.py"),
        *(bound.def_graph_skill / "scripts").rglob("*.py"),
        *(bound.repo_root / "src" / "cross_r2g").rglob("*.py"),
        *(Path(__file__).resolve().parent).glob("*.py"),
        Path(sys.modules["run_mul8"].__file__),
        *(path for _, inputs, projects in inputs_by_arm.values()
          for path in (*inputs.iterdir(), *(p / fn for p in projects.values()
                        for fn in ("candidate.v", "constraints/config.mk", "constraints/constraint.sdc")))),
    ])}
    _, first_inputs, first_projects = inputs_by_arm[names[0]]
    sdc_sha = sha256_file(first_inputs / "constraints.sdc")
    rtl_sha = sha256_file(first_inputs / "golden.v")
    for _, inputs, projects in inputs_by_arm.values():
        require(sha256_file(inputs / "constraints.sdc") == sdc_sha, "SDC differs between arms")
        require(sha256_file(inputs / "golden.v") == rtl_sha, "parent RTL differs between arms")
        require(all(sha256_file(p / "candidate.v") == sha256_file(first_projects[c] / "candidate.v")
                    for c, p in projects.items()), "candidate pool differs between arms")
    case_id = "mul8_nangate45"
    plan = {
        "role": "development_timing_challenge",
        "cases": [{"case_id": case_id, "qualification": "strict_signoff",
                   "parent_rtl_sha256": rtl_sha, "sdc_sha256": sdc_sha,
                   "platform_contract_sha256": canonical_identity(platform_files), "area_cap_um2": AREA_CAP_UM2}],
        "budgets": {"flow_launches": MAX_LAUNCHES, "drt_entries": MAX_LAUNCHES, "wall_s": 1200},
        "threads_per_flow": 4, "drt_seed": 17, "period_ps": PERIOD_PS,
        "mode": "stage3_observation_only" if checkpoint_dir else "reference_arms",
        "manifest_sha256": canonical_identity(manifest),
    }
    write_json(out / "plan.json", plan)
    write_json(out / "contract.json", {
        "role": "matched_development_smoke", "case": case_id,
        "period_ps": PERIOD_PS, "initial_core_utilization_pct": UTILIZATION, "area_cap_um2": AREA_CAP_UM2,
        "maximum_launches_per_arm": MAX_LAUNCHES, "threads_per_flow": 4, "drt_seed": 17,
        "arms": list(names), "manifest_sha256": manifest,
    })
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        futures = [pool.submit(run_arm, name, *inputs_by_arm[name], bound, context,
                               checkpoint_dir, calibration) for name in names]
        results = [future.result() for future in futures]
    verify_manifest(manifest)
    write_json(out / "results.json", {"role": "development_smoke", "arms": results})
    if checkpoint_dir:
        receipts = [{"case_id": case_id, "plan_sha256": canonical_identity(plan), **r} for r in results]
        write_json(out / "receipts.json", receipts)
        write_json(out / "comparison.json", summarize(plan, receipts))


if __name__ == "__main__":
    main()
