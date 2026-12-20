#!/usr/bin/env python3
"""Compare measured timing cutoffs with full-flow feedback on matched mul8 cases."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp04_distilled_rewrite_funnel"))
import torch
from run_mul8 import (
    AREA_CAP_UM2, TOP, BoundPaths, _build_pinned_env, build_projects, measure_synthesis, run_physical, synthesis_context,
)

from cross_r2g.core.utils import (
    GateError, files_manifest, read_json, require, run_checked_job, sha256_file, verify_manifest, write_json,
)
from cross_r2g.frontend.synthesis_probe import build_mapped_sta_tcl, parse_mapped_sta_output
from cross_r2g.orchestrator.closure_loop import PlacementObserver
from cross_r2g.triage.placement_sta import read_placement_sta

ARMS = ("full_route_feedback", "placement_sta", "placement_sta_shadow_graph")
CASES = {"timing_challenge": 5400, "nominal_control": 10000}
MIN_SETUP_NS = 0.0


def path_receipt(path, section):
    if not path.is_file():
        return None
    match = re.search(r"^" + re.escape(section)
                      + r" report_checks -path_delay max\s*\n-+\nStartpoint: (\S+)[^\n]*\n"
                      r"Endpoint: (product\[\d+\])(?:\s|$)", path.read_text(), re.M)
    if match:
        return {"startpoint": match[1], "endpoint": match[2], "report_sha256": sha256_file(path)}
    return None


def feasible(run):
    return (run.get("strict_pass") is True and run["setup_slack_ns"] >= MIN_SETUP_NS
            and run["routed_area_um2"] <= AREA_CAP_UM2)


def measure_parent_synth_sta(run, sdc, out, bound, context):
    """Measure zero-wire-load STA on the same flow's existing mapped netlist."""
    pins, _, liberty, tech_lef, cell_lef, *_ = context
    mapped = run / "results/1_2_yosys.v"
    tcl, paths, log = (out / name for name in ("parent_synth.tcl", "parent_synth_paths.json", "parent_synth.log"))
    tcl.write_text(build_mapped_sta_tcl(
        tech_lef=tech_lef, cell_lef=cell_lef, liberty=liberty, netlist=mapped,
        top=TOP, sdc=sdc, paths_json=paths,
    ))
    started = time.monotonic()
    try:
        job = run_checked_job(
            [pins["OPENROAD_EXE"], "-no_init", "-exit", tcl], out, log, timeout=90,
            env=_build_pinned_env(bound, pins, out / "sta_tmp"),
        )
        sta = parse_mapped_sta_output(log.read_text(), paths.read_text(), job)
    except (GateError, OSError, ValueError) as exc:
        sta = {"status": "ERROR", "reason": str(exc)}
    return {
        "status": sta["status"], "reason": sta.get("reason"),
        "setup_slack_ns": sta["setup_ws"] * 1e9 if sta["status"] == "VALID" else None,
        "netlist_sha256": sha256_file(mapped), "sta_elapsed_s": time.monotonic() - started,
    }


def run_arm(name, case, arm, inputs, projects, bound, context, ckpt, calibration):
    started = time.monotonic()
    probes = []
    attempts = []
    decisions = []
    policy = "finish_first" if name == "full_route_feedback" else "placement_timing_deficit_then_rewrite"

    def synthesis(candidate):
        probe_at = time.monotonic()
        try:
            record, _ = measure_synthesis(candidate, projects[candidate], inputs, bound, *context)
            result = {"status": "valid", **record}
        except (GateError, OSError, ValueError) as exc:
            result = {"candidate_id": candidate, "status": "failed", "reason": str(exc)}
        result["wall_s"] = time.monotonic() - probe_at
        probes.append(result)
        write_json(arm / "synthesis_probes.json", probes)
        return result

    def physical(candidate, proof=None, callback=None):
        require(len(attempts) < 2, "matched physical launch budget exhausted")
        result = run_physical(candidate, projects[candidate], inputs, proof, bound, on_place_cutoff=callback)
        attempts.append(result)
        write_json(arm / "attempts.json", attempts)
        return result

    if name == "full_route_feedback":
        parent = physical("golden")
        path = (path_receipt(Path(parent["run_dir"]) / "reports_orfs/6_finish.rpt", "finish")
                if parent.get("run_dir") else None)
        trigger = (parent.get("route_state") == "clean" and parent.get("setup_slack_ns") is not None
                   and parent["setup_slack_ns"] < MIN_SETUP_NS and path is not None)
        decisions.append({"stage": "finish", "action": "rewrite" if trigger else "keep_result", "path": path})
    else:
        project = projects["golden"]
        observer = (PlacementObserver(ckpt, calibration, arm / "graph_shadow.json", project / "backend")
                    if name == "placement_sta_shadow_graph" else None)

        def cutoff(bundle):
            run = project / "backend" / bundle.run_id
            require((run / "results/3_place.odb").is_file(), "missing same-run placement artifact")
            sta = read_placement_sta(run / "logs/3_5_place_dp.json", run_id=bundle.run_id, time_unit_ns=1.0)
            path = path_receipt(run / "reports_orfs/3_detailed_place.rpt", "detailed place")
            pre = measure_parent_synth_sta(run, inputs / "constraints.sdc", arm, bound, context)
            if observer is not None:
                observer(bundle)
            trigger = (
                pre["status"] == "VALID" and pre["setup_slack_ns"] < MIN_SETUP_NS
                and sta["status"] == "valid" and sta["setup_slack_ns"] < MIN_SETUP_NS and path is not None
            )
            decisions.append({
                "stage": "3_place", "action": "rewrite" if trigger else "continue",
                "sta": sta, "path": path, "synthesis_sta": pre,
                "graph_used_for_action": False,
            })
            write_json(arm / "decisions.json", decisions)
            return "escalate_rtl_rewrite_l3" if trigger else None

        parent = physical("golden", callback=cutoff)
        trigger = parent["status"] == "early_stop"
    write_json(arm / "decisions.json", decisions)

    if trigger:
        candidate = synthesis("balanced")
        if candidate["status"] == "valid":
            physical("balanced", candidate["mapped_sha256"])
    accepted = next((run for run in attempts if feasible(run)), None)
    result = {
        "case": case, "arm": name, "policy": policy, "wall_s": time.monotonic() - started,
        "physical_launches": len(attempts), "drt_entries": sum(a["drt_entered"] for a in attempts),
        "early_stops": sum(a["status"] == "early_stop" for a in attempts),
        "local_resumes": 0, "synthesis_probes": probes, "decisions": decisions, "attempts": attempts, "accepted": accepted,
    }
    write_json(arm / "result.json", result)
    print(f"{case}/{name}: {result['physical_launches']} launches, {result['drt_entries']} DRT, "
          f"close={accepted is not None}, wall={result['wall_s']:.2f}s", flush=True)
    return result


def summarize(rows):
    pairs = []
    for case in CASES:
        by_arm = {r["arm"]: r for r in rows if r["case"] == case}
        full = by_arm[ARMS[0]]
        for name in ARMS[1:]:
            alt = by_arm[name]
            joint = full["accepted"] is not None and alt["accepted"] is not None
            pairs.append({
                "case": case, "arm": name, "both_accepted": joint,
                "drt_entries_saved": full["drt_entries"] - alt["drt_entries"],
                "physical_launches_saved": full["physical_launches"] - alt["physical_launches"],
                "wall_s_saved": full["wall_s"] - alt["wall_s"],
                "slack_delta_ns": alt["accepted"]["setup_slack_ns"] - full["accepted"]["setup_slack_ns"]
                if joint else None,
                "area_delta_um2": alt["accepted"]["routed_area_um2"] - full["accepted"]["routed_area_um2"]
                if joint else None,
            })
    return pairs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "checkpoint-dir", "calibration-report"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    args = cli.parse_args()
    root, ckpt, calibration = (p.resolve() for p in (args.out, args.checkpoint_dir, args.calibration_report))
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    bound = BoundPaths.load()
    context = synthesis_context(bound)
    workload = {}
    for case, period in CASES.items():
        for name in ARMS:
            arm = root / case / name
            arm.mkdir(parents=True)
            inputs, projects = build_projects(arm, period_ps=period, utilization=32)
            workload[case, name] = (arm, inputs, projects)
    manifest = files_manifest([__file__, calibration, ckpt / "teacher.pt", ckpt / "student.pt", *context[2:5],
                               *(file for _, inputs, projects in workload.values()
                                 for file in (*inputs.iterdir(), *(p / name for p in projects.values()
                                  for name in ("candidate.v", "constraints/config.mk", "constraints/constraint.sdc"))))])
    write_json(root / "contract.json", {
        "role": "development_timing_only_paired_cost", "clock_period_ps": CASES, "area_cap_um2": AREA_CAP_UM2,
        "minimum_setup_slack_ns": MIN_SETUP_NS, "max_physical_launches_per_arm": 2, "max_drt_entries_per_arm": 2,
        "arms": list(ARMS), "design": "mul8", "flow_seed": 17, "threads": 4, "mapped_action": "balanced_sum_tree",
        "intervention": "verified negative synthesis and placement setup slack on a product endpoint",
        "graph_policy": "observation_only", "files": manifest,
    })
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = [pool.submit(run_arm, name, case, *parts, bound, context, ckpt, calibration)
                   for (case, name), parts in workload.items()]
        rows = [f.result() for f in results]
    verify_manifest(manifest)
    write_json(root / "report.json", {"arms": rows, "comparisons": summarize(rows)})


if __name__ == "__main__":
    main()
