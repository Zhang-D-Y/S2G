#!/usr/bin/env python3
"""Select on archived pre-route inputs, then score against the frozen pre_norm outcomes."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch

from cross_r2g.adapters.online_stage_probe import export_cutoff_feature_graphs
from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, require, sha256_file, verify_manifest, write_json
from cross_r2g.models.distill_contract import CandidateGroundTruth, FunnelSelectionResult, evaluate_candidate_pool_regret, select_distilled_funnel
from cross_r2g.models.teacher_student import build_teacher_student_pair, predict_funnel_candidates
from cross_r2g.pdk.extractor import load_and_verify_sample_pdk_binding
from cross_r2g.pdk.tensor_transform import CrossPDKTensorTransform
from cross_r2g.triage.placement_sta import compare_cutoff_timing, read_placement_sta, timing_signal


AREA_CAP_UM2 = 2077.7875  # Original contract: 1.25 × the previously measured parent area.
TOP = "pre_norm"
PLATFORM = "nangate45"


def verified_file(manifest, path):
    digest = manifest.get(str(path))
    require(digest and sha256_file(path) == digest, f"archive evidence mismatch: {path}")
    return path


def load_checkpoint(directory, role):
    ckpt = torch.load(directory / f"{role}.pt", map_location="cpu", weights_only=True)
    teacher, student = build_teacher_student_pair(ckpt["model_cfg"])
    model = teacher if role == "teacher" else student
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def collect_inputs(archive):
    plan = read_json(archive / "plan.json")
    verify_manifest(plan["inputs"])
    require(plan["period_ns"] == 4.1 and plan["area_cap_ratio"] == 1.25, "unexpected archive contract")
    workload = archive / "physical/workspace"
    freeze = read_json(workload / "freeze.json")
    sdc = verified_file(freeze["files"], workload / "frozen/constraints.sdc")
    parent = verified_file(freeze["files"], workload / "frozen/reference.v")
    caps = read_json(archive / "qualification.json")["rows"]
    inputs = []
    for name, cid in plan["candidates"].items():
        project = workload / "candidates" / cid
        run = project / "run-000"
        original = archive / "candidates" / name / "run-000"
        evidence = read_json(run / "evidence.json")["files"]
        synth = read_json(verified_file(evidence, run / "parent_synthesis_evidence.json"))
        rtl_hash = sha256_file(project / "rtl.v")
        require(synth["rtl_sha256"] == rtl_hash, f"RTL identity mismatch: {name}")
        synth_proof = verified_file(evidence, run / "mapped_transition_proof/proof.json")
        rtl_proof = verified_file(evidence, run / "rtl_transition_proof/proof.json")
        require(all(read_json(proof)["status"] == "PASS" for proof in (rtl_proof, synth_proof)),
                f"unproven candidate: {name}")
        qual = caps[name]
        require(qual["status"] == qual["functional"] == qual["mapped_proof"] == "PASS", f"failed qualification: {name}")
        mapped = verified_file(evidence, run / "mapped.v")
        results = run / "backend/work/results" / PLATFORM / TOP / "base"
        require(synth["structure"]["netlist_sha256"] == sha256_file(mapped)
                == sha256_file(verified_file(evidence, results / "1_synth.v"))
                == sha256_file(verified_file(qual["evidence"], original / "mapped.v")),
                f"synthesis differs from routed input: {name}")
        area, slack = (synth["metrics"][key] for key in ("mapped_area", "setup_ws"))
        require(area["status"] == slack["status"] == "VALID"
                and area["unit"] == "um^2" and slack["unit"] == "ns"
                and area["value"] == qual["synth_area_um2"] and slack["value"] == qual["synth_slack_ns"],
                f"unqualified synthesis metrics: {name}")
        fingerprint = synth["structure"]["fingerprint"]
        require(fingerprint == qual["fingerprint"], f"mapped fingerprint mismatch: {name}")
        inputs.append({
            "candidate_id": name, "rtl_hash": rtl_hash, "mapped_wl_fingerprint": fingerprint,
            "synth_area_um2": area["value"], "synth_slack_ns": slack["value"],
            "mapped": mapped, "config": verified_file(evidence, run / "backend/config.mk"),
            "sdc": sdc, "parent": parent, "run": run, "results": results, "evidence": evidence,
        })
    require(len(inputs) == len({r["mapped_wl_fingerprint"] for r in inputs}) == 4, "pool changed or collapsed")
    return plan, freeze, inputs


def build_graph(row, out, bound, *, with_placement):
    candidate = row["candidate_id"]
    result_files = row["results"]
    evidence = row["evidence"]
    bundle = export_cutoff_feature_graphs(
        design_name=TOP, platform=PLATFORM, yosys_netlist=row["mapped"],
        out_dir=out / candidate / ("placed" if with_placement else "synth"),
        cutoff_stage="place" if with_placement else "synth", run_id=f"archive_pre_norm_{candidate}",
        parent_rtl_sha256=sha256_file(row["parent"]), candidate_rtl_sha256=row["rtl_hash"],
        design_family=TOP, config_mk_path=row["config"], bound_paths=bound,
        sdc_path=verified_file(evidence, result_files / "3_place.sdc") if with_placement else row["sdc"],
        place_def_or_odb=verified_file(evidence, result_files / "3_place.odb") if with_placement else None,
        floorplan_def_or_odb=verified_file(evidence, result_files / "2_floorplan.odb") if with_placement else None,
    )
    anchor, binding = load_and_verify_sample_pdk_binding(bundle.sample_dir, verify_on_disk_files=True)
    stage = "cts" if with_placement else "floorplan"
    transform = CrossPDKTensorTransform(anchor, expected_stage=stage, allow_unlabeled=True)
    return transform(bundle.stage_graphs[stage]), anchor, binding, bundle


def verify_collateral(binding, freeze):
    frozen = set(freeze["files"].values())
    actual = (*binding.liberty_sha256s, binding.tech_lef_sha256, *binding.cell_lef_sha256s,
              binding.set_rc_sha256)
    require(actual and all(sha in frozen for sha in actual), "graph uses different Nangate45 collateral")


def bind_archived_toolchain(bound, freeze, out):
    files = freeze["files"]
    lib = next(Path(p) for p in files if p.endswith(
        "/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib"
    ))
    verified_file(files, lib)
    openroad = verified_file(files, Path(freeze["tools"]["openroad"]["path"]))
    graph_py = bound.resolve_pinned_tools()["R2G_GRAPH_PYTHON"]
    env = out / "graph_toolchain.env"
    env.write_text(f'export ORFS_ROOT="{lib.parents[4]}"\nexport OPENROAD_EXE="{openroad}"\n'
                   f'export R2G_GRAPH_PYTHON="{graph_py}"\n')
    return replace(bound, toolchain_env_sh=env)


def mul8_pair(run):
    arm = run / "crossr2g"
    decision = read_json(arm / "stage3_decision.json")
    measured = read_json(arm / "result.json")["attempts"][0]
    d = Path(measured["run_dir"])
    require(d.name == decision["run_id"] and measured["candidate_id"] == "golden", "mul8 run binding mismatch")
    pdk = read_json(arm / "cases/golden/cutoff/generated/pdk_binding.json")
    comparison = read_json(arm / "synthesis_probes.json")
    synth = next(row for row in comparison if row["candidate_id"] == "golden")
    require(synth["mapped_sha256"] == sha256_file(d / "results/1_2_yosys.v"), "mul8 synthesis input mismatch")
    placement = read_placement_sta(
        d / "logs/3_5_place_dp.json", run_id=d.name,
        time_unit_ns=pdk["collateral"]["time_unit_ns_scale"],
    )
    teacher = decision["predictions"]["cts"]["setup_slack_fo4"] * pdk["anchor"]["fo4_delay_ns"]
    return {"case_id": "mul8/golden", "placement_sta": placement, "teacher_slack_ns": teacher,
            "synth_slack_ns": synth["setup_slack_ns"],
            "decision_source_sha256": sha256_file(arm / "stage3_decision.json"),
            "comparison": compare_cutoff_timing(placement, teacher_slack_ns=teacher,
                                                synth_slack_ns=synth["setup_slack_ns"]),
            "routed_slack_ns": measured["setup_slack_ns"]}


def evaluate_archive(archive, plan, rows, selection, predictions, anchor):
    report_path = archive / "report.json"
    audit = read_json(archive / "final-validation.json")
    require(audit["status"] == "PASS", "archived final validation failed")
    verified_file(audit["inputs"], report_path)
    report = read_json(report_path)
    require(report["plan_sha256"] == plan["report_sha256"], "routed archive belongs to another contract")
    reported = {row["name"]: row for row in report["rows"]}
    truth = {}
    for row in rows:
        cid, run = row["candidate_id"], row["run"]
        record = reported[cid]
        verified_file(report["evidence"], run / "evidence.json")
        acceptance = read_json(verified_file(report["evidence"], run / "acceptance.json"))
        require(acceptance["rtl_hash"] == row["rtl_hash"], f"routed RTL mismatch: {cid}")
        trace = read_json(verified_file(audit["inputs"], archive / "audits-v2" / cid / "trace.json"))
        verify_manifest(trace["original_inputs"])
        route_proof = read_json(verified_file(row["evidence"], run / "postroute_transition_proof/proof.json"))
        require(Path(record["run"]) == run and record["extracted"] is True and record["status"] == "COMPLETE"
                and acceptance["status"] == "ACCEPTED" and all(value is True for value in acceptance["gates"].values())
                and route_proof["status"] == "PASS" and trace["candidate_rtl_sha256"] == row["rtl_hash"]
                and trace["dynamic_endpoint_coverage"]["unconstrained_dynamic_endpoints"] == 0
                and abs(trace["setup_ws_ns"] - record["final_slack_ns"]) <= 0.00001,
                f"routed outcome unqualified: {cid}")
        truth[cid] = CandidateGroundTruth(cid, True, record["final_area_um2"] / anchor.inv1_area_um2,
                                          record["final_slack_ns"] / anchor.fo4_delay_ns)
    cap = AREA_CAP_UM2 / anchor.inv1_area_um2
    reference = max((r for r in truth.values() if r.final_area_ge <= cap), key=lambda r: r.verified_wns_fo4)
    alternatives = {}
    for key in selection:
        choice = next(p for p in predictions if p.candidate_id == selection[key]) if selection[key] else None
        outcome = evaluate_candidate_pool_regret(
            FunnelSelectionResult([choice] if choice else [], len(rows), len(rows), key, False),
            truth, parent_baseline=truth["base"], max_final_area_ge=cap,
        )
        outcome["replay_queries"] = outcome.pop("pnr_runs_spent")
        alternatives[key] = {
            "choice": selection[key], **outcome,
            "regret_ps": (reference.verified_wns_fo4 - truth[choice.candidate_id].verified_wns_fo4)
            * anchor.fo4_delay_ns * 1000 if choice else None,
        }
    return {"routed_oracle": reference.candidate_id, "per_candidate": list(reported.values()), "top1": alternatives,
            "archive_report_sha256": sha256_file(report_path),
            "qualification": "s2g_registered_parent_archived_signoff"}


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "out", "checkpoint-dir", "mul8-run"):
        cmd.add_argument(f"--{name}", type=Path, required=True)
    args = cmd.parse_args()
    archive, out, checkpoints, mul8 = (p.resolve() for p in (args.archive, args.out, args.checkpoint_dir, args.mul8_run))
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    plan, freeze, rows = collect_inputs(archive)
    os.environ.pop("R2G_ENV_FILE", None)
    os.environ["R2G_IGNORE_ENV_LOCAL"] = "1"
    bound = bind_archived_toolchain(BoundPaths.load(), freeze, out)
    hashes = {role: sha256_file(checkpoints / f"{role}.pt") for role in ("teacher", "student")}
    write_json(out / "contract.json", {
        "design": TOP, "platform": PLATFORM, "period_ns": plan["period_ns"], "area_cap_um2": AREA_CAP_UM2,
        "role": "known_rank_reversal_development_replay", "checkpoint_sha256": hashes,
        "source_plan_sha256": sha256_file(archive / "plan.json"),
        "script_sha256": sha256_file(__file__),
        "graph_toolchain_env_sha256": sha256_file(bound.toolchain_env_sh),
        "top_k": 1, "student_route_risk_cap": 1.0, "route_runs": 0,
    })
    with ThreadPoolExecutor(max_workers=4) as pool:
        synth_graphs = list(pool.map(lambda r: build_graph(r, out, bound, with_placement=False), rows))
    anchor = synth_graphs[0][1]
    for graph, a, binding, _ in synth_graphs:
        require(a == anchor, "graph anchors differ")
        verify_collateral(binding, freeze)
    model_keys = ("candidate_id", "rtl_hash", "mapped_wl_fingerprint")
    records = [{**{key: row[key] for key in model_keys}, "floorplan_graph": g[0]}
               for row, g in zip(rows, synth_graphs)]
    predictions = predict_funnel_candidates(load_checkpoint(checkpoints, "student"), records)
    require(all(p.is_finite_valid() for p in predictions), "nonfinite model output")
    selected = select_distilled_funnel(
        predictions, max_final_area_ge=AREA_CAP_UM2 / anchor.inv1_area_um2, max_route_risk=1.0,
    )
    synth = min((r for r in rows if r["synth_area_um2"] <= AREA_CAP_UM2),
                key=lambda r: (-r["synth_slack_ns"], r["synth_area_um2"], r["candidate_id"]))
    choices = {"synthesis": synth["candidate_id"], "student": selected.selected[0].candidate_id if selected.selected else None}
    selection = {
        "selection": choices, "status": selected.status, "candidate_predictions": [
            {**asdict(p), "pred_routed_area_um2": p.pred_final_area_ge * anchor.inv1_area_um2,
             "pred_routed_slack_ns": p.pred_slack_fo4 * anchor.fo4_delay_ns,
             "graph_sha256": sha256_file(g[3].stage_pt_paths["floorplan"])}
            for p, g in zip(predictions, synth_graphs)
        ],
        "synth_slack_ns": {r["candidate_id"]: r["synth_slack_ns"] for r in rows},
        "contract_sha256": sha256_file(out / "contract.json"),
    }
    write_json(out / "selection.json", selection)
    print(f"Frozen selections: {choices}", flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        placed_graphs = list(pool.map(lambda r: build_graph(r, out, bound, with_placement=True), rows))
    teacher = load_checkpoint(checkpoints, "teacher")
    place_table = []
    for row, (graph, a, binding, bundle) in zip(rows, placed_graphs):
        require(a == anchor, "placement anchor differs from synthesis")
        verify_collateral(binding, freeze)
        log = row["run"] / "backend/work/logs" / PLATFORM / TOP / "base/3_5_place_dp.json"
        sta = read_placement_sta(verified_file(row["evidence"], log), run_id=bundle.run_id,
                                 time_unit_ns=binding.time_unit_ns_scale)
        with torch.inference_mode():
            teacher_slack = teacher(graph).wns_fo4.item() * anchor.fo4_delay_ns
        place_table.append({
            "case_id": f'{TOP}/{row["candidate_id"]}', "placement_sta": sta,
            "teacher_slack_ns": teacher_slack, "synth_slack_ns": row["synth_slack_ns"],
            "teacher_graph_sha256": sha256_file(bundle.stage_pt_paths["cts"]),
            "comparison": compare_cutoff_timing(sta, teacher_slack_ns=teacher_slack, synth_slack_ns=row["synth_slack_ns"]),
        })
    write_json(out / "placement_signals.json", place_table)
    synth_eligible = {r["candidate_id"] for r in rows if r["synth_area_um2"] <= AREA_CAP_UM2}
    place_ranking = sorted(
        ((row["candidate_id"], place["placement_sta"]["setup_slack_ns"]) for row, place in zip(rows, place_table)
         if row["candidate_id"] in synth_eligible and place["placement_sta"]["status"] == "valid"),
        key=lambda item: (-item[1], item[0]),
    )
    write_json(out / "placement_ranking.json", {
        "role": "exploratory_cutoff_ranking_comparison", "prerequisite": "placement_metrics_for_each_candidate",
        "ordered_candidates": [cid for cid, _ in place_ranking],
        "placement_signals_sha256": sha256_file(out / "placement_signals.json"),
    })
    outcome = evaluate_archive(archive, plan, rows, {
        **choices, "placement_sta_exploratory": place_ranking[0][0] if place_ranking else None,
    }, predictions, anchor)
    reported = {row["name"]: row for row in outcome["per_candidate"]}
    for place in place_table:
        place["routed_slack_ns"] = reported[place["case_id"].split("/")[1]]["final_slack_ns"]
    place_table.insert(0, mul8_pair(mul8))
    for place in place_table:
        place["routed_signal"] = timing_signal(place["routed_slack_ns"])
    report = {
        "selection_sha256": sha256_file(out / "selection.json"),
        "placement_signals_sha256": sha256_file(out / "placement_signals.json"),
        "placement_ranking_sha256": sha256_file(out / "placement_ranking.json"),
        "selection": outcome, "timing_triage": place_table,
    }
    write_json(out / "report.json", report)
    print(f"Report: {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
