#!/usr/bin/env python3
"""Measure one independently routed selection per method on two frozen ALU pools."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import shutil
import time

import torch

from run_mul8 import (
    ROOT, BoundPaths, _build_pinned_env, measure_synthesis, run_physical, synthesis_context,
)
from cross_r2g.adapters.online_stage_probe import export_cutoff_feature_graphs
from cross_r2g.core.utils import GateError, files_manifest, read_json, require, run_checked_job, sha256_file, verify_manifest, write_json
from cross_r2g.models.distill_contract import select_distilled_funnel
from cross_r2g.models.teacher_student import build_teacher_student_pair, predict_funnel_candidates
from cross_r2g.pdk.extractor import load_and_verify_sample_pdk_binding
from cross_r2g.pdk.tensor_transform import CrossPDKTensorTransform
from cross_r2g.rewrites.alu_datapath import render_alu_verilog
from cross_r2g.triage.placement_sta import read_placement_sta


AREA_CAP = 2000.0
ARMS = ("synthesis", "student_no_distill", "student_distilled", "placement_sta")
VARIANTS = {
    "separate_native_case": ([], "separate", "native", "case"),
    "reverse_right_native_andor": ([], "reverse_right", "native", "and_or"),
    "shared_right_staged_grouped": (["ADD", "SUB"], "right_merged", "stages_msb_first", "grouped"),
}


def prepare_family(root, family, fixture):
    ir = read_json(ROOT / "assets" / "benchmarks" / family / "alu_ir.json")
    top = ir["top"]
    inputs = root / "inputs"
    inputs.mkdir(parents=True)
    for source, target in (("reference.v", "golden.v"), ("tb.v", "tb.v"), ("spec.json", "spec.json"),
                           ("constraints.sdc", "constraints.sdc")):
        shutil.copy2(fixture / source, inputs / target)
    require(read_json(inputs / "spec.json")["top"] == top, "fixture top and operator disagree")
    require("create_clock -name virtual_io -period 6.0\n" in (inputs / "constraints.sdc").read_text(),
            "fixture SDC period changed")
    projects = {}
    frozen = list(inputs.iterdir())
    for candidate in ("golden", *VARIANTS):
        project = root / "pool" / candidate
        cfgdir = project / "constraints"
        cfgdir.mkdir(parents=True)
        rtl = project / "candidate.v"
        if candidate == "golden":
            shutil.copy2(inputs / "golden.v", rtl)
        else:
            vals = VARIANTS[candidate]
            settings = dict(zip(("addsub_share", "shifter", "shift_style", "select"), vals))
            rtl.write_text(render_alu_verilog(ir, settings))
        sdc = cfgdir / "constraint.sdc"
        shutil.copy2(inputs / "constraints.sdc", sdc)
        cfg = cfgdir / "config.mk"
        cfg.write_text(
            f"export DESIGN_NAME = {top}\nexport PLATFORM = nangate45\nexport VERILOG_FILES = {rtl}\n"
            f"export SDC_FILE = {sdc}\nexport ABC_CLOCK_PERIOD_IN_PS = 6000\nexport ABC_AREA = 1\n"
            "export DIE_AREA = 0 0 90 90\nexport CORE_AREA = 10 10 80 80\nexport PLACE_DENSITY = 0.4\n"
            "export NUM_CORES = 4\nexport OR_SEED = 17\n"
        )
        projects[candidate] = project
        frozen += [rtl, sdc, cfg]
    return inputs, top, projects, frozen


def synth_job(args, bound, context, inputs):
    candidate, project = args
    t0 = time.monotonic()
    try:
        row, mapped = measure_synthesis(candidate, project, inputs, bound, *context)
    except (GateError, OSError, ValueError) as exc:
        return {"candidate_id": candidate, "status": "failed", "reason": str(exc),
                "elapsed_s": time.monotonic() - t0}, None
    row.update(status="valid", elapsed_s=time.monotonic() - t0)
    return row, mapped


def graph_job(candidate, rows, mapped, inputs, projects, top, family, bound):
    t0 = time.monotonic()
    row, project = rows[candidate], projects[candidate]
    bundle = export_cutoff_feature_graphs(
        design_name=top, platform="nangate45", yosys_netlist=mapped[candidate], out_dir=project / "stage_graph",
        cutoff_stage="synth", run_id=f"alu_{family}_{candidate}",
        parent_rtl_sha256=sha256_file(inputs / "golden.v"), candidate_rtl_sha256=row["rtl_hash"],
        design_family=family, sdc_path=inputs / "constraints.sdc",
        config_mk_path=project / "constraints/config.mk", bound_paths=bound,
    )
    anchor, binding = load_and_verify_sample_pdk_binding(bundle.sample_dir, verify_on_disk_files=True)
    require(binding.time_unit_ns_scale == 1.0, "placement metrics expected in ns")
    transform = CrossPDKTensorTransform(anchor, expected_stage="floorplan", allow_unlabeled=True)
    graph = transform(bundle.stage_graphs["floorplan"])
    record = {k: row[k] for k in ("candidate_id", "rtl_hash", "mapped_wl_fingerprint")}
    record["floorplan_graph"] = graph
    return record, anchor, sha256_file(bundle.stage_pt_paths["floorplan"]), time.monotonic() - t0


def place_job(candidate, project, top, mapped_sha, bound, context, pdk_scale):
    started = time.monotonic()
    pins, flow = context[:2]
    work = project / "placement_probe"
    work.mkdir()
    try:
        run_checked_job([
            "make", "-C", flow, f"DESIGN_CONFIG={project / 'constraints/config.mk'}",
            f"WORK_HOME={work / 'orfs'}", "FLOW_VARIANT=matched", "place",
        ], work, work / "place.log", timeout=420, env=_build_pinned_env(bound, pins, work / "tmp"))
        require(sha256_file(work / "orfs/results/nangate45" / top / "matched/1_2_yosys.v") == mapped_sha,
                f"placement probe changed mapped netlist for {candidate}")
        sta = read_placement_sta(work / "orfs/logs/nangate45" / top / "matched/3_5_place_dp.json",
                                 run_id=f"place_{top}_{candidate}", time_unit_ns=pdk_scale)
    except (GateError, OSError) as exc:
        sta = {"status": "failed", "reason": str(exc)}
    return {**sta, "elapsed_s": time.monotonic() - started}


def select_models(arm, checkpoint, graph_results, anchor):
    started = time.monotonic()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    _, student = build_teacher_student_pair(saved["model_cfg"])
    student.load_state_dict(saved["state_dict"])
    preds = predict_funnel_candidates(student, [g[0] for g in graph_results])
    selection = select_distilled_funnel(preds, max_final_area_ge=AREA_CAP / anchor.inv1_area_um2, max_route_risk=1.0)
    return {
        "candidate_id": selection.selected[0].candidate_id if selection.selected else None,
        "status": selection.status, "inference_s": time.monotonic() - started,
        "graph_job_s": sum(g[3] for g in graph_results),
        "predictions": [{**asdict(p), "setup_slack_ns": p.pred_slack_fo4 * anchor.fo4_delay_ns,
                         "predicted_area_um2": p.pred_final_area_ge * anchor.inv1_area_um2, "graph_sha256": g[2]}
                        for p, g in zip(preds, graph_results) if p.is_finite_valid()],
    }


def run_family(root, family, fixture_data, checkpoints, bound, context):
    inputs, top, projects, _ = fixture_data
    with ThreadPoolExecutor(max_workers=4) as pool:
        tested = list(pool.map(lambda job: synth_job(job, bound, context, inputs), projects.items()))
    rows, mapped, wl = {}, {}, set()
    for row, mapping in tested:
        if mapping is None:
            continue
        fp = row["mapped_wl_fingerprint"]
        row["duplicate"] = fp in wl
        wl.add(fp)
        if not row["duplicate"]:
            rows[row["candidate_id"]], mapped[row["candidate_id"]] = row, mapping
    write_json(root / "qualification.json", [row for row, _ in tested])
    if len(rows) < 2 or "golden" not in rows:
        return {"family": family, "status": "qualification_blocked", "unique_candidates": len(rows)}
    with ThreadPoolExecutor(max_workers=4) as pool:
        graphs = list(pool.map(lambda name: graph_job(name, rows, mapped, inputs, projects, top, family, bound), rows))
    anchor = graphs[0][1]
    require(all(g[1] == anchor for g in graphs), "candidate anchor changed")
    eligible = {k: r for k, r in rows.items() if r["synthesis_area_um2"] <= AREA_CAP}
    synth_choice = min(eligible, key=lambda k: (-eligible[k]["setup_slack_ns"], eligible[k]["synthesis_area_um2"], k),
                       default=None)
    choices = {"synthesis": {"candidate_id": synth_choice}}
    for arm, checkpoint in checkpoints.items():
        choices[arm] = select_models(arm, checkpoint, graphs, anchor)
    write_json(root / "synth_only_choices.json", choices)
    with ThreadPoolExecutor(max_workers=4) as pool:
        places = dict(zip(eligible, pool.map(
            lambda name: place_job(name, projects[name], top, rows[name]["mapped_sha256"], bound, context, 1.0),
            eligible,
        )))
    placed = {k: p for k, p in places.items() if p["status"] == "valid"}
    place_choice = min(placed, key=lambda k: (-placed[k]["setup_slack_ns"], eligible[k]["synthesis_area_um2"], k),
                       default=None)
    choices["placement_sta"] = {"candidate_id": place_choice, "placement_probes": places}
    write_json(root / "selection.json", choices)
    print(f"{family}: {[(k, v['candidate_id']) for k, v in choices.items()]}", flush=True)

    def confirm(arm):
        name = choices[arm]["candidate_id"]
        if name is None:
            return {"arm": arm, "status": "no_selection", "detailed_routes": 0}
        project = root / "confirmations" / arm
        shutil.copytree(projects[name] / "constraints", project / "constraints")
        shutil.copy2(projects[name] / "candidate.v", project / "candidate.v")
        # Keep config paths to the exact same immutable RTL/SDC to preserve mapped src attributes.
        result = run_physical(name, project, inputs, rows[name]["mapped_sha256"], bound)
        area = result.get("routed_area_um2")
        return {"arm": arm, **result, "detailed_routes": int(result.get("drt_entered", False)),
                "accepted": result.get("strict_pass") is True and area is not None and area <= AREA_CAP}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(confirm, ARMS))
    report = {"family": family, "status": "measured", "unique_candidates": len(rows), "arms": results}
    write_json(root / "report.json", report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "riscv-fixture", "kleine-fixture", "checkpoint-dir"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--checkpoint-tag", type=str, default="pilot10")
    args = cli.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    cp = args.checkpoint_dir.resolve()
    checkpoints = {"student_no_distill": cp / f"{args.checkpoint_tag}_no_distill/student.pt",
                   "student_distilled": cp / f"{args.checkpoint_tag}_none/student.pt"}
    n, d = (read_json(p.parent / "summary.json") for p in checkpoints.values())
    for key in ("model_config", "split_designs", "split_mode", "transform_mode", "transfer_regime"):
        require(n.get(key) == d.get(key), f"Student ablation differs in {key}")
    bound = BoundPaths.load()
    context = synthesis_context(bound)
    fixtures = {family: prepare_family(root / family, family, local.resolve())
                for family, local in (("riscv_alu32", args.riscv_fixture), ("kleine_alu32", args.kleine_fixture))}
    manifest = files_manifest([__file__, Path(__file__).with_name("run_mul8.py"), *context[2:5],
                               *checkpoints.values(), *(p.parent / "summary.json" for p in checkpoints.values()),
                               *(file for fixture in fixtures.values() for file in fixture[-1])])
    write_json(root / "contract.json", {
        "role": "two_ALU_development_pools_tool_fresh_top1", "period_ns": 6.0, "routed_area_cap_um2": AREA_CAP,
        "candidate_recipes": VARIANTS, "flow_seed": 17, "threads_per_flow": 4,
        "student_route_risk_cap": 1.0, "max_full_launches_per_arm_and_family": 1,
        "arms": list(ARMS), "files": manifest,
    })
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run_family, root / fam, fam, fixture, checkpoints, bound, context)
                   for fam, fixture in fixtures.items()]
        reports = [f.result() for f in futures]
    verify_manifest(manifest)
    write_json(root / "report.json", {"families": reports})


if __name__ == "__main__":
    main()
