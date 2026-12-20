#!/usr/bin/env python3
"""Measured Top-1 selection smoke on a frozen mul8 rewrite pool."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import torch

from cross_r2g.adapters import BoundPaths, execute_staged_orfs_and_backfill, export_cutoff_feature_graphs
from cross_r2g.adapters.online_stage_probe import _build_pinned_env
from cross_r2g.adapters.signoff_harness import StagedFlowEarlyStop
from cross_r2g.core.utils import GateError, files_manifest, read_json, require, run_checked_job, sha256_file, verify_manifest, write_json, yosys_quote
from cross_r2g.frontend.netlist_graph import MappedNetlist, infer_area_unit, parse_liberty_cells
from cross_r2g.frontend.synthesis_probe import build_mapped_sta_tcl, parse_mapped_sta_output
from cross_r2g.models.distill_contract import CandidateGroundTruth, FunnelSelectionResult, evaluate_candidate_pool_regret, select_distilled_funnel
from cross_r2g.models.teacher_student import build_teacher_student_pair, predict_funnel_candidates
from cross_r2g.orchestrator.ledger import FlowCostLedger
from cross_r2g.pdk.extractor import load_and_verify_sample_pdk_binding
from cross_r2g.pdk.tensor_transform import CrossPDKTensorTransform
from cross_r2g.rewrites.arithmetic_trees import apply_arithmetic_rewrite, initial_arithmetic_state
from cross_r2g.verify.combinational import prove_combinational_equiv, run_yosys_script, verify_combinational_candidate


PLATFORM = "nangate45"
TOP = "TopModule"
AREA_CAP_UM2 = 800.0
ASSETS = ROOT / "assets" / "benchmarks" / "mul8"
VARIANTS = {
    "balanced": ("balanced", list(range(8))),
    "reverse_serial": ("left", list(reversed(range(8)))),
    "interleaved": ("balanced", [0, 4, 1, 5, 2, 6, 3, 7]),
}


def build_projects(out, *, period_ps=10000, utilization=None):
    inputs = out / "inputs"
    inputs.mkdir()
    for name in ("golden.v", "constraints.sdc", "spec.json", "tb.v"):
        shutil.copy2(ASSETS / name, inputs / name)
    if period_ps != 10000:
        sdc = inputs / "constraints.sdc"
        text = sdc.read_text()
        marker = "create_clock -name virtual_io -period 10.0"
        require(text.count(marker) == 1, "mul8 clock marker changed")
        sdc.write_text(text.replace(marker, f"create_clock -name virtual_io -period {period_ps / 1000:g}"))
    golden = (inputs / "golden.v").read_text()
    projects = {}
    for name in ("golden", *VARIANTS):
        project = out / "cases" / name
        constraints = project / "constraints"
        constraints.mkdir(parents=True)
        shutil.copy2(inputs / "constraints.sdc", constraints / "constraint.sdc")
        rtl = project / "candidate.v"
        text = golden
        if name != "golden":
            shape, order = VARIANTS[name]
            _, block = apply_arithmetic_rewrite("mul8", initial_arithmetic_state("mul8"), {
                "op": "sum_tree", "params": {"shape": shape, "order": order},
            })
            prefix, sep, _ = golden.partition("  always @* begin")
            require(sep and golden.rstrip().endswith("endmodule"), "golden rewrite boundary changed")
            text = f"{prefix}  {block}\n\nendmodule\n"
        rtl.write_text(text)
        config = constraints / "config.mk"
        floorplan = (
            "export DIE_AREA = 0 0 50 50\nexport CORE_AREA = 2 2 48 48\n"
            if utilization is None else f"export CORE_UTILIZATION = {utilization}\nexport CORE_MARGIN = 2\n"
        )
        config.write_text(
            f"export DESIGN_NAME = {TOP}\nexport PLATFORM = {PLATFORM}\n"
            f"export VERILOG_FILES = {rtl}\nexport SDC_FILE = {constraints / 'constraint.sdc'}\n"
            f"export ABC_CLOCK_PERIOD_IN_PS = {period_ps}\nexport ABC_AREA = 1\n"
            f"{floorplan}export NUM_CORES = 4\nexport OR_SEED = 17\n"
        )
        projects[name] = project
    return inputs, projects


def measure_synthesis(name, project, inputs, bound, pins, flow, liberty, tech_lef, cell_lef, cells, sizes):
    work = project / "synthesis"
    work.mkdir()
    cfg = project / "constraints" / "config.mk"
    rtl, sdc, golden = project / "candidate.v", inputs / "constraints.sdc", inputs / "golden.v"
    spec = read_json(inputs / "spec.json")
    top = spec["top"]
    env = _build_pinned_env(bound, pins, work / "tmp")
    tools = {key: pins[f"{key.upper()}_EXE"] for key in ("yosys", "iverilog", "vvp")}
    t0 = time.monotonic()
    candidate_proof = verify_combinational_candidate(
        run_dir=work, candidate_rtl=rtl, reference_rtl=golden, tb_verilog=inputs / "tb.v",
        spec=spec, tools=tools, timeout_s=90,
    )
    verify_s = time.monotonic() - t0
    t0 = time.monotonic()
    run_checked_job([
        "make", "-C", flow, f"DESIGN_CONFIG={cfg}", f"WORK_HOME={work / 'orfs'}",
        "FLOW_VARIANT=matched", "synth",
    ], project, work / "orfs.log", timeout=180, env=env)
    mapped = work / "orfs" / "results" / PLATFORM / top / "matched" / "1_2_yosys.v"
    mapped_json = work / "mapped.json"
    run_yosys_script(tools["yosys"], work, "read_mapped", (
        f"read_liberty -lib {yosys_quote(liberty)}\nread_verilog {yosys_quote(mapped)}\n"
        f"hierarchy -check -top {top}\nwrite_json {yosys_quote(mapped_json)}"
    ), timeout_s=90)
    net = MappedNetlist(read_json(mapped_json), top, cells)
    used = {cell["type"] for cell in net.cells.values()}
    require(used and all(c in cells and cells[c]["area"] is not None and c in sizes for c in used),
            f"unmeasured cell areas in {name}: {sorted(used - cells.keys())}")
    require(infer_area_unit({c: cells[c] for c in used}, sizes)["unit"] == "um^2", "Liberty area unit not qualified")
    area = sum(cells[c["type"]]["area"] for c in net.cells.values())
    path_report = work / "synth_paths.json"
    sta_tcl = work / "synth_sta.tcl"
    sta_tcl.write_text(build_mapped_sta_tcl(
        tech_lef=tech_lef, cell_lef=cell_lef, liberty=liberty, netlist=mapped,
        top=top, sdc=sdc, paths_json=path_report,
    ))
    job = run_checked_job([pins["OPENROAD_EXE"], "-no_init", "-exit", sta_tcl], project, work / "synth_sta.log", timeout=90, env=env)
    timing = parse_mapped_sta_output((work / "synth_sta.log").read_text(), path_report.read_text(), job)
    require(timing["status"] == "VALID", f"invalid synthesis timing in {name}: {timing['reason']}")
    synth_s = time.monotonic() - t0
    t0 = time.monotonic()
    proof = prove_combinational_equiv(tools["yosys"], work, "orfs_mapped_equiv", golden, mapped, top, liberty, mapped=True, timeout_s=90)
    verify_s += time.monotonic() - t0
    record = {
        "candidate_id": name, "rtl_hash": sha256_file(rtl), "mapped_sha256": sha256_file(mapped),
        "mapped_wl_fingerprint": net.fingerprint(), "synthesis_area_um2": round(area, 6),
        "setup_slack_ns": timing["setup_ws"] * 1e9, "synthesis_elapsed_s": synth_s,
        "validation_elapsed_s": verify_s, "rtl_validation": candidate_proof, "mapped_validation": proof,
        "mapped_equivalence_log_sha256": sha256_file(work / "orfs_mapped_equiv.log"),
    }
    return record, mapped


def score_student(rows, mapped_paths, projects, inputs, checkpoint, bound):
    started = time.monotonic()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    _, student = build_teacher_student_pair(ckpt["model_cfg"])
    student.load_state_dict(ckpt["state_dict"])
    graphs, anchors = [], {}
    for row in rows:
        name = row["candidate_id"]
        project = projects[name]
        bundle = export_cutoff_feature_graphs(
            design_name=TOP, platform=PLATFORM, yosys_netlist=mapped_paths[name],
            out_dir=project / "student_features", cutoff_stage="synth", run_id=f"mul8_synth_{name}",
            parent_rtl_sha256=sha256_file(inputs / "golden.v"), candidate_rtl_sha256=row["rtl_hash"],
            design_family="pilot_mul8", sdc_path=inputs / "constraints.sdc",
            config_mk_path=project / "constraints" / "config.mk", bound_paths=bound,
        )
        anchor, _ = load_and_verify_sample_pdk_binding(bundle.sample_dir, verify_on_disk_files=True)
        anchors[name] = anchor
        transform = CrossPDKTensorTransform(anchor, expected_stage="floorplan", allow_unlabeled=True)
        graphs.append({**row, "floorplan_graph": transform(bundle.stage_graphs["floorplan"])})
    require(len(set(anchors.values())) == 1, "candidate pool crosses physical PDK anchors")
    with torch.inference_mode():
        preds = predict_funnel_candidates(student, graphs)
    anchor = next(iter(anchors.values()))
    selection = select_distilled_funnel(preds, max_final_area_ge=AREA_CAP_UM2 / anchor.inv1_area_um2, max_route_risk=1.0)
    return selection, preds, anchor, time.monotonic() - started


def run_physical(name, project, inputs, expected_mapped_hash, bound, *, on_place_cutoff=None):
    sdc = inputs / "constraints.sdc"
    spec = read_json(inputs / "spec.json")
    top = spec["top"]
    family = spec.get("design_family", top)
    ledger = FlowCostLedger(top, PLATFORM, sha256_file(inputs / "golden.v"), sha256_file(sdc))
    started = time.monotonic()
    try:
        res = execute_staged_orfs_and_backfill(
            project_dir=project, out_bundle_dir=project / "cutoff", platform=PLATFORM,
            design_name=top, flow_variant="matched", frozen_parent_rtl_files=[inputs / "golden.v"],
            candidate_rtl_files=[project / "candidate.v"], frozen_sdc_path=sdc,
            design_family=family, case_id=f"{family}_{name}", ledger=ledger, bound_paths=bound,
            on_place_cutoff=on_place_cutoff,
        )
    except (GateError, OSError, RuntimeError, ValueError) as exc:
        marker = project / ".signoff_record.json"
        run_dir = Path(read_json(marker)["run_dir"]) if marker.is_file() else None
        drt_entered = run_dir is not None and (run_dir / "results" / "5_2_drt_entry_stamp.json").is_file()
        return {"candidate_id": name, "status": "execution_error", "error": str(exc),
                "run_dir": str(run_dir) if run_dir else None,
                "drt_entered": drt_entered, "wall_s": time.monotonic() - started}
    if isinstance(res, StagedFlowEarlyStop):
        return {"candidate_id": name, "status": "early_stop", "run_dir": str(res.run_dir),
                "action": res.action, "drt_entered": False, "wall_s": res.wall_s,
                "cutoff_export_s": res.cutoff_export_s, "ledger_events": ledger.events}
    observed = res.backfill.outcome
    match = None if expected_mapped_hash is None else (
        sha256_file(res.run_dir / "results" / "1_2_yosys.v") == expected_mapped_hash
    )
    attestation_sha256 = None
    if res.ledger_accepted and match is not False:
        attestation = asdict(res.attestation)
        attestation_path = project / "reports" / "strict_attestation.json"
        write_json(attestation_path, attestation)
        attestation_sha256 = sha256_file(attestation_path)
    return {
        "candidate_id": name, "status": "completed", "run_dir": str(res.run_dir),
        "mapped_netlist_matches_synthesis": match, "strict_pass": res.ledger_accepted and match is not False,
        "setup_slack_ns": observed.setup_wns_ns if observed.final_measurements_valid else None,
        "routed_area_um2": observed.routed_stdcell_area_um2 if observed.final_measurements_valid else None,
        "route_state": observed.route_state.value, "strict_reasons": res.ledger_reasons,
        "wall_s": res.wall_s, "drt_entered": observed.route_entered,
        "attestation_sha256": attestation_sha256, "cutoff_export_s": res.cutoff_export_s,
        "stages": {s.substage: s.elapsed_s for s in res.substage_records},
        "ledger_events": ledger.events,
    }


def synthesis_context(bound):
    pins = bound.resolve_pinned_tools()
    flow = Path(pins["ORFS_ROOT"]) / "flow"
    pdk = flow / "platforms" / PLATFORM
    liberty = pdk / "lib" / "NangateOpenCellLibrary_typical.lib"
    tech_lef = pdk / "lef" / "NangateOpenCellLibrary.tech.lef"
    cell_lef = pdk / "lef" / "NangateOpenCellLibrary.macro.mod.lef"
    cells = parse_liberty_cells(liberty)
    sizes = {n: (float(w), float(h)) for n, w, h in re.findall(
        r"^MACRO\s+(\S+)\s*\n(?:(?!^END\s+\1\b).)*?^\s*SIZE\s+([\d.]+)\s+BY\s+([\d.]+)",
        cell_lef.read_text(), re.M | re.S,
    )}
    return pins, flow, liberty, tech_lef, cell_lef, cells, sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Local Student checkpoint")
    args = parser.parse_args()
    checkpoint, out = args.checkpoint.resolve(), args.out.resolve()
    require(re.fullmatch(r"[A-Za-z0-9_./-]+", str(out)), "ORFS workspace must be path-safe")
    require(checkpoint.is_file(), "Student checkpoint missing")
    torch.set_num_threads(4)
    bound = BoundPaths.load()
    pins, flow, liberty, tech_lef, cell_lef, cells, sizes = synthesis_context(bound)
    out.mkdir(parents=True, exist_ok=False)
    inputs, projects = build_projects(out)
    manifest = files_manifest([
        *inputs.iterdir(), checkpoint, liberty, tech_lef, cell_lef,
        *(p / name for p in projects.values() for name in ("candidate.v", "constraints/config.mk", "constraints/constraint.sdc")),
    ])
    write_json(out / "contract.json", {
        "study": "mul8 development smoke", "platform": PLATFORM, "area_cap_um2": AREA_CAP_UM2,
        "threads_per_flow": 4, "drt_seed": 17, "student_risk_gate": "unrestricted_uncalibrated_development_checkpoint",
        "manifest_sha256": manifest, "candidate_ids": list(projects), "route_budget_per_selection": 1,
    })
    rows, mapped_paths, rejected = [], {}, {}
    seen = set()
    for name, project in projects.items():
        try:
            row, mapped = measure_synthesis(name, project, inputs, bound, pins, flow, liberty, tech_lef, cell_lef, cells, sizes)
        except GateError as exc:
            if name == "golden":
                raise
            rejected[name] = {"reason": str(exc)}
            continue
        fp = row["mapped_wl_fingerprint"]
        if fp in seen:
            rejected[name] = {"reason": "mapped_duplicate", **row}
            continue
        seen.add(fp)
        rows.append(row)
        mapped_paths[name] = mapped
        print(f"validated {name}: area={row['synthesis_area_um2']:.3f}, slack={row['setup_slack_ns']:.5f} ns", flush=True)
    verify_manifest(manifest)
    choices = [r for r in rows if r["synthesis_area_um2"] <= AREA_CAP_UM2]
    synth = min(choices, key=lambda r: (-r["setup_slack_ns"], r["synthesis_area_um2"], r["candidate_id"])) if choices else None
    selection, preds, anchor, student_s = score_student(rows, mapped_paths, projects, inputs, checkpoint, bound)
    selected = selection.selected[0].candidate_id if selection.selected else None
    synth_id = synth["candidate_id"] if synth else None
    verify_manifest(manifest)
    write_json(out / "selection.json", {
        "synthesis_top1": synth_id, "student_top1": selected, "student_status": selection.status,
        "student_scoring_wall_s": student_s, "predictions": [asdict(p) for p in preds],
        "eligible": rows, "rejected": rejected,
    })
    print(f"frozen selections: synth={synth_id}, student={selected}; measuring the evaluator-only routed pool", flush=True)

    def eval_candidate(row):
        name = row["candidate_id"]
        return run_physical(name, projects[name], inputs, row["mapped_sha256"], bound)

    with ThreadPoolExecutor(max_workers=2) as pool:
        measured = list(pool.map(eval_candidate, rows))
    verify_manifest(manifest)
    truth = {
        r["candidate_id"]: CandidateGroundTruth(
            r["candidate_id"], r.get("strict_pass", False),
            r["routed_area_um2"] / anchor.inv1_area_um2 if r.get("routed_area_um2") is not None else float("nan"),
            r["setup_slack_ns"] / anchor.fo4_delay_ns if r.get("setup_slack_ns") is not None else float("nan"),
        ) for r in measured
    }
    synth_selected = [p for p in preds if p.candidate_id == synth_id]
    synth_choice = FunnelSelectionResult(synth_selected, len(rows), len(choices), "synth_selection", False)
    metrics = {}
    for name, choice in (("synthesis", synth_choice), ("student", selection)):
        metrics[name] = evaluate_candidate_pool_regret(
            choice, truth, max_final_area_ge=AREA_CAP_UM2 / anchor.inv1_area_um2,
        )
    write_json(out / "report.json", {"measured": measured, "top1_metrics": metrics, "role": "development_smoke"})
    print(f"report: {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
