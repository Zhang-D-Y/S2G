#!/usr/bin/env python3
"""Collect paired post-3_place clean vs DRT-failed trajectories on 1.9k-15k cell Nangate45 designs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_training_dataset as builder

from cross_r2g.adapters.signoff_harness import execute_staged_orfs_and_backfill
from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, require, sha256_file, verify_manifest, write_json
from cross_r2g.data.stage_dataset import PairedStageDataset, discover_four_stage_samples
from cross_r2g.orchestrator.ledger import FlowCostLedger, hash_rtl_sources

PLATFORM = "nangate45"
FLOORPLAN_HOOK = ROOT / "experiments/exp03_stage3_early_stop_triage/min_pdn_core.tcl"

# 10 independent logic-dense 4.2k..14.5k-cell lineages (all side_u85 >> min_side) across dev / cal / holdout
PAIRED_STRESS_DESIGNS: Tuple[Tuple[str, str], ...] = (
    ("C02819", "development"),  # 14,204 cells, tinynpu_apb (min_side=32, side_u85=117)
    ("C00924", "development"),  # 14,465 cells, mdu_top (min_side=32, side_u85=115)
    ("C02933", "development"),  # 13,120 cells, booth_r4_mul (min_side=32, side_u85=98)
    ("C01038", "development"),  # 11,543 cells, tv80s Z80 CPU (min_side=32, side_u85=92)
    ("C01808", "development"),  # 10,438 cells, tiny_tensor_core (min_side=32, side_u85=96)
    ("C03376", "development"),  # 12,139 cells, biquad DSP (min_side=32, side_u85=101)
    ("C01730", "calibration"),  # 11,133 cells, butterfly FFT (min_side=42, side_u85=100)
    ("C03382", "calibration"),  # 13,402 cells, can2 controller (min_side=32, side_u85=100)
    ("C03857", "holdout"),      # 14,306 cells, rv_decode RISC-V (min_side=75, side_u85=119)
    ("C00042", "holdout"),      #  4,261 cells, mips alu (min_side=32, side_u85=55)
)

PROFILES: Tuple[Dict[str, Any], ...] = (
    {"id": "nominal_u40", "util": 40, "max_layer": "metal10", "allow_grt_cong": False, "density_addon": 0.08},
    {"id": "stress_u86_m10", "util": 86, "max_layer": "metal10", "allow_grt_cong": True, "density_addon": 0.04},
    {"id": "stress_u82_m4", "util": 82, "max_layer": "metal4", "allow_grt_cong": True, "density_addon": 0.05},
)


def run_one_trajectory(
    case_id: str,
    split_role: str,
    profile: Dict[str, Any],
    dataset_root: Path,
    out_root: Path,
    bound: BoundPaths,
    dont_use_cells: str,
) -> Dict[str, Any]:
    src_case = dataset_root / "samples" / case_id
    sample = read_json(src_case / "sample_receipt.json")
    top = sample["case"]["top"]
    family = sample["case"]["family"]
    rtl_orig = src_case / "generic.v"
    sdc_orig = src_case / "constraints/constraint.sdc"
    cfg_orig = src_case / "constraints/config.mk"
    verify_manifest({
        str(rtl_orig): sample["artifacts_sha256"]["generic.v"],
        str(sdc_orig): sample["artifacts_sha256"]["constraints/constraint.sdc"],
        str(cfg_orig): sample["artifacts_sha256"]["constraints/config.mk"],
    })

    prof_id = profile["id"]
    tag = f"{case_id}__{prof_id}"
    work = out_root / "work" / tag
    staging = out_root / "trajectories" / tag
    if (staging / "trajectory_receipt.json").is_file():
        return read_json(staging / "trajectory_receipt.json")
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(staging, ignore_errors=True)
    (work / "constraints").mkdir(parents=True, exist_ok=True)
    rtl = work / "generic.v"
    sdc = work / "constraints/constraint.sdc"
    shutil.copy2(rtl_orig, rtl)
    shutil.copy2(sdc_orig, sdc)

    m_side = re.search(r"^export STAGE3_MIN_CORE_SIDE_UM = (\d+)", cfg_orig.read_text(), flags=re.M)
    min_side = int(m_side.group(1)) if m_side else 36

    extra = ""
    if profile["allow_grt_cong"]:
        extra += "export GLOBAL_ROUTE_ARGS = -allow_congestion\n"
    if profile["max_layer"] == "metal4":
        fr_tcl = work / "constraints/fastroute_m4.tcl"
        fr_tcl.write_text(
            "set_global_routing_layer_adjustment metal2-metal3 0.5\n"
            "set_global_routing_layer_adjustment metal4 0.25\n"
            "set_routing_layers -clock metal3-metal4\n"
            "set_routing_layers -signal metal2-metal4\n"
        )
        extra += "override export MIN_CLK_ROUTING_LAYER = metal3\n"
        extra += f"override export FASTROUTE_TCL = {fr_tcl}\n"
    eff_side = min_side
    cfg_txt = (
        f"export DESIGN_NAME = {top}\n"
        f"export PLATFORM = {PLATFORM}\n"
        f"export VERILOG_FILES = {rtl}\n"
        f"export SDC_FILE = {sdc}\n"
        f"export CORE_UTILIZATION = {profile['util']}\n"
        "export CORE_MARGIN = 2\n"
        "export CORE_ASPECT_RATIO = 1\n"
        f"export PRE_FLOORPLAN_TCL = {FLOORPLAN_HOOK}\n"
        f"export STAGE3_MIN_CORE_SIDE_UM = {eff_side}\n"
        f"export PLACE_DENSITY_LB_ADDON = {profile['density_addon']:.2f}\n"
        f"override export MAX_ROUTING_LAYER = {profile['max_layer']}\n"
        "export ABC_CLOCK_PERIOD_IN_PS = 12000\n"
        "export NUM_CORES = 2\n"
        "export OR_SEED = 17\n"
        f"override export DONT_USE_CELLS = {dont_use_cells}\n"
        f"{extra}"
    )
    (work / "constraints/config.mk").write_text(cfg_txt)

    t0 = time.monotonic()
    ledger = FlowCostLedger(tag, PLATFORM, hash_rtl_sources([rtl]), sha256_file(sdc))
    try:
        res = execute_staged_orfs_and_backfill(
            project_dir=work,
            out_bundle_dir=work / "cutoff",
            platform=PLATFORM,
            design_name=top,
            flow_variant=prof_id,
            frozen_parent_rtl_files=[rtl],
            candidate_rtl_files=[rtl],
            frozen_sdc_path=sdc,
            ledger=ledger,
            design_family=family,
            case_id=tag,
            pre_cutoff_timeout_s=1800.0,
            drt_timeout_s=1200.0,
            cleanup_work_home=True,
            bound_paths=bound,
        )
        sample_gen = builder.compact(work, staging, res)
        meta = read_json(sample_gen / "metadata.json")
        meta.update(
            source_case_id=case_id,
            profile_id=prof_id,
            split_role=split_role,
            signoff_attested=bool(res.ledger_accepted),
        )
        write_json(sample_gen / "metadata.json", meta)
        recs = discover_four_stage_samples([staging], require_pdk_binding=True)
        require(len(recs) == 1, "compacted M3 trajectory failed discovery")
        item = PairedStageDataset(recs, cache_in_memory=False, require_pdk_binding=True)[0]
        masks = item["teacher"]["graph_y_mask"][0].tolist()
        oc = recs[0].outcome
        rf = recs[0].graph_targets.get("route_fail")
        post_place_s = round(
            sum(s.elapsed_s for s in res.substage_records if s.substage in ("cts", "grt", "drt", "route_finalize", "finish")),
            3,
        )
        doc = {
            "trajectory_id": tag,
            "source_case_id": case_id,
            "top": top,
            "family": family,
            "split": split_role,
            "profile": prof_id,
            "status": "qualified_route_label" if bool(masks[0]) else "unsupervised_pre_drt",
            "route_fail_valid": bool(masks[0]),
            "route_fail": rf if bool(masks[0]) else None,
            "route_total_violations": oc.route_total_violations,
            "drt_entered": oc.drt_entered,
            "drt_timed_out": oc.drt_timed_out,
            "drt_elapsed_s": oc.drt_elapsed_s,
            "cutoff_export_s": round(res.cutoff_export_s, 3),
            "post_place_orfs_wall_s": post_place_s,
            "strict_verdict": oc.strict_verdict.value,
            "sample_dir": str(sample_gen),
            "label_mask": masks,
            "wall_s": round(time.monotonic() - t0, 2),
        }
        write_json(staging / "trajectory_receipt.json", doc)
        if not bool(masks[0]):
            shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)
        return doc
    except Exception as exc:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(staging, ignore_errors=True)
        return {
            "trajectory_id": tag,
            "source_case_id": case_id,
            "top": top,
            "family": family,
            "split": split_role,
            "profile": prof_id,
            "status": "failed",
            "route_fail_valid": False,
            "route_fail": None,
            "error": f"{type(exc).__name__}: {exc}"[-600:],
            "wall_s": round(time.monotonic() - t0, 2),
        }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=ROOT / "data/raw/r2g_ng45_1000_v2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    bound = BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    pmk = (Path(pins["ORFS_ROOT"]) / "flow/platforms/nangate45/config.mk").read_text()
    m_du = re.search(r"^export DONT_USE_CELLS = (.+)$", pmk, flags=re.M)
    require(m_du is not None, "missing DONT_USE_CELLS")
    dont_use = f"{m_du.group(1).strip()} OAI221_X4"

    jobs = [(cid, srole, prof) for cid, srole in PAIRED_STRESS_DESIGNS for prof in PROFILES]
    write_json(out / "plan.json", {
        "schema": "cross_r2g.m3_paired_stress_trajectories.v2",
        "designs": [{"case_id": c, "split": s} for c, s in PAIRED_STRESS_DESIGNS],
        "profiles": list(PROFILES),
        "planned_runs": len(jobs),
    })

    docs: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(run_one_trajectory, cid, srole, prof, args.dataset.resolve(), out, bound, dont_use): (cid, prof["id"])
            for cid, srole, prof in jobs
        }
        for fut in as_completed(futs):
            doc = fut.result()
            docs.append(doc)
            print(
                f"[M3 {doc['trajectory_id']}] status={doc['status']} rf={doc.get('route_fail')} "
                f"viol={doc.get('route_total_violations')} ({doc['wall_s']}s)",
                flush=True,
            )
            pos = sum(1 for d in docs if d.get("route_fail_valid") and d.get("route_fail") == 1.0)
            neg = sum(1 for d in docs if d.get("route_fail_valid") and d.get("route_fail") == 0.0)
            write_json(out / "summary.json", {
                "planned": len(jobs),
                "completed": len(docs),
                "qualified_positive_drt_fail": pos,
                "qualified_negative_drt_clean": neg,
                "trajectories": sorted(docs, key=lambda x: x["trajectory_id"]),
            })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
