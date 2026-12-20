#!/usr/bin/env python3
"""Unified audit & holdout evaluation across:
1. 1,000-design Nangate45 strict-signoff reproof & physical DRC/hold repair coverage,
2. M3 Stage-3 (3_place) DRT failure prediction, threshold calibration & holdout stage-time savings,
3. M4 same-parent formally-equivalent rewrite candidate-pool ranking & Top-1 WNS regret on unseen pools.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cross_r2g.core.utils import read_json, require, utc_stamp, write_json
from cross_r2g.data.collate import collate_paired_stages
from cross_r2g.data.stage_dataset import (
    FourStageSampleRecord,
    PairedStageDataset,
    discover_four_stage_samples,
)
from cross_r2g.models.distill_contract import (
    CandidateGroundTruth,
    FunnelCandidatePrediction,
    evaluate_candidate_pool_regret,
    select_distilled_funnel,
)
from cross_r2g.models.teacher_student import build_teacher_student_pair
from cross_r2g.pdk.extractor import load_pdk_anchors
from cross_r2g.triage.calibrator import (
    ReplayTrajectoryRecord,
    evaluate_subset_metrics,
    select_observation_threshold,
)


THRESHOLD_GRID: Tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20)) + (0.97, 0.99)


def _binary_auroc_and_prauc(scores: Sequence[float], labels: Sequence[int]) -> Tuple[float | None, float | None]:
    if len(scores) != len(labels) or len(scores) < 2:
        return None, None
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None, None
    order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
    tp = 0
    fp = 0
    prev_tpr = 0.0
    prev_fpr = 0.0
    auroc = 0.0
    ap = 0.0
    i = 0
    while i < len(order):
        j = i
        s_val = float(scores[order[i]])
        grp_pos = 0
        grp_neg = 0
        while j < len(order) and float(scores[order[j]]) == s_val:
            if labels[order[j]] == 1:
                grp_pos += 1
            else:
                grp_neg += 1
            j += 1
        tp += grp_pos
        fp += grp_neg
        tpr = tp / n_pos
        fpr = fp / n_neg
        auroc += 0.5 * (tpr + prev_tpr) * (fpr - prev_fpr)
        prec = tp / max(1, tp + fp)
        ap += prec * (tpr - prev_tpr)
        prev_tpr = tpr
        prev_fpr = fpr
        i = j
    return round(auroc, 5), round(ap, 5)


def audit_1000_corpus_signoff(
    dataset_root: Path,
    reproof_dirs: Sequence[Path],
    repair_dirs: Sequence[Path],
) -> Dict[str, Any]:
    samples_dir = dataset_root / "samples"
    orig_strict: set[str] = set()
    orig_phys_clean: set[str] = set()
    cell_counts: Dict[str, int] = {}

    for p in sorted(samples_dir.iterdir()):
        if not p.is_dir():
            continue
        cid = p.name
        sr = read_json(p / "sample_receipt.json")
        ppa_p = p / "cutoff/generated/reports/ppa.json"
        inst = 0
        if ppa_p.is_file():
            inst = int(read_json(ppa_p).get("geometry", {}).get("instance_count") or 0)
        cell_counts[cid] = inst
        if sr.get("original_attestation"):
            orig_strict.add(cid)
        if sr.get("outcome", {}).get("strict_verdict") == "strict_pass":
            orig_phys_clean.add(cid)

    reproven_by_batch: Dict[str, int] = {}
    reproven_strict: set[str] = set()
    for rdir in reproof_dirs:
        if not (rdir / "cases").is_dir():
            continue
        cnt = 0
        for rcp in sorted((rdir / "cases").glob("C*/receipt.json")):
            cid = rcp.parent.name
            doc = read_json(rcp)
            if doc.get("strict_pass") is True and (rcp.parent / "strict_attestation.json").is_file():
                if cid not in orig_strict and cid not in reproven_strict:
                    cnt += 1
                reproven_strict.add(cid)
        reproven_by_batch[rdir.name] = cnt

    repaired_strict: set[str] = set()
    repaired_phys_clean: set[str] = set()
    repaired_by_batch: Dict[str, Dict[str, int]] = {}
    for pdir in repair_dirs:
        if not pdir.is_dir():
            continue
        b_strict = 0
        b_phys = 0
        for rcp in sorted(pdir.glob("C*/receipt.json")):
            cid = rcp.parent.name
            doc = read_json(rcp)
            if doc.get("status") != "routed":
                continue
            oc = doc.get("outcome", {})
            if oc.get("strict_verdict") == "strict_pass" and oc.get("orfs_complete") is True:
                if cid not in orig_phys_clean and cid not in repaired_phys_clean:
                    b_phys += 1
                repaired_phys_clean.add(cid)
            if doc.get("strict_pass") is True and (rcp.parent / "reports/strict_attestation.json").is_file():
                if cid not in orig_strict and cid not in reproven_strict and cid not in repaired_strict:
                    b_strict += 1
                repaired_strict.add(cid)
        repaired_by_batch[pdir.name] = {"new_strict_pass": b_strict, "new_physically_clean": b_phys}

    all_strict = orig_strict | reproven_strict | repaired_strict
    all_phys_clean = orig_phys_clean | repaired_phys_clean

    def _bucket_breakdown(cids: set[str]) -> Dict[str, int]:
        return {
            "lt_1k_cells": sum(1 for c in cids if cell_counts.get(c, 0) < 1000),
            "1k_to_10k_cells": sum(1 for c in cids if 1000 <= cell_counts.get(c, 0) < 10000),
            "ge_10k_cells": sum(1 for c in cids if cell_counts.get(c, 0) >= 10000),
            "total": len(cids),
        }

    return {
        "total_corpus_samples": len(cell_counts),
        "corpus_size_buckets": _bucket_breakdown(set(cell_counts.keys())),
        "original_strict_signoff": _bucket_breakdown(orig_strict),
        "after_reproof_and_repair_strict_signoff": _bucket_breakdown(all_strict),
        "original_physically_clean_drc_lvs_timing": _bucket_breakdown(orig_phys_clean),
        "after_repair_physically_clean_drc_lvs_timing": _bucket_breakdown(all_phys_clean),
        "reproof_batch_new_strict_counts": reproven_by_batch,
        "physical_repair_batch_counts": repaired_by_batch,
    }


def _load_model_pair(ckpt_dir: Path, device: torch.device) -> Tuple[torch.nn.Module, torch.nn.Module]:
    t_ckpt = torch.load(ckpt_dir / "teacher.pt", map_location=device, weights_only=True)
    s_ckpt = torch.load(ckpt_dir / "student.pt", map_location=device, weights_only=True)
    teacher, _ = build_teacher_student_pair(t_ckpt["model_cfg"])
    _, student = build_teacher_student_pair(s_ckpt["model_cfg"])
    teacher.load_state_dict(t_ckpt["state_dict"])
    student.load_state_dict(s_ckpt["state_dict"])
    teacher.to(device).eval()
    student.to(device).eval()
    return teacher, student


@torch.no_grad()
def _infer_records(
    records: Sequence[FourStageSampleRecord],
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    anchors: Mapping[str, Any],
    device: torch.device,
) -> List[Dict[str, Any]]:
    ds = PairedStageDataset(records, anchors=anchors, cache_in_memory=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_paired_stages)
    rows: List[Dict[str, Any]] = []
    idx = 0
    for batch in loader:
        batch = batch.to(device)
        t_out = teacher(batch.teacher)
        s_out = student(batch.student)
        for b in range(batch.batch_size):
            rec = records[idx]
            idx += 1
            rows.append({
                "record": rec,
                "teacher_risk": float(t_out.route_risk_prob[b].item()),
                "student_risk": float(s_out.route_risk_prob[b].item()),
                "teacher_infl": float(t_out.area_inflation_ratio[b].item()),
                "student_infl": float(s_out.area_inflation_ratio[b].item()),
                "teacher_wns_fo4": float(t_out.wns_fo4[b].item()),
                "student_wns_fo4": float(s_out.wns_fo4[b].item()),
                "synth_area_ge": float(batch.synth_area_ges[b]),
            })
    return rows


def _extract_post_place_wall_s(rec: FourStageSampleRecord) -> Tuple[float, float]:
    # Locate backend run directory for substage wall-clock timing
    cand_parent = rec.sample_dir.parent.parent
    tr_rcp = cand_parent / "trajectory_receipt.json"
    if tr_rcp.is_file():
        doc = read_json(tr_rcp)
        return float(doc.get("post_place_orfs_wall_s") or 0.0), max(0.5, float(doc.get("cutoff_export_s") or 2.0))

    meta_p = rec.sample_dir / "metadata.json"
    run_id = str(read_json(meta_p).get("run_id") or "") if meta_p.is_file() else ""
    sub_log = cand_parent / "backend" / run_id / "substage_log.jsonl"
    post_s = 0.0
    if sub_log.is_file():
        for ln in sub_log.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row.get("substage") in ("cts", "grt", "drt", "route_finalize", "finish"):
                post_s += float(row.get("elapsed_s") or 0.0)
    if post_s <= 0.0 and rec.outcome.drt_elapsed_s is not None:
        post_s = float(rec.outcome.drt_elapsed_s)
    return round(post_s, 3), 2.5


def evaluate_m3_early_stop(
    m3_roots: Sequence[Path],
    checkpoints: Mapping[str, Path],
    joint_summary: Mapping[str, Any],
    anchors: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    records = discover_four_stage_samples(m3_roots, require_pdk_binding=True)
    # Assign leak-free development / calibration / holdout split matching train/val/test of joint training
    train_fams = set()
    val_fams = set()
    test_fams = set()
    # Recover exact family split from joint training summary + metadata
    train_sids = set(joint_summary["split_sample_ids"].get("train", []))
    val_sids = set(joint_summary["split_sample_ids"].get("val", []))
    test_sids = set(joint_summary["split_sample_ids"].get("test", []))

    for r in records:
        if r.sample_id in train_sids:
            train_fams.add(r.design_family)
        elif r.sample_id in val_sids:
            val_fams.add(r.design_family)
        elif r.sample_id in test_sids:
            test_fams.add(r.design_family)

    require(not (train_fams & test_fams) and not (val_fams & test_fams), "M3 train/val vs test family leak detected")

    split_of_rec: Dict[Path, str] = {}
    for r in records:
        meta = read_json(r.sample_dir / "metadata.json") if (r.sample_dir / "metadata.json").is_file() else {}
        explicit_role = str(meta.get("split_role") or "")
        if r.design_family in test_fams or explicit_role == "holdout":
            require(
                r.design_family not in train_fams and r.design_family not in val_fams,
                f"Holdout M3 family {r.design_family} leaked into train/val!",
            )
            split_of_rec[r.sample_dir] = "holdout"
        elif r.design_family in val_fams or explicit_role == "calibration":
            require(r.design_family not in train_fams, f"Calibration M3 family {r.design_family} in train!")
            split_of_rec[r.sample_dir] = "calibration"
        else:
            split_of_rec[r.sample_dir] = "development"

    pos_total = sum(1 for r in records if r.graph_targets.get("route_fail_valid") == 1.0 and r.graph_targets.get("route_fail") == 1.0)
    neg_total = sum(1 for r in records if r.graph_targets.get("route_fail_valid") == 1.0 and r.graph_targets.get("route_fail") == 0.0)

    by_model: Dict[str, Any] = {}
    for tag, ckpt_dir in checkpoints.items():
        if not (ckpt_dir / "teacher.pt").is_file():
            continue
        teacher, student = _load_model_pair(ckpt_dir, device)
        preds = _infer_records(records, teacher, student, anchors, device)

        traj_records: List[ReplayTrajectoryRecord] = []
        for row in preds:
            r: FourStageSampleRecord = row["record"]
            srole = split_of_rec[r.sample_dir]
            meta = read_json(r.sample_dir / "metadata.json") if (r.sample_dir / "metadata.json").is_file() else {}
            prof = str(meta.get("profile_id") or "baseline")
            if prof.startswith("nominal"):
                prof_norm = "baseline"
            elif prof == "baseline":
                prof_norm = "baseline"
            else:
                prof_norm = prof
            rf_valid = bool(r.graph_targets.get("route_fail_valid", 0.0) >= 0.5)
            rf_val = (1 if float(r.graph_targets.get("route_fail", 0.0)) >= 0.5 else 0) if rf_valid else None
            post_s, probe_s = _extract_post_place_wall_s(r)
            traj_records.append(
                ReplayTrajectoryRecord(
                    case_id=r.sample_id,
                    family=r.design_family,
                    platform=r.platform,
                    split=srole,
                    profile=prof_norm,
                    effective_config_key=f"{r.sample_id}:{prof}",
                    is_primary_effective_config=True,
                    route_fail_valid=rf_valid,
                    route_fail=rf_val,
                    strict_platform_qualified=True,
                    strict_signoff_pass=(r.outcome.strict_verdict.value == "strict_pass"),
                    post_place_orfs_wall_s=post_s,
                    probe_cost_s=probe_s,
                    placement_risk=row["teacher_risk"],
                    synthesis_risk=row["student_risk"],
                )
            )

        dev_cal = [x for x in traj_records if x.split in ("development", "calibration")]
        holdout = [x for x in traj_records if x.split == "holdout"]

        model_res: Dict[str, Any] = {}
        for score_field, label in (("placement_risk", "teacher_3_place"), ("synthesis_risk", "student_synth")):
            sel = select_observation_threshold(dev_cal, THRESHOLD_GRID, score_field=score_field)
            tau = sel["selected_threshold"]
            cal_rows = [x for x in traj_records if x.split == "calibration" and x.route_fail_valid]
            hold_valid = [x for x in holdout if x.route_fail_valid]
            all_valid = [x for x in traj_records if x.route_fail_valid]
            cal_auroc, cal_prauc = _binary_auroc_and_prauc(
                [getattr(x, score_field) for x in cal_rows],
                [int(x.route_fail) for x in cal_rows],
            )
            hold_auroc, hold_prauc = _binary_auroc_and_prauc(
                [getattr(x, score_field) for x in hold_valid],
                [int(x.route_fail) for x in hold_valid],
            )
            all_auroc, all_prauc = _binary_auroc_and_prauc(
                [getattr(x, score_field) for x in all_valid],
                [int(x.route_fail) for x in all_valid],
            )
            hold_metrics = evaluate_subset_metrics(holdout, threshold=tau, score_field=score_field)
            cal_metrics = evaluate_subset_metrics(
                [x for x in traj_records if x.split == "calibration"],
                threshold=tau,
                score_field=score_field,
            )
            model_res[label] = {
                "selected_policy": sel["selected_policy"],
                "selected_threshold": tau,
                "selection_reason": sel["selection_reason"],
                "eligibility": sel["eligibility"],
                "all_m3_auroc": all_auroc,
                "all_m3_pr_auc": all_prauc,
                "calibration_auroc": cal_auroc,
                "calibration_pr_auc": cal_prauc,
                "holdout_auroc": hold_auroc,
                "holdout_pr_auc": hold_prauc,
                "calibration_replay": {
                    k: cal_metrics[k]
                    for k in (
                        "clean_runs_total",
                        "failed_runs_total",
                        "false_stops_route_clean",
                        "true_failures_intercepted",
                        "verified_failure_time_saved_s",
                        "probe_overhead_s",
                        "net_stage_time_saved_s",
                    )
                },
                "holdout_replay": {
                    k: hold_metrics[k]
                    for k in (
                        "clean_runs_total",
                        "failed_runs_total",
                        "false_stops_route_clean",
                        "true_failures_intercepted",
                        "verified_failure_time_saved_s",
                        "probe_overhead_s",
                        "net_stage_time_saved_s",
                        "clean_families_total",
                        "missed_clean_families",
                        "family_clean_miss_rate_upper_bound",
                    )
                },
            }
        by_model[tag] = model_res

    split_summary: Dict[str, Dict[str, int]] = {}
    for srole in ("development", "calibration", "holdout"):
        sub = [r for r in records if split_of_rec[r.sample_dir] == srole]
        split_summary[srole] = {
            "total": len(sub),
            "distinct_families": len({r.design_family for r in sub}),
            "drt_fail_pos": sum(1 for r in sub if r.graph_targets.get("route_fail_valid") == 1.0 and r.graph_targets.get("route_fail") == 1.0),
            "drt_clean_neg": sum(1 for r in sub if r.graph_targets.get("route_fail_valid") == 1.0 and r.graph_targets.get("route_fail") == 0.0),
        }

    return {
        "total_m3_trajectories": len(records),
        "qualified_drt_fail_positives": pos_total,
        "qualified_drt_clean_negatives": neg_total,
        "split_breakdown": split_summary,
        "models": by_model,
    }


def evaluate_m4_rewrite_pools(
    m4_roots: Sequence[Path],
    checkpoints: Mapping[str, Path],
    joint_summary: Mapping[str, Any],
    anchors: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    records = discover_four_stage_samples(m4_roots, require_pdk_binding=True)
    train_sids = set(joint_summary["split_sample_ids"].get("train", []))
    val_sids = set(joint_summary["split_sample_ids"].get("val", []))
    test_sids = set(joint_summary["split_sample_ids"].get("test", []))

    pools: Dict[str, List[FourStageSampleRecord]] = defaultdict(list)
    for r in records:
        if not r.pool_group_id.startswith("unverified_singleton:"):
            pools[r.pool_group_id].append(r)

    multi_pools = {k: sorted(v, key=lambda x: x.sample_id) for k, v in pools.items() if len(v) >= 2}

    # Determine each pool's split role & area cap
    pool_meta: Dict[str, Dict[str, Any]] = {}
    ng_anchor = anchors["nangate45"]
    for pgid, cands in multi_pools.items():
        fams = {c.design_family for c in cands}
        require(len(fams) == 1, f"Pool {pgid} spans multiple families: {fams}")
        fam = next(iter(fams))
        sids = {c.sample_id for c in cands}
        if sids & test_sids:
            require(not (sids & train_sids) and not (sids & val_sids), f"Pool {pgid} split across train/test")
            split_role = "holdout"
        elif sids & (train_sids | val_sids):
            split_role = "development"
        else:
            meta0 = read_json(cands[0].sample_dir / "metadata.json") if (cands[0].sample_dir / "metadata.json").is_file() else {}
            split_role = str(meta0.get("split_role") or "holdout")

        # Look up explicit area cap from pool_binding.json or default 1.05x golden routed area
        area_cap_um2 = None
        for anc_p in (cands[0].sample_dir.parents[3] / "pool_binding.json", cands[0].sample_dir.parents[2] / "pool_binding.json"):
            if anc_p.is_file():
                bdoc = read_json(anc_p)
                area_cap_um2 = bdoc.get("routed_area_cap_um2") or bdoc.get("area_cap_um2")
                break
        if area_cap_um2 is None and ("riscv_alu" in fam or "kleine" in fam):
            area_cap_um2 = 2000.0
        if area_cap_um2 is None:
            gold_areas = [
                c.outcome.routed_stdcell_area_um2
                for c in cands
                if c.outcome.routed_stdcell_area_um2 and ("golden" in c.sample_id or "golden" in str(c.sample_dir))
            ]
            base_a = gold_areas[0] if gold_areas else min(
                (c.outcome.routed_stdcell_area_um2 for c in cands if c.outcome.routed_stdcell_area_um2),
                default=None,
            )
            if base_a is not None:
                area_cap_um2 = round(float(base_a) * 1.08, 3)

        pool_meta[pgid] = {
            "pool_group_id": pgid,
            "family": fam,
            "top_module": cands[0].top_module,
            "split": split_role,
            "num_candidates": len(cands),
            "gate_count_range": [
                min(c.node_counts.get("gate", 0) for c in cands),
                max(c.node_counts.get("gate", 0) for c in cands),
            ],
            "area_cap_um2": area_cap_um2,
        }

    holdout_pgids = [k for k, m in sorted(pool_meta.items()) if m["split"] == "holdout"]
    dev_pgids = [k for k, m in sorted(pool_meta.items()) if m["split"] != "holdout"]
    flat_holdout_recs = [c for pgid in holdout_pgids for c in multi_pools[pgid]]

    model_results: Dict[str, Any] = {}
    for tag, ckpt_dir in checkpoints.items():
        if not (ckpt_dir / "student.pt").is_file() or not flat_holdout_recs:
            continue
        teacher, student = _load_model_pair(ckpt_dir, device)
        inferred = _infer_records(flat_holdout_recs, teacher, student, anchors, device)
        by_sample = {row["record"].sample_id: row for row in inferred}

        for role_key, infl_f, wns_f, risk_f in (
            ("student_synth", "student_infl", "student_wns_fo4", "student_risk"),
            ("teacher_3_place", "teacher_infl", "teacher_wns_fo4", "teacher_risk"),
        ):
            per_pool: List[Dict[str, Any]] = []
            hits: List[float] = []
            regrets_ps: List[float] = []
            cond_regrets_ps: List[float] = []
            solvable_cnt = 0

            for pgid in holdout_pgids:
                cands = multi_pools[pgid]
                pmeta = pool_meta[pgid]
                cap_um2 = pmeta["area_cap_um2"]
                cap_ge = (float(cap_um2) / ng_anchor.inv1_area_um2) if cap_um2 is not None else None

                f_preds: List[FunnelCandidatePrediction] = []
                gts: Dict[str, CandidateGroundTruth] = {}
                for c in cands:
                    row = by_sample[c.sample_id]
                    f_preds.append(
                        FunnelCandidatePrediction(
                            candidate_id=c.sample_id,
                            rtl_hash=c.candidate_rtl_sha256,
                            mapped_wl_fingerprint=f"{c.candidate_rtl_sha256}:{c.sample_id}",
                            pred_route_risk=float(row[risk_f]),
                            pred_area_inflation_ratio=float(row[infl_f]),
                            synth_area_ge=float(row["synth_area_ge"]),
                            pred_slack_fo4=float(row[wns_f]),
                        )
                    )
                    fin_ge = (
                        float(c.outcome.routed_stdcell_area_um2) / ng_anchor.inv1_area_um2
                        if c.outcome.routed_stdcell_area_um2 is not None
                        else float("nan")
                    )
                    wns_fo4 = (
                        float(c.outcome.setup_wns_ns) / ng_anchor.fo4_delay_ns
                        if c.outcome.setup_wns_ns is not None
                        else float("nan")
                    )
                    gts[c.sample_id] = CandidateGroundTruth(
                        candidate_id=c.sample_id,
                        strict_clean=(c.outcome.strict_verdict.value == "strict_pass"),
                        final_area_ge=fin_ge,
                        verified_wns_fo4=wns_fo4,
                    )

                sel = select_distilled_funnel(
                    f_preds,
                    max_final_area_ge=cap_ge,
                    max_route_risk=0.85,
                    top_k=1,
                    on_all_infeasible="abstain",
                )
                peval = evaluate_candidate_pool_regret(sel, gts, max_final_area_ge=cap_ge)
                fo4_ps = ng_anchor.fo4_delay_ns * 1000.0
                reg_ps = round(float(peval["top1_wns_regret_fo4"]) * fo4_ps, 2) if peval["top1_wns_regret_fo4"] is not None else None
                creg_ps = (
                    round(float(peval["conditional_wns_regret_fo4"]) * fo4_ps, 2)
                    if peval["conditional_wns_regret_fo4"] is not None
                    else None
                )
                if peval["query_solvable"]:
                    solvable_cnt += 1
                    hits.append(1.0 if peval["feasible_hit"] else 0.0)
                    if reg_ps is not None:
                        regrets_ps.append(reg_ps)
                    if creg_ps is not None:
                        cond_regrets_ps.append(creg_ps)
                per_pool.append({
                    "pool_group_id": pgid,
                    "family": pmeta["family"],
                    "top_module": pmeta["top_module"],
                    "num_candidates": len(cands),
                    "area_cap_um2": cap_um2,
                    "selected_candidate": peval["top1_selected_id"],
                    "oracle_best_wns_ns": (
                        round(float(peval["oracle_best_wns_fo4"]) * ng_anchor.fo4_delay_ns, 4)
                        if peval["oracle_best_wns_fo4"] is not None
                        else None
                    ),
                    "query_solvable": peval["query_solvable"],
                    "feasible_hit": peval["feasible_hit"],
                    "top1_wns_regret_ps": reg_ps,
                    "conditional_hit_wns_regret_ps": creg_ps,
                })

            model_results[f"{tag}__{role_key}"] = {
                "holdout_pools_evaluated": len(holdout_pgids),
                "oracle_solvable_pools": solvable_cnt,
                "feasible_hit_rate": round(sum(hits) / len(hits), 5) if hits else None,
                "mean_penalized_top1_wns_regret_ps": round(sum(regrets_ps) / len(regrets_ps), 2) if regrets_ps else None,
                "mean_conditional_hit_wns_regret_ps": (
                    round(sum(cond_regrets_ps) / len(cond_regrets_ps), 2) if cond_regrets_ps else None
                ),
                "per_pool": per_pool,
            }

    return {
        "total_multi_candidate_pools": len(multi_pools),
        "development_pools_count": len(dev_pgids),
        "holdout_unseen_pools_count": len(holdout_pgids),
        "total_pooled_candidates": sum(len(v) for v in multi_pools.values()),
        "pools_inventory": [pool_meta[k] for k in sorted(pool_meta.keys())],
        "holdout_funnel_evaluation": model_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-1000", type=Path, default=REPO_ROOT / "data/raw/r2g_ng45_1000_v2")
    ap.add_argument("--joint-summary", type=Path, required=True)
    ap.add_argument("--m3-root", type=Path, action="append", required=True)
    ap.add_argument("--m4-root", type=Path, action="append", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="Format: name=/path/to/ckpt_dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.set_num_threads(4)
    device = torch.device(args.device)
    anchors = load_pdk_anchors()
    runs_dir = REPO_ROOT / "runs"

    reproof_dirs = [
        runs_dir / "ng45_signoff_reproof_v3",
        runs_dir / "ng45_signoff_reproof_v4",
        runs_dir / "ng45_signoff_reproof_v5",
    ]
    repair_dirs = [
        runs_dir / "ng45_cell_avoidance_v1",
        runs_dir / "ng45_spacing_repair_v1",
        runs_dir / "ng45_spacing_repair_v2",
        runs_dir / "ng45_spacing_repair_v3",
        runs_dir / "ng45_antenna_repair_v1",
        runs_dir / "ng45_antenna_repair_v2",
        runs_dir / "ng45_antenna_repair_v3",
        runs_dir / "ng45_hold_repair_v1",
    ]

    ckpts: Dict[str, Path] = {}
    for item in args.ckpt:
        name, p_str = item.split("=", 1)
        ckpts[name.strip()] = Path(p_str.strip()).resolve()

    joint_summary = read_json(args.joint_summary.resolve())

    report = {
        "schema": "cross_r2g.joint_m3_m4_verification.v1",
        "generated_at": utc_stamp(),
        "corpus_1000_signoff_and_repair_audit": audit_1000_corpus_signoff(
            args.dataset_1000.resolve(), reproof_dirs, repair_dirs
        ),
        "m3_stage3_early_stop_verification": evaluate_m3_early_stop(
            [p.resolve() for p in args.m3_root], ckpts, joint_summary, anchors, device
        ),
        "m4_rewrite_funnel_verification": evaluate_m4_rewrite_pools(
            [p.resolve() for p in args.m4_root], ckpts, joint_summary, anchors, device
        ),
    }
    write_json(args.out.resolve(), report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
