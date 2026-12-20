#!/usr/bin/env python3
"""Offline observation-mode calibration & Leave-One-PDK-Out (LOPO) replay (`exp03/README.md`).

Enforces all protocol invariants:
1. Requires `release_inventory.json` to have been exported BEFORE computing class balance or fitting.
2. Fits Teacher (`3_place` / `cts` graph) and Student (`post-Yosys` / `floorplan` graph) ONLY on
   `development` families (and in LOPO mode, strictly excluding the held-out PDK from both
   `development` fitting and `calibration` threshold selection).
3. Applies the `>= 3` distinct clean families & `>= 3` distinct failed families eligibility gate
   on `development ∪ calibration` (with both classes in `calibration`) before scanning
   `risk_thresholds`.
4. Evaluates `placement_risk` (Teacher), `synthesis_risk` (Student), and `continue-all` on
   `holdout` (revealed once after selection), reporting nominal (`baseline`) and `stress` cohorts
   separately, strict-pass false stops separately on qualified platforms, net stage time saved
   after subtracting graph extraction + model inference cost, and the exact one-sided 95%
   Clopper-Pearson upper bound on family-level clean miss rate (keeping all platform groups in
   `observation_mode`).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

REPO_ROOT = Path(__file__).resolve().parents[2]
MATRIX_PATH = Path(__file__).with_name("matrix.v1.json")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import torch
from torch.utils.data import DataLoader, Subset

torch.set_num_threads(4)

from cross_r2g.data import (
    FourStageSampleRecord,
    PairedStageDataset,
    collate_paired_stages,
    discover_four_stage_samples,
    parse_reports_directory,
)
from cross_r2g.models import (
    build_teacher_student_pair,
    compute_distillation_loss,
    compute_supervised_loss,
)
from cross_r2g.triage import (
    ReplayTrajectoryRecord,
    evaluate_replay_with_profile_breakdown,
    select_observation_threshold,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _fit_and_score_models(
    shared_ds: PairedStageDataset,
    train_indices: Sequence[int],
    eval_records: Sequence[FourStageSampleRecord],
    *,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1.5e-3,
    seed: int = 17,
) -> Dict[str, Tuple[float, float, float]]:
    """Fit Teacher (`3_place`) and Student (`floorplan`) strictly on `train_indices` and score `shared_ds`."""
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_cfg = {
        "hidden_dim": 64,
        "num_layers": 3,
        "dropout": 0.1,
        "use_film": True,
        "image_in_channels": 0,
    }
    teacher, student = build_teacher_student_pair(model_cfg)
    teacher.to(device)
    student.to(device)

    if train_indices:
        train_sub = Subset(shared_ds, list(train_indices))
        train_loader = DataLoader(
            train_sub,
            batch_size=min(batch_size, len(train_sub)),
            shuffle=True,
            collate_fn=collate_paired_stages,
        )
        opt_t = torch.optim.AdamW(teacher.parameters(), lr=lr, weight_decay=1e-4)
        opt_s = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)

        teacher.train()
        for _ in range(epochs):
            for batch in train_loader:
                b_dev = batch.to(device)
                opt_t.zero_grad()
                out_t = teacher(b_dev.teacher)
                loss_t, _ = compute_supervised_loss(
                    out_t,
                    b_dev.teacher,
                    pool_group_ids=b_dev.pool_group_ids,
                )
                if torch.isfinite(loss_t) and loss_t.requires_grad:
                    loss_t.backward()
                    torch.nn.utils.clip_grad_norm_(teacher.parameters(), 2.0)
                    opt_t.step()

        teacher.eval()
        student.train()
        for _ in range(epochs):
            for batch in train_loader:
                b_dev = batch.to(device)
                opt_s.zero_grad()
                with torch.no_grad():
                    out_t = teacher(b_dev.teacher)
                out_s = student(b_dev.student)
                loss_s, _ = compute_distillation_loss(
                    out_s,
                    out_t,
                    b_dev.student,
                    pool_group_ids=b_dev.pool_group_ids,
                )
                if torch.isfinite(loss_s) and loss_s.requires_grad:
                    loss_s.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                    opt_s.step()

    teacher.eval()
    student.eval()
    scores: Dict[str, Tuple[float, float, float]] = {}
    if not eval_records:
        return scores

    eval_loader = DataLoader(shared_ds, batch_size=1, shuffle=False, collate_fn=collate_paired_stages)
    with torch.no_grad():
        for rec, batch in zip(eval_records, eval_loader):
            t0 = time.perf_counter()
            b_dev = batch.to(device)
            out_t = teacher(b_dev.teacher)
            out_s = student(b_dev.student)
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_s = round(time.perf_counter() - t0, 6)
            p_place = float(out_t.route_risk_prob.reshape(-1)[0].detach().cpu().item())
            p_synth = float(out_s.route_risk_prob.reshape(-1)[0].detach().cpu().item())
            cid = rec.sample_id.split(":", 1)[-1]
            scores[cid] = (p_place, p_synth, infer_s)
    return scores


def _assemble_replay_records(
    inv_cases: Sequence[Mapping[str, Any]],
    scores_by_case_id: Mapping[str, Tuple[float, float, float]],
) -> List[ReplayTrajectoryRecord]:
    out: List[ReplayTrajectoryRecord] = []
    for c in inv_cases:
        cid = str(c["case_id"])
        targs = c.get("training_targets", {})
        rf_valid = float(targs.get("route_fail_valid", 0.0)) > 0.5
        rf_val = (1 if float(targs.get("route_fail", 0.0)) > 0.5 else 0) if rf_valid else None
        strict_qual = bool(c.get("strict_platform_qualified", False))
        strict_pass = bool(strict_qual and float(targs.get("strict_signoff_pass", 0.0)) > 0.5)

        wc = c.get("wall_clock_s", {})
        post_place_s = float(wc.get("post_place_orfs_wall_s", 0.0))
        cutoff_s = float(wc.get("cutoff_export_s", 0.0))

        if cid in scores_by_case_id:
            p_place, p_synth, infer_s = scores_by_case_id[cid]
        else:
            p_place, p_synth, infer_s = float("nan"), float("nan"), 0.0

        out.append(
            ReplayTrajectoryRecord(
                case_id=cid,
                family=str(c["family"]),
                platform=str(c["platform"]).lower(),
                split=str(c["split"]),
                profile=str(c["profile"]),
                effective_config_key=str(c["effective_config_key"]),
                is_primary_effective_config=bool(c.get("is_primary_effective_config", True)),
                route_fail_valid=rf_valid,
                route_fail=rf_val,
                strict_platform_qualified=strict_qual,
                strict_signoff_pass=strict_pass,
                post_place_orfs_wall_s=post_place_s,
                probe_cost_s=cutoff_s + infer_s,
                placement_risk=p_place,
                synthesis_risk=p_synth,
            )
        )
    return out


def _summarize_class_balance(inv_cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_split: Dict[str, Counter[str]] = {}
    by_platform: Dict[str, Counter[str]] = {}
    by_cohort: Dict[str, Counter[str]] = {"nominal_baseline": Counter(), "stress": Counter()}

    for c in inv_cases:
        targs = c.get("training_targets", {})
        if float(targs.get("route_fail_valid", 0.0)) <= 0.5:
            lbl = "masked"
        elif float(targs.get("route_fail", 0.0)) > 0.5:
            lbl = "route_fail_1"
        else:
            lbl = "route_clean_0"

        sp = str(c["split"])
        pl = str(c["platform"]).lower()
        coh = "nominal_baseline" if c["profile"] == "baseline" else "stress"
        by_split.setdefault(sp, Counter())[lbl] += 1
        by_platform.setdefault(pl, Counter())[lbl] += 1
        by_cohort[coh][lbl] += 1

    return {
        "by_split": {k: dict(v) for k, v in sorted(by_split.items())},
        "by_platform": {k: dict(v) for k, v in sorted(by_platform.items())},
        "by_cohort": {k: dict(v) for k, v in by_cohort.items()},
    }


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"Missing required artifact file on disk: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_release_inventory_digests(
    plan_dir: Path,
    inv_path: Path | None = None,
    matrix_path: Path | None = None,
) -> Dict[str, Any]:
    """Verify `release_inventory.json` digest, full `plan.json` case-set/family/split parity, and all artifact hashes."""
    resolved_inv = (inv_path or (plan_dir / "release_inventory.json")).resolve()
    if not resolved_inv.is_file():
        raise FileNotFoundError(
            f"Missing {resolved_inv}: export release inventory BEFORE computing class balance or fitting!"
        )
    inv_sha = _sha256_file(resolved_inv)
    inv_doc = json.loads(resolved_inv.read_text(encoding="utf-8"))
    if inv_doc.get("exported_before_class_balance_and_fitting") is not True:
        raise ValueError("release_inventory.json lacks pre-fitting provenance stamp!")

    plan_path = (plan_dir / "plan.json").resolve()
    if not plan_path.is_file():
        raise FileNotFoundError(f"Missing frozen plan.json required to verify case-set & split parity: {plan_path}")
    plan_sha = _sha256_file(plan_path)
    plan_doc = json.loads(plan_path.read_text(encoding="utf-8"))

    if inv_doc.get("matrix_sha256") != plan_doc.get("matrix_sha256"):
        raise ValueError(
            f"matrix_sha256 mismatch between release_inventory ({inv_doc.get('matrix_sha256')}) "
            f"and plan.json ({plan_doc.get('matrix_sha256')})"
        )
    if inv_doc.get("floorplan_hook_sha256") != plan_doc.get("floorplan_hook_sha256"):
        raise ValueError(
            f"floorplan_hook_sha256 mismatch between release_inventory ({inv_doc.get('floorplan_hook_sha256')}) "
            f"and plan.json ({plan_doc.get('floorplan_hook_sha256')})"
        )

    plan_cases_all = plan_doc.get("cases")
    if not isinstance(plan_cases_all, list) or not plan_cases_all:
        raise ValueError(f"plan.json contains no cases: {plan_path}")
    plan_sampling_rows = [r for r in plan_cases_all if str(r.get("role", "")) == "sampling"]
    if not plan_sampling_rows:
        raise ValueError(f"plan.json contains zero sampling cases: {plan_path}")
    plan_sampling_ids = [str(r["case_id"]) for r in plan_sampling_rows]
    if len(plan_sampling_ids) != len(set(plan_sampling_ids)):
        raise ValueError("Duplicate sampling case_id in plan.json!")
    plan_row_by_id: Dict[str, Mapping[str, Any]] = {str(r["case_id"]): r for r in plan_sampling_rows}

    # When `matrix_path` is supplied, also bind `plan.json` directly to the hashed matrix specification!
    if matrix_path is not None:
        resolved_mat = matrix_path.resolve()
        mat_sha = _sha256_file(resolved_mat)
        if mat_sha != str(plan_doc.get("matrix_sha256", "")).lower():
            raise ValueError(
                f"Matrix file {resolved_mat} SHA256 ({mat_sha}) disagrees with plan.json ({plan_doc.get('matrix_sha256')})"
            )
        hook_p = resolved_mat.with_name("min_pdn_core.tcl")
        if _sha256_file(hook_p) != str(plan_doc.get("floorplan_hook_sha256", "")).lower():
            raise ValueError("min_pdn_core.tcl SHA256 disagrees with plan.json floorplan_hook_sha256")
        mat_doc = json.loads(resolved_mat.read_text(encoding="utf-8"))
        mat_fam_splits: Dict[str, str] = {}
        non_infra_designs: List[Mapping[str, Any]] = []
        for d in mat_doc.get("designs", []):
            fam_d, sp_d = str(d["family"]), str(d["split"])
            if mat_fam_splits.setdefault(fam_d, sp_d) != sp_d:
                raise ValueError(f"Matrix family {fam_d!r} crosses splits!")
            if sp_d != "infrastructure":
                non_infra_designs.append(d)
        expected_rows = {}
        case_prefix = mat_doc.get("case_prefix", "s3v1")
        for design in non_infra_designs:
            slug = str(design.get("slug") or design["top"]).lower()
            for platform in mat_doc["platforms"]:
                for profile in mat_doc["profiles"]:
                    cid = f"{case_prefix}__{platform}__{slug}__{profile['id']}"
                    if cid in expected_rows:
                        raise ValueError(f"Duplicate sampling case_id in matrix: {cid}")
                    expected_rows[cid] = {
                        **design,
                        "platform": platform,
                        "profile": profile["id"],
                        "core_utilization_pct": profile["core_utilization_pct"],
                    }
        if set(plan_sampling_ids) != expected_rows.keys():
            missing = sorted(expected_rows.keys() - set(plan_sampling_ids))
            unexpected = sorted(set(plan_sampling_ids) - expected_rows.keys())
            raise ValueError(
                "plan.json sampling case set disagrees with matrix: "
                f"missing={missing[:10]}, unexpected={unexpected[:10]}"
            )
        matrix_fields = (
            "source", "top", "clock_port", "rtl_sha256", "family", "split", "platform", "profile", "core_utilization_pct"
        )
        for r in plan_sampling_rows:
            cid = str(r["case_id"])
            expected = expected_rows[cid]
            for key in matrix_fields:
                if r.get(key) != expected[key]:
                    raise ValueError(
                        f"plan.json case {cid} {key} disagrees with matrix: {r.get(key)!r} != {expected[key]!r}"
                    )

    inv_cases = inv_doc.get("cases")
    if not isinstance(inv_cases, list) or not inv_cases:
        raise ValueError("release_inventory.json contains no cases!")

    inv_ids = [str(c["case_id"]) for c in inv_cases]
    if len(inv_ids) != len(set(inv_ids)):
        raise ValueError("Duplicate case_id in release_inventory.json!")
    expected_id_set = set(plan_row_by_id.keys())
    actual_id_set = set(inv_ids)
    if (
        actual_id_set != expected_id_set
        or len(inv_cases) != len(plan_sampling_rows)
        or inv_doc.get("planned_sampling_cases") not in (None, len(plan_sampling_rows))
        or inv_doc.get("executed_sampling_cases") not in (None, len(plan_sampling_rows))
    ):
        missing_ids = sorted(expected_id_set - actual_id_set)
        extra_ids = sorted(actual_id_set - expected_id_set)
        raise ValueError(
            f"Release inventory case set mismatch against plan.json "
            f"(expected {len(plan_sampling_rows)}, got {len(inv_cases)}): "
            f"missing={missing_ids[:10]}, unexpected={extra_ids[:10]}"
        )

    inv_family_splits: Dict[str, str] = {}
    counts = {
        "cases": 0,
        "pre_cutoff_failed_cases": 0,
        "sdc_files": 0,
        "config_mk_files": 0,
        "mapped_netlists": 0,
        "pdk_bindings": 0,
        "stage_graphs": 0,
        "report_jsons": 0,
    }
    for c in inv_cases:
        cid = str(c["case_id"])
        prow = plan_row_by_id[cid]
        counts["cases"] += 1

        # Strict per-case assignment & provenance parity against frozen `plan.json`
        if str(c.get("role", "")) != "sampling":
            raise ValueError(f"Non-sampling role {c.get('role')!r} in release_inventory on {cid}")
        for exact_key in ("family", "split", "profile", "top"):
            if str(c.get(exact_key, "")) != str(prow.get(exact_key, "")):
                raise ValueError(
                    f"Case {cid} {exact_key!r} mismatch: release_inventory={c.get(exact_key)!r} "
                    f"vs plan.json={prow.get(exact_key)!r}"
                )
        if str(c.get("platform", "")).lower() != str(prow.get("platform", "")).lower():
            raise ValueError(
                f"Case {cid} platform mismatch: release_inventory={c.get('platform')!r} "
                f"vs plan.json={prow.get('platform')!r}"
            )
        for hex_key in ("rtl_sha256", "sdc_sha256", "config_mk_sha256"):
            if str(c.get(hex_key, "")).lower() != str(prow.get(hex_key, "")).lower():
                raise ValueError(
                    f"Case {cid} {hex_key} mismatch: release_inventory={c.get(hex_key)!r} "
                    f"vs plan.json={prow.get(hex_key)!r}"
                )
        fam_c, sp_c = str(c["family"]), str(c["split"])
        if inv_family_splits.setdefault(fam_c, sp_c) != sp_c:
            raise ValueError(f"Family {fam_c!r} crosses splits inside release_inventory.json!")

        if bool(c.get("pre_cutoff_failed", False)):
            counts["pre_cutoff_failed_cases"] += 1
            if _sha256_file(plan_dir / str(prow["sdc"])) != str(c["sdc_sha256"]).lower():
                raise ValueError(f"SDC SHA256 mismatch on pre-cutoff failed case {cid}")
            counts["sdc_files"] += 1
            if _sha256_file(plan_dir / str(prow["config_mk"])) != str(c["config_mk_sha256"]).lower():
                raise ValueError(f"config.mk SHA256 mismatch on pre-cutoff failed case {cid}")
            counts["config_mk_files"] += 1
            continue

        if prow.get("period_ps") is not None and c.get("period_ps") is not None:
            if int(c["period_ps"]) != int(prow["period_ps"]):
                raise ValueError(f"period_ps mismatch on {cid}: {c['period_ps']} != {prow['period_ps']}")
        if prow.get("core_utilization_pct") is not None and c.get("core_utilization_target_pct") is not None:
            if int(c["core_utilization_target_pct"]) != int(prow["core_utilization_pct"]):
                raise ValueError(
                    f"core_utilization mismatch on {cid}: {c['core_utilization_target_pct']} != {prow['core_utilization_pct']}"
                )

        sample_dir = plan_dir / str(c["sample_dir"])
        run_dir = plan_dir / str(c["run_dir"])
        if not sample_dir.is_dir():
            raise ValueError(f"Missing sample_dir on disk for {cid}: {sample_dir}")
        if not run_dir.is_dir():
            raise ValueError(f"Missing run_dir on disk for {cid}: {run_dir}")
        if run_dir.name != str(c.get("run_id", "")):
            raise ValueError(f"run_id mismatch for {cid}: expected {c.get('run_id')!r}, dir is {run_dir.name!r}")

        sample_meta_p = sample_dir / "metadata.json"
        if sample_meta_p.is_file():
            smeta = json.loads(sample_meta_p.read_text(encoding="utf-8"))
            s_fam = str(smeta.get("design_family") or "").strip()
            if s_fam and s_fam != fam_c:
                raise ValueError(f"Sample metadata.json design_family ({s_fam!r}) != plan family ({fam_c!r}) on {cid}")

        if cid in plan_row_by_id and "sdc" in plan_row_by_id[cid]:
            sdc_p = plan_dir / str(plan_row_by_id[cid]["sdc"])
        elif (plan_dir / cid / "constraints" / "constraint.sdc").is_file():
            sdc_p = plan_dir / cid / "constraints" / "constraint.sdc"
        else:
            sdc_p = sample_dir / "constraints" / "constraint.sdc"
        if _sha256_file(sdc_p) != str(c["sdc_sha256"]).lower():
            raise ValueError(f"SDC SHA256 mismatch on {cid}: {sdc_p}")
        counts["sdc_files"] += 1

        if cid in plan_row_by_id and "config_mk" in plan_row_by_id[cid]:
            cfg_p = plan_dir / str(plan_row_by_id[cid]["config_mk"])
        elif (plan_dir / cid / "constraints" / "config.mk").is_file():
            cfg_p = plan_dir / cid / "constraints" / "config.mk"
        else:
            cfg_p = sample_dir / "constraints" / "config.mk"
        if _sha256_file(cfg_p) != str(c["config_mk_sha256"]).lower():
            raise ValueError(f"config.mk SHA256 mismatch on {cid}: {cfg_p}")
        counts["config_mk_files"] += 1

        netlist_p = run_dir / "results" / "1_2_yosys.v"
        if _sha256_file(netlist_p) != str(c["mapped_netlist_sha256"]).lower():
            raise ValueError(f"mapped_netlist_sha256 mismatch on {cid}: {netlist_p}")
        counts["mapped_netlists"] += 1

        pdk_bind_p = sample_dir / "pdk_binding.json"
        exp_pdk_sha = str((c.get("collateral_hashes") or {}).get("pdk_binding_sha256", "")).lower()
        if not exp_pdk_sha or _sha256_file(pdk_bind_p) != exp_pdk_sha:
            raise ValueError(f"pdk_binding_sha256 mismatch on {cid}: {pdk_bind_p}")
        counts["pdk_bindings"] += 1

        ghashes = c.get("graph_hashes")
        if not isinstance(ghashes, dict) or not {"floorplan", "cts"}.issubset(ghashes.keys()):
            raise ValueError(f"Missing floorplan/cts graph_hashes on {cid}")
        for stg, exp_gsha in sorted(ghashes.items()):
            gpt = sample_dir / "stages" / str(stg) / "heterograph.pt"
            if _sha256_file(gpt) != str(exp_gsha).lower():
                raise ValueError(f"Stage graph SHA256 mismatch on {cid}[{stg}]: {gpt}")
            counts["stage_graphs"] += 1

        rhashes = c.get("report_hashes")
        if not isinstance(rhashes, dict) or not {"ppa.json", "route.json"}.issubset(rhashes.keys()):
            raise ValueError(f"Missing required report_hashes on {cid}")
        rdir = sample_dir / "reports"
        disk_rnames = sorted(p.name for p in rdir.glob("*.json"))
        if disk_rnames != sorted(str(k) for k in rhashes.keys()):
            raise ValueError(
                f"Report file set mismatch on {cid}: inventory={sorted(rhashes.keys())} vs disk={disk_rnames}"
            )
        for rname, exp_rsha in sorted(rhashes.items()):
            rp = rdir / str(rname)
            if _sha256_file(rp) != str(exp_rsha).lower():
                raise ValueError(f"Report SHA256 mismatch on {cid}/{rname}: {rp}")
            counts["report_jsons"] += 1

        # Re-verify DRT training targets directly from on-disk reports + run_dir evidence
        live_targets = parse_reports_directory(rdir, run_dir=run_dir).to_training_targets()
        inv_targets = c.get("training_targets") or {}
        if (float(live_targets.get("route_fail_valid", 0.0)) > 0.5) != (
            float(inv_targets.get("route_fail_valid", 0.0)) > 0.5
        ) or (float(live_targets.get("route_fail", 0.0)) > 0.5) != (
            float(inv_targets.get("route_fail", 0.0)) > 0.5
        ):
            raise ValueError(
                f"Training target mismatch between release_inventory and live report verification on {cid}: "
                f"inventory={inv_targets} vs live={live_targets}"
            )

    return {
        "release_inventory_path": str(resolved_inv),
        "release_inventory_sha256": inv_sha,
        "plan_json_path": str(plan_path),
        "plan_json_sha256": plan_sha,
        "release_inventory_sha256_verified": True,
        "plan_case_set_and_splits_verified": True,
        "verified_artifact_digest_counts": counts,
    }


def run_evaluation(
    plan_dir: Path,
    epochs: int = 25,
    seed: int = 17,
    matrix_path: Path | None = None,
) -> Dict[str, Any]:
    resolved_matrix = (matrix_path or MATRIX_PATH).resolve()
    inv_path = plan_dir / "release_inventory.json"
    inv_verification = verify_release_inventory_digests(plan_dir, inv_path, matrix_path=resolved_matrix)
    inv_doc = json.loads(inv_path.read_text(encoding="utf-8"))

    matrix = json.loads(resolved_matrix.read_text(encoding="utf-8"))
    cal_cfg = matrix["calibration"]
    thresholds: List[float] = [float(t) for t in cal_cfg["risk_thresholds"]]
    min_clean_fams = int(cal_cfg["min_distinct_clean_families"])
    min_fail_fams = int(cal_cfg["min_distinct_failed_families"])
    max_miss_rate = float(cal_cfg["max_missed_clean_family_rate"])
    conf_level = float(cal_cfg["one_sided_confidence"])

    inv_cases: List[Dict[str, Any]] = list(inv_doc["cases"])
    case_by_id: Dict[str, Dict[str, Any]] = {str(c["case_id"]): c for c in inv_cases}

    # Discover sample graph bundles ONLY among the planned sampling directories
    expected_graph_cids = {
        str(c["case_id"]) for c in inv_cases if not bool(c.get("pre_cutoff_failed", False))
    }
    sample_roots = [
        plan_dir / str(c["sample_dir"])
        for c in inv_cases
        if not bool(c.get("pre_cutoff_failed", False))
    ]
    all_graph_recs = discover_four_stage_samples(sample_roots, require_pdk_binding=True)
    rec_by_case_id: Dict[str, FourStageSampleRecord] = {}
    for gr in all_graph_recs:
        cid = gr.sample_id.split(":", 1)[-1]
        if cid in case_by_id:
            if gr.design_family != str(case_by_id[cid]["family"]):
                raise ValueError(
                    f"Discovered graph family ({gr.design_family!r}) != inventory family "
                    f"({case_by_id[cid]['family']!r}) on {cid}"
                )
            rec_by_case_id[cid] = gr
    if set(rec_by_case_id.keys()) != expected_graph_cids:
        raise ValueError(
            f"Discovered graph sample set mismatch: missing={sorted(expected_graph_cids - set(rec_by_case_id.keys()))}"
        )

    # 1. Class-balance accounting (computed strictly AFTER `release_inventory.json` exists)
    class_balance = _summarize_class_balance(inv_cases)

    # 2. Pre-load and verify all 150 paired graphs & PDK bindings ONCE in memory
    ordered_cids = sorted(rec_by_case_id)
    all_eval_recs = [rec_by_case_id[cid] for cid in ordered_cids]
    shared_ds = PairedStageDataset(all_eval_recs, require_pdk_binding=True, cache_in_memory=True)
    print(f"[calibration] Pre-loading and verifying {len(shared_ds)} paired stage graphs...", flush=True)
    for idx in range(len(shared_ds)):
        _ = shared_ds[idx]
    print("[calibration] All paired graphs & PDK bindings verified.", flush=True)

    # Pooled Five-PDK Observation-Mode Fit (`development` ONLY) -> Calibrate -> Reveal `holdout` ONCE
    dev_indices_pooled = [
        i
        for i, cid in enumerate(ordered_cids)
        if case_by_id[cid]["split"] == "development"
    ]
    dev_recs_pooled = [all_eval_recs[i] for i in dev_indices_pooled]
    print("[calibration] Fitting pooled five-PDK Teacher/Student on development split...", flush=True)
    pooled_scores = _fit_and_score_models(
        shared_ds, dev_indices_pooled, all_eval_recs, epochs=epochs, seed=seed
    )
    pooled_trajs = _assemble_replay_records(inv_cases, pooled_scores)

    dev_cal_pooled = [r for r in pooled_trajs if r.split in ("development", "calibration")]
    holdout_pooled = [r for r in pooled_trajs if r.split == "holdout"]

    sel_place_pooled = select_observation_threshold(
        dev_cal_pooled,
        thresholds,
        score_field="placement_risk",
        min_distinct_clean_families=min_clean_fams,
        min_distinct_failed_families=min_fail_fams,
        max_missed_clean_family_rate=max_miss_rate,
        one_sided_confidence=conf_level,
    )
    sel_synth_pooled = select_observation_threshold(
        dev_cal_pooled,
        thresholds,
        score_field="synthesis_risk",
        min_distinct_clean_families=min_clean_fams,
        min_distinct_failed_families=min_fail_fams,
        max_missed_clean_family_rate=max_miss_rate,
        one_sided_confidence=conf_level,
    )

    pooled_holdout_eval = {
        "placement_risk_policy": evaluate_replay_with_profile_breakdown(
            holdout_pooled,
            threshold=sel_place_pooled["selected_threshold"],
            score_field="placement_risk",
            max_missed_clean_family_rate=max_miss_rate,
            one_sided_confidence=conf_level,
        ),
        "synthesis_only_risk_policy": evaluate_replay_with_profile_breakdown(
            holdout_pooled,
            threshold=sel_synth_pooled["selected_threshold"],
            score_field="synthesis_risk",
            max_missed_clean_family_rate=max_miss_rate,
            one_sided_confidence=conf_level,
        ),
        "continue_all_baseline": evaluate_replay_with_profile_breakdown(
            holdout_pooled,
            threshold=None,
            score_field="placement_risk",
            max_missed_clean_family_rate=max_miss_rate,
            one_sided_confidence=conf_level,
        ),
    }

    # 3. Five-Fold Leave-One-PDK-Out (LOPO): held-out PDK excluded from BOTH fitting AND calibration!
    platforms = list(matrix["platforms"].keys())
    lopo_folds: Dict[str, Any] = {}
    for target_pdk in platforms:
        src_dev_indices = [
            i
            for i, cid in enumerate(ordered_cids)
            if case_by_id[cid]["split"] == "development"
            and str(case_by_id[cid]["platform"]).lower() != target_pdk
        ]
        src_dev_recs = [all_eval_recs[i] for i in src_dev_indices]
        print(f"[calibration] Fitting LOPO fold (held-out PDK={target_pdk})...", flush=True)
        fold_scores = _fit_and_score_models(
            shared_ds, src_dev_indices, all_eval_recs, epochs=epochs, seed=seed
        )
        fold_trajs = _assemble_replay_records(inv_cases, fold_scores)

        src_dev_cal = [
            r
            for r in fold_trajs
            if r.split in ("development", "calibration") and r.platform != target_pdk
        ]
        tgt_holdout = [
            r for r in fold_trajs if r.platform == target_pdk and r.split == "holdout"
        ]
        tgt_all_splits = [r for r in fold_trajs if r.platform == target_pdk]

        sel_place_lopo = select_observation_threshold(
            src_dev_cal,
            thresholds,
            score_field="placement_risk",
            min_distinct_clean_families=min_clean_fams,
            min_distinct_failed_families=min_fail_fams,
            max_missed_clean_family_rate=max_miss_rate,
            one_sided_confidence=conf_level,
        )
        sel_synth_lopo = select_observation_threshold(
            src_dev_cal,
            thresholds,
            score_field="synthesis_risk",
            min_distinct_clean_families=min_clean_fams,
            min_distinct_failed_families=min_fail_fams,
            max_missed_clean_family_rate=max_miss_rate,
            one_sided_confidence=conf_level,
        )

        lopo_folds[target_pdk] = {
            "target_platform": target_pdk,
            "source_platforms": [p for p in platforms if p != target_pdk],
            "source_dev_samples": len(src_dev_recs),
            "placement_selection": sel_place_lopo,
            "synthesis_selection": sel_synth_lopo,
            "target_holdout_unseen_design_unseen_pdk": {
                "placement_risk_policy": evaluate_replay_with_profile_breakdown(
                    tgt_holdout,
                    threshold=sel_place_lopo["selected_threshold"],
                    score_field="placement_risk",
                    max_missed_clean_family_rate=max_miss_rate,
                    one_sided_confidence=conf_level,
                ),
                "synthesis_only_risk_policy": evaluate_replay_with_profile_breakdown(
                    tgt_holdout,
                    threshold=sel_synth_lopo["selected_threshold"],
                    score_field="synthesis_risk",
                    max_missed_clean_family_rate=max_miss_rate,
                    one_sided_confidence=conf_level,
                ),
                "continue_all_baseline": evaluate_replay_with_profile_breakdown(
                    tgt_holdout,
                    threshold=None,
                    score_field="placement_risk",
                    max_missed_clean_family_rate=max_miss_rate,
                    one_sided_confidence=conf_level,
                ),
            },
            "target_all_families_unseen_pdk_diagnostic": {
                "placement_risk_policy": evaluate_replay_with_profile_breakdown(
                    tgt_all_splits,
                    threshold=sel_place_lopo["selected_threshold"],
                    score_field="placement_risk",
                    max_missed_clean_family_rate=max_miss_rate,
                    one_sided_confidence=conf_level,
                ),
                "synthesis_only_risk_policy": evaluate_replay_with_profile_breakdown(
                    tgt_all_splits,
                    threshold=sel_synth_lopo["selected_threshold"],
                    score_field="synthesis_risk",
                    max_missed_clean_family_rate=max_miss_rate,
                    one_sided_confidence=conf_level,
                ),
            },
        }

    report = {
        "schema": "cross_r2g.stage3_calibration_replay_report.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "operating_mode": "observation_mode",
        "deployment_note": (
            "All platform groups remain in observation_mode. Active early stopping requires "
            "a one-sided 95% Clopper-Pearson upper bound <= 0.05 on family-level clean miss rate "
            "(>= 59 independent clean audit families with 0 misses)."
        ),
        "release_inventory_sha256": inv_verification["release_inventory_sha256"],
        "release_inventory_sha256_verified": bool(inv_verification["release_inventory_sha256_verified"]),
        "release_inventory_verification": inv_verification,
        "planned_sampling_cases": inv_doc["planned_sampling_cases"],
        "unique_effective_configurations": inv_doc["unique_effective_configurations"],
        "duplicate_effective_configurations": inv_doc["duplicate_effective_configurations"],
        "class_balance": class_balance,
        "pooled_five_pdk_replay": {
            "development_fit_samples": len(dev_recs_pooled),
            "placement_threshold_selection": sel_place_pooled,
            "synthesis_threshold_selection": sel_synth_pooled,
            "holdout_evaluation": pooled_holdout_eval,
            "full_cohort_observation_summary": evaluate_replay_with_profile_breakdown(
                pooled_trajs,
                threshold=sel_place_pooled["selected_threshold"],
                score_field="placement_risk",
                max_missed_clean_family_rate=max_miss_rate,
                one_sided_confidence=conf_level,
            ),
        },
        "leave_one_pdk_out_replay": lopo_folds,
        "per_case_scores": [
            {
                "case_id": r.case_id,
                "family": r.family,
                "platform": r.platform,
                "split": r.split,
                "profile": r.profile,
                "is_primary_effective_config": r.is_primary_effective_config,
                "route_fail_valid": r.route_fail_valid,
                "route_fail": r.route_fail,
                "strict_signoff_pass": r.strict_signoff_pass,
                "placement_risk": round(r.placement_risk, 6) if r.placement_risk == r.placement_risk else None,
                "synthesis_risk": round(r.synthesis_risk, 6) if r.synthesis_risk == r.synthesis_risk else None,
                "post_place_orfs_wall_s": r.post_place_orfs_wall_s,
                "probe_cost_s": round(r.probe_cost_s, 4),
            }
            for r in pooled_trajs
        ],
    }
    out_path = plan_dir / "calibration_replay_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report_path": str(out_path),
                "operating_mode": report["operating_mode"],
                "class_balance_by_split": class_balance["by_split"],
                "pooled_selected_placement_policy": sel_place_pooled["selected_policy"],
                "pooled_selected_synthesis_policy": sel_synth_pooled["selected_policy"],
            },
            indent=2,
        )
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-dir", required=True, type=Path)
    parser.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    run_evaluation(
        args.plan_dir.resolve(),
        epochs=args.epochs,
        seed=args.seed,
        matrix_path=args.matrix.resolve(),
    )


if __name__ == "__main__":
    main()
