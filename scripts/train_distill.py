#!/usr/bin/env python3
"""Train and evaluate Cross-PDK Teacher (`cts`) -> Student (`floorplan`) HeteroGNN distillation."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import torch
from torch.utils.data import DataLoader

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, utc_stamp, write_json
from cross_r2g.data import (
    CrossPDKTransferRegime,
    PairedStageDataset,
    collate_paired_stages,
    discover_four_stage_samples,
    split_by_design_family,
    split_leave_one_pdk_out,
)
from cross_r2g.models import (
    AllInfeasiblePolicy,
    CandidateGroundTruth,
    FunnelCandidatePrediction,
    StageHeteroModel,
    build_teacher_student_pair,
    compute_distillation_loss,
    compute_supervised_loss,
    evaluate_candidate_pool_regret,
    select_distilled_funnel,
)
from cross_r2g.pdk import load_pdk_anchors

SPEARMAN_MIN_SAMPLES = 5


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rankdata(vals: Sequence[float]) -> List[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman_rho(xs: Sequence[float], ys: Sequence[float], *, min_n: int = SPEARMAN_MIN_SAMPLES) -> float | None:
    """Return Spearman rank correlation only when `len(xs) >= min_n` (suppressing trivial N=2 +/-1.0 noise)."""
    if len(xs) < min_n or len(xs) != len(ys):
        return None
    rx = _rankdata(xs)
    ry = _rankdata(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    denom = math.sqrt(vx * vy)
    return round(cov / denom, 5) if denom > 1e-12 else 0.0


@torch.no_grad()
def evaluate_stage_model(
    model: StageHeteroModel,
    loader: DataLoader,
    *,
    role: str,
    device: torch.device,
    teacher_for_cos: StageHeteroModel | None = None,
    funnel_cfg: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    model.eval()
    if teacher_for_cos is not None:
        teacher_for_cos.eval()

    fcfg = dict(funnel_cfg or {})
    max_route_risk = float(fcfg.get("max_route_risk", 0.35))
    raw_max_infl = fcfg.get("max_area_inflation_ratio", 1.25)
    max_infl_ratio = float(raw_max_infl) if raw_max_infl is not None else None
    top_k = int(fcfg.get("top_k", 1))
    on_all_inf = fcfg.get("on_all_infeasible", AllInfeasiblePolicy.KEEP_PARENT_NO_OP.value)

    pred_infl: List[float] = []
    true_infl: List[float] = []
    pred_wns: List[float] = []
    true_wns: List[float] = []
    pred_p95: List[float] = []
    true_p95: List[float] = []

    pool_preds: Dict[str, List[FunnelCandidatePrediction]] = defaultdict(list)
    pool_gts: Dict[str, Dict[str, CandidateGroundTruth]] = defaultdict(dict)

    gate_abs_err = 0.0
    gate_cnt = 0
    net_wl_abs_err = 0.0
    net_wl_cnt = 0
    pin_abs_err = 0.0
    pin_cnt = 0
    cos_sims: List[float] = []
    num_graphs_total = 0

    for batch in loader:
        batch = batch.to(device)
        g = batch.teacher if role == "teacher" else batch.student
        out = model(g)
        num_graphs_total += batch.batch_size

        gm = g["gate"].y_mask[:, 0]
        if gm.any():
            gate_abs_err += float((out.gate_congestion[gm, 0] - g["gate"].y_target[gm, 0]).abs().sum().item())
            gate_cnt += int(gm.sum().item())

        nm = g["net"].y_mask[:, 0]
        if nm.any():
            net_wl_abs_err += float((out.net_phys[nm, 0] - g["net"].y_target[nm, 0]).abs().sum().item())
            net_wl_cnt += int(nm.sum().item())

        pm = g["pin"].y_mask[:, 0]
        if pm.any():
            pin_abs_err += float((out.pin_setup_slack_fo4[pm, 0] - g["pin"].y_target[pm, 0]).abs().sum().item())
            pin_cnt += int(pm.sum().item())

        gy = g["graph_y"]
        gmask = g["graph_y_mask"]
        for b in range(gy.shape[0]):
            pgid = batch.pool_group_ids[b]
            p_infl_val = float(out.area_inflation_ratio[b].item())
            t_infl_val = float(torch.exp(gy[b, 1]).item()) if bool(gmask[b, 1].item()) else float("nan")
            pw = float(out.wns_fo4[b].item())
            tw = float(gy[b, 2].item()) if bool(gmask[b, 2].item()) else float("nan")

            if bool(gmask[b, 1].item()):
                pred_infl.append(p_infl_val)
                true_infl.append(t_infl_val)
            if bool(gmask[b, 2].item()):
                pred_wns.append(pw)
                true_wns.append(tw)
            if bool(gmask[b, 3].item()):
                pred_p95.append(float(out.p95_congestion[b].item()))
                true_p95.append(float(gy[b, 3].item()))

            if not pgid.startswith("unverified_singleton:"):
                cid = batch.sample_ids[b]
                synth_ge = float(batch.synth_area_ges[b])
                rtl_h = batch.candidate_rtl_hashes[b]
                pool_preds[pgid].append(
                    FunnelCandidatePrediction(
                        candidate_id=cid,
                        rtl_hash=rtl_h,
                        mapped_wl_fingerprint=f"{rtl_h}:{cid}",
                        pred_route_risk=float(out.route_risk_prob[b].item()),
                        pred_area_inflation_ratio=p_infl_val,
                        synth_area_ge=synth_ge,
                        pred_slack_fo4=pw,
                    )
                )
                pool_gts[pgid][cid] = CandidateGroundTruth(
                    candidate_id=cid,
                    strict_clean=(batch.strict_verdicts[b] == "strict_pass"),
                    final_area_ge=(synth_ge * t_infl_val) if math.isfinite(t_infl_val) else float("nan"),
                    verified_wns_fo4=tw,
                )

        if teacher_for_cos is not None and role == "student":
            t_out = teacher_for_cos(batch.teacher)
            for nt in ("gate", "net", "pin"):
                if out.distill_embeddings[nt].shape[0] > 0:
                    cs = torch.nn.functional.cosine_similarity(
                        out.distill_embeddings[nt], t_out.node_embeddings[nt], dim=-1
                    ).mean()
                    cos_sims.append(float(cs.item()))

    def _mae(ps: List[float], ts: List[float]) -> float | None:
        return round(sum(abs(p - t) for p, t in zip(ps, ts)) / len(ps), 5) if ps else None

    multi_pool_count = 0
    solvable_pool_count = 0
    failed_query_count = 0
    feasible_hits: List[float] = []
    penalized_regrets: List[float] = []
    cond_hit_regrets: List[float] = []

    for pgid, cands in pool_preds.items():
        if len(cands) < 2:
            continue
        multi_pool_count += 1
        base_ge = min((c.synth_area_ge for c in cands if c.synth_area_ge > 0), default=None)
        area_cap_ge = (
            base_ge * max_infl_ratio
            if (base_ge is not None and max_infl_ratio is not None)
            else None
        )
        sel = select_distilled_funnel(
            cands,
            max_final_area_ge=area_cap_ge,
            max_route_risk=max_route_risk,
            top_k=top_k,
            on_all_infeasible=on_all_inf,
        )
        peval = evaluate_candidate_pool_regret(
            sel,
            pool_gts[pgid],
            max_final_area_ge=area_cap_ge,
        )
        if peval["query_solvable"]:
            solvable_pool_count += 1
            if peval["query_failed"]:
                failed_query_count += 1
            feasible_hits.append(1.0 if peval["feasible_hit"] else 0.0)
            if peval["top1_wns_regret_fo4"] is not None:
                penalized_regrets.append(float(peval["top1_wns_regret_fo4"]))
            if peval["conditional_wns_regret_fo4"] is not None:
                cond_hit_regrets.append(float(peval["conditional_wns_regret_fo4"]))

    res: Dict[str, Any] = {
        "num_graphs": num_graphs_total,
        "gate_cong_mae": round(gate_abs_err / gate_cnt, 5) if gate_cnt else None,
        "net_log_wl_mae": round(net_wl_abs_err / net_wl_cnt, 5) if net_wl_cnt else None,
        "pin_slack_fo4_mae": round(pin_abs_err / pin_cnt, 5) if pin_cnt else None,
        "area_inflation_mae": _mae(pred_infl, true_infl),
        "area_inflation_spearman": _spearman_rho(pred_infl, true_infl),
        "wns_fo4_mae": _mae(pred_wns, true_wns),
        "wns_fo4_spearman": _spearman_rho(pred_wns, true_wns),
        "p95_cong_mae": _mae(pred_p95, true_p95),
        "p95_cong_spearman": _spearman_rho(pred_p95, true_p95),
        "intra_pool_count": multi_pool_count,
        "intra_pool_oracle_solvable_count": solvable_pool_count,
        "intra_pool_failed_query_count": failed_query_count,
        "intra_pool_feasible_hit_rate": (
            round(sum(feasible_hits) / len(feasible_hits), 5) if feasible_hits else None
        ),
        "intra_pool_top1_wns_regret_fo4": (
            round(sum(penalized_regrets) / len(penalized_regrets), 5) if penalized_regrets else None
        ),
        "intra_pool_conditional_hit_wns_regret_fo4": (
            round(sum(cond_hit_regrets) / len(cond_hit_regrets), 5) if cond_hit_regrets else None
        ),
    }
    if cos_sims:
        res["teacher_latent_cosine_sim"] = round(sum(cos_sims) / len(cos_sims), 5)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "triage_distill_default.json",
    )
    ap.add_argument("--data-root", type=Path, action="append", default=None)
    ap.add_argument("--split-mode", choices=("family", "lopo"), default="family")
    ap.add_argument(
        "--transfer-regime",
        choices=(
            CrossPDKTransferRegime.UNSEEN_DESIGN_UNSEEN_PDK.value,
            CrossPDKTransferRegime.SEEN_DESIGN_UNSEEN_PDK.value,
        ),
        default=CrossPDKTransferRegime.UNSEEN_DESIGN_UNSEEN_PDK.value,
    )
    ap.add_argument("--held-out-pdk", type=str, default="asap7")
    ap.add_argument("--few-shot-k", type=int, default=0)
    ap.add_argument("--ablation", choices=("none", "no_distill", "no_film", "raw_fillna"), default="none")
    ap.add_argument("--teacher-epochs", type=int, default=None)
    ap.add_argument("--student-epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tag", type=str, default="distill_run")
    args = ap.parse_args()

    cfg = read_json(args.config)
    mcfg = dict(cfg["model"])
    tcfg = dict(cfg["training"])

    transform_mode = "physics_dedim"
    if args.ablation == "no_film":
        mcfg["use_film"] = False
    elif args.ablation == "raw_fillna":
        mcfg["use_film"] = False
        transform_mode = "raw_fillna"

    seed = int(tcfg.get("seed", 42))
    _set_seed(seed)

    bound = BoundPaths.load()
    roots = args.data_root if args.data_root else list(bound.dataset_roots)
    anchors = load_pdk_anchors()
    records = discover_four_stage_samples(roots)
    if len(records) < 2:
        raise SystemExit(f"Need at least 2 four-stage designs to train/evaluate; found {len(records)}")

    if args.split_mode == "lopo":
        try:
            splits = split_leave_one_pdk_out(
                records,
                args.held_out_pdk,
                regime=args.transfer_regime,
                few_shot_k_families=args.few_shot_k,
                seed=seed,
            )
        except ValueError as exc:
            raise SystemExit(f"Refusing invalid Cross-PDK split: {exc}") from exc
    else:
        splits = split_by_design_family(records, ratios=(0.6, 0.2, 0.2), seed=seed)

    if not splits["train"] or not splits["test"]:
        raise SystemExit(
            f"Refusing training run with empty train or test split: "
            f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}"
        )

    batch_size = int(args.batch_size or tcfg.get("batch_size", 4))
    t_epochs = int(args.teacher_epochs if args.teacher_epochs is not None else tcfg.get("teacher_epochs", 30))
    s_epochs = int(args.student_epochs if args.student_epochs is not None else tcfg.get("student_epochs", 30))
    lr = float(tcfg.get("lr", 1e-3))
    wd = float(tcfg.get("weight_decay", 1e-4))
    grad_clip = float(tcfg.get("grad_clip_norm", 2.0))

    loaders: Dict[str, DataLoader] = {}
    for sname, srecs in splits.items():
        if not srecs:
            continue
        ds = PairedStageDataset(srecs, anchors=anchors, transform_mode=transform_mode)
        loaders[sname] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(sname == "train"),
            collate_fn=collate_paired_stages,
        )

    device = torch.device(args.device)
    teacher, student = build_teacher_student_pair(mcfg)
    teacher.to(device)
    student.to(device)

    run_dir = bound.runs_root / "distill" / f"{args.tag}_{args.ablation}"
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    opt_t = torch.optim.AdamW(teacher.parameters(), lr=lr, weight_decay=wd)
    best_t_state = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
    best_t_val = float("inf")
    teacher_hist: List[Dict[str, Any]] = []

    for ep in range(1, t_epochs + 1):
        teacher.train()
        ep_losses: List[float] = []
        for batch in loaders["train"]:
            batch = batch.to(device)
            opt_t.zero_grad()
            out_t = teacher(batch.teacher)
            loss_t, _ = compute_supervised_loss(
                out_t, batch.teacher, pool_group_ids=batch.pool_group_ids
            )
            loss_t.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), grad_clip)
            opt_t.step()
            ep_losses.append(float(loss_t.detach().item()))

        mean_tr = sum(ep_losses) / max(1, len(ep_losses))
        val_loader = loaders.get("val") or loaders["train"]
        val_m = evaluate_stage_model(
            teacher, val_loader, role="teacher", device=device, funnel_cfg=cfg.get("funnel")
        )
        score = (val_m["area_inflation_mae"] or 0.0) + 0.05 * (val_m["pin_slack_fo4_mae"] or 0.0) + (val_m["gate_cong_mae"] or 0.0)
        if score <= best_t_val:
            best_t_val = score
            best_t_state = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
        teacher_hist.append({"epoch": ep, "train_loss": round(mean_tr, 5), "val_proxy": round(score, 5)})

    teacher.load_state_dict(best_t_state)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    opt_s = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=wd)
    best_s_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    best_s_val = float("inf")
    student_hist: List[Dict[str, Any]] = []

    lam_feat = 0.0 if args.ablation == "no_distill" else float(tcfg.get("lambda_feat", 1.0))
    lam_soft = 0.0 if args.ablation == "no_distill" else float(tcfg.get("lambda_soft", 1.0))
    lam_sup = float(tcfg.get("lambda_sup", 1.0))

    for ep in range(1, s_epochs + 1):
        student.train()
        ep_losses = []
        for batch in loaders["train"]:
            batch = batch.to(device)
            opt_s.zero_grad()
            out_s = student(batch.student)
            if args.ablation == "no_distill":
                loss_s, _ = compute_supervised_loss(
                    out_s, batch.student, pool_group_ids=batch.pool_group_ids
                )
            else:
                with torch.no_grad():
                    out_t = teacher(batch.teacher)
                loss_s, _ = compute_distillation_loss(
                    out_s,
                    out_t,
                    batch.student,
                    pool_group_ids=batch.pool_group_ids,
                    lambda_sup=lam_sup,
                    lambda_feat=lam_feat,
                    lambda_soft=lam_soft,
                )
            loss_s.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), grad_clip)
            opt_s.step()
            ep_losses.append(float(loss_s.detach().item()))

        mean_tr = sum(ep_losses) / max(1, len(ep_losses))
        val_loader = loaders.get("val") or loaders["train"]
        val_m = evaluate_stage_model(
            student,
            val_loader,
            role="student",
            device=device,
            teacher_for_cos=teacher,
            funnel_cfg=cfg.get("funnel"),
        )
        score = (val_m["area_inflation_mae"] or 0.0) + 0.05 * (val_m["pin_slack_fo4_mae"] or 0.0) + (val_m["gate_cong_mae"] or 0.0)
        if score <= best_s_val:
            best_s_val = score
            best_s_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        student_hist.append({"epoch": ep, "train_loss": round(mean_tr, 5), "val_proxy": round(score, 5)})

    student.load_state_dict(best_s_state)
    elapsed_s = round(time.perf_counter() - t0, 3)

    eval_out: Dict[str, Any] = {"teacher": {}, "student": {}}
    for sname, ldr in loaders.items():
        eval_out["teacher"][sname] = evaluate_stage_model(
            teacher, ldr, role="teacher", device=device, funnel_cfg=cfg.get("funnel")
        )
        eval_out["student"][sname] = evaluate_stage_model(
            student,
            ldr,
            role="student",
            device=device,
            teacher_for_cos=teacher,
            funnel_cfg=cfg.get("funnel"),
        )

    torch.save({"model_cfg": mcfg, "state_dict": best_t_state}, run_dir / "teacher.pt")
    torch.save({"model_cfg": mcfg, "state_dict": best_s_state}, run_dir / "student.pt")

    unseen_circuit_claim_valid = (
        args.split_mode == "family"
        or args.transfer_regime == CrossPDKTransferRegime.UNSEEN_DESIGN_UNSEEN_PDK.value
    )
    summary = {
        "schema": "cross_r2g.distill_training_summary.v2",
        "completed_at": utc_stamp(),
        "device": str(device),
        "elapsed_s": elapsed_s,
        "ablation": args.ablation,
        "transform_mode": transform_mode,
        "split_mode": args.split_mode,
        "transfer_regime": args.transfer_regime if args.split_mode == "lopo" else "within_corpus_family_isolated",
        "unseen_circuit_claim_valid": unseen_circuit_claim_valid,
        "spearman_min_samples": SPEARMAN_MIN_SAMPLES,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_designs": {k: [r.design_name for r in v] for k, v in splits.items()},
        "model_config": mcfg,
        "metrics": eval_out,
        "teacher_history_tail": teacher_hist[-5:],
        "student_history_tail": student_hist[-5:],
    }
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved checkpoints and summary to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
