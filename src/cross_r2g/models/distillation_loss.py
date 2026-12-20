"""Multi-task supervision, exact node-aligned distillation, and intra-pool pairwise ranking losses.

Resolves Audit P1-5:
- Restricts `pairwise_margin_ranking_loss` to candidate pairs sharing the **exact same
  `pool_group_id` (`platform:design_family:sdc_hash`)** so ranking loss optimizes intra-pool
  rewrite selection rather than trivial cross-design size sorting.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

from .teacher_student import StageModelOutputs


_SLACK_LOSS_SCALE_FO4 = 20.0


def _masked_smooth_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    if mask.numel() == 0 or not mask.any():
        return pred.sum() * 0.0
    return F.smooth_l1_loss(pred[mask], target[mask], beta=beta)


def _asymmetric_slack_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    neg_slack_weight: float = 2.0,
    scale_fo4: float = _SLACK_LOSS_SCALE_FO4,
) -> torch.Tensor:
    if mask.numel() == 0 or not mask.any():
        return pred.sum() * 0.0
    raw_t = target[mask]
    p = pred[mask] / scale_fo4
    t = raw_t / scale_fo4
    elem = F.smooth_l1_loss(p, t, reduction="none", beta=0.25)
    weights = torch.where(raw_t < 0.0, torch.full_like(t, neg_slack_weight), torch.ones_like(t))
    return (elem * weights).mean()


def pairwise_margin_ranking_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    pool_group_ids: Sequence[str] | None = None,
    margin: float = 0.05,
    min_target_diff: float = 0.02,
) -> Tuple[torch.Tensor, int]:
    """Intra-pool margin ranking loss over candidate pairs sharing the same `pool_group_id`."""
    idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if idx.numel() < 2:
        return pred.sum() * 0.0, 0

    p = pred[idx]
    t = target[idx]
    diff_t = t.unsqueeze(1) - t.unsqueeze(0)  # [M, M]
    sig_pairs = diff_t > min_target_diff

    if pool_group_ids is not None:
        valid_groups = [pool_group_ids[int(i.item())] for i in idx]
        same_pool = torch.tensor(
            [
                [
                    (g_i == g_j and not str(g_i).startswith("unverified_singleton:"))
                    for g_j in valid_groups
                ]
                for g_i in valid_groups
            ],
            dtype=torch.bool,
            device=pred.device,
        )
        sig_pairs = sig_pairs & same_pool

    num_pairs = int(sig_pairs.sum().item())
    if num_pairs == 0:
        return pred.sum() * 0.0, 0
    diff_p = p.unsqueeze(1) - p.unsqueeze(0)
    losses = F.relu(margin - diff_p[sig_pairs])
    return losses.mean(), num_pairs


def compute_supervised_loss(
    outputs: StageModelOutputs,
    data: HeteroData,
    weights: Mapping[str, float] | None = None,
    *,
    pool_group_ids: Sequence[str] | None = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute masked node-level + graph-level + intra-pool pairwise ranking supervised loss."""
    w = {
        "gate_cong": 2.0,
        "net_wl": 1.0,
        "net_cap": 1.0,
        "pin_slack": 1.5,
        "iopin_slack": 1.0,
        "graph_risk": 1.0,
        "graph_inflation": 2.0,
        "graph_wns": 1.5,
        "graph_p95_cong": 1.5,
        "pairwise_rank": 1.0,
    }
    if weights:
        w.update(weights)

    l_gate_cong = _masked_smooth_l1(
        outputs.gate_congestion[:, 0],
        data["gate"].y_target[:, 0],
        data["gate"].y_mask[:, 0],
        beta=0.1,
    )
    l_net_wl = _masked_smooth_l1(
        outputs.net_phys[:, 0],
        data["net"].y_target[:, 0],
        data["net"].y_mask[:, 0],
    )
    l_net_cap = _masked_smooth_l1(
        outputs.net_phys[:, 1],
        data["net"].y_target[:, 1],
        data["net"].y_mask[:, 1],
    )
    l_pin_slack = _asymmetric_slack_loss(
        outputs.pin_setup_slack_fo4[:, 0],
        data["pin"].y_target[:, 0],
        data["pin"].y_mask[:, 0],
    )
    l_iopin_slack = _asymmetric_slack_loss(
        outputs.iopin_setup_slack_fo4[:, 0],
        data["io_pin"].y_target[:, 0],
        data["io_pin"].y_mask[:, 0],
    )

    gy = data["graph_y"]       # [B, 4]: [route_fail, log_inflation, wns_fo4, p95_cong]
    gm = data["graph_y_mask"]  # [B, 4]

    if gm[:, 0].any():
        pos_w = gy.new_tensor(10.0)
        l_risk = F.binary_cross_entropy_with_logits(
            outputs.route_risk_logit[gm[:, 0]],
            gy[gm[:, 0], 0],
            pos_weight=pos_w,
        )
    else:
        l_risk = outputs.route_risk_logit.sum() * 0.0

    l_infl = _masked_smooth_l1(outputs.log_area_inflation, gy[:, 1], gm[:, 1], beta=0.05)
    l_wns = _asymmetric_slack_loss(outputs.wns_fo4, gy[:, 2], gm[:, 2])
    l_p95 = _masked_smooth_l1(outputs.p95_congestion, gy[:, 3], gm[:, 3], beta=0.05)

    r_infl, n_p1 = pairwise_margin_ranking_loss(
        outputs.log_area_inflation, gy[:, 1], gm[:, 1],
        pool_group_ids=pool_group_ids, margin=0.02, min_target_diff=0.01,
    )
    r_wns, n_p2 = pairwise_margin_ranking_loss(
        outputs.wns_fo4, gy[:, 2], gm[:, 2],
        pool_group_ids=pool_group_ids, margin=0.5, min_target_diff=0.5,
    )
    r_p95, n_p3 = pairwise_margin_ranking_loss(
        outputs.p95_congestion, gy[:, 3], gm[:, 3],
        pool_group_ids=pool_group_ids, margin=0.02, min_target_diff=0.01,
    )
    l_rank = (r_infl + r_wns + r_p95) / 3.0

    total = (
        w["gate_cong"] * l_gate_cong
        + w["net_wl"] * l_net_wl
        + w["net_cap"] * l_net_cap
        + w["pin_slack"] * l_pin_slack
        + w["iopin_slack"] * l_iopin_slack
        + w["graph_risk"] * l_risk
        + w["graph_inflation"] * l_infl
        + w["graph_wns"] * l_wns
        + w["graph_p95_cong"] * l_p95
        + w["pairwise_rank"] * l_rank
    )
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_gate_cong": float(l_gate_cong.detach().item()),
        "loss_net_wl": float(l_net_wl.detach().item()),
        "loss_net_cap": float(l_net_cap.detach().item()),
        "loss_pin_slack": float(l_pin_slack.detach().item()),
        "loss_graph_inflation": float(l_infl.detach().item()),
        "loss_graph_wns": float(l_wns.detach().item()),
        "loss_graph_p95_cong": float(l_p95.detach().item()),
        "loss_rank": float(l_rank.detach().item()),
        "intra_pool_rank_pairs": float(n_p1 + n_p2 + n_p3),
    }
    return total, metrics


def compute_distillation_loss(
    student_out: StageModelOutputs,
    teacher_out: StageModelOutputs,
    student_data: HeteroData,
    *,
    pool_group_ids: Sequence[str] | None = None,
    lambda_sup: float = 1.0,
    lambda_feat: float = 1.0,
    lambda_soft: float = 1.0,
    sup_weights: Mapping[str, float] | None = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Three-level Teacher(`cts`) -> Student(`floorplan`) distillation objective."""
    t_det = teacher_out.detach()
    l_sup, sup_metrics = compute_supervised_loss(
        student_out, student_data, weights=sup_weights, pool_group_ids=pool_group_ids
    )

    feat_terms = []
    for nt in ("gate", "net", "io_pin", "pin"):
        hs = student_out.distill_embeddings[nt]
        ht = t_det.node_embeddings[nt]
        if hs.shape[0] > 0:
            cos = F.cosine_similarity(hs, ht, dim=-1, eps=1e-8)
            feat_terms.append((1.0 - cos).mean())
    l_feat = torch.stack(feat_terms).mean() if feat_terms else (l_sup * 0.0)

    pin_ep = getattr(student_data["pin"], "is_endpoint", None)
    if pin_ep is not None and pin_ep.numel() == student_out.pin_setup_slack_fo4.shape[0]:
        soft_pin_slack = _masked_smooth_l1(
            student_out.pin_setup_slack_fo4[:, 0] / _SLACK_LOSS_SCALE_FO4,
            t_det.pin_setup_slack_fo4[:, 0] / _SLACK_LOSS_SCALE_FO4,
            pin_ep,
            beta=0.25,
        )
    elif student_out.pin_setup_slack_fo4.numel() > 0:
        soft_pin_slack = F.smooth_l1_loss(
            student_out.pin_setup_slack_fo4 / _SLACK_LOSS_SCALE_FO4,
            t_det.pin_setup_slack_fo4 / _SLACK_LOSS_SCALE_FO4,
            beta=0.25,
        )
    else:
        soft_pin_slack = l_sup * 0.0

    iopin_ep = getattr(student_data["io_pin"], "is_endpoint", None)
    if iopin_ep is not None and iopin_ep.numel() == student_out.iopin_setup_slack_fo4.shape[0]:
        soft_iopin_slack = _masked_smooth_l1(
            student_out.iopin_setup_slack_fo4[:, 0] / _SLACK_LOSS_SCALE_FO4,
            t_det.iopin_setup_slack_fo4[:, 0] / _SLACK_LOSS_SCALE_FO4,
            iopin_ep,
            beta=0.25,
        )
    elif student_out.iopin_setup_slack_fo4.numel() > 0:
        soft_iopin_slack = F.smooth_l1_loss(
            student_out.iopin_setup_slack_fo4 / _SLACK_LOSS_SCALE_FO4,
            t_det.iopin_setup_slack_fo4 / _SLACK_LOSS_SCALE_FO4,
            beta=0.25,
        )
    else:
        soft_iopin_slack = l_sup * 0.0

    soft_terms = [
        F.smooth_l1_loss(student_out.gate_congestion, t_det.gate_congestion, beta=0.05)
        if student_out.gate_congestion.numel() > 0 else (l_sup * 0.0),
        F.smooth_l1_loss(student_out.net_phys, t_det.net_phys, beta=0.2)
        if student_out.net_phys.numel() > 0 else (l_sup * 0.0),
        soft_pin_slack,
        soft_iopin_slack,
        F.smooth_l1_loss(student_out.log_area_inflation, t_det.log_area_inflation, beta=0.05),
        F.smooth_l1_loss(
            student_out.wns_fo4 / _SLACK_LOSS_SCALE_FO4,
            t_det.wns_fo4 / _SLACK_LOSS_SCALE_FO4,
            beta=0.25,
        ),
        F.smooth_l1_loss(student_out.p95_congestion, t_det.p95_congestion, beta=0.05),
        F.binary_cross_entropy_with_logits(student_out.route_risk_logit, t_det.route_risk_prob),
    ]
    l_soft = torch.stack(soft_terms).mean()

    total = lambda_sup * l_sup + lambda_feat * l_feat + lambda_soft * l_soft
    out_metrics: Dict[str, Any] = dict(sup_metrics)
    out_metrics["loss_sup"] = float(l_sup.detach().item())
    out_metrics["loss_feat_align"] = float(l_feat.detach().item())
    out_metrics["loss_soft_kd"] = float(l_soft.detach().item())
    out_metrics["loss_total"] = float(total.detach().item())
    return total, out_metrics
