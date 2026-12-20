"""Teacher (`cts` / `3_place`) and Student (`floorplan` / post-Yosys) multi-task predictors."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import global_max_pool, global_mean_pool

from ..pdk.tensor_transform import TRANSFORMED_GLOBAL_DIM
from .distill_contract import FunnelCandidatePrediction
from .hetero_backbone import CrossPDKHeteroBackbone


@dataclass
class StageModelOutputs:
    """Structured node-level, latent-alignment, and graph-level outputs of Teacher or Student."""

    node_embeddings: Dict[str, torch.Tensor]
    distill_embeddings: Dict[str, torch.Tensor]
    gate_congestion: torch.Tensor       # [N_gate, 1] non-negative demand/capacity ratio
    net_phys: torch.Tensor              # [N_net, 2] [log1p(WL/p0), log1p(Cg/C0)]
    pin_setup_slack_fo4: torch.Tensor   # [N_pin, 1]
    iopin_setup_slack_fo4: torch.Tensor # [N_iopin, 1]
    route_risk_logit: torch.Tensor      # [B] raw logit for DRC/route failure
    log_area_inflation: torch.Tensor    # [B] log(routed_area / synth_area)
    wns_fo4: torch.Tensor               # [B] graph worst setup slack in FO4
    p95_congestion: torch.Tensor        # [B] 95th-percentile gate congestion

    @property
    def route_risk_prob(self) -> torch.Tensor:
        return torch.sigmoid(self.route_risk_logit)

    @property
    def area_inflation_ratio(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_area_inflation, min=-1.5, max=3.0))

    def detach(self) -> "StageModelOutputs":
        return StageModelOutputs(
            node_embeddings={k: v.detach() for k, v in self.node_embeddings.items()},
            distill_embeddings={k: v.detach() for k, v in self.distill_embeddings.items()},
            gate_congestion=self.gate_congestion.detach(),
            net_phys=self.net_phys.detach(),
            pin_setup_slack_fo4=self.pin_setup_slack_fo4.detach(),
            iopin_setup_slack_fo4=self.iopin_setup_slack_fo4.detach(),
            route_risk_logit=self.route_risk_logit.detach(),
            log_area_inflation=self.log_area_inflation.detach(),
            wns_fo4=self.wns_fo4.detach(),
            p95_congestion=self.p95_congestion.detach(),
        )


class AttentiveExtremalGraphPool(nn.Module):
    """Combines attention-weighted mean pooling and extremal max pooling per node type."""

    def __init__(self, hidden_dim: int, node_types: Sequence[str] = ("gate", "net", "pin")) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.node_types = tuple(node_types)
        self.attn_gates = nn.ModuleDict({
            nt: nn.Linear(hidden_dim, 1) for nt in self.node_types
        })

    @property
    def out_dim(self) -> int:
        return len(self.node_types) * 2 * self.hidden_dim

    def forward(
        self,
        h_dict: Mapping[str, torch.Tensor],
        batch_dict: Mapping[str, torch.Tensor],
        batch_size: int,
    ) -> torch.Tensor:
        chunks: List[torch.Tensor] = []
        for nt in self.node_types:
            h = h_dict[nt]
            b = batch_dict[nt]
            if h.shape[0] == 0:
                chunks.append(h.new_zeros((batch_size, 2 * self.hidden_dim)))
                continue
            gate_w = torch.sigmoid(self.attn_gates[nt](h))
            pooled_attn = global_mean_pool(h * gate_w, b, size=batch_size)
            pooled_max = global_max_pool(h, b, size=batch_size)
            chunks.append(torch.cat([pooled_attn, pooled_max], dim=-1))
        return torch.cat(chunks, dim=-1)


class StageHeteroModel(nn.Module):
    """Multi-task Cross-PDK HeteroGNN used for both `cts` Teacher and `floorplan` Student."""

    def __init__(
        self,
        *,
        role: str = "student",
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        use_film: bool = True,
        image_in_channels: int = 0,
        clock_anchored_slack: bool = False,
    ) -> None:
        super().__init__()
        if role not in ("teacher", "student"):
            raise ValueError(f"role must be 'teacher' or 'student', got {role!r}")
        self.role = role
        self.hidden_dim = hidden_dim
        self.clock_anchored_slack = bool(clock_anchored_slack)

        self.backbone = CrossPDKHeteroBackbone(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            include_spatial_edges=(role == "teacher"),
            use_film=use_film,
            image_in_channels=image_in_channels if role == "teacher" else 0,
        )

        # Latent alignment adapters phi_tau(h_S) -> h_T space (Identity on Teacher)
        if role == "student":
            self.distill_adapters = nn.ModuleDict({
                nt: nn.Linear(hidden_dim, hidden_dim) for nt in ("gate", "net", "io_pin", "pin")
            })
        else:
            self.distill_adapters = nn.ModuleDict({
                nt: nn.Identity() for nt in ("gate", "net", "io_pin", "pin")
            })

        # Node-level heads
        self.gate_cong_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.net_phys_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 2),
        )
        self.pin_slack_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.iopin_slack_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Graph-level readout + multi-target head
        self.graph_pool = AttentiveExtremalGraphPool(hidden_dim, node_types=("gate", "net", "pin"))
        graph_in_dim = self.graph_pool.out_dim + TRANSFORMED_GLOBAL_DIM + (6 if use_film else 0) + 2
        self.use_film = use_film
        self.graph_head = nn.Sequential(
            nn.Linear(graph_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4),
        )

    def forward(
        self,
        data: HeteroData,
        stage_images: torch.Tensor | None = None,
    ) -> StageModelOutputs:
        h_dict, batch_dict = self.backbone(data, stage_images=stage_images)
        bsz = data["global_x"].shape[0]

        distill_dict = {nt: self.distill_adapters[nt](h_dict[nt]) for nt in h_dict}

        gate_cong = F.softplus(self.gate_cong_head(h_dict["gate"]))
        net_phys = F.softplus(self.net_phys_head(h_dict["net"]))
        raw_pin_out = self.pin_slack_head(h_dict["pin"])
        raw_iopin_out = self.iopin_slack_head(h_dict["io_pin"])

        # Summarize predicted worst endpoint slack & max gate congestion per graph to anchor graph head
        if self.clock_anchored_slack:
            if "clk_period_fo4" in data:
                clk_base = data["clk_period_fo4"].reshape(bsz).to(dtype=data["global_x"].dtype)
            else:
                clk_base = data["global_x"].new_zeros((bsz,))
            pin_clk = clk_base[batch_dict["pin"]].unsqueeze(-1) if raw_pin_out.shape[0] > 0 else raw_pin_out
            iopin_clk = clk_base[batch_dict["io_pin"]].unsqueeze(-1) if raw_iopin_out.shape[0] > 0 else raw_iopin_out
            pin_slack = pin_clk - raw_pin_out
            iopin_slack = iopin_clk - raw_iopin_out

            ep_slacks: List[torch.Tensor] = []
            ep_batches: List[torch.Tensor] = []
            pin_ep_mask = getattr(data["pin"], "is_endpoint", None)
            if pin_slack.shape[0] > 0 and pin_ep_mask is not None and bool(pin_ep_mask.any().item()):
                ep_slacks.append(pin_slack[pin_ep_mask])
                ep_batches.append(batch_dict["pin"][pin_ep_mask])
            iopin_ep_mask = getattr(data["io_pin"], "is_endpoint", None)
            if iopin_slack.shape[0] > 0 and iopin_ep_mask is not None and bool(iopin_ep_mask.any().item()):
                ep_slacks.append(iopin_slack[iopin_ep_mask])
                ep_batches.append(batch_dict["io_pin"][iopin_ep_mask])

            if ep_slacks:
                cat_slacks = torch.cat(ep_slacks, dim=0)
                cat_batch = torch.cat(ep_batches, dim=0)
                neg_max = global_max_pool(-cat_slacks, cat_batch, size=bsz)
                has_ep = torch.zeros((bsz, 1), dtype=torch.bool, device=cat_slacks.device)
                has_ep[cat_batch] = True
                min_pred_pin_slack = torch.where(has_ep, -neg_max, clk_base.unsqueeze(-1))
            elif pin_slack.shape[0] > 0:
                min_pred_pin_slack = -global_max_pool(-pin_slack, batch_dict["pin"], size=bsz)
            else:
                min_pred_pin_slack = clk_base.unsqueeze(-1)
            slack_feat_for_head = torch.asinh(min_pred_pin_slack / 20.0)
        else:
            pin_slack = raw_pin_out
            iopin_slack = raw_iopin_out
            if pin_slack.shape[0] > 0:
                neg_max_slack = global_max_pool(-pin_slack, batch_dict["pin"], size=bsz)
                min_pred_pin_slack = -neg_max_slack  # [B, 1]
            else:
                min_pred_pin_slack = data["global_x"].new_zeros((bsz, 1))
            slack_feat_for_head = min_pred_pin_slack

        if gate_cong.shape[0] > 0:
            max_pred_cong = global_max_pool(gate_cong, batch_dict["gate"], size=bsz)  # [B, 1]
        else:
            max_pred_cong = data["global_x"].new_zeros((bsz, 1))

        pooled = self.graph_pool(h_dict, batch_dict, batch_size=bsz)
        g_parts = [pooled, data["global_x"], slack_feat_for_head, max_pred_cong]
        if self.use_film:
            g_parts.append(data["z_pdk"])
        g_raw = self.graph_head(torch.cat(g_parts, dim=-1))  # [B, 4]

        return StageModelOutputs(
            node_embeddings=h_dict,
            distill_embeddings=distill_dict,
            gate_congestion=gate_cong,
            net_phys=net_phys,
            pin_setup_slack_fo4=pin_slack,
            iopin_setup_slack_fo4=iopin_slack,
            route_risk_logit=g_raw[:, 0],
            log_area_inflation=g_raw[:, 1],
            # Residual skip on min predicted endpoint slack stabilizes graph WNS learning
            wns_fo4=g_raw[:, 2] + min_pred_pin_slack.squeeze(-1),
            p95_congestion=F.softplus(g_raw[:, 3]),
        )


def build_teacher_student_pair(config: Mapping[str, Any] | None = None) -> Tuple[StageHeteroModel, StageHeteroModel]:
    """Instantiate matched `(Teacher, Student)` Cross-PDK HeteroGNN models from config."""
    cfg = dict(config or {})
    hidden_dim = int(cfg.get("hidden_dim", 128))
    num_layers = int(cfg.get("num_layers", 3))
    dropout = float(cfg.get("dropout", 0.1))
    use_film = bool(cfg.get("use_film", True))
    image_channels = int(cfg.get("image_in_channels", 0))
    clock_anchored = bool(cfg.get("clock_anchored_slack", False))

    teacher = StageHeteroModel(
        role="teacher",
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        use_film=use_film,
        image_in_channels=image_channels,
        clock_anchored_slack=clock_anchored,
    )
    student = StageHeteroModel(
        role="student",
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        use_film=use_film,
        image_in_channels=0,
        clock_anchored_slack=clock_anchored,
    )
    return teacher, student


@torch.no_grad()
def predict_funnel_candidates(
    student_model: StageHeteroModel,
    candidate_records: Sequence[Mapping[str, Any]],
    device: torch.device | str = "cpu",
) -> List[FunnelCandidatePrediction]:
    """Run zero-PnR Student inference on synthesized candidate `floorplan` graphs for Scheme 2 funnel."""
    student_model.eval()
    results: List[FunnelCandidatePrediction] = []
    for rec in candidate_records:
        g: HeteroData = rec["floorplan_graph"].to(device)
        out = student_model(g)
        results.append(
            FunnelCandidatePrediction(
                candidate_id=str(rec["candidate_id"]),
                rtl_hash=str(rec.get("rtl_hash", "")),
                mapped_wl_fingerprint=str(rec["mapped_wl_fingerprint"]),
                pred_route_risk=float(out.route_risk_prob[0].item()),
                pred_area_inflation_ratio=float(out.area_inflation_ratio[0].item()),
                synth_area_ge=float(g["synth_area_ge"][0].item()),
                pred_slack_fo4=float(out.wns_fo4[0].item()),
            )
        )
    return results
