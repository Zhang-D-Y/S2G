"""Edge-attribute-aware Cross-PDK heterogeneous GNN backbone with optional 2D RUDY fusion."""
from __future__ import annotations

from typing import Dict, Mapping, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import MessagePassing

from ..pdk.tensor_transform import (
    LOGICAL_EDGE_DIMS,
    SPATIAL_EDGE_TYPE,
    TRANSFORMED_GLOBAL_DIM,
    TRANSFORMED_NODE_DIMS,
)
from .film import ResidualFiLMLayer


class MeanMaxEdgeMPConv(MessagePassing):
    """Edge-attribute-aware bipartite/homogeneous message passing with dual (mean + max) aggregation.

    Preserves both average neighborhood load/density (mean) and critical worst-case arrival/fanout
    extremes (max) without exploding on high-fanout nets.
    """

    def __init__(self, hidden_dim: int, edge_dim: int) -> None:
        super().__init__(aggr=["mean", "max"])
        self.src_lin = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_lin = nn.Linear(edge_dim, hidden_dim)
        self.out_lin = nn.Linear(2 * hidden_dim, hidden_dim)

    def forward(
        self,
        x: Tuple[torch.Tensor, torch.Tensor],
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        x_src, x_dst = x
        if edge_index.numel() == 0 or x_src.shape[0] == 0 or x_dst.shape[0] == 0:
            return x_dst.new_zeros((x_dst.shape[0], self.out_lin.out_features))
        out = self.propagate(edge_index, x=(x_src, x_dst), edge_attr=edge_attr, size=(x_src.shape[0], x_dst.shape[0]))
        return self.out_lin(out)

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return F.silu(self.src_lin(x_j) + self.edge_lin(edge_attr))


class StageImageSpatialFusion(nn.Module):
    """Lightweight 2D CNN encoder sampling `[B, C, H, W]` GCell rasters back onto `gate` nodes."""

    def __init__(self, in_channels: int, hidden_dim: int) -> None:
        super().__init__()
        mid = max(16, hidden_dim // 2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

    def forward(
        self,
        stage_images: torch.Tensor,
        gate_norm_xy: torch.Tensor,
        gate_pos_valid: torch.Tensor,
        gate_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Sample encoded spatial feature map at each placed gate's normalized `(x, y)` in `[0, 1]`."""
        feat_map = self.conv(stage_images)  # [B, H_dim, H_grid, W_grid]
        bsz, hdim, _, _ = feat_map.shape
        sampled = gate_norm_xy.new_zeros((gate_norm_xy.shape[0], hdim))
        for b in range(bsz):
            mask = (gate_batch == b) & gate_pos_valid
            if not mask.any():
                continue
            # F.grid_sample expects coordinates in [-1, 1] shaped [1, N_b, 1, 2]
            coords = gate_norm_xy[mask] * 2.0 - 1.0
            grid = coords.view(1, -1, 1, 2)
            vals = F.grid_sample(
                feat_map[b : b + 1],
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )  # [1, H_dim, N_b, 1]
            sampled[mask] = vals.squeeze(0).squeeze(-1).transpose(0, 1)
        return self.gate_proj(sampled)


class CrossPDKHeteroBackbone(nn.Module):
    """Multi-layer FiLM-conditioned heterogeneous netlist/layout graph encoder."""

    def __init__(
        self,
        *,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        include_spatial_edges: bool = False,
        use_film: bool = True,
        image_in_channels: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.include_spatial_edges = include_spatial_edges
        self.use_film = use_film
        self.node_types: Tuple[str, ...] = ("gate", "net", "io_pin", "pin")

        self.active_edge_dims: Dict[Tuple[str, str, str], int] = dict(LOGICAL_EDGE_DIMS)
        if include_spatial_edges:
            self.active_edge_dims[SPATIAL_EDGE_TYPE] = 1

        self.input_encoders = nn.ModuleDict({
            nt: nn.Sequential(
                nn.Linear(TRANSFORMED_NODE_DIMS[nt] + TRANSFORMED_GLOBAL_DIM, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for nt in self.node_types
        })

        self.image_fusion = (
            StageImageSpatialFusion(image_in_channels, hidden_dim)
            if image_in_channels > 0 and include_spatial_edges
            else None
        )

        self.mp_layers = nn.ModuleList()
        self.dst_Linears = nn.ModuleList()
        self.film_layers = nn.ModuleList()
        for _ in range(num_layers):
            rel_convs = nn.ModuleDict({
                self._edge_key(et): MeanMaxEdgeMPConv(hidden_dim, edim)
                for et, edim in self.active_edge_dims.items()
            })
            dst_self = nn.ModuleDict({
                nt: nn.Linear(hidden_dim, hidden_dim) for nt in self.node_types
            })
            self.mp_layers.append(rel_convs)
            self.dst_Linears.append(dst_self)
            self.film_layers.append(
                ResidualFiLMLayer(
                    hidden_dim=hidden_dim,
                    cond_dim=6,
                    node_types=self.node_types,
                    use_film=use_film,
                )
            )

        # Jumping-Knowledge fusion of initial topological/physical features + deep cone embeddings
        self.jk_proj = nn.ModuleDict({
            nt: nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            for nt in self.node_types
        })

    @staticmethod
    def _edge_key(et: Tuple[str, str, str]) -> str:
        return f"{et[0]}__{et[1]}__{et[2]}"

    @staticmethod
    def _resolve_batch_dict(data: HeteroData, node_types: Sequence[str]) -> Dict[str, torch.Tensor]:
        bdict: Dict[str, torch.Tensor] = {}
        for nt in node_types:
            x = data[nt].x
            if hasattr(data[nt], "batch") and data[nt].batch is not None:
                bdict[nt] = data[nt].batch
            else:
                bdict[nt] = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        return bdict

    def forward(
        self,
        data: HeteroData,
        stage_images: torch.Tensor | None = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        batch_dict = self._resolve_batch_dict(data, self.node_types)
        global_x = data["global_x"]  # [B, 21]
        z_pdk = data["z_pdk"]        # [B, 6]

        h0: Dict[str, torch.Tensor] = {}
        for nt in self.node_types:
            x = data[nt].x
            gx_b = global_x[batch_dict[nt]] if x.shape[0] > 0 else global_x.new_zeros((0, global_x.shape[1]))
            h0[nt] = self.input_encoders[nt](torch.cat([x, gx_b], dim=-1))

        if self.image_fusion is not None and stage_images is not None and h0["gate"].shape[0] > 0:
            h0["gate"] = h0["gate"] + self.image_fusion(
                stage_images,
                data["gate"].norm_xy,
                data["gate"].pos_valid,
                batch_dict["gate"],
            )

        h = {nt: t for nt, t in h0.items()}
        for layer_idx in range(self.num_layers):
            rel_convs = self.mp_layers[layer_idx]
            dst_self = self.dst_Linears[layer_idx]
            acc: Dict[str, torch.Tensor] = {nt: dst_self[nt](h[nt]) for nt in self.node_types}

            for et in self.active_edge_dims:
                if et not in data.edge_types:
                    continue
                src_t, _, dst_t = et
                conv = rel_convs[self._edge_key(et)]
                msg = conv((h[src_t], h[dst_t]), data[et].edge_index, data[et].edge_attr)
                acc[dst_t] = acc[dst_t] + msg

            updated: Dict[str, torch.Tensor] = {}
            for nt in self.node_types:
                delta = F.gelu(acc[nt])
                delta = F.dropout(delta, p=self.dropout, training=self.training)
                updated[nt] = h[nt] + delta
            h = self.film_layers[layer_idx](updated, batch_dict, z_pdk)

        out = {
            nt: self.jk_proj[nt](torch.cat([h0[nt], h[nt]], dim=-1))
            for nt in self.node_types
        }
        return out, batch_dict
