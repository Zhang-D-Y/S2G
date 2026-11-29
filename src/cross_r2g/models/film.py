"""6-D PDK Physics Conditioning via Zero-Initialized Residual FiLM Modulation."""
from __future__ import annotations

from typing import Dict, Mapping, Sequence

import torch
from torch import nn


class ResidualFiLMLayer(nn.Module):
    """Per-node-type Feature-wise Linear Modulation conditioned on `z_pdk` in R^6.

    Implements:
        h_tilde_v = (1 + tanh(gamma_tau(z_PDK))) * LayerNorm(h_v) + beta_tau(z_PDK)
    with zero-initialized output projections so initial forward passes act as exact LayerNorm.
    """

    def __init__(
        self,
        hidden_dim: int,
        cond_dim: int = 6,
        node_types: Sequence[str] = ("gate", "net", "io_pin", "pin"),
        use_film: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim
        self.node_types = tuple(node_types)
        self.use_film = use_film

        self.norms = nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types})
        if self.use_film:
            self.generators = nn.ModuleDict()
            for nt in self.node_types:
                mlp = nn.Sequential(
                    nn.Linear(cond_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, 2 * hidden_dim),
                )
                nn.init.zeros_(mlp[-1].weight)
                nn.init.zeros_(mlp[-1].bias)
                self.generators[nt] = mlp

    def forward(
        self,
        x_dict: Mapping[str, torch.Tensor],
        batch_dict: Mapping[str, torch.Tensor],
        z_pdk: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for nt in self.node_types:
            if nt not in x_dict:
                continue
            h = self.norms[nt](x_dict[nt])
            if not self.use_film or h.shape[0] == 0:
                out[nt] = h
                continue
            gb = self.generators[nt](z_pdk)  # [B, 2*H]
            gamma, beta = gb.chunk(2, dim=-1)
            b_idx = batch_dict[nt]
            scale = 1.0 + torch.tanh(gamma[b_idx])
            shift = beta[b_idx]
            out[nt] = scale * h + shift
        return out
