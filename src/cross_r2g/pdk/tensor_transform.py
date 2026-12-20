"""R2G2.0 HeteroData Cross-PDK de-dimensionalization and causal stage-cutoff guards.

Resolves Audit P0-3 and P1-6:
1. Enforces causal stage-cutoff contracts (`_enforce_stage_cutoff_contract`):
   - `floorplan` (post-Yosys Student) hard-rejects ANY non-NaN standard-cell/pin/IO coordinates,
     `die_width/height/area`, `hpwl_um`, `congestion_*`, `placement_valid > 0`, `hpwl_valid > 0`,
     or `gate|congestion_geom|gate` edges. Passing a `cts` graph into a `floorplan` Student
     transform immediately raises `ValueError`, even if `include_spatial_edges=False`.
   - `cts` (post-`3_place` Teacher) requires `prediction_stage == 'cts'` and rejects `route` cutoffs.
2. Enforces PVT supply voltage (`v_nom`) consistency against `PDKAnchor.vdd_v` (catching e.g.
   GF180 BC 5.5V vs TC 5.0V mismatches fail-closed).
3. Supports `allow_unlabeled=True` for online `3_place` inference before post-route labels exist,
   while preserving all input anti-leakage and finiteness checks.
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Sequence, Tuple

import torch
from torch_geometric.data import HeteroData

from .normalizer import PDKAnchor

CANONICAL_NODE_SCHEMAS: Dict[str, Tuple[str, ...]] = {
    "gate": (
        "x_um", "y_um", "center_x_um", "center_y_um",
        "center_x_normalized", "center_y_normalized",
        "cell_type_id", "cell_function_id",
        "is_sequential_cell", "is_buffer_cell", "is_inverter_cell",
        "is_clock_buffer_cell", "is_clock_gate_cell",
        "drive_strength", "cell_area_um2", "cell_leakage_power",
        "clock_domain_id", "timing_forward_level", "timing_reverse_level",
        "timing_level_valid", "orientation_id", "placement_status_id",
        "placement_valid",
        "congestion_pin_density", "congestion_cell_density", "congestion_net_density",
        "congestion_rudy", "congestion_rudy_pin", "congestion_feature_valid",
        "graph_id",
    ),
    "net": (
        "net_type_id", "pin_count", "fanout", "num_drivers", "num_sinks",
        "connects_macro_flag", "is_clock_net", "clock_domain_id",
        "total_sink_cap_fF", "net_bbox_width_um", "net_bbox_height_um", "hpwl_um",
        "stage_net_count", "stage_direct_net_count", "stage_inferred_backend_net_count",
        "stage_net_split_flag", "stage_net_renamed_flag", "stage_net_anchor_count",
        "stage_net_anchor_coverage", "stage_net_alignment_valid",
        "stage_lineage_ambiguous_flag", "stage_lineage_valid",
        "stage_segment_total_hpwl_um", "stage_segment_max_hpwl_um", "stage_segment_mean_hpwl_um",
        "hpwl_valid", "stage_segment_hpwl_valid", "graph_id",
    ),
    "io_pin": (
        "pin_x_um", "pin_y_um", "pin_x_normalized", "pin_y_normalized",
        "distance_to_die_left_um", "distance_to_die_right_um",
        "distance_to_die_bottom_um", "distance_to_die_top_um",
        "pin_position_valid", "pin_direction_id", "pin_role_id",
        "is_clock_port", "is_driver_pin", "is_sink_pin",
        "is_timing_startpoint", "is_timing_endpoint",
        "clock_domain_id", "clock_period_ns", "clock_uncertainty_ns",
        "clock_constraint_valid", "input_delay_ns", "output_delay_ns",
        "io_constraint_valid", "pin_layer_id",
        "timing_forward_level", "timing_reverse_level", "timing_level_valid",
        "net_type_id", "nearest_tap_distance_um", "graph_id",
    ),
    "pin": (
        "pin_type_id", "pin_role_id", "pin_direction_id",
        "pin_cap_fF", "pin_max_transition_ns", "pin_max_capacitance_fF",
        "cell_type_id", "cell_function_id", "owner_drive_strength",
        "is_clock_pin", "is_data_pin", "is_reset_pin", "is_set_pin",
        "is_enable_pin", "is_sequential_pin", "is_combinational_pin",
        "is_driver_pin", "is_sink_pin", "is_timing_startpoint", "is_timing_endpoint",
        "clock_domain_id", "clock_period_ns", "clock_uncertainty_ns",
        "clock_constraint_valid", "timing_forward_level", "timing_reverse_level",
        "timing_level_valid",
        "pin_x_um", "pin_y_um", "pin_x_normalized", "pin_y_normalized",
        "distance_to_die_left_um", "distance_to_die_right_um",
        "distance_to_die_bottom_um", "distance_to_die_top_um",
        "pin_position_valid", "graph_id",
    ),
}

CANONICAL_GLOBAL_SCHEMA: Tuple[str, ...] = (
    "num_logical_cells", "num_logical_nets", "num_ios", "avg_fanout",
    "die_width_um", "die_height_um", "die_area_um2", "dbu_per_um",
    "place_density", "place_density_is_default", "core_utilization",
    "abc_area", "total_lib_pin_cap_fF", "v_nom", "freq_hz", "num_clocks",
    "min_clock_period_ns", "max_clock_period_ns", "avg_clock_period_ns",
)

FORBIDDEN_LEAKAGE_COLUMNS = frozenset({
    "cell_type_id",
    "pin_layer_id",
    "dbu_per_um",
    "v_nom",
    "cell_leakage_power",
    "graph_id",
})

SUPERVISION_RELATIONS = frozenset({
    "rc_coupling",
    "rc_resistance",
    "timing_path",
})

ENUM_SIZES = {
    "orientation_id": 9,
    "placement_status_id": 4,
    "pin_direction_id": 5,
    "net_type_id": 7,
    "pin_type_id": 15,
    "cell_function_id": 11,
    "pin_role_id": 18,
}

LOGICAL_EDGE_DIMS: Dict[Tuple[str, str, str], int] = {
    ("gate", "has", "pin"): 15,
    ("pin", "rev_has", "gate"): 15,
    ("pin", "connects_to", "net"): 22,
    ("net", "rev_connects_to", "pin"): 22,
    ("io_pin", "connects_to", "net"): 12,
    ("net", "rev_connects_to_io", "io_pin"): 12,
}
SPATIAL_EDGE_TYPE: Tuple[str, str, str] = ("gate", "congestion_geom", "gate")

TRANSFORMED_NODE_DIMS: Dict[str, int] = {
    "gate": 49,
    "net": 34,
    "io_pin": 57,
    "pin": 84,
}
TRANSFORMED_GLOBAL_DIM: int = 21


def _nan_safe_onehot(col: torch.Tensor, num_classes: int) -> torch.Tensor:
    out = torch.zeros((col.shape[0], num_classes), dtype=torch.float32, device=col.device)
    valid = torch.isfinite(col)
    if valid.any():
        idx = col[valid].round().long()
        in_bounds = (idx >= 0) & (idx < num_classes)
        if in_bounds.any():
            rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)[in_bounds]
            out[rows, idx[in_bounds]] = 1.0
    return out


def _clock_domain_flags(col: torch.Tensor) -> torch.Tensor:
    valid = torch.isfinite(col)
    clean = torch.where(valid, col, torch.zeros_like(col))
    is_clocked = (clean > 0.5).to(torch.float32)
    is_secondary = (clean > 1.5).to(torch.float32)
    return torch.stack([is_clocked, is_secondary], dim=-1)


def _masked_log1p_ratio(col: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    out = torch.zeros_like(col, dtype=torch.float32)
    valid = torch.isfinite(col)
    if valid.any():
        out[valid] = torch.log1p(torch.clamp(col[valid].to(torch.float32), min=0.0) / float(scale))
    return out


def _masked_asinh_ratio(col: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    out = torch.zeros_like(col, dtype=torch.float32)
    valid = torch.isfinite(col)
    if valid.any():
        out[valid] = torch.asinh(col[valid].to(torch.float32) / float(scale))
    return out


def _masked_identity(col: torch.Tensor, clip_max: float | None = None) -> torch.Tensor:
    out = torch.zeros_like(col, dtype=torch.float32)
    valid = torch.isfinite(col)
    if valid.any():
        vals = col[valid].to(torch.float32)
        if clip_max is not None:
            vals = torch.clamp(vals, min=-clip_max, max=clip_max)
        out[valid] = vals
    return out


def _verify_schema(actual: Sequence[str] | None, expected: Tuple[str, ...], label: str) -> None:
    if actual is None:
        raise ValueError(f"Missing required R2G2.0 schema metadata on {label}")
    if tuple(actual) != expected:
        raise ValueError(f"R2G2.0 schema mismatch on {label}: got {list(actual)} vs expected {list(expected)}")


def _enforce_stage_cutoff_contract(raw: HeteroData, expected_stage: str | None) -> str:
    """Fail-closed verification that `raw` obeys its declared R2G2.0 causal cutoff."""
    stage = str(raw.get("prediction_stage", "")).strip()
    if stage not in ("floorplan", "placement", "cts", "route"):
        raise ValueError(f"Invalid or missing prediction_stage={stage!r} in HeteroData")
    if expected_stage is not None and stage != expected_stage:
        raise ValueError(
            f"Causal stage mismatch: transform bound to expected_stage={expected_stage!r}, "
            f"but received graph with prediction_stage={stage!r}"
        )

    cutoff = str(raw.get("feature_cutoff", "")).strip()
    expected_cutoffs = {
        "floorplan": {"post_yosys", ""},
        "placement": {"floorplan", ""},
        "cts": {"placement", ""},
        "route": {"cts", ""},
    }
    if cutoff not in expected_cutoffs[stage]:
        raise ValueError(
            f"Causal cutoff violation: prediction_stage={stage!r} cannot have feature_cutoff={cutoff!r}"
        )

    if stage == "floorplan":
        # Post-Yosys Student MUST NEVER contain layout/placement geometry, HPWL, RUDY, or spatial edges!
        if SPATIAL_EDGE_TYPE in raw.edge_types:
            raise ValueError(
                "Causal cutoff violation: floorplan (post-Yosys) graph contains gate|congestion_geom|gate edges"
            )
        gf = raw["global_features"].reshape(1, 19)
        if torch.isfinite(gf[0, 4:7]).any():
            raise ValueError("Causal cutoff violation: floorplan global_features has finite die dimensions")

        gx = raw["gate"].x
        if gx.shape[0] > 0:
            if torch.isfinite(gx[:, 0:6]).any() or (gx[:, 22] > 0).any():
                raise ValueError("Causal cutoff violation: floorplan gate.x contains placed coordinates")
            if torch.isfinite(gx[:, 23:28]).any() or (gx[:, 28] > 0).any():
                raise ValueError("Causal cutoff violation: floorplan gate.x contains layout congestion/RUDY")

        nx = raw["net"].x
        if nx.shape[0] > 0:
            if torch.isfinite(nx[:, 9:12]).any() or torch.isfinite(nx[:, 22:25]).any() or (nx[:, 25:27] > 0).any():
                raise ValueError("Causal cutoff violation: floorplan net.x contains HPWL or bounding-box geometry")

        iox = raw["io_pin"].x
        if iox.shape[0] > 0:
            if torch.isfinite(iox[:, 0:8]).any() or (iox[:, 8] > 0).any() or torch.isfinite(iox[:, 28]).any():
                raise ValueError("Causal cutoff violation: floorplan io_pin.x contains placed pin/tap coordinates")

        px = raw["pin"].x
        if px.shape[0] > 0:
            if torch.isfinite(px[:, 27:35]).any() or (px[:, 35] > 0).any():
                raise ValueError("Causal cutoff violation: floorplan pin.x contains placed pin coordinates")

    return stage


class CrossPDKTensorTransform:
    """Deterministic PyG transform producing Cross-PDK dimensionless, leakage-free `HeteroData`."""

    def __init__(
        self,
        anchor: PDKAnchor,
        *,
        expected_stage: str | None = None,
        include_spatial_edges: bool | None = None,
        mode: str = "physics_dedim",
        allow_unlabeled: bool = False,
        check_vdd_tolerance_v: float = 0.05,
    ) -> None:
        if mode not in ("physics_dedim", "raw_fillna"):
            raise ValueError(f"Unsupported transform mode {mode!r}")
        if expected_stage == "floorplan" and include_spatial_edges:
            raise ValueError("floorplan (post-Yosys) transform cannot enable include_spatial_edges=True")
        self.anchor = anchor
        self.expected_stage = expected_stage
        self.include_spatial_edges = include_spatial_edges
        self.mode = mode
        self.allow_unlabeled = allow_unlabeled
        self.check_vdd_tolerance_v = check_vdd_tolerance_v

    def __call__(
        self,
        raw: HeteroData,
        *,
        graph_targets: Mapping[str, float] | None = None,
    ) -> HeteroData:
        for nt, expected_cols in CANONICAL_NODE_SCHEMAS.items():
            if nt not in raw.node_types:
                raise ValueError(f"Missing required node type {nt!r} in HeteroData")
            _verify_schema(getattr(raw[nt], "x_schema", None), expected_cols, f"node[{nt}].x")
        _verify_schema(raw.get("global_feature_schema"), CANONICAL_GLOBAL_SCHEMA, "global_features")

        stage = _enforce_stage_cutoff_contract(raw, self.expected_stage)

        gf = raw["global_features"].reshape(1, 19)
        if self.mode == "physics_dedim" and torch.isfinite(gf[0, 13]):
            sample_vnom = float(gf[0, 13].item())
            if abs(sample_vnom - self.anchor.vdd_v) > self.check_vdd_tolerance_v:
                raise ValueError(
                    f"PVT corner supply voltage mismatch on platform={self.anchor.platform!r}: "
                    f"sample v_nom={sample_vnom}V vs PDKAnchor.vdd_v={self.anchor.vdd_v}V. "
                    "Bind the sample's active PVT corner via `extract_run_bound_pdk_anchor`."
                )

        a0 = self.anchor.inv1_area_um2 if self.mode == "physics_dedim" else 1.0
        p0 = self.anchor.gcell_pitch_um if self.mode == "physics_dedim" else 1.0
        c0 = self.anchor.inv1_input_cap_ff if self.mode == "physics_dedim" else 1.0
        tau0 = self.anchor.fo4_delay_ns if self.mode == "physics_dedim" else 1.0
        vdd = self.anchor.vdd_v

        out = HeteroData()
        out["prediction_stage"] = stage
        out["design_name"] = str(raw.get("design_name", ""))
        out["platform"] = self.anchor.platform
        out["transform_mode"] = self.mode

        z_vals = self.anchor.conditioning_vector() if self.mode == "physics_dedim" else (0.0,) * 6
        out["z_pdk"] = torch.tensor([z_vals], dtype=torch.float32)

        gx_raw = raw["gate"].x
        gate_area_valid = torch.isfinite(gx_raw[:, 14])
        synth_area_um2 = float(gx_raw[gate_area_valid, 14].sum().item()) if gate_area_valid.any() else 0.0
        synth_area_ge = synth_area_um2 / max(self.anchor.inv1_area_um2, 1e-9)
        out["synth_area_um2"] = torch.tensor([synth_area_um2], dtype=torch.float32)
        out["synth_area_ge"] = torch.tensor([synth_area_ge], dtype=torch.float32)

        # 1. Global features [1, 21]
        die_valid = (torch.isfinite(gf[:, 4]) & torch.isfinite(gf[:, 5]) & torch.isfinite(gf[:, 6])).to(torch.float32)
        pd_valid = torch.isfinite(gf[:, 8]).to(torch.float32)
        cu_valid = torch.isfinite(gf[:, 10]).to(torch.float32)
        clk_valid_mask = torch.isfinite(gf[:, 16]) & (gf[:, 16] > 0.0) & (gf[:, 16].abs() < 1e20)
        clk_valid = clk_valid_mask.to(torch.float32)
        clk_period_fo4 = torch.zeros((1,), dtype=torch.float32)
        if bool(clk_valid_mask.any().item()):
            clk_period_fo4[0] = float(
                torch.clamp(gf[0, 16].to(torch.float32) / float(tau0), min=0.0, max=2500.0).item()
            )
        out["clk_period_fo4"] = clk_period_fo4
        out["clk_period_valid"] = clk_valid

        eff_area_for_global = torch.tensor(
            [synth_area_um2 if float(gf[0, 11]) <= 1.0001 and synth_area_um2 > 0 else float(gf[0, 11])],
            dtype=torch.float32,
        )
        freq_scaled = torch.zeros_like(gf[:, 14], dtype=torch.float32)
        if torch.isfinite(gf[:, 14]).any():
            freq_val = torch.clamp(gf[:, 14].to(torch.float32), min=0.0)
            freq_scaled = (
                torch.log1p(freq_val * tau0 * 1e-9)
                if self.mode == "physics_dedim"
                else torch.log1p(freq_val * 1e-9)
            )

        global_cols = [
            _masked_log1p_ratio(gf[:, 0], 1.0),
            _masked_log1p_ratio(gf[:, 1], 1.0),
            _masked_log1p_ratio(gf[:, 2], 1.0),
            _masked_log1p_ratio(gf[:, 3], 1.0),
            _masked_log1p_ratio(gf[:, 4], p0),
            _masked_log1p_ratio(gf[:, 5], p0),
            _masked_log1p_ratio(gf[:, 6], a0),
            _masked_identity(gf[:, 8], clip_max=2.0),
            _masked_identity(gf[:, 9], clip_max=1.0),
            _masked_identity(gf[:, 10], clip_max=2.0),
            _masked_log1p_ratio(eff_area_for_global, a0),
            _masked_log1p_ratio(gf[:, 12], c0),
            freq_scaled,
            _masked_log1p_ratio(gf[:, 15], 1.0),
            _masked_log1p_ratio(gf[:, 16], tau0),
            _masked_log1p_ratio(gf[:, 17], tau0),
            _masked_log1p_ratio(gf[:, 18], tau0),
            die_valid,
            pd_valid,
            cu_valid,
            clk_valid,
        ]
        out["global_x"] = torch.stack([c.squeeze(0) for c in global_cols], dim=0).unsqueeze(0)
        out["global_x_schema"] = [
            "log_num_cells", "log_num_nets", "log_num_ios", "log_avg_fanout",
            "log_die_w_p0", "log_die_h_p0", "log_die_area_ge",
            "place_density", "place_density_is_default", "core_utilization",
            "log_synth_area_ge", "log_total_pin_cap_c0", "log_freq_tau0", "log_num_clocks",
            "log_min_clk_tau0", "log_max_clk_tau0", "log_avg_clk_tau0",
            "die_geom_valid", "place_density_valid", "core_util_valid", "clock_period_valid",
        ]

        # 2. Gate node features [N_g, 49]
        out["gate"].x = torch.cat([
            _masked_asinh_ratio(gx_raw[:, 0], p0).unsqueeze(-1),
            _masked_asinh_ratio(gx_raw[:, 1], p0).unsqueeze(-1),
            _masked_asinh_ratio(gx_raw[:, 2], p0).unsqueeze(-1),
            _masked_asinh_ratio(gx_raw[:, 3], p0).unsqueeze(-1),
            _masked_identity(gx_raw[:, 4], clip_max=2.0).unsqueeze(-1),
            _masked_identity(gx_raw[:, 5], clip_max=2.0).unsqueeze(-1),
            _nan_safe_onehot(gx_raw[:, 7], ENUM_SIZES["cell_function_id"]),
            _masked_identity(gx_raw[:, 8:13], clip_max=1.0),
            _masked_log1p_ratio(gx_raw[:, 13], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(gx_raw[:, 14], a0).unsqueeze(-1),
            _clock_domain_flags(gx_raw[:, 16]),
            _masked_log1p_ratio(gx_raw[:, 17], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(gx_raw[:, 18], 1.0).unsqueeze(-1),
            _masked_identity(gx_raw[:, 19], clip_max=1.0).unsqueeze(-1),
            _nan_safe_onehot(gx_raw[:, 20], ENUM_SIZES["orientation_id"]),
            _nan_safe_onehot(gx_raw[:, 21], ENUM_SIZES["placement_status_id"]),
            _masked_identity(gx_raw[:, 22], clip_max=1.0).unsqueeze(-1),
            _masked_log1p_ratio(gx_raw[:, 23], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(gx_raw[:, 24], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(gx_raw[:, 25], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(gx_raw[:, 26], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(gx_raw[:, 27], 1.0).unsqueeze(-1),
            _masked_identity(gx_raw[:, 28], clip_max=1.0).unsqueeze(-1),
        ], dim=-1)
        out["gate"].norm_xy = torch.stack([
            _masked_identity(gx_raw[:, 4], clip_max=1.0),
            _masked_identity(gx_raw[:, 5], clip_max=1.0),
        ], dim=-1)
        out["gate"].pos_valid = (_masked_identity(gx_raw[:, 22], clip_max=1.0) > 0.5)

        # 3. Net node features [N_n, 34]
        nx_raw = raw["net"].x
        out["net"].x = torch.cat([
            _nan_safe_onehot(nx_raw[:, 0], ENUM_SIZES["net_type_id"]),
            _masked_log1p_ratio(nx_raw[:, 1], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(nx_raw[:, 2], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(nx_raw[:, 3], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(nx_raw[:, 4], 1.0).unsqueeze(-1),
            _masked_identity(nx_raw[:, 5:7], clip_max=1.0),
            _clock_domain_flags(nx_raw[:, 7]),
            _masked_log1p_ratio(nx_raw[:, 8], c0).unsqueeze(-1),
            _masked_log1p_ratio(nx_raw[:, 9], p0).unsqueeze(-1),
            _masked_log1p_ratio(nx_raw[:, 10], p0).unsqueeze(-1),
            _masked_log1p_ratio(nx_raw[:, 11], p0).unsqueeze(-1),
            _masked_log1p_ratio(nx_raw[:, 12], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(nx_raw[:, 13], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(nx_raw[:, 14], 1.0).unsqueeze(-1),
            _masked_identity(nx_raw[:, 15:17], clip_max=1.0),
            _masked_log1p_ratio(nx_raw[:, 17], 1.0).unsqueeze(-1),
            _masked_identity(nx_raw[:, 18:22], clip_max=1.0),
            _masked_log1p_ratio(nx_raw[:, 22], p0).unsqueeze(-1),
            _masked_log1p_ratio(nx_raw[:, 23], p0).unsqueeze(-1),
            _masked_log1p_ratio(nx_raw[:, 24], p0).unsqueeze(-1),
            _masked_identity(nx_raw[:, 25:27], clip_max=1.0),
        ], dim=-1)

        # 4. IO-Pin node features [N_io, 57]
        iox_raw = raw["io_pin"].x
        tap_valid = torch.isfinite(iox_raw[:, 28]).to(torch.float32).unsqueeze(-1)
        out["io_pin"].x = torch.cat([
            _masked_asinh_ratio(iox_raw[:, 0], p0).unsqueeze(-1),
            _masked_asinh_ratio(iox_raw[:, 1], p0).unsqueeze(-1),
            _masked_identity(iox_raw[:, 2:4], clip_max=2.0),
            _masked_log1p_ratio(iox_raw[:, 4], p0).unsqueeze(-1),
            _masked_log1p_ratio(iox_raw[:, 5], p0).unsqueeze(-1),
            _masked_log1p_ratio(iox_raw[:, 6], p0).unsqueeze(-1),
            _masked_log1p_ratio(iox_raw[:, 7], p0).unsqueeze(-1),
            _masked_identity(iox_raw[:, 8], clip_max=1.0).unsqueeze(-1),
            _nan_safe_onehot(iox_raw[:, 9], ENUM_SIZES["pin_direction_id"]),
            _nan_safe_onehot(iox_raw[:, 10], ENUM_SIZES["pin_role_id"]),
            _masked_identity(iox_raw[:, 11:16], clip_max=1.0),
            _clock_domain_flags(iox_raw[:, 16]),
            _masked_log1p_ratio(iox_raw[:, 17], tau0).unsqueeze(-1),
            _masked_log1p_ratio(iox_raw[:, 18], tau0).unsqueeze(-1),
            _masked_identity(iox_raw[:, 19], clip_max=1.0).unsqueeze(-1),
            _masked_asinh_ratio(iox_raw[:, 20], tau0).unsqueeze(-1),
            _masked_asinh_ratio(iox_raw[:, 21], tau0).unsqueeze(-1),
            _masked_identity(iox_raw[:, 22], clip_max=1.0).unsqueeze(-1),
            _masked_log1p_ratio(iox_raw[:, 24], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(iox_raw[:, 25], 1.0).unsqueeze(-1),
            _masked_identity(iox_raw[:, 26], clip_max=1.0).unsqueeze(-1),
            _nan_safe_onehot(iox_raw[:, 27], ENUM_SIZES["net_type_id"]),
            _masked_log1p_ratio(iox_raw[:, 28], p0).unsqueeze(-1),
            tap_valid,
        ], dim=-1)
        out["io_pin"].is_endpoint = (torch.isfinite(iox_raw[:, 15]) & (iox_raw[:, 15] > 0.5))

        # 5. Pin node features [N_p, 84]
        px_raw = raw["pin"].x
        pin_lib_valids = torch.isfinite(px_raw[:, 3:6]).to(torch.float32)
        out["pin"].x = torch.cat([
            _nan_safe_onehot(px_raw[:, 0], ENUM_SIZES["pin_type_id"]),
            _nan_safe_onehot(px_raw[:, 1], ENUM_SIZES["pin_role_id"]),
            _nan_safe_onehot(px_raw[:, 2], ENUM_SIZES["pin_direction_id"]),
            _masked_log1p_ratio(px_raw[:, 3], c0).unsqueeze(-1),
            _masked_log1p_ratio(px_raw[:, 4], tau0).unsqueeze(-1),
            _masked_log1p_ratio(px_raw[:, 5], c0).unsqueeze(-1),
            pin_lib_valids,
            _nan_safe_onehot(px_raw[:, 7], ENUM_SIZES["cell_function_id"]),
            _masked_log1p_ratio(px_raw[:, 8], 1.0).unsqueeze(-1),
            _masked_identity(px_raw[:, 9:20], clip_max=1.0),
            _clock_domain_flags(px_raw[:, 20]),
            _masked_log1p_ratio(px_raw[:, 21], tau0).unsqueeze(-1),
            _masked_log1p_ratio(px_raw[:, 22], tau0).unsqueeze(-1),
            _masked_identity(px_raw[:, 23], clip_max=1.0).unsqueeze(-1),
            _masked_log1p_ratio(px_raw[:, 24], 1.0).unsqueeze(-1),
            _masked_log1p_ratio(px_raw[:, 25], 1.0).unsqueeze(-1),
            _masked_identity(px_raw[:, 26], clip_max=1.0).unsqueeze(-1),
            _masked_asinh_ratio(px_raw[:, 27], p0).unsqueeze(-1),
            _masked_asinh_ratio(px_raw[:, 28], p0).unsqueeze(-1),
            _masked_identity(px_raw[:, 29:31], clip_max=2.0),
            _masked_log1p_ratio(px_raw[:, 31], p0).unsqueeze(-1),
            _masked_log1p_ratio(px_raw[:, 32], p0).unsqueeze(-1),
            _masked_log1p_ratio(px_raw[:, 33], p0).unsqueeze(-1),
            _masked_log1p_ratio(px_raw[:, 34], p0).unsqueeze(-1),
            _masked_identity(px_raw[:, 35], clip_max=1.0).unsqueeze(-1),
        ], dim=-1)
        out["pin"].is_endpoint = (torch.isfinite(px_raw[:, 19]) & (px_raw[:, 19] > 0.5))

        # 6. Bidirectional logical message-passing edges (cell_type_id stripped from gate->pin!)
        gp_idx = raw["gate", "has", "pin"].edge_index.long()
        gp_attr_raw = raw["gate", "has", "pin"].edge_attr
        gp_attr = _nan_safe_onehot(gp_attr_raw[:, 1], ENUM_SIZES["pin_type_id"])
        out["gate", "has", "pin"].edge_index = gp_idx
        out["gate", "has", "pin"].edge_attr = gp_attr
        out["pin", "rev_has", "gate"].edge_index = gp_idx.flip(0)
        out["pin", "rev_has", "gate"].edge_attr = gp_attr

        pn_idx = raw["pin", "connects_to", "net"].edge_index.long()
        pn_attr_raw = raw["pin", "connects_to", "net"].edge_attr
        pn_attr = torch.cat([
            _nan_safe_onehot(pn_attr_raw[:, 0], ENUM_SIZES["pin_type_id"]),
            _nan_safe_onehot(pn_attr_raw[:, 1], ENUM_SIZES["net_type_id"]),
        ], dim=-1)
        out["pin", "connects_to", "net"].edge_index = pn_idx
        out["pin", "connects_to", "net"].edge_attr = pn_attr
        out["net", "rev_connects_to", "pin"].edge_index = pn_idx.flip(0)
        out["net", "rev_connects_to", "pin"].edge_attr = pn_attr

        ion_idx = raw["io_pin", "connects_to", "net"].edge_index.long()
        ion_attr_raw = raw["io_pin", "connects_to", "net"].edge_attr
        ion_attr = torch.cat([
            _nan_safe_onehot(ion_attr_raw[:, 0], ENUM_SIZES["pin_direction_id"]),
            _nan_safe_onehot(ion_attr_raw[:, 1], ENUM_SIZES["net_type_id"]),
        ], dim=-1)
        out["io_pin", "connects_to", "net"].edge_index = ion_idx
        out["io_pin", "connects_to", "net"].edge_attr = ion_attr
        out["net", "rev_connects_to_io", "io_pin"].edge_index = ion_idx.flip(0)
        out["net", "rev_connects_to_io", "io_pin"].edge_attr = ion_attr

        # 7. Spatial geometry edges (`gate|congestion_geom|gate`) ONLY for placement-aware stages
        want_spatial = (
            self.include_spatial_edges
            if self.include_spatial_edges is not None
            else (stage in ("cts", "route"))
        )
        if want_spatial:
            if stage not in ("cts", "route"):
                raise ValueError(f"Spatial congestion_geom edges are illegal at prediction_stage={stage!r}")
            if SPATIAL_EDGE_TYPE in raw.edge_types:
                cg_idx = raw[SPATIAL_EDGE_TYPE].edge_index.long()
                cg_dist = raw[SPATIAL_EDGE_TYPE].edge_attr[:, 0]
                cg_attr = _masked_log1p_ratio(cg_dist, p0).unsqueeze(-1)
            else:
                cg_idx = torch.zeros((2, 0), dtype=torch.long)
                cg_attr = torch.zeros((0, 1), dtype=torch.float32)
            out[SPATIAL_EDGE_TYPE].edge_index = cg_idx
            out[SPATIAL_EDGE_TYPE].edge_attr = cg_attr

        # 8. Dimensionless multi-task node & graph targets
        #    Supports three tiers cleanly:
        #    - Full post-route SPEF samples (`has_node_labels` and `final_measurements_valid > 0`),
        #    - Cutoff outcome-only samples (e.g. DRT timeout or CTS abort backfilled without SPEF:
        #      `graph_targets is not None`, node/pin/net `y_mask` forced all-False while `route_fail`
        #      validity follows `graph_targets`), and
        #    - Online pre-route inference (`allow_unlabeled=True`, `graph_targets is None`).
        has_node_labels = all(
            hasattr(raw[nt], "y") and hasattr(raw[nt], "y_valid_mask")
            for nt in ("gate", "net", "pin", "io_pin")
        )
        final_meas_ok = (
            float(graph_targets.get("final_measurements_valid", 1.0)) > 0.5
            if graph_targets is not None
            else True
        )
        if has_node_labels and final_meas_ok:
            self._attach_node_targets(raw, out, p0=p0, c0=c0, tau0=tau0, vdd=vdd)
            self._attach_graph_targets(out, graph_targets=graph_targets, tau0=tau0)
        elif graph_targets is not None:
            self._attach_masked_empty_node_targets(raw, out)
            self._attach_graph_targets(out, graph_targets=graph_targets, tau0=tau0, force_unmeasured_invalid=(not final_meas_ok))
        elif not self.allow_unlabeled:
            raise ValueError(
                f"HeteroData ({out['design_name']}) lacks post-route supervision labels; "
                "pass allow_unlabeled=True ONLY for online stage-cutoff inference."
            )

        assert_cross_pdk_clean(out, require_labels=(graph_targets is not None or not self.allow_unlabeled))
        return out

    @staticmethod
    def _attach_masked_empty_node_targets(raw: HeteroData, out: HeteroData) -> None:
        """Initialize zeroed `y_target` with all-False `y_mask` so outcome-only samples batch cleanly."""
        for nt in ("gate", "net", "pin", "io_pin"):
            n_rows = int(raw[nt].x.shape[0])
            out[nt].y_target = torch.zeros((n_rows, 2), dtype=torch.float32)
            out[nt].y_mask = torch.zeros((n_rows, 2), dtype=torch.bool)

    def _attach_node_targets(
        self,
        raw: HeteroData,
        out: HeteroData,
        *,
        p0: float,
        c0: float,
        tau0: float,
        vdd: float,
    ) -> None:
        gy = raw["gate"].y.to(torch.float32)
        gm = raw["gate"].y_valid_mask.bool() & torch.isfinite(gy)
        gt = torch.zeros_like(gy)
        if gm[:, 0].any():
            gt[gm[:, 0], 0] = torch.clamp(gy[gm[:, 0], 0], min=0.0, max=10.0)
        if gm[:, 1].any():
            gt[gm[:, 1], 1] = torch.clamp((gy[gm[:, 1], 1] * 1e-3) / max(vdd, 0.1), min=0.0, max=2.0)
        out["gate"].y_target = gt
        out["gate"].y_mask = gm

        ny = raw["net"].y.to(torch.float32)
        nm = raw["net"].y_valid_mask.bool() & torch.isfinite(ny)
        nt = torch.zeros_like(ny)
        if nm[:, 0].any():
            nt[nm[:, 0], 0] = torch.log1p(torch.clamp(ny[nm[:, 0], 0], min=0.0) / p0)
        if nm[:, 1].any():
            cap_scale = (1000.0 / c0) if self.mode == "physics_dedim" else 1000.0
            nt[nm[:, 1], 1] = torch.log1p(torch.clamp(ny[nm[:, 1], 1], min=0.0) * cap_scale)
        out["net"].y_target = nt
        out["net"].y_mask = nm

        for ntype in ("pin", "io_pin"):
            py = raw[ntype].y.to(torch.float32)
            # Reject OpenSTA `1e30` (`|py| >= 1e20`) unconstrained sentinels!
            pm = raw[ntype].y_valid_mask.bool() & torch.isfinite(py) & (py.abs() < 1e20)
            pt = torch.zeros_like(py)
            if pm[:, 0].any():
                pt[pm[:, 0], 0] = torch.clamp(py[pm[:, 0], 0] / tau0, min=-2500.0, max=2500.0)
            if pm[:, 1].any():
                pt[pm[:, 1], 1] = torch.clamp(py[pm[:, 1], 1] / tau0, min=-2500.0, max=2500.0)
            out[ntype].y_target = pt
            out[ntype].y_mask = pm

    def _attach_graph_targets(
        self,
        out: HeteroData,
        *,
        graph_targets: Mapping[str, float] | None,
        tau0: float,
        force_unmeasured_invalid: bool = False,
    ) -> None:
        gt = dict(graph_targets or {})
        if force_unmeasured_invalid:
            p95_cong = 0.0
            p95_valid = False
            wns_fo4 = 0.0
            wns_valid = False
            log_inflation = 0.0
            inflation_valid = False
        else:
            p95_cong = float(gt.get("p95_congestion", float("nan")))
            p95_valid = math.isfinite(p95_cong)
            if not p95_valid and hasattr(out["gate"], "y_mask") and out["gate"].y_mask[:, 0].any():
                vals = out["gate"].y_target[out["gate"].y_mask[:, 0], 0]
                p95_cong = float(torch.quantile(vals, 0.95).item())
                p95_valid = True
            if not p95_valid:
                p95_cong = 0.0

            raw_wns = float(gt.get("setup_wns_ns", float("nan")))
            if math.isfinite(raw_wns) and abs(raw_wns) < 1e20:
                wns_fo4 = max(-2500.0, min(2500.0, raw_wns / tau0))
                wns_valid = True
            else:
                slacks: List[torch.Tensor] = []
                for ntype in ("pin", "io_pin"):
                    if hasattr(out[ntype], "y_mask") and out[ntype].y_mask[:, 0].any():
                        slacks.append(out[ntype].y_target[out[ntype].y_mask[:, 0], 0])
                if slacks:
                    wns_fo4 = float(torch.cat(slacks).min().item())
                    wns_valid = True
                else:
                    wns_fo4 = 0.0
                    wns_valid = False

            synth_area = float(out["synth_area_um2"].item())
            routed_area = float(gt.get("routed_stdcell_area_um2", float("nan")))
            if math.isfinite(routed_area) and routed_area > 0 and synth_area > 0:
                inflation = max(0.25, min(20.0, routed_area / synth_area))
                log_inflation = math.log(inflation)
                inflation_valid = True
            else:
                log_inflation = 0.0
                inflation_valid = False

        # Never fabricate `route_fail_valid = True` when `graph_targets` has no verified DRC/route outcome!
        route_fail_valid = bool(float(gt.get("route_fail_valid", 0.0)) > 0.5)
        route_fail = float(gt.get("route_fail", 0.0)) if route_fail_valid else 0.0

        out["graph_y"] = torch.tensor(
            [[route_fail, log_inflation, wns_fo4, p95_cong]],
            dtype=torch.float32,
        )
        out["graph_y_mask"] = torch.tensor(
            [[route_fail_valid, inflation_valid, wns_valid, p95_valid]],
            dtype=torch.bool,
        )


def assert_cross_pdk_clean(data: HeteroData, *, require_labels: bool = True) -> None:
    """Fail-closed anti-leakage and numerical-finiteness gate on transformed `HeteroData`."""
    for et in data.edge_types:
        if et[1] in SUPERVISION_RELATIONS:
            raise AssertionError(f"Supervision relation leaked into message-passing edge_types: {et}")
        if not torch.isfinite(data[et].edge_attr).all():
            raise AssertionError(f"Non-finite values in edge_attr of {et}")

    if str(data.get("prediction_stage", "")) == "floorplan" and SPATIAL_EDGE_TYPE in data.edge_types:
        raise AssertionError("Spatial edge leaked into floorplan transformed graph")

    for col_name in data.get("global_x_schema", []):
        if col_name in FORBIDDEN_LEAKAGE_COLUMNS:
            raise AssertionError(f"Forbidden platform column leaked into global_x_schema: {col_name}")

    if not torch.isfinite(data["global_x"]).all():
        raise AssertionError("Non-finite values in global_x")
    if not torch.isfinite(data["z_pdk"]).all():
        raise AssertionError("Non-finite values in z_pdk")

    if require_labels:
        if "graph_y" not in data or not torch.isfinite(data["graph_y"]).all():
            raise AssertionError("Missing or non-finite values in graph_y")

    for nt, exp_dim in TRANSFORMED_NODE_DIMS.items():
        x = data[nt].x
        if x.ndim != 2 or x.shape[1] != exp_dim:
            raise AssertionError(f"Unexpected {nt}.x shape {tuple(x.shape)}; expected (*, {exp_dim})")
        if not torch.isfinite(x).all():
            raise AssertionError(f"Non-finite values remained in transformed {nt}.x")
        if require_labels:
            if not hasattr(data[nt], "y_target") or not torch.isfinite(data[nt].y_target).all():
                raise AssertionError(f"Missing or non-finite values in transformed {nt}.y_target")
