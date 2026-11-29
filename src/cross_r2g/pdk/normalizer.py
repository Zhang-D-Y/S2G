"""Physics-informed PDK anchor representation and feature de-dimensionalization.

Eliminates the three Cross-PDK transfer traps identified in R2G2.0:
1. Categorical vocabulary collision (`cell_type_id`, `pin_layer_id` are dropped/masked).
2. Multi-order dimensional scale shift across 180nm -> 130nm -> 45nm -> 7nm.
3. Gate-dominated vs. interconnect-dominated physics shift (captured via `z_pdk` FiLM conditioning).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping


@dataclass(frozen=True)
class PDKAnchor:
    """Reference physical constants for one PDK library used for dimensionless scaling."""

    platform: str
    vdd_v: float
    inv1_area_um2: float        # A_0: minimum unit inverter area (Gate-Equivalent unit)
    gcell_pitch_um: float       # p_0: R2G2.0 15-track GCell grid step (3rd routing layer pitch * 15)
    inv1_input_cap_ff: float    # C_0: minimum unit inverter input pin capacitance (fF)
    fo4_delay_ns: float         # tau_0: closed-loop FO4 inverter delay (ns)
    num_routing_layers: int
    wire_rc_per_pitch_ns: float # R_pitch * C_pitch intrinsic interconnect RC product per p_0 (ns)
    reference_cell: str = ""

    def __post_init__(self) -> None:
        for field_name in (
            "vdd_v",
            "inv1_area_um2",
            "gcell_pitch_um",
            "inv1_input_cap_ff",
            "fo4_delay_ns",
            "wire_rc_per_pitch_ns",
        ):
            val = getattr(self, field_name)
            if not (isinstance(val, (int, float)) and math.isfinite(val) and val > 0):
                raise ValueError(f"PDKAnchor.{field_name} must be finite and > 0, got {val!r}")
        if self.num_routing_layers < 2:
            raise ValueError(f"num_routing_layers must be >= 2, got {self.num_routing_layers}")

    def conditioning_vector(self) -> tuple[float, ...]:
        """6-D continuous PDK physics descriptor z_PDK for FiLM conditioning."""
        interconnect_to_gate_ratio = self.wire_rc_per_pitch_ns / self.fo4_delay_ns
        return (
            math.log10(self.inv1_area_um2),
            math.log10(self.gcell_pitch_um),
            math.log10(self.inv1_input_cap_ff),
            math.log10(self.fo4_delay_ns),
            float(self.num_routing_layers) / 10.0,
            math.log10(max(interconnect_to_gate_ratio, 1e-12)),
        )

    def normalize_scalar_metrics(
        self,
        *,
        area_um2: float | None = None,
        hpwl_um: float | None = None,
        cap_ff: float | None = None,
        slack_ns: float | None = None,
        clock_period_ns: float | None = None,
    ) -> Dict[str, float | None]:
        """Convert raw dimensional physical quantities into cross-PDK dimensionless units."""
        return {
            "area_ge": (area_um2 / self.inv1_area_um2) if area_um2 is not None else None,
            "hpwl_pitches": (hpwl_um / self.gcell_pitch_um) if hpwl_um is not None else None,
            "cap_inv1_loads": (cap_ff / self.inv1_input_cap_ff) if cap_ff is not None else None,
            "slack_fo4": (slack_ns / self.fo4_delay_ns) if slack_ns is not None else None,
            "slack_period_ratio": (
                slack_ns / clock_period_ns
                if (slack_ns is not None and clock_period_ns is not None and clock_period_ns > 0)
                else None
            ),
        }

    def to_dict(self) -> Dict[str, Any]:
        rec = asdict(self)
        rec["z_pdk"] = [round(v, 6) for v in self.conditioning_vector()]
        return rec

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PDKAnchor":
        return cls(
            platform=str(raw["platform"]).lower(),
            vdd_v=float(raw["vdd_v"]),
            inv1_area_um2=float(raw["inv1_area_um2"]),
            gcell_pitch_um=float(raw["gcell_pitch_um"]),
            inv1_input_cap_ff=float(raw["inv1_input_cap_ff"]),
            fo4_delay_ns=float(raw["fo4_delay_ns"]),
            num_routing_layers=int(raw["num_routing_layers"]),
            wire_rc_per_pitch_ns=float(raw["wire_rc_per_pitch_ns"]),
            reference_cell=str(raw.get("reference_cell", "")),
        )


DEFAULT_APPROX_ANCHORS: Mapping[str, PDKAnchor] = {
    "gf180": PDKAnchor("gf180", 5.0, 9.05, 8.4, 2.5, 0.220, 5, 2.15e-6, "gf180mcu_fd_sc_mcu7t5v0__inv_1"),
    "sky130hd": PDKAnchor("sky130hd", 1.8, 3.7536, 6.9, 2.302, 0.095, 6, 7.90e-6, "sky130_fd_sc_hd__inv_1"),
    "sky130hs": PDKAnchor("sky130hs", 1.8, 4.7952, 7.2, 2.950, 0.068, 6, 9.50e-6, "sky130_fd_sc_hs__inv_1"),
    "nangate45": PDKAnchor("nangate45", 1.1, 0.532, 2.1, 1.700, 0.024, 10, 1.64e-6, "INV_X1"),
    "asap7": PDKAnchor("asap7", 0.70, 0.04374, 0.54, 0.28, 0.0085, 9, 1.63e-6, "INVx1_ASAP7_75t_R"),
}


def load_pdk_anchors(anchors_json_path: str | Path | None = None) -> Dict[str, PDKAnchor]:
    """Load frozen PDK anchors from `configs/pdk_anchors.json` if available, merged over defaults."""
    merged: Dict[str, PDKAnchor] = dict(DEFAULT_APPROX_ANCHORS)
    if anchors_json_path is None:
        repo_root = Path(__file__).resolve().parents[3]
        candidate = repo_root / "configs" / "pdk_anchors.json"
        if candidate.is_file():
            anchors_json_path = candidate
    if anchors_json_path is not None and Path(anchors_json_path).is_file():
        payload = json.loads(Path(anchors_json_path).read_text(encoding="utf-8"))
        for k, rec in payload.get("anchors", {}).items():
            merged[k.lower()] = PDKAnchor.from_dict(rec)
    return merged


def resolve_pdk_anchor(platform: str, anchors_json_path: str | Path | None = None) -> PDKAnchor:
    """Return the `PDKAnchor` for `platform` (case-insensitive), raising KeyError if unknown."""
    key = platform.strip().lower()
    anchors = load_pdk_anchors(anchors_json_path)
    if key not in anchors:
        raise KeyError(f"Unknown PDK platform {platform!r}; supported: {sorted(anchors)}")
    return anchors[key]
