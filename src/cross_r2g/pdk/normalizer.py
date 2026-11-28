"""Physics-informed PDK anchor representation and feature de-dimensionalization.

Eliminates the three Cross-PDK transfer traps identified in R2G2.0:
1. Categorical vocabulary collision (`cell_type_id`, `pin_layer_id` are dropped/masked).
2. Multi-order dimensional scale shift across 180nm -> 130nm -> 45nm -> 7nm.
3. Gate-dominated vs. interconnect-dominated physics shift (captured via `z_pdk` FiLM conditioning).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Mapping


@dataclass(frozen=True)
class PDKAnchor:
    """Reference physical constants for one PDK library used for dimensionless scaling."""

    platform: str
    vdd_v: float
    inv1_area_um2: float        # A_0: minimum unit inverter area (Gate-Equivalent unit)
    gcell_pitch_um: float       # p_0: R2G2.0 ~15-track GCell grid step (or std-cell row height)
    inv1_input_cap_ff: float    # C_0: minimum unit inverter input pin capacitance
    fo4_delay_ns: float         # tau_0: intrinsic FO4 inverter delay
    num_routing_layers: int
    wire_rc_per_pitch_ns: float # R_pitch * C_pitch intrinsic interconnect RC product per p_0

    def __post_init__(self) -> None:
        for field_name in ("vdd_v", "inv1_area_um2", "gcell_pitch_um", "inv1_input_cap_ff", "fo4_delay_ns"):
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
            math.log10(max(interconnect_to_gate_ratio, 1e-9)),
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
        out: Dict[str, float | None] = {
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
        return out


DEFAULT_APPROX_ANCHORS: Mapping[str, PDKAnchor] = {
    # Initial reference priors; exact values should be extracted per-library from Liberty/TechLEF.
    "gf180": PDKAnchor("gf180", 5.0, 32.2, 8.4, 4.5, 0.220, 5, 0.0004),
    "sky130hd": PDKAnchor("sky130hd", 1.8, 3.75, 6.9, 1.7, 0.095, 5, 0.0006),
    "sky130hs": PDKAnchor("sky130hs", 1.8, 5.33, 7.2, 2.4, 0.068, 5, 0.0006),
    "nangate45": PDKAnchor("nangate45", 1.1, 0.798, 2.1, 1.5, 0.024, 10, 0.0003),
    "asap7": PDKAnchor("asap7", 0.70, 0.0437, 0.81, 0.28, 0.0065, 9, 0.0009),
}
