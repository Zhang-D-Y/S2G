"""Scheme 2: Teacher (`cts`) -> Student (`floorplan`) Distillation & Candidate Funnel Contract.

Exploits the R2G2.0 invariant that `floorplan` (post-Yosys) and `cts` (`3_place.def`)
share the exact same canonical `(gate, net, io_pin, pin)` node ordering.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List


@dataclass(frozen=True)
class FunnelCandidatePrediction:
    """Student-predicted post-route outcome on a candidate's post-Yosys `floorplan` graph."""

    candidate_id: str
    rtl_hash: str
    mapped_wl_fingerprint: str
    pred_route_risk: float         # [0, 1] probability of DRC / routing failure
    pred_area_inflation_ratio: float  # Expected final_routed_area / synth_area
    synth_area_ge: float           # Post-Yosys area in Gate-Equivalents (A / A_INV1)
    pred_slack_fo4: float          # Expected post-RCX worst setup slack in FO4 units

    @property
    def pred_final_area_ge(self) -> float:
        return self.synth_area_ge * self.pred_area_inflation_ratio


def rank_distilled_funnel(
    candidates: Iterable[FunnelCandidatePrediction],
    *,
    max_final_area_ge: float | None = None,
    max_route_risk: float = 0.35,
    top_k: int = 1,
) -> List[FunnelCandidatePrediction]:
    """Select top-K unique mapped candidates predicted to survive routing within area bounds."""
    seen_fingerprints: set[str] = set()
    unique: List[FunnelCandidatePrediction] = []
    for c in candidates:
        if c.mapped_wl_fingerprint in seen_fingerprints:
            continue
        seen_fingerprints.add(c.mapped_wl_fingerprint)
        unique.append(c)

    def is_feasible(c: FunnelCandidatePrediction) -> bool:
        if c.pred_route_risk > max_route_risk:
            return False
        if max_final_area_ge is not None and c.pred_final_area_ge > max_final_area_ge:
            return False
        return True

    feasible = [c for c in unique if is_feasible(c)]
    pool = feasible if feasible else unique

    # Primary: higher predicted signoff slack (FO4); Secondary: lower route risk; Tertiary: smaller final area
    ranked = sorted(
        pool,
        key=lambda c: (-c.pred_slack_fo4, c.pred_route_risk, c.pred_final_area_ge, c.candidate_id),
    )
    return ranked[: max(0, top_k)]
