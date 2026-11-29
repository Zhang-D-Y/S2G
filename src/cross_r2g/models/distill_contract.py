"""Scheme 2: Teacher (`cts`) -> Student (`floorplan`) Distillation & Candidate Funnel Contract.

Resolves Audit Round-1 (P1-5) and Round-2 (P1-5):
1. Makes all-infeasible candidate pool handling an explicit, auditable policy (`AllInfeasiblePolicy`):
   - `KEEP_PARENT_NO_OP` (default): promotes `0` candidates (`selected=[]`) so no full PnR budget is
     wasted on candidates predicted to violate area/risk caps, preserving the verified parent design.
   - `EXPLORATORY_LEAST_RISK`: promotes up to `top_k` least-risk candidates ONLY with
     `exploratory_fallback_used=True` so `FlowCostLedger.record_verified_signoff(..., exploratory=True)`
     accounts for exploratory fallback separately.
2. Rejects non-finite (`NaN`/`Inf`) candidate predictions inside `select_distilled_funnel`.
3. `evaluate_candidate_pool_regret(...)` accounts explicitly for **failed queries** (pools where at least
   one oracle-feasible candidate exists, yet the funnel either abstained without a feasible parent or
   promoted an actually infeasible candidate that violated strict signoff or the area cap), reporting both
   penalized `top1_wns_regret_fo4` (inclusive of failed queries) and `conditional_wns_regret_fo4`.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, Iterable, List, Mapping


class AllInfeasiblePolicy(str, Enum):
    KEEP_PARENT_NO_OP = "keep_parent_no_op"
    EXPLORATORY_LEAST_RISK = "exploratory_least_risk"


@dataclass(frozen=True)
class FunnelCandidatePrediction:
    """Student-predicted post-route outcome on a candidate's post-Yosys `floorplan` graph."""

    candidate_id: str
    rtl_hash: str
    mapped_wl_fingerprint: str
    pred_route_risk: float            # [0, 1] probability of DRC / routing failure
    pred_area_inflation_ratio: float  # Expected final_routed_area / synth_area
    synth_area_ge: float              # Post-Yosys area in Gate-Equivalents (A / A_INV1)
    pred_slack_fo4: float             # Expected post-RCX worst setup slack in FO4 units

    @property
    def pred_final_area_ge(self) -> float:
        return self.synth_area_ge * self.pred_area_inflation_ratio

    def is_finite_valid(self) -> bool:
        return (
            math.isfinite(self.pred_route_risk)
            and 0.0 <= self.pred_route_risk <= 1.0
            and math.isfinite(self.pred_area_inflation_ratio)
            and self.pred_area_inflation_ratio > 0.0
            and math.isfinite(self.synth_area_ge)
            and self.synth_area_ge > 0.0
            and math.isfinite(self.pred_slack_fo4)
        )


@dataclass(frozen=True)
class FunnelSelectionResult:
    """Auditable funnel selection outcome distinguishing confident promotions from all-infeasible pools."""

    selected: List[FunnelCandidatePrediction]
    unique_candidates: int
    feasible_candidates: int
    status: str  # "feasible_selected" | "empty_pool" | "all_infeasible_keep_parent" | "all_infeasible_exploratory"
    exploratory_fallback_used: bool


def select_distilled_funnel(
    candidates: Iterable[FunnelCandidatePrediction],
    *,
    max_final_area_ge: float | None = None,
    max_route_risk: float = 0.35,
    top_k: int = 1,
    on_all_infeasible: AllInfeasiblePolicy | str = AllInfeasiblePolicy.KEEP_PARENT_NO_OP,
) -> FunnelSelectionResult:
    """Deduplicate by WL fingerprint, enforce area/risk caps, and apply explicit all-infeasible policy."""
    policy = AllInfeasiblePolicy(on_all_infeasible)
    seen_fingerprints: set[str] = set()
    unique: List[FunnelCandidatePrediction] = []
    for c in candidates:
        if c.mapped_wl_fingerprint in seen_fingerprints:
            continue
        seen_fingerprints.add(c.mapped_wl_fingerprint)
        unique.append(c)

    if not unique or top_k <= 0:
        return FunnelSelectionResult(
            selected=[],
            unique_candidates=len(unique),
            feasible_candidates=0,
            status="empty_pool",
            exploratory_fallback_used=False,
        )

    def is_feasible(c: FunnelCandidatePrediction) -> bool:
        if not c.is_finite_valid():
            return False
        if c.pred_route_risk > max_route_risk:
            return False
        if max_final_area_ge is not None:
            if not math.isfinite(max_final_area_ge) or c.pred_final_area_ge > max_final_area_ge:
                return False
        return True

    feasible = [c for c in unique if is_feasible(c)]
    if feasible:
        ranked = sorted(
            feasible,
            key=lambda c: (-c.pred_slack_fo4, c.pred_route_risk, c.pred_final_area_ge, c.candidate_id),
        )
        return FunnelSelectionResult(
            selected=ranked[:top_k],
            unique_candidates=len(unique),
            feasible_candidates=len(feasible),
            status="feasible_selected",
            exploratory_fallback_used=False,
        )

    if policy == AllInfeasiblePolicy.KEEP_PARENT_NO_OP:
        return FunnelSelectionResult(
            selected=[],
            unique_candidates=len(unique),
            feasible_candidates=0,
            status="all_infeasible_keep_parent",
            exploratory_fallback_used=False,
        )

    finite_unique = [c for c in unique if c.is_finite_valid()]
    if not finite_unique:
        return FunnelSelectionResult(
            selected=[],
            unique_candidates=len(unique),
            feasible_candidates=0,
            status="all_infeasible_keep_parent",
            exploratory_fallback_used=False,
        )

    exploratory_ranked = sorted(
        finite_unique,
        key=lambda c: (c.pred_route_risk, c.pred_final_area_ge, -c.pred_slack_fo4, c.candidate_id),
    )
    return FunnelSelectionResult(
        selected=exploratory_ranked[:top_k],
        unique_candidates=len(unique),
        feasible_candidates=0,
        status="all_infeasible_exploratory",
        exploratory_fallback_used=True,
    )


def rank_distilled_funnel(
    candidates: Iterable[FunnelCandidatePrediction],
    *,
    max_final_area_ge: float | None = None,
    max_route_risk: float = 0.35,
    top_k: int = 1,
    on_all_infeasible: AllInfeasiblePolicy | str = AllInfeasiblePolicy.KEEP_PARENT_NO_OP,
) -> List[FunnelCandidatePrediction]:
    """Convenience list wrapper over `select_distilled_funnel` (defaults to `KEEP_PARENT_NO_OP`!)."""
    return select_distilled_funnel(
        candidates,
        max_final_area_ge=max_final_area_ge,
        max_route_risk=max_route_risk,
        top_k=top_k,
        on_all_infeasible=on_all_infeasible,
    ).selected


@dataclass(frozen=True)
class CandidateGroundTruth:
    """Verified backend ground truth for one candidate in a parent RTL rewrite pool."""

    candidate_id: str
    strict_clean: bool
    final_area_ge: float
    verified_wns_fo4: float


def evaluate_candidate_pool_regret(
    selection: FunnelSelectionResult,
    ground_truth: Mapping[str, CandidateGroundTruth],
    *,
    parent_baseline: CandidateGroundTruth | None = None,
    max_final_area_ge: float | None = None,
    infeasible_penalty_fo4: float = 5.0,
) -> Dict[str, Any]:
    """Evaluate real backend hit rate and Top-1 slack regret (including failed queries!)."""
    def _truly_feasible(gt: CandidateGroundTruth) -> bool:
        if not gt.strict_clean:
            return False
        if not math.isfinite(gt.final_area_ge) or gt.final_area_ge <= 0.0:
            return False
        if not math.isfinite(gt.verified_wns_fo4):
            return False
        if max_final_area_ge is not None and gt.final_area_ge > max_final_area_ge:
            return False
        return True

    oracle_feasible = [gt for gt in ground_truth.values() if _truly_feasible(gt)]
    parent_ok = parent_baseline is not None and _truly_feasible(parent_baseline)
    oracle_candidates_wns = [gt.verified_wns_fo4 for gt in oracle_feasible]
    if parent_ok and parent_baseline is not None:
        oracle_candidates_wns.append(parent_baseline.verified_wns_fo4)
    oracle_best_wns = max(oracle_candidates_wns) if oracle_candidates_wns else None
    query_solvable = oracle_best_wns is not None

    if not selection.selected:
        if parent_ok and parent_baseline is not None:
            achieved_wns: float | None = parent_baseline.verified_wns_fo4
            hit = True
        else:
            achieved_wns = None
            hit = False
        pnr_runs_spent = 0
    else:
        evaluated = [ground_truth[c.candidate_id] for c in selection.selected if c.candidate_id in ground_truth]
        pnr_runs_spent = len(evaluated)
        valid_eval = [gt for gt in evaluated if _truly_feasible(gt)]
        if valid_eval:
            hit = True
            achieved_wns = max(gt.verified_wns_fo4 for gt in valid_eval)
        elif parent_ok and parent_baseline is not None:
            hit = False
            achieved_wns = parent_baseline.verified_wns_fo4
        else:
            hit = False
            achieved_wns = None

    query_failed = bool(query_solvable and not hit)
    conditional_regret: float | None = None
    penalized_regret: float | None = None
    if oracle_best_wns is not None:
        if achieved_wns is not None:
            conditional_regret = round(oracle_best_wns - achieved_wns, 4)
            penalized_regret = conditional_regret
        else:
            # Failed query on an oracle-solvable pool: penalize below worst finite pool slack / 0.0
            # instead of dropping the query as `None` (preventing survivorship bias!).
            finite_pool_slacks = [
                gt.verified_wns_fo4 for gt in ground_truth.values() if math.isfinite(gt.verified_wns_fo4)
            ]
            failure_floor = min(finite_pool_slacks + [0.0]) - abs(float(infeasible_penalty_fo4))
            penalized_regret = round(oracle_best_wns - failure_floor, 4)

    return {
        "pool_size": len(ground_truth),
        "oracle_feasible_count": len(oracle_feasible),
        "query_solvable": query_solvable,
        "query_failed": query_failed,
        "funnel_status": selection.status,
        "exploratory_fallback_used": selection.exploratory_fallback_used,
        "pnr_runs_spent": pnr_runs_spent,
        "feasible_hit": hit,
        "achieved_wns_fo4": achieved_wns,
        "oracle_best_wns_fo4": oracle_best_wns,
        "conditional_wns_regret_fo4": conditional_regret,
        "top1_wns_regret_fo4": penalized_regret,
    }
