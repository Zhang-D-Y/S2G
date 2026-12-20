"""Scheme 1: Stage-3 (`3_place`) Early-Stopping & Stage-Transition Triage Policy.

Resolves Audit P1-4:
1. Defines `stage_belief_shift = r_place - r_topo` explicitly as the inter-stage prediction
   shift between nested information sets (`post-Yosys` -> `post-3_place`), rather than claiming
   uncalibrated model residuals are purely causal layout effects.
2. Fixes the misclassification bug when `r_place < r_topo` (negative `stage_belief_shift`) with
   negative predicted slack: when synthesis-stage risk already dominates (`r_topo >= moderate_topo_risk_min`
   and `stage_belief_shift <= min_positive_layout_shift`), escalates to L3 RTL rewrite rather than
   falsely claiming "extrinsic layout risk dominates".
3. Introduces an explicit uncertainty/evidence guard (`evidence_status="insufficient_evidence_continue"`):
   when predicted failure risk or slack violation sits inside the calibration uncertainty margin,
   continues the flow to gather ground-truth signoff evidence instead of prematurely aborting.
4. Provides `evaluate_paired_action_arms()` to empirically validate the 3-way counterfactual
   action value (`continue_flow` vs `freeze_rtl_tune_backend` vs `freeze_backend_rewrite_rtl`)
   under matched compute/wall-clock budgets.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Dict, Mapping, Sequence


class TriageAction(str, Enum):
    CONTINUE_TO_SIGNOFF = "continue_to_signoff"
    BACKEND_REPAIR_L1_L2 = "backend_repair_l1_l2"
    ESCALATE_RTL_REWRITE_L3 = "escalate_rtl_rewrite_l3"


@dataclass(frozen=True)
class StageRiskAssessment:
    r_topo: float                        # [0, 1] Student failure risk on post-Yosys `floorplan` graph
    r_place: float                       # [0, 1] Teacher failure risk on post-placement `cts` graph
    pred_slack_fo4: float                # Teacher predicted worst setup slack (FO4 units)
    backend_attempts_used: int           # Number of L1/L2 backend retries already spent on this RTL
    pred_topo_slack_fo4: float | None = None  # Optional Student predicted worst setup slack (FO4)
    place_risk_uncertainty: float = 0.0  # Epistemic/calibration half-width on `r_place`
    slack_uncertainty_fo4: float = 0.0   # Calibration half-width on `pred_slack_fo4`


@dataclass(frozen=True)
class TriageThresholds:
    clean_place_risk_max: float = 0.30
    min_acceptable_slack_fo4: float = 0.0
    intrinsic_topo_risk_min: float = 0.65
    moderate_topo_risk_min: float = 0.45
    min_positive_layout_shift: float = 0.05
    max_backend_retries_before_escalate: int = 2
    max_uncertainty_for_early_stop: float = 0.25
    max_recoverable_setup_deficit_fo4: float = 1.0


@dataclass(frozen=True)
class TriageDecision:
    action: TriageAction
    stage_belief_shift: float
    evidence_status: str
    rationale: str


def decide_stage3_triage(
    obs: StageRiskAssessment,
    cfg: TriageThresholds = TriageThresholds(),
) -> TriageDecision:
    # 0. Fail-safe validity gate: NaN / Inf / out-of-domain predictions MUST NEVER early-stop or rewrite RTL!
    finite_ok = (
        math.isfinite(obs.r_topo)
        and math.isfinite(obs.r_place)
        and math.isfinite(obs.pred_slack_fo4)
        and math.isfinite(obs.place_risk_uncertainty)
        and math.isfinite(obs.slack_uncertainty_fo4)
        and (obs.pred_topo_slack_fo4 is None or math.isfinite(obs.pred_topo_slack_fo4))
    )
    domain_ok = (
        finite_ok
        and 0.0 <= obs.r_topo <= 1.0
        and 0.0 <= obs.r_place <= 1.0
        and obs.place_risk_uncertainty >= 0.0
        and obs.slack_uncertainty_fo4 >= 0.0
    )
    if not domain_ok:
        return TriageDecision(
            action=TriageAction.CONTINUE_TO_SIGNOFF,
            stage_belief_shift=float("nan"),
            evidence_status="invalid_prediction_continue",
            rationale=(
                f"Invalid or non-finite risk/slack prediction "
                f"(R_topo={obs.r_topo}, R_place={obs.r_place}, slack={obs.pred_slack_fo4}); "
                "falling back to full ground-truth flow verification."
            ),
        )

    shift = obs.r_place - obs.r_topo
    conservative_upper_risk = obs.r_place + obs.place_risk_uncertainty
    conservative_lower_risk = obs.r_place - obs.place_risk_uncertainty
    conservative_lower_slack = obs.pred_slack_fo4 - obs.slack_uncertainty_fo4
    conservative_upper_slack = obs.pred_slack_fo4 + obs.slack_uncertainty_fo4

    # 1. Confidently clean -> continue to CTS + Detailed Route + RCX + DRC/LVS signoff
    if (
        conservative_upper_risk <= cfg.clean_place_risk_max
        and conservative_lower_slack >= cfg.min_acceptable_slack_fo4
    ):
        return TriageDecision(
            action=TriageAction.CONTINUE_TO_SIGNOFF,
            stage_belief_shift=shift,
            evidence_status="confident_clean",
            rationale="Predicted post-route risk and setup slack are confidently within clean bounds.",
        )

    # 2. Insufficient evidence to early-stop (high model uncertainty straddling the clean boundary)
    straddles_clean_boundary = (
        conservative_lower_risk <= cfg.clean_place_risk_max
        and conservative_upper_slack >= cfg.min_acceptable_slack_fo4
    )
    if straddles_clean_boundary or obs.place_risk_uncertainty > cfg.max_uncertainty_for_early_stop:
        return TriageDecision(
            action=TriageAction.CONTINUE_TO_SIGNOFF,
            stage_belief_shift=shift,
            evidence_status="insufficient_evidence_continue",
            rationale=(
                f"Prediction uncertainty straddles early-stop boundary "
                f"(R_place={obs.r_place:.2f}±{obs.place_risk_uncertainty:.2f}, "
                f"slack={obs.pred_slack_fo4:.2f}±{obs.slack_uncertainty_fo4:.2f} FO4); "
                "continuing flow to collect ground-truth checker evidence."
            ),
        )

    # 3. Backend repair budget exhausted -> escalate to L3 RTL rewrite funnel
    if obs.backend_attempts_used >= cfg.max_backend_retries_before_escalate:
        return TriageDecision(
            action=TriageAction.ESCALATE_RTL_REWRITE_L3,
            stage_belief_shift=shift,
            evidence_status="backend_budget_exhausted",
            rationale=(
                f"Backend L1/L2 repair retries exhausted ({obs.backend_attempts_used}); "
                "escalating to localized RTL rewrite funnel."
            ),
        )

    # 4. High synthesis-stage topological risk OR negative stage shift with elevated synthesis risk:
    #    Placement did NOT add positive squeeze (`shift <= min_positive_layout_shift`); the bottleneck
    #    was already predicted on the post-Yosys topology!
    topo_slack_bad = (
        obs.pred_topo_slack_fo4 is not None
        and obs.pred_topo_slack_fo4 < cfg.min_acceptable_slack_fo4
    )
    if obs.r_topo >= cfg.intrinsic_topo_risk_min or (
        obs.r_topo >= cfg.moderate_topo_risk_min and shift <= cfg.min_positive_layout_shift
    ) or (
        topo_slack_bad and obs.r_place <= cfg.clean_place_risk_max and shift <= 0.0
    ):
        return TriageDecision(
            action=TriageAction.ESCALATE_RTL_REWRITE_L3,
            stage_belief_shift=shift,
            evidence_status="synthesis_intrinsic_bottleneck",
            rationale=(
                f"Synthesis-stage topological risk already elevated without positive layout-induced shift "
                f"(R_topo={obs.r_topo:.2f}, R_place={obs.r_place:.2f}, shift={shift:+.2f}); "
                "escalating to localized RTL rewrite funnel."
            ),
        )

    # 5. Require evidence for a backend intervention on low-topology-risk runs.
    positive_layout_shift = shift - obs.place_risk_uncertainty > cfg.min_positive_layout_shift
    mild_setup_deficit = (
        not topo_slack_bad
        and cfg.min_acceptable_slack_fo4 - cfg.max_recoverable_setup_deficit_fo4
        <= conservative_lower_slack <= conservative_upper_slack < cfg.min_acceptable_slack_fo4
    )
    if obs.r_topo < cfg.moderate_topo_risk_min and (positive_layout_shift or mild_setup_deficit):
        return TriageDecision(
            action=TriageAction.BACKEND_REPAIR_L1_L2,
            stage_belief_shift=shift,
            evidence_status="layout_shift_or_recoverable_backend",
            rationale=(
                "Low topology risk with evidence of a positive placement risk shift "
                "or a mild placement-stage setup deficit."
            ),
        )

    return TriageDecision(
        action=TriageAction.CONTINUE_TO_SIGNOFF,
        stage_belief_shift=shift,
        evidence_status="unattributed_risk_continue",
        rationale="The current stage evidence does not support a targeted intervention.",
    )


@dataclass(frozen=True)
class CounterfactualArmOutcome:
    """Empirical ground-truth outcome of one action arm executed from the same `(RTL, SDC)` checkpoint."""

    arm_name: str  # "continue_original", "backend_l1_l2", "rtl_rewrite_l3"
    strict_signed_off: bool
    verified_wns_fo4: float
    wall_s: float
    full_route_runs: int


def evaluate_paired_action_arms(
    chosen_action: TriageAction,
    arms: Mapping[str, CounterfactualArmOutcome],
) -> Dict[str, float | str | bool]:
    """Compare the triage policy's chosen action against oracle counterfactual arms on the same case."""
    action_to_arm = {
        TriageAction.CONTINUE_TO_SIGNOFF: "continue_original",
        TriageAction.BACKEND_REPAIR_L1_L2: "backend_l1_l2",
        TriageAction.ESCALATE_RTL_REWRITE_L3: "rtl_rewrite_l3",
    }
    picked_key = action_to_arm[chosen_action]
    if picked_key not in arms:
        raise KeyError(f"Missing counterfactual outcome for arm {picked_key!r}; available: {sorted(arms)}")
    picked = arms[picked_key]

    # Oracle prefers: (1) strict_signed_off == True, (2) fewer full_route_runs, (3) less wall_s, (4) higher WNS
    best_arm: CounterfactualArmOutcome = sorted(
        arms.values(),
        key=lambda a: (not a.strict_signed_off, a.full_route_runs, a.wall_s, -a.verified_wns_fo4),
    )[0]
    cont = arms.get("continue_original")
    wall_saved_vs_continue = (cont.wall_s - picked.wall_s) if cont is not None else 0.0
    false_early_abort = bool(
        cont is not None
        and cont.strict_signed_off
        and chosen_action != TriageAction.CONTINUE_TO_SIGNOFF
    )
    return {
        "chosen_arm": picked_key,
        "oracle_best_arm": best_arm.arm_name,
        "matched_oracle_closure": picked.strict_signed_off == best_arm.strict_signed_off,
        "matched_oracle_arm": picked_key == best_arm.arm_name,
        "false_early_abort": false_early_abort,
        "wall_s_saved_vs_continue": round(wall_saved_vs_continue, 3),
        "slack_regret_fo4": round(best_arm.verified_wns_fo4 - picked.verified_wns_fo4, 4),
    }
