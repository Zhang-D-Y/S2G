"""Scheme 1: Stage-3 (`3_place`) Early-Stopping & Counterfactual Dual-Graph Triage Policy.

Compares:
  - R_topo:  Intrinsic topological risk predicted by the Distilled Student on `floorplan` (post-Yosys).
  - R_place: Spatial + routing/signoff risk predicted by the Teacher on `cts` (`3_place.def`).

Routes every attempt to the minimum-invasion engineering action:
  1. CONTINUE_TO_SIGNOFF: Predicted to pass DRC/LVS and close setup/hold slack -> run full CTS/Route/Signoff.
  2. BACKEND_REPAIR_L1_L2: Extrinsic layout/config squeeze (R_place high, R_topo low, repair budget left)
     -> abort before detailed route, apply signoff-loop knob/padding/SDC recipe via FROM_STAGE.
  3. ESCALATE_RTL_REWRITE_L3: Intrinsic structural bottleneck (R_topo already critical) or backend repair
     budget exhausted (`escalated`) -> invoke S2G distilled rewrite funnel.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TriageAction(str, Enum):
    CONTINUE_TO_SIGNOFF = "continue_to_signoff"
    BACKEND_REPAIR_L1_L2 = "backend_repair_l1_l2"
    ESCALATE_RTL_REWRITE_L3 = "escalate_rtl_rewrite_l3"


@dataclass(frozen=True)
class StageRiskAssessment:
    r_topo: float               # [0, 1] Student risk on post-Yosys canonical topology
    r_place: float              # [0, 1] Teacher risk on post-placement DEF + spatial neighborhood
    pred_slack_fo4: float       # Predicted signoff worst setup slack normalized by FO4
    backend_attempts_used: int  # Number of L1/L2 backend recipe retries already spent on this RTL


@dataclass(frozen=True)
class TriageThresholds:
    clean_place_risk_max: float = 0.30
    min_acceptable_slack_fo4: float = 0.0
    intrinsic_topo_risk_min: float = 0.65
    max_backend_retries_before_escalate: int = 2


@dataclass(frozen=True)
class TriageDecision:
    action: TriageAction
    delta_extrinsic: float
    rationale: str


def decide_stage3_triage(
    obs: StageRiskAssessment,
    cfg: TriageThresholds = TriageThresholds(),
) -> TriageDecision:
    delta_ext = obs.r_place - obs.r_topo

    # 1. Clean prediction -> proceed to actual CTS + Detailed Route + RCX + DRC/LVS signoff
    if obs.r_place <= cfg.clean_place_risk_max and obs.pred_slack_fo4 >= cfg.min_acceptable_slack_fo4:
        return TriageDecision(
            action=TriageAction.CONTINUE_TO_SIGNOFF,
            delta_extrinsic=delta_ext,
            rationale="Predicted post-route signoff risk and setup slack are within clean bounds.",
        )

    # 2. Intrinsic topological wall -> backend knobs cannot cure structural congestion/depth
    if obs.r_topo >= cfg.intrinsic_topo_risk_min:
        return TriageDecision(
            action=TriageAction.ESCALATE_RTL_REWRITE_L3,
            delta_extrinsic=delta_ext,
            rationale=(
                f"Intrinsic post-synth topology risk ({obs.r_topo:.2f}) >= {cfg.intrinsic_topo_risk_min:.2f}; "
                "escalating directly to S2G localized RTL rewrite funnel."
            ),
        )

    # 3. Backend repair saturation -> signoff-loop style escalation
    if obs.backend_attempts_used >= cfg.max_backend_retries_before_escalate:
        return TriageDecision(
            action=TriageAction.ESCALATE_RTL_REWRITE_L3,
            delta_extrinsic=delta_ext,
            rationale=(
                f"Backend L1/L2 repair retries exhausted ({obs.backend_attempts_used}); "
                "escalating from backend fixing to S2G structural rewrite."
            ),
        )

    # 4. Extrinsic spatial/config bottleneck -> early-stop route and apply cheap L1/L2 backend fix
    return TriageDecision(
        action=TriageAction.BACKEND_REPAIR_L1_L2,
        delta_extrinsic=delta_ext,
        rationale=(
            f"Extrinsic layout risk dominates (R_place={obs.r_place:.2f}, R_topo={obs.r_topo:.2f}, "
            f"delta={delta_ext:+.2f}); early-stopping before detailed route for L1/L2 backend recipe."
        ),
    )
