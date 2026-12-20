"""Stage-3 counterfactual triage policies, paired action-value evaluators, and observation-mode calibrator."""
from .calibrator import (
    ReplayTrajectoryRecord,
    check_calibration_eligibility,
    clopper_pearson_one_sided_upper_bound,
    evaluate_replay_with_profile_breakdown,
    evaluate_subset_metrics,
    select_observation_threshold,
)
from .policy import (
    CounterfactualArmOutcome,
    StageRiskAssessment,
    TriageAction,
    TriageDecision,
    TriageThresholds,
    decide_stage3_triage,
    evaluate_paired_action_arms,
)

__all__ = [
    "CounterfactualArmOutcome",
    "ReplayTrajectoryRecord",
    "StageRiskAssessment",
    "TriageAction",
    "TriageDecision",
    "TriageThresholds",
    "check_calibration_eligibility",
    "clopper_pearson_one_sided_upper_bound",
    "decide_stage3_triage",
    "evaluate_paired_action_arms",
    "evaluate_replay_with_profile_breakdown",
    "evaluate_subset_metrics",
    "select_observation_threshold",
]
