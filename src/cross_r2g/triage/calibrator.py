"""Observation-mode Stage-3 early-stop threshold calibration, LOPO replay & Clopper-Pearson audit.

Implements the exact statistical & replay protocol specified in
`experiments/exp03_stage3_early_stop_triage/README.md`:
1. Eligibility gate on `development ∪ calibration` (`>= 3` distinct clean families and `>= 3`
   distinct failed families, with both classes present in `calibration`) before scanning the
   fixed threshold grid; otherwise defaults to `continue-all`.
2. Replay rule: propose early stop at `3_place` iff `risk_score > threshold` (non-finite scores
   never stop). Among thresholds with **zero** route-clean stops on `calibration` and strictly
   positive net stage time saved (after subtracting `3_place` graph extraction + model inference
   cost), pick the highest net time saved, breaking ties toward the higher threshold; otherwise
   select `continue-all`.
3. Leave-One-PDK-Out (LOPO) isolation: when evaluating held-out platform `p`, all measurements on
   `p` are excluded from both fitting (`development`) and threshold selection (`calibration`).
4. Deployment safety gate: exact one-sided Clopper-Pearson binomial upper confidence bound
   (`confidence=0.95`) on the family-level clean miss rate (`<= 0.05` required to leave
   `observation_mode`, which requires `>= 59` independent clean audit families at `0` misses).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, List, Sequence


def _binom_cdf_le(k: int, n: int, p: float) -> float:
    """Exact cumulative probability P(X <= k) for X ~ Binomial(n, p)."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    terms: List[float] = []
    for j in range(0, k + 1):
        log_pmf = (
            lg_n1
            - math.lgamma(j + 1)
            - math.lgamma(n - j + 1)
            + j * log_p
            + (n - j) * log_q
        )
        terms.append(math.exp(log_pmf))
    return min(1.0, math.fsum(terms))


def clopper_pearson_one_sided_upper_bound(
    k_misses: int,
    n_trials: int,
    confidence: float = 0.95,
) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound on binomial failure probability."""
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_trials <= 0 or k_misses >= n_trials:
        return 1.0
    if k_misses < 0:
        raise ValueError(f"k_misses cannot be negative: {k_misses}")
    alpha = 1.0 - confidence
    if k_misses == 0:
        return 1.0 - (alpha ** (1.0 / float(n_trials)))
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binom_cdf_le(k_misses, n_trials, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


@dataclass(frozen=True)
class ReplayTrajectoryRecord:
    """Observed trajectory outcome, wall-clock costs, and Stage-3 risk scores for one sampled run."""

    case_id: str
    family: str
    platform: str
    split: str  # "development" | "calibration" | "holdout"
    profile: str  # "baseline" | "clock_tight" | "floorplan_medium" | "floorplan_tight" | "joint_tight"
    effective_config_key: str
    is_primary_effective_config: bool
    route_fail_valid: bool
    route_fail: int | None  # 0 or 1 iff route_fail_valid else None
    strict_platform_qualified: bool
    strict_signoff_pass: bool
    post_place_orfs_wall_s: float
    probe_cost_s: float  # 3_place graph export + model inference seconds
    placement_risk: float
    synthesis_risk: float


def check_calibration_eligibility(
    dev_and_cal_records: Iterable[ReplayTrajectoryRecord],
    *,
    min_distinct_clean_families: int = 3,
    min_distinct_failed_families: int = 3,
) -> Dict[str, Any]:
    """Verify minimum distinct clean/failed family counts in `dev ∪ cal` and class presence in `cal`."""
    rows = [r for r in dev_and_cal_records if r.split in ("development", "calibration")]
    clean_fams = sorted({r.family for r in rows if r.route_fail_valid and r.route_fail == 0})
    fail_fams = sorted({r.family for r in rows if r.route_fail_valid and r.route_fail == 1})

    cal_rows = [r for r in rows if r.split == "calibration"]
    cal_clean = sum(1 for r in cal_rows if r.route_fail_valid and r.route_fail == 0)
    cal_fail = sum(1 for r in cal_rows if r.route_fail_valid and r.route_fail == 1)

    eligible = bool(
        len(clean_fams) >= min_distinct_clean_families
        and len(fail_fams) >= min_distinct_failed_families
        and cal_clean >= 1
        and cal_fail >= 1
    )
    reasons: List[str] = []
    if len(clean_fams) < min_distinct_clean_families:
        reasons.append(f"distinct_clean_families({len(clean_fams)})<{min_distinct_clean_families}")
    if len(fail_fams) < min_distinct_failed_families:
        reasons.append(f"distinct_failed_families({len(fail_fams)})<{min_distinct_failed_families}")
    if cal_clean < 1:
        reasons.append("calibration_missing_clean_class")
    if cal_fail < 1:
        reasons.append("calibration_missing_failed_class")

    return {
        "eligible": eligible,
        "reasons": reasons,
        "dev_cal_clean_families": clean_fams,
        "dev_cal_failed_families": fail_fams,
        "calibration_clean_runs": cal_clean,
        "calibration_failed_runs": cal_fail,
    }


def _score_of(rec: ReplayTrajectoryRecord, score_field: str) -> float:
    if score_field == "placement_risk":
        return rec.placement_risk
    if score_field == "synthesis_risk":
        return rec.synthesis_risk
    raise ValueError(f"Unsupported score_field: {score_field!r}")


def _proposes_stop(rec: ReplayTrajectoryRecord, threshold: float | None, score_field: str) -> bool:
    if threshold is None:
        return False
    s = _score_of(rec, score_field)
    return bool(math.isfinite(s) and s > threshold)


def evaluate_subset_metrics(
    records: Sequence[ReplayTrajectoryRecord],
    *,
    threshold: float | None,
    score_field: str = "placement_risk",
    max_missed_clean_family_rate: float = 0.05,
    one_sided_confidence: float = 0.95,
) -> Dict[str, Any]:
    """Compute exact coverage, false-stop, family miss-bound, and net stage-time metrics."""
    n_total = len(records)
    n_valid = sum(1 for r in records if r.route_fail_valid)
    primary_eff = [r for r in records if r.is_primary_effective_config]
    n_eff_total = len(primary_eff)
    n_eff_valid = sum(1 for r in primary_eff if r.route_fail_valid)

    clean_runs = [r for r in records if r.route_fail_valid and r.route_fail == 0]
    failed_runs = [r for r in records if r.route_fail_valid and r.route_fail == 1]
    masked_runs = [r for r in records if not r.route_fail_valid]

    stopped_ids = {r.case_id for r in records if _proposes_stop(r, threshold, score_field)}

    false_stops_clean = [r for r in clean_runs if r.case_id in stopped_ids]
    true_fails_intercepted = [r for r in failed_runs if r.case_id in stopped_ids]
    masked_stopped = [r for r in masked_runs if r.case_id in stopped_ids]

    strict_qual_runs = [r for r in records if r.strict_platform_qualified]
    strict_pass_runs = [r for r in strict_qual_runs if r.strict_signoff_pass]
    false_stops_strict = [r for r in strict_pass_runs if r.case_id in stopped_ids]

    clean_families = sorted({r.family for r in clean_runs})
    missed_clean_families = sorted({r.family for r in false_stops_clean})
    upper_95 = clopper_pearson_one_sided_upper_bound(
        len(missed_clean_families),
        len(clean_families),
        confidence=one_sided_confidence,
    )
    audit_passed = bool(
        threshold is not None
        and len(clean_families) > 0
        and upper_95 <= max_missed_clean_family_rate
    )

    # Under `continue-all` (`threshold is None`), online probe extraction/inference is not invoked (cost 0).
    # Only verified failures (`route_fail_valid=True, route_fail=1`) count toward post-place time saved;
    # stopped time on masked/unknown-outcome runs and false-stopped clean runs are reported separately.
    verified_failure_time_saved_s = math.fsum(r.post_place_orfs_wall_s for r in true_fails_intercepted)
    masked_stopped_time_s = math.fsum(r.post_place_orfs_wall_s for r in masked_stopped)
    false_stop_clean_time_s = math.fsum(r.post_place_orfs_wall_s for r in false_stops_clean)
    gross_saved_s = verified_failure_time_saved_s
    probe_overhead_s = 0.0 if threshold is None else math.fsum(r.probe_cost_s for r in records)
    net_saved_s = verified_failure_time_saved_s - probe_overhead_s

    return {
        "policy": "continue_all" if threshold is None else f"{score_field}>{threshold}",
        "threshold": threshold,
        "operating_mode": "qualified_active" if audit_passed else "observation_mode",
        "planned_cases": n_total,
        "reachable_valid_labels_raw": n_valid,
        "reachable_label_coverage_raw": round(n_valid / n_total, 6) if n_total > 0 else 0.0,
        "effective_configs_total": n_eff_total,
        "reachable_valid_labels_effective": n_eff_valid,
        "reachable_label_coverage_effective": round(n_eff_valid / n_eff_total, 6) if n_eff_total > 0 else 0.0,
        "clean_runs_total": len(clean_runs),
        "failed_runs_total": len(failed_runs),
        "masked_runs_total": len(masked_runs),
        "proposed_stops_total": len(stopped_ids),
        "false_stops_route_clean": len(false_stops_clean),
        "false_stop_case_ids": [r.case_id for r in false_stops_clean],
        "false_stop_clean_time_cut_s": round(false_stop_clean_time_s, 4),
        "strict_qualified_runs_total": len(strict_qual_runs),
        "strict_pass_runs_total": len(strict_pass_runs),
        "false_stops_strict_pass": len(false_stops_strict),
        "clean_families_total": len(clean_families),
        "missed_clean_families": len(missed_clean_families),
        "missed_clean_family_names": missed_clean_families,
        "family_clean_miss_rate_upper_bound": round(upper_95, 6),
        "deployment_audit_passed": audit_passed,
        "true_failures_intercepted": len(true_fails_intercepted),
        "intercepted_failure_case_ids": [r.case_id for r in true_fails_intercepted],
        "verified_failure_time_saved_s": round(verified_failure_time_saved_s, 4),
        "masked_runs_stopped": len(masked_stopped),
        "masked_stopped_case_ids": [r.case_id for r in masked_stopped],
        "masked_unknown_outcome_stopped_time_s": round(masked_stopped_time_s, 4),
        "gross_post_place_time_saved_s": round(gross_saved_s, 4),
        "probe_overhead_s": round(probe_overhead_s, 4),
        "net_stage_time_saved_s": round(net_saved_s, 4),
    }


def evaluate_replay_with_profile_breakdown(
    records: Sequence[ReplayTrajectoryRecord],
    *,
    threshold: float | None,
    score_field: str = "placement_risk",
    max_missed_clean_family_rate: float = 0.05,
    one_sided_confidence: float = 0.95,
) -> Dict[str, Any]:
    """Evaluate overall, nominal (`baseline`), and `stress` cohorts separately."""
    nominal = [r for r in records if r.profile == "baseline"]
    stress = [r for r in records if r.profile != "baseline"]
    return {
        "overall": evaluate_subset_metrics(
            records,
            threshold=threshold,
            score_field=score_field,
            max_missed_clean_family_rate=max_missed_clean_family_rate,
            one_sided_confidence=one_sided_confidence,
        ),
        "nominal_baseline": evaluate_subset_metrics(
            nominal,
            threshold=threshold,
            score_field=score_field,
            max_missed_clean_family_rate=max_missed_clean_family_rate,
            one_sided_confidence=one_sided_confidence,
        ),
        "stress": evaluate_subset_metrics(
            stress,
            threshold=threshold,
            score_field=score_field,
            max_missed_clean_family_rate=max_missed_clean_family_rate,
            one_sided_confidence=one_sided_confidence,
        ),
    }


def select_observation_threshold(
    dev_and_cal_records: Sequence[ReplayTrajectoryRecord],
    risk_thresholds: Sequence[float],
    *,
    score_field: str = "placement_risk",
    min_distinct_clean_families: int = 3,
    min_distinct_failed_families: int = 3,
    max_missed_clean_family_rate: float = 0.05,
    one_sided_confidence: float = 0.95,
) -> Dict[str, Any]:
    """Select an exploratory threshold on `calibration` or fall back to `continue-all`."""
    elig = check_calibration_eligibility(
        dev_and_cal_records,
        min_distinct_clean_families=min_distinct_clean_families,
        min_distinct_failed_families=min_distinct_failed_families,
    )
    cal_rows = [r for r in dev_and_cal_records if r.split == "calibration"]
    grid_scan: List[Dict[str, Any]] = []
    if not elig["eligible"]:
        return {
            "eligibility": elig,
            "selected_policy": "continue_all",
            "selected_threshold": None,
            "selection_reason": "ineligible_for_threshold_grid_fallback_continue_all",
            "calibration_grid": grid_scan,
        }

    candidates: List[Dict[str, Any]] = []
    for tau in sorted(float(t) for t in risk_thresholds):
        m = evaluate_subset_metrics(
            cal_rows,
            threshold=tau,
            score_field=score_field,
            max_missed_clean_family_rate=max_missed_clean_family_rate,
            one_sided_confidence=one_sided_confidence,
        )
        grid_scan.append(m)
        if (
            m["false_stops_route_clean"] == 0
            and m["true_failures_intercepted"] >= 1
            and m["net_stage_time_saved_s"] > 0.0
        ):
            candidates.append(m)

    if not candidates:
        return {
            "eligibility": elig,
            "selected_policy": "continue_all",
            "selected_threshold": None,
            "selection_reason": "no_zero_clean_stop_positive_saving_threshold_fallback_continue_all",
            "calibration_grid": grid_scan,
        }

    # Highest positive net time saved; ties broken toward the HIGHER threshold!
    best = max(
        candidates,
        key=lambda row: (round(float(row["net_stage_time_saved_s"]), 6), float(row["threshold"])),
    )
    return {
        "eligibility": elig,
        "selected_policy": best["policy"],
        "selected_threshold": float(best["threshold"]),
        "selection_reason": "max_positive_net_time_saved_with_zero_clean_stops",
        "calibration_grid": grid_scan,
    }
