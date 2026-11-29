"""Evidence-bound flow-cost and strict-signoff accounting ledger.

Resolves Audit Round-1 (P1-6) and Round-2 (P0-1):
- Eliminates bare boolean self-certification for BOTH signoff and equivalence.
- `strict_signed_off` can ONLY become `True` via `SignoffAttestation`, which requires:
  (1) `SignoffOutcomeRecord` with exact `STRICT_PASS`:
      - `orfs_complete is True` (all 6 ORFS stages succeeded),
      - `route_state == CLEAN` (`total_violations == 0`, `completed == True`),
      - `rcx_state == CLEAN` (`status == "complete"`, valid 64-hex `spef_sha256`, 0 RCX errors),
      - `drc_state == CLEAN` (full-deck KLayout/Calibre DRC `total_violations == 0`),
      - `lvs_state == CLEAN` (executed LVS `mismatch_count == 0`; `skipped`/`unverified` rejected),
      - `timing_state == CLEAN` with finite constrained `setup_wns_ns >= 0`, `hold_wns_ns >= 0`
        (`|slack| < 1e20`, rejecting OpenSTA `1e30` unconstrained sentinels), and `drv_violations == 0`,
      - `upstream_gate_status == "pass"`,
      - `provenance_bound is True` with consensus `run_tag` and valid 64-hex `gds_sha256`,
        `def_sha256`, and `spef_sha256` matching on-disk artifacts.
  (2) Dynamic timing endpoint coverage:
      - Finite (`not math.isnan`) `endpoint_coverage_ratio >= min_endpoint_coverage`,
      - `endpoints_total > 0` and `unconstrained_endpoints == 0`.
  (3) Frozen contract digests (`frozen_sdc_sha256 == run_sdc_sha256` unless explicit `fmax_search` mode)
      and valid 64-hex digests on `parent_rtl_sha256`, `candidate_rtl_sha256`, `config_mk_sha256`.
  (4) Cryptographically bound `EquivalenceProofReceipt` verifying that the exact candidate RTL
      and synthesized netlist (`1_2_yosys.v` / `1_synth.v`) entering the backend run were proven
      equivalent to `parent_rtl_sha256` with a recorded proof artifact SHA256.
- Provides `derive_run_signoff_attestation(...)` to derive the entire attestation directly from
  one run's on-disk artifacts and checker reports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List

from ..data.report_outcomes import (
    CheckState,
    SignoffOutcomeRecord,
    StrictSignoffVerdict,
    is_valid_sha256,
    parse_reports_directory,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_rtl_sources(paths: Iterable[str | Path]) -> str:
    """Deterministic SHA256 over one or more RTL source files sorted by basename."""
    files = sorted((Path(p) for p in paths), key=lambda p: p.name)
    if not files or any(not p.is_file() for p in files):
        return ""
    if len(files) == 1:
        return _sha256_file(files[0])
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode("utf-8") + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


@dataclass(frozen=True)
class EquivalenceProofReceipt:
    """Artifact-bound equivalence proof linking parent RTL, candidate RTL, and run netlist."""

    proven: bool
    method: str
    reference_rtl_sha256: str
    candidate_rtl_sha256: str
    verified_netlist_sha256: str = ""
    proof_artifact_sha256: str = ""


@dataclass(frozen=True)
class SignoffAttestation:
    """Cryptographically bound checker + equivalence record required to claim signoff closure."""

    outcome: SignoffOutcomeRecord
    parent_rtl_sha256: str
    candidate_rtl_sha256: str
    frozen_sdc_sha256: str
    run_sdc_sha256: str
    config_mk_sha256: str
    synth_netlist_sha256: str = ""
    equivalence_receipt: EquivalenceProofReceipt | None = None
    equivalence_proven: bool = False  # Legacy flag; CANNOT pass without `equivalence_receipt`!
    endpoint_coverage_ratio: float = float("nan")
    min_endpoint_coverage: float = 1.0
    allow_sdc_change_for_fmax_search: bool = False

    def verify_strict_closure(self) -> tuple[bool, List[str]]:
        """Return `(is_strict_clean, failure_reasons)` fail-closed across every evidence item."""
        reasons: List[str] = []

        # 1. Source, constraint, and config SHA256 validity
        if not is_valid_sha256(self.parent_rtl_sha256) or not is_valid_sha256(self.candidate_rtl_sha256):
            reasons.append("missing_or_invalid_rtl_sha256")
        if not is_valid_sha256(self.frozen_sdc_sha256) or not is_valid_sha256(self.run_sdc_sha256):
            reasons.append("missing_or_invalid_sdc_sha256")
        if not is_valid_sha256(self.config_mk_sha256):
            reasons.append("missing_or_invalid_config_mk_sha256")
        if not self.allow_sdc_change_for_fmax_search and self.run_sdc_sha256 != self.frozen_sdc_sha256:
            reasons.append("sdc_constraint_relaxed_or_modified")

        # 2. Artifact-bound formal equivalence verification (rejects bare `equivalence_proven=True`!)
        eq = self.equivalence_receipt
        if eq is None:
            reasons.append("equivalence_receipt_missing")
        else:
            if not eq.proven:
                reasons.append("equivalence_not_proven")
            if not eq.method.strip():
                reasons.append("equivalence_method_missing")
            if not is_valid_sha256(eq.proof_artifact_sha256):
                reasons.append("equivalence_proof_artifact_unbound")
            if eq.reference_rtl_sha256 != self.parent_rtl_sha256:
                reasons.append("equivalence_reference_rtl_mismatch")
            if eq.candidate_rtl_sha256 != self.candidate_rtl_sha256:
                reasons.append("equivalence_candidate_rtl_mismatch")
            if self.synth_netlist_sha256:
                if not is_valid_sha256(self.synth_netlist_sha256):
                    reasons.append("invalid_synth_netlist_sha256")
                elif eq.verified_netlist_sha256 != self.synth_netlist_sha256:
                    reasons.append("equivalence_netlist_mismatch_against_backend_run")
            elif not is_valid_sha256(eq.verified_netlist_sha256):
                reasons.append("synth_netlist_sha256_unbound")

        # 3. NaN-proof dynamic endpoint coverage verification
        if (
            not isinstance(self.endpoint_coverage_ratio, (int, float))
            or not isinstance(self.min_endpoint_coverage, (int, float))
            or not math.isfinite(float(self.endpoint_coverage_ratio))
            or not math.isfinite(float(self.min_endpoint_coverage))
            or float(self.min_endpoint_coverage) <= 0.0
            or float(self.endpoint_coverage_ratio) > 1.000001
        ):
            reasons.append("endpoint_coverage_invalid_or_nan")
        elif float(self.endpoint_coverage_ratio) < float(self.min_endpoint_coverage):
            reasons.append(
                f"endpoint_coverage_insufficient({self.endpoint_coverage_ratio:.3f}<{self.min_endpoint_coverage:.3f})"
            )

        out = self.outcome
        if out.endpoints_total is None or out.endpoints_total <= 0:
            reasons.append("dynamic_endpoints_unrecorded_or_zero")
        if out.unconstrained_endpoints is None or out.unconstrained_endpoints != 0:
            reasons.append("unconstrained_endpoints_unverified_or_nonzero")

        # 4. Decomposed physical, parasitic, timing/DRV, LVS, DRC, ORFS, and upstream gate checks
        if out.orfs_complete is not True:
            reasons.append("orfs_not_complete")
        if out.route_state != CheckState.CLEAN or out.route_total_violations != 0:
            reasons.append(f"route_not_strict_clean({out.route_state.value})")
        if out.rcx_state != CheckState.CLEAN or not is_valid_sha256(out.spef_sha256):
            reasons.append(f"rcx_not_strict_clean({out.rcx_state.value})")
        if out.drc_state != CheckState.CLEAN or out.drc_total_violations != 0:
            reasons.append(f"drc_not_strict_clean({out.drc_state.value})")
        if out.lvs_state != CheckState.CLEAN or out.lvs_mismatch_count != 0:
            reasons.append(f"lvs_not_strict_clean({out.lvs_state.value})")
        if out.timing_state != CheckState.CLEAN:
            reasons.append(f"timing_not_strict_clean({out.timing_state.value})")
        if out.setup_wns_ns is None or not math.isfinite(out.setup_wns_ns) or out.setup_wns_ns < 0.0 or abs(out.setup_wns_ns) >= 1e20:
            reasons.append("setup_slack_unverified_or_negative")
        if out.hold_wns_ns is None or not math.isfinite(out.hold_wns_ns) or out.hold_wns_ns < 0.0 or abs(out.hold_wns_ns) >= 1e20:
            reasons.append("hold_slack_unverified_or_negative")
        if out.drv_violations is None or out.drv_violations != 0:
            reasons.append("drv_unverified_or_nonzero")
        if out.upstream_gate_status != "pass":
            reasons.append(f"upstream_signoff_gate_not_pass({out.upstream_gate_status})")
        if (
            not out.provenance_bound
            or not out.run_tag
            or not is_valid_sha256(out.gds_sha256)
            or not is_valid_sha256(out.def_sha256)
            or not is_valid_sha256(out.spef_sha256)
        ):
            reasons.append("artifact_provenance_unbound")
        if out.strict_verdict != StrictSignoffVerdict.STRICT_PASS:
            reasons.append(f"signoff_verdict_{out.strict_verdict.value}")
            reasons.extend(out.blockers)
            reasons.extend(out.caveats)

        dedup = list(dict.fromkeys(reasons))
        return (len(dedup) == 0), dedup


def derive_run_signoff_attestation(
    *,
    project_dir: str | Path,
    run_dir: str | Path,
    frozen_parent_rtl_files: Iterable[str | Path],
    frozen_sdc_path: str | Path,
    candidate_rtl_files: Iterable[str | Path] | None = None,
    min_endpoint_coverage: float = 1.0,
    allow_sdc_change_for_fmax_search: bool = False,
) -> SignoffAttestation:
    """Derive `SignoffAttestation` directly from a run's on-disk artifacts & checker reports."""
    proj_p = Path(project_dir).resolve()
    run_p = Path(run_dir).resolve()
    reports_dir = proj_p / "reports"

    outcome = parse_reports_directory(reports_dir, run_dir=run_p)

    parent_sha = hash_rtl_sources(frozen_parent_rtl_files)
    cand_files = (
        list(candidate_rtl_files)
        if candidate_rtl_files is not None
        else sorted((proj_p / "rtl").rglob("*.v")) + sorted((proj_p / "rtl").rglob("*.sv"))
    )
    cand_sha = hash_rtl_sources(cand_files)
    frozen_sdc_sha = _sha256_file(Path(frozen_sdc_path))

    res_sub = run_p / "results" if (run_p / "results").is_dir() else run_p
    run_sdc_p = proj_p / "constraints" / "constraint.sdc"
    run_sdc_sha = _sha256_file(run_sdc_p)
    cfg_mk_sha = _sha256_file(proj_p / "constraints" / "config.mk")

    synth_netlist_sha = ""
    for cand_net in (res_sub / "1_2_yosys.v", res_sub / "1_synth.v"):
        if cand_net.is_file():
            synth_netlist_sha = _sha256_file(cand_net)
            break

    # Dynamic endpoint coverage report (`reports/endpoint_coverage.json`)
    ep_ratio = float("nan")
    ep_path = reports_dir / "endpoint_coverage.json"
    if ep_path.is_file():
        ep_doc = json.loads(ep_path.read_text(encoding="utf-8"))
        ep_run_tag = str(ep_doc.get("run_tag", "")).strip()
        if not ep_run_tag or ep_run_tag == run_p.name:
            ep_tot = outcome.endpoints_total
            ep_unc = outcome.unconstrained_endpoints
            if ep_tot is not None and ep_tot > 0 and ep_unc is not None and ep_unc >= 0:
                ep_ratio = max(0.0, float(ep_tot - ep_unc) / float(ep_tot))

    # Equivalence proof receipt (`reports/equivalence_proof.json`)
    eq_receipt: EquivalenceProofReceipt | None = None
    eq_path = reports_dir / "equivalence_proof.json"
    if eq_path.is_file():
        eq_doc = json.loads(eq_path.read_text(encoding="utf-8"))
        proof_log_rel = str(eq_doc.get("proof_log_path", "")).strip()
        proof_sha = str(eq_doc.get("proof_artifact_sha256", "")).strip().lower()
        if proof_log_rel:
            p_cand = Path(proof_log_rel)
            if not p_cand.is_absolute():
                p_cand = proj_p / p_cand
            disk_proof_sha = _sha256_file(p_cand)
            if not disk_proof_sha or (proof_sha and disk_proof_sha != proof_sha):
                proof_sha = ""
            else:
                proof_sha = disk_proof_sha
        eq_receipt = EquivalenceProofReceipt(
            proven=bool(eq_doc.get("proven") is True and str(eq_doc.get("status", "")).upper() == "PASS"),
            method=str(eq_doc.get("method", "")),
            reference_rtl_sha256=str(eq_doc.get("reference_rtl_sha256", "")).strip().lower(),
            candidate_rtl_sha256=str(eq_doc.get("candidate_rtl_sha256", "")).strip().lower(),
            verified_netlist_sha256=str(eq_doc.get("verified_netlist_sha256", "")).strip().lower(),
            proof_artifact_sha256=proof_sha,
        )

    return SignoffAttestation(
        outcome=outcome,
        parent_rtl_sha256=parent_sha,
        candidate_rtl_sha256=cand_sha,
        frozen_sdc_sha256=frozen_sdc_sha,
        run_sdc_sha256=run_sdc_sha,
        config_mk_sha256=cfg_mk_sha,
        synth_netlist_sha256=synth_netlist_sha,
        equivalence_receipt=eq_receipt,
        equivalence_proven=bool(eq_receipt and eq_receipt.proven),
        endpoint_coverage_ratio=ep_ratio,
        min_endpoint_coverage=min_endpoint_coverage,
        allow_sdc_change_for_fmax_search=allow_sdc_change_for_fmax_search,
    )


@dataclass
class FlowCostLedger:
    """Tracks all synthesis probes, SAT proofs, `3_place` early stops, and verified full signoff runs."""

    design_name: str
    platform: str
    frozen_rtl_sha256: str = ""
    frozen_sdc_sha256: str = ""
    synth_only_runs: int = 0
    equivalence_checks: int = 0
    place_early_stops: int = 0
    full_route_signoff_runs: int = 0
    exploratory_full_runs: int = 0
    total_eda_wall_s: float = 0.0
    strict_signed_off: bool = False
    winning_attestation: SignoffAttestation | None = None
    events: List[Dict[str, Any]] = field(default_factory=list)

    def record_synth_probe(self, wall_s: float, note: str = "") -> None:
        self.synth_only_runs += 1
        self.total_eda_wall_s += float(wall_s)
        self.events.append({"kind": "synth_probe", "wall_s": round(float(wall_s), 3), "note": note})

    def record_equivalence_check(self, wall_s: float, proven: bool, candidate_id: str = "") -> None:
        self.equivalence_checks += 1
        self.total_eda_wall_s += float(wall_s)
        self.events.append({
            "kind": "equivalence_check",
            "wall_s": round(float(wall_s), 3),
            "proven": bool(proven),
            "candidate_id": candidate_id,
        })

    def record_place_early_stop(self, wall_s: float, action: str, rationale: str = "") -> None:
        self.place_early_stops += 1
        self.total_eda_wall_s += float(wall_s)
        self.events.append({
            "kind": "place_early_stop",
            "wall_s": round(float(wall_s), 3),
            "action": action,
            "rationale": rationale,
        })

    def record_verified_signoff(
        self,
        wall_s: float,
        attestation: SignoffAttestation,
        *,
        exploratory: bool = False,
    ) -> tuple[bool, List[str]]:
        """Verify multi-checker attestation before allowing `strict_signed_off = True`."""
        self.full_route_signoff_runs += 1
        if exploratory:
            self.exploratory_full_runs += 1
        self.total_eda_wall_s += float(wall_s)

        reasons: List[str] = []
        if self.frozen_rtl_sha256 and attestation.parent_rtl_sha256 != self.frozen_rtl_sha256:
            reasons.append("parent_rtl_sha256_mismatch_against_ledger")
        if (
            self.frozen_sdc_sha256
            and not attestation.allow_sdc_change_for_fmax_search
            and attestation.frozen_sdc_sha256 != self.frozen_sdc_sha256
        ):
            reasons.append("frozen_sdc_sha256_mismatch_against_ledger")

        att_ok, att_reasons = attestation.verify_strict_closure()
        reasons.extend(att_reasons)
        dedup = list(dict.fromkeys(reasons))
        ok = len(dedup) == 0

        if ok:
            self.strict_signed_off = True
            self.winning_attestation = attestation

        self.events.append({
            "kind": "verified_full_signoff",
            "wall_s": round(float(wall_s), 3),
            "exploratory": exploratory,
            "strict_pass": ok,
            "run_tag": attestation.outcome.run_tag,
            "gds_sha256": attestation.outcome.gds_sha256,
            "reasons": dedup,
        })
        return ok, dedup
