"""Fail-closed parser for `signoff-loop` / `def-graph` backend & signoff reports.

Resolves Audit Round-1 (P0-1, P1-6) and Round-2 (P0-1, P0-2):
1. Separates `NOT_REACHED` (e.g. CTS/place/synth abort where `route.json` has
   `status="unknown", completed=false, route_stage_status=null`) from actual
   Detailed Route failure (`FAIL` / `TIMEOUT` / `ABORT`). Pre-route aborts NEVER
   contaminate `route_fail` (`route_fail_valid = 0.0`).
2. Gates final area, timing, and parasitic training labels on actual post-route /
   post-RCX completion (`final_measurements_valid = 1.0` ONLY when `orfs_complete`
   is `True` and `rcx_state == CLEAN`), keeping unmeasured targets masked out.
3. Enforces fail-closed `STRICT_PASS` verification across the entire checker chain:
   - Explicit `orfs_complete is True` (plus 6-stage `stage_log.jsonl` & final artifacts
     when `run_dir` is bound on disk),
   - Explicit `rcx.json` `status == "complete"` with valid 64-hex `spef_sha256`,
   - Constrained finite `setup_wns` and `hold_wns` (`|slack| < 1e20`, rejecting
     OpenSTA's `1e30` unconstrained sentinel), explicit `drv_violations == 0`,
     and `timing_check.json` `tier == "clean"`,
   - Full-deck `drc == clean` (`0` violations) and executed `lvs == clean` (`0` mismatches),
   - Upstream `signoff_gate.json` `status == "pass"`,
   - Consensus `run_tag` across `drc`, `lvs`, `route`, `timing_check` (and `ppa`) plus
     valid 64-hex `gds_sha256`, `def_sha256`, and `spef_sha256` matching on-disk files.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import zlib
from typing import Any, Dict, List, Mapping, Tuple


class CheckState(str, Enum):
    CLEAN = "clean"
    CLEAN_BEOL = "clean_beol"
    FAIL = "fail"
    TIMEOUT = "timeout"
    ABORT = "abort"
    MISMATCH = "mismatch"
    UNVERIFIED = "unverified"
    NOT_REACHED = "not_reached"
    NOT_EXECUTED = "not_executed"
    SKIPPED = "skipped"
    ERROR = "error"
    MISSING = "missing"


class StrictSignoffVerdict(str, Enum):
    STRICT_PASS = "strict_pass"
    PASS_WITH_CAVEATS = "pass_with_caveats"
    DIRTY = "dirty"
    UNVERIFIED = "unverified"
    MISSING = "missing"


_TIMEOUT_EXIT_CODES = frozenset({124, 137})
_PRE_ROUTE_STAGES = frozenset({"synth", "floorplan", "place", "cts"})
_PRE_DRT_SUBSTAGES = frozenset({"synth", "floorplan", "place", "cts", "grt"})
_CANONICAL_ORFS_STAGES: Tuple[str, ...] = ("synth", "floorplan", "place", "cts", "route", "finish")
_OPENSTA_UNCONSTRAINED_ABS_THRESHOLD = 1e20
_MIN_QUALIFIED_DRT_BUDGET_S = 1200.0
_DRT_TIMEOUT_ELAPSED_TOL_S = 1.0
_QUALIFIED_DRT_TIMEOUT_REASONS = frozenset({"budget_timeout", "drt_budget_timeout"})


def is_valid_sha256(val: Any) -> bool:
    """Return True iff `val` is a lowercase/uppercase 64-character hex SHA256 digest."""
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(c in "0123456789abcdefABCDEF" for c in val)
    )


def _sha256_file_if_exists(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json_if_exists(path: Path) -> Dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    try:
        return int(str(val).strip())
    except ValueError:
        return None


def _parse_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _parse_constrained_slack(val: Any) -> Tuple[float | None, bool]:
    """Return `(slack_ns, hit_unconstrained_sentinel)`.

    OpenSTA emits `1e30` (`INF`, `|val| >= 1e20`) when clocks or endpoints are unconstrained.
    """
    f = _parse_float_or_none(val)
    if f is None:
        return None, False
    if abs(f) >= _OPENSTA_UNCONSTRAINED_ABS_THRESHOLD:
        return None, True
    return f, False


def _extract_violation_count(doc: Mapping[str, Any]) -> int | None:
    """Prefer R2G's canonical `total_violations`; fall back to `violations` only if explicit."""
    if "total_violations" in doc:
        return _parse_int_or_none(doc.get("total_violations"))
    if "violations" in doc:
        return _parse_int_or_none(doc.get("violations"))
    return None


def _verify_on_disk_stage_log(run_dir: Path) -> Tuple[bool | None, str | None]:
    """Inspect `<run_dir>/stage_log.jsonl` when present; return `(all_six_zero, fail_stage)`."""
    slog = run_dir / "stage_log.jsonl"
    if not slog.is_file():
        return None, None
    statuses: Dict[str, int | None] = {}
    fail_stage: str | None = None
    for line in slog.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        stg = str(row.get("stage", "")).strip()
        st = _parse_int_or_none(row.get("status"))
        if stg:
            statuses[stg] = st
            if st is not None and st != 0:
                fail_stage = stg
    if all(statuses.get(s) == 0 for s in _CANONICAL_ORFS_STAGES):
        return True, None
    return False, fail_stage


_DRT_LOG_ENTRY_RE = re.compile(
    r"(?:^CR2G_DRT_ENTERED\s+detailed_route\b|^detailed_route\s+-output_drc\b|\[(?:INFO|WARNING|ERROR)\s+DRT-\d+\])",
    flags=re.MULTILINE,
)


def _has_dual_drt_entry_evidence(ev_str: str) -> bool:
    """Require BOTH the Tcl entry stamp (`5_2_drt_entry_stamp.json`) and DRT log (`5_2_route.log`)."""
    parts = {p.strip() for p in str(ev_str or "").split("+") if p.strip()}
    return "5_2_drt_entry_stamp.json" in parts and "5_2_route.log" in parts


def _verify_compressed_grt_checkpoint(
    path: Path, run_id: str, substages: Mapping[str, Any], route: Mapping[str, Any],
) -> bool:
    """Accept the original checkpoint bytes in gzip form for successfully completed DRT."""
    expected = route.get("grt_odb_sha256")
    if (
        not path.is_file()
        or not is_valid_sha256(expected)
        or route.get("run_tag") != run_id
        or route.get("status") not in ("clean", "fail")
        or route.get("grt_completed") is not True
        or route.get("drt_completed") is not True
        or route.get("drt_timed_out") is not False
        or route.get("grt_status") != 0
        or route.get("drt_status") != 0
    ):
        return False
    for stage in ("grt", "drt"):
        row = substages.get(stage, {})
        if (row.get("run_id") != run_id or row.get("status") != 0
                or row.get("timed_out") is not False or row.get("termination_reason") != "completed"):
            return False
    digest = hashlib.sha256()
    size = 0
    try:
        with gzip.open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                size += len(block)
                digest.update(block)
    except (OSError, EOFError, zlib.error):
        return False
    return size > 0 and digest.hexdigest() == expected


def _verify_on_disk_substage_and_drt(
    run_dir: Path, route: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    """Inspect `<run_dir>/substage_log.jsonl`, `5_1_grt.odb`, `5_2_drt_entry_stamp.json`, and `5_2_route.log`."""
    res_sub = run_dir / "results" if (run_dir / "results").is_dir() else run_dir
    sublog = run_dir / "substage_log.jsonl"
    substage_rows: Dict[str, Dict[str, Any]] = {}
    if sublog.is_file():
        for line in sublog.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            sub = str(row.get("substage", "")).strip().lower()
            if sub:
                substage_rows[sub] = row

    grt_odb = res_sub / "5_1_grt.odb"
    has_grt_odb = grt_odb.is_file() and grt_odb.stat().st_size > 0
    stamp_file = res_sub / "5_2_drt_entry_stamp.json"
    has_stamp = False
    stamp_rid = ""
    stamp_run_mismatch = False
    if stamp_file.is_file():
        try:
            sdoc = json.loads(stamp_file.read_text(encoding="utf-8"))
            stamp_rid = str(sdoc.get("run_id") or "").strip()
            if stamp_rid and stamp_rid != run_dir.name:
                stamp_run_mismatch = True
            elif sdoc.get("called") is True and sdoc.get("command") == "detailed_route":
                has_stamp = True
        except (OSError, ValueError):
            has_stamp = False

    has_log_entry = False
    log_run_ids: set[str] = set()
    log_run_mismatch = False
    drt_logs = sorted(run_dir.glob("logs/**/5_2_route.log"))
    if drt_logs:
        ltxt = drt_logs[-1].read_text(encoding="utf-8", errors="ignore")
        log_run_ids = set(re.findall(r"^CR2G_DRT_ENTERED\s+detailed_route\s+run_id=(\S+)", ltxt, flags=re.M))
        log_run_mismatch = bool(log_run_ids - {run_dir.name})
        if not log_run_mismatch and _DRT_LOG_ENTRY_RE.search(ltxt):
            has_log_entry = True

    drc_rpt = run_dir / "reports_orfs" / "5_route_drc.rpt"
    final_drc_present = drc_rpt.is_file()
    final_drc_count: int | None = None
    if final_drc_present:
        rtxt = drc_rpt.read_text(encoding="utf-8", errors="ignore")
        if not rtxt.strip():
            final_drc_count = 0
        else:
            markers = re.findall(r"violation type", rtxt, flags=re.IGNORECASE)
            final_drc_count = len(markers) if markers else sum(1 for ln in rtxt.splitlines() if ln.strip())

    ev_parts: List[str] = []
    if has_stamp:
        ev_parts.append("5_2_drt_entry_stamp.json")
    if has_log_entry:
        ev_parts.append("5_2_route.log")

    entry_run_mismatch = bool(stamp_run_mismatch or log_run_mismatch)
    compressed_grt_ok = (
        not grt_odb.exists()
        and has_stamp and stamp_rid == run_dir.name and has_log_entry and log_run_ids == {run_dir.name}
        and final_drc_present
        and _verify_compressed_grt_checkpoint(
            res_sub / "5_1_grt.odb.gz", run_dir.name, substage_rows, route or {},
        )
    )
    grt_checkpoint_verified = has_grt_odb or compressed_grt_ok
    return {
        "has_substage_log": bool(substage_rows),
        "substages": substage_rows,
        "grt_checkpoint_verified": grt_checkpoint_verified,
        "has_drt_entry": bool(grt_checkpoint_verified and has_stamp and has_log_entry and not entry_run_mismatch),
        # Timeout qualification continues to require the raw same-run checkpoint.
        "has_run_bound_drt_entry": bool(
            has_grt_odb and has_stamp and stamp_rid == run_dir.name and log_run_ids == {run_dir.name}
        ),
        "entry_run_mismatch": entry_run_mismatch,
        "drt_entry_evidence": "+".join(ev_parts),
        "final_drc_present": final_drc_present,
        "final_drc_count": final_drc_count,
    }


@dataclass(frozen=True)
class SignoffOutcomeRecord:
    """Decomposed physical, RCX, timing, LVS, and provenance verdict for one backend run."""

    orfs_complete: bool | None
    orfs_fail_stage: str | None

    route_state: CheckState
    route_total_violations: int | None
    route_exit_code: int | None

    rcx_state: CheckState
    spef_sha256: str

    drc_state: CheckState
    drc_total_violations: int | None
    drc_deck_sha256: str

    lvs_state: CheckState
    lvs_mismatch_count: int | None
    lvs_rule_sha256: str

    timing_state: CheckState
    setup_wns_ns: float | None
    setup_tns_ns: float | None
    hold_wns_ns: float | None
    hold_tns_ns: float | None
    drv_violations: int | None
    endpoints_total: int | None
    unconstrained_endpoints: int | None
    routed_stdcell_area_um2: float | None

    upstream_gate_status: str
    provenance_bound: bool
    run_tag: str
    def_sha256: str
    gds_sha256: str

    strict_verdict: StrictSignoffVerdict
    blockers: Tuple[str, ...]
    caveats: Tuple[str, ...]

    cts_state: CheckState = CheckState.MISSING
    grt_state: CheckState = CheckState.MISSING
    drt_entered: bool | None = None
    drt_entry_evidence: str = ""
    artificial_timeout: bool = False
    drt_budget_s: float | None = None
    drt_elapsed_s: float | None = None
    drt_timed_out: bool | None = None
    on_disk_drt_timeout_verified: bool = False
    final_route_drc_rpt_present: bool | None = None
    termination_reason: str = ""

    @property
    def route_entered(self) -> bool:
        """True iff Detailed Route (`5_2_route`) was verifiably entered."""
        if self.drt_entered is not None:
            return bool(self.drt_entered)
        return self.route_state in (CheckState.CLEAN, CheckState.FAIL)

    @property
    def qualified_drt_timeout(self) -> bool:
        """True iff on-disk dual DRT entry, independent `substage_log.jsonl` timer record, and >=1,200 s runtime all hold."""
        return bool(
            self.on_disk_drt_timeout_verified is True
            and self.grt_state == CheckState.CLEAN
            and self.route_state == CheckState.TIMEOUT
            and self.drt_entered is True
            and _has_dual_drt_entry_evidence(self.drt_entry_evidence)
            and self.drt_timed_out is True
            and self.termination_reason in _QUALIFIED_DRT_TIMEOUT_REASONS
            and not self.artificial_timeout
            and self.drt_budget_s is not None
            and self.drt_budget_s >= _MIN_QUALIFIED_DRT_BUDGET_S
            and self.drt_elapsed_s is not None
            and self.drt_elapsed_s >= max(_MIN_QUALIFIED_DRT_BUDGET_S, self.drt_budget_s) - _DRT_TIMEOUT_ELAPSED_TOL_S
        )

    @property
    def final_measurements_valid(self) -> bool:
        """True ONLY when ORFS completed all stages AND post-route RCX SPEF extraction succeeded."""
        return bool(
            self.orfs_complete is True
            and self.route_state in (CheckState.CLEAN, CheckState.FAIL)
            and self.drt_entered is True
            and self.rcx_state == CheckState.CLEAN
        )

    def to_training_targets(self) -> Dict[str, float]:
        """Derive leak-free, non-fabricated supervision scalars & validity flags for GNN training.

        Enforces the Five-PDK Stage-3 Pilot binary DRT target contract (`exp03/README.md`):
        - `0` (`valid=1`): Completed DRT (`drt_entered is True`) with explicit final route DRC count == 0.
        - `1` (`valid=1`): Completed DRT (`drt_entered is True`) with explicit final route DRC count > 0,
          OR qualified full-budget DRT timeout (same-run dual entry evidence, supervisor timer
          expiration, and elapsed DRT runtime >= max(1,200 s, configured budget) - tol).
        - Masked (`valid=0`): Pre-DRT failure (`synth`/`floorplan`/`place`/`cts`/`grt`),
          unknown completion, self-exit 124 without supervisor timer trigger, forced/artificial
          timeout, `drt_entered=False`, or missing dual DRT-entry / final-DRC evidence.
        Post-finish signoff DRC/LVS/timing outcomes are accounted separately.
        """
        pre_drt_abort = bool(
            (self.route_state == CheckState.NOT_REACHED and self.orfs_complete is False)
            or self.grt_state in (CheckState.FAIL, CheckState.TIMEOUT, CheckState.ABORT)
            or self.cts_state in (CheckState.FAIL, CheckState.TIMEOUT, CheckState.ABORT)
        )
        out: Dict[str, float] = {
            "route_entered": 1.0 if self.route_entered else 0.0,
            "pre_route_abort": 1.0 if pre_drt_abort else 0.0,
            "final_measurements_valid": 1.0 if self.final_measurements_valid else 0.0,
        }

        # 1. Binary Detailed-Route (`DRT`) failure target (`route_fail` / `route_fail_valid`)
        explicit_completed_clean = bool(
            self.route_state == CheckState.CLEAN
            and self.drt_entered is True
            and self.route_total_violations == 0
            and self.final_route_drc_rpt_present is not False
        )
        explicit_completed_dirty = bool(
            self.route_state == CheckState.FAIL
            and self.drt_entered is True
            and self.route_total_violations is not None
            and self.route_total_violations > 0
            and self.final_route_drc_rpt_present is not False
        )
        if explicit_completed_dirty or self.qualified_drt_timeout:
            out["route_fail"] = 1.0
            out["route_fail_valid"] = 1.0
        elif explicit_completed_clean:
            out["route_fail"] = 0.0
            out["route_fail_valid"] = 1.0
        else:
            out["route_fail"] = 0.0
            out["route_fail_valid"] = 0.0

        # 2. Explicit DRT timeout indicator (only valid on completed DRT or qualified full-budget DRT timeout)
        if self.qualified_drt_timeout:
            out["route_timeout"] = 1.0
            out["route_timeout_valid"] = 1.0
        elif explicit_completed_clean or explicit_completed_dirty:
            out["route_timeout"] = 0.0
            out["route_timeout_valid"] = 1.0
        else:
            out["route_timeout"] = 0.0
            out["route_timeout_valid"] = 0.0

        # 3. Separate post-finish signoff DRC target (qualified platforms only; masked on asap7/missing)
        if self.drc_state == CheckState.FAIL:
            out["signoff_drc_fail"] = 1.0
            out["signoff_drc_fail_valid"] = 1.0
        elif self.drc_state in (CheckState.CLEAN, CheckState.CLEAN_BEOL):
            out["signoff_drc_fail"] = 0.0
            out["signoff_drc_fail_valid"] = 1.0
        else:
            out["signoff_drc_fail"] = 0.0
            out["signoff_drc_fail_valid"] = 0.0

        if self.drc_total_violations is not None and self.drc_total_violations >= 0:
            out["drc_total_violations"] = float(self.drc_total_violations)
        if self.route_total_violations is not None and self.route_total_violations >= 0:
            out["route_total_violations"] = float(self.route_total_violations)

        # 4. Post-route area & SPEF-backed timing targets: ONLY emitted when final measurements exist!
        if (
            self.orfs_complete is True
            and self.route_state in (CheckState.CLEAN, CheckState.FAIL)
            and self.routed_stdcell_area_um2 is not None
            and self.routed_stdcell_area_um2 > 0.0
        ):
            out["routed_stdcell_area_um2"] = self.routed_stdcell_area_um2

        if self.final_measurements_valid and self.timing_state in (CheckState.CLEAN, CheckState.FAIL):
            if self.setup_wns_ns is not None:
                out["setup_wns_ns"] = self.setup_wns_ns
            if self.hold_wns_ns is not None:
                out["hold_wns_ns"] = self.hold_wns_ns

        out["strict_signoff_pass"] = 1.0 if self.strict_verdict == StrictSignoffVerdict.STRICT_PASS else 0.0
        return out

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        raw["cts_state"] = self.cts_state.value
        raw["grt_state"] = self.grt_state.value
        raw["route_state"] = self.route_state.value
        raw["rcx_state"] = self.rcx_state.value
        raw["drc_state"] = self.drc_state.value
        raw["lvs_state"] = self.lvs_state.value
        raw["timing_state"] = self.timing_state.value
        raw["strict_verdict"] = self.strict_verdict.value
        raw["blockers"] = list(self.blockers)
        raw["caveats"] = list(self.caveats)
        return raw


def parse_reports_directory(
    reports_dir: str | Path,
    *,
    run_dir: str | Path | None = None,
) -> SignoffOutcomeRecord:
    """Parse `reports/` bundle (and optional bound `run_dir`) fail-closed."""
    rdir = Path(reports_dir)
    ppa = _load_json_if_exists(rdir / "ppa.json")
    rt = _load_json_if_exists(rdir / "route.json")
    rcx = _load_json_if_exists(rdir / "rcx.json")
    drc = _load_json_if_exists(rdir / "drc.json")
    lvs = _load_json_if_exists(rdir / "lvs.json")
    tchk = _load_json_if_exists(rdir / "timing_check.json")
    ep_doc = _load_json_if_exists(rdir / "endpoint_coverage.json")
    sgate = _load_json_if_exists(rdir / "signoff_gate.json")
    sman = _load_json_if_exists(rdir / "signoff_manifest.json")

    blockers: List[str] = []
    caveats: List[str] = []

    # 1. ORFS completion & geometry/timing from ppa.json (+ optional on-disk stage_log.jsonl)
    orfs_complete: bool | None = None
    orfs_fail_stage: str | None = None
    routed_area: float | None = None
    setup_wns: float | None = None
    setup_tns: float | None = None
    hold_wns: float | None = None
    hold_tns: float | None = None
    drv_total: int | None = None
    hit_unconstrained = False

    if ppa is not None:
        orfs_st = str(ppa.get("orfs_status", "")).strip().lower()
        if orfs_st == "complete":
            orfs_complete = True
        elif orfs_st in ("fail", "failed", "incomplete", "error", "timeout"):
            orfs_complete = False
        if ppa.get("orfs_fail_stage") is not None:
            orfs_fail_stage = str(ppa["orfs_fail_stage"]).strip()
        geom = ppa.get("geometry", {})
        if isinstance(geom, dict):
            routed_area = _parse_float_or_none(geom.get("stdcell_area_um2"))
        tm = ppa.get("summary", {}).get("timing", {})
        if isinstance(tm, dict):
            setup_wns, u1 = _parse_constrained_slack(tm.get("setup_wns"))
            setup_tns, u2 = _parse_constrained_slack(tm.get("setup_tns"))
            hold_wns, u3 = _parse_constrained_slack(tm.get("hold_wns"))
            hold_tns, u4 = _parse_constrained_slack(tm.get("hold_tns"))
            hit_unconstrained = hit_unconstrained or u1 or u2 or u3 or u4
            mc = _parse_int_or_none(tm.get("max_cap_violations"))
            ms = _parse_int_or_none(tm.get("max_slew_violations"))
            if mc is not None and ms is not None and mc >= 0 and ms >= 0:
                drv_total = mc + ms

    if sgate is not None and isinstance(sgate.get("checks"), dict):
        sg_orfs = sgate["checks"].get("orfs", {})
        if isinstance(sg_orfs, dict) and sg_orfs.get("status") not in (None, "complete"):
            orfs_complete = False

    resolved_run_dir = Path(run_dir).resolve() if run_dir is not None else None
    if resolved_run_dir is None:
        sample_meta = _load_json_if_exists(rdir.parent / "metadata.json")
        meta_rid = str((sample_meta or {}).get("run_id") or "").strip()
        if meta_rid:
            sibling_backend = rdir.parent.parent.parent / "backend" / meta_rid
            if sibling_backend.is_dir():
                resolved_run_dir = sibling_backend.resolve()
    if resolved_run_dir is not None and resolved_run_dir.is_dir():
        slog_ok, slog_fail = _verify_on_disk_stage_log(resolved_run_dir)
        if slog_ok is False:
            orfs_complete = False
            if orfs_fail_stage is None and slog_fail is not None:
                orfs_fail_stage = slog_fail

    if orfs_complete is False:
        blockers.append("orfs_incomplete")
    elif orfs_complete is None:
        blockers.append("orfs_completion_unverified")

    # Supplement timing / DRV / endpoint coverage from `timing_check.json` and `endpoint_coverage.json`
    endpoints_total: int | None = None
    unconstrained_ep: int | None = None
    if tchk is not None:
        t_tier = str(tchk.get("tier", "")).strip().lower()
        if t_tier == "unconstrained":
            hit_unconstrained = True
        if setup_wns is None:
            w_cand, u_w = _parse_constrained_slack(tchk.get("wns_ns", tchk.get("wns")))
            hit_unconstrained = hit_unconstrained or u_w
            setup_wns = w_cand
        if setup_tns is None:
            t_cand, u_t = _parse_constrained_slack(tchk.get("tns"))
            hit_unconstrained = hit_unconstrained or u_t
            setup_tns = t_cand
        if hold_wns is None:
            h_cand, u_h = _parse_constrained_slack(tchk.get("hold_wns"))
            hit_unconstrained = hit_unconstrained or u_h
            hold_wns = h_cand
        if hold_tns is None:
            ht_cand, u_ht = _parse_constrained_slack(tchk.get("hold_tns"))
            hit_unconstrained = hit_unconstrained or u_ht
            hold_tns = ht_cand
        drv_doc = tchk.get("drv")
        if drv_total is None and isinstance(drv_doc, dict):
            d_tot = _parse_int_or_none(drv_doc.get("total"))
            d_slew = _parse_int_or_none(drv_doc.get("max_slew_violations"))
            d_cap = _parse_int_or_none(drv_doc.get("max_cap_violations"))
            if d_tot is not None and d_tot >= 0 and d_slew is not None and d_cap is not None:
                drv_total = d_tot
        endpoints_total = _parse_int_or_none(tchk.get("endpoints_total", tchk.get("endpoints")))
        unconstrained_ep = _parse_int_or_none(tchk.get("unconstrained_endpoints"))

    if ep_doc is not None:
        if endpoints_total is None:
            endpoints_total = _parse_int_or_none(ep_doc.get("endpoints_total", ep_doc.get("endpoints")))
        if unconstrained_ep is None:
            unconstrained_ep = _parse_int_or_none(ep_doc.get("unconstrained_endpoints"))
        if str(ep_doc.get("status", "")).upper() not in ("", "VALID", "CLEAN"):
            blockers.append("endpoint_check_invalid")

    # 2. Substage (`cts`, `grt`) & Detailed Route (`drt` / `route.json`) state
    disk_sub = (
        _verify_on_disk_substage_and_drt(resolved_run_dir, rt)
        if (resolved_run_dir is not None and resolved_run_dir.is_dir())
        else {
            "has_substage_log": False,
            "substages": {},
            "grt_checkpoint_verified": None,
            "has_drt_entry": None,
            "has_run_bound_drt_entry": False,
            "entry_run_mismatch": False,
            "drt_entry_evidence": "",
            "final_drc_present": None,
            "final_drc_count": None,
        }
    )

    cts_state = CheckState.MISSING
    grt_state = CheckState.MISSING
    drt_entered: bool | None = None
    drt_entry_ev = ""
    artificial_timeout = False
    drt_budget_s: float | None = None
    drt_elapsed_s: float | None = None
    drt_timed_out: bool | None = None
    drt_term_reason = ""
    final_drc_rpt_present: bool | None = disk_sub["final_drc_present"]
    termination_reason = ""
    route_run_id_mismatch = bool(disk_sub.get("entry_run_mismatch", False))

    cts_rc = _parse_int_or_none((rt or {}).get("cts_status"))
    if cts_rc is None and "cts" in disk_sub["substages"]:
        cts_rc = _parse_int_or_none(disk_sub["substages"]["cts"].get("status"))
    if cts_rc == 0:
        cts_state = CheckState.CLEAN
    elif cts_rc in _TIMEOUT_EXIT_CODES:
        cts_state = CheckState.TIMEOUT
    elif cts_rc is not None and cts_rc != 0:
        cts_state = CheckState.FAIL

    grt_rc = _parse_int_or_none((rt or {}).get("grt_status"))
    if grt_rc is None and "grt" in disk_sub["substages"]:
        grt_rc = _parse_int_or_none(disk_sub["substages"]["grt"].get("status"))
    grt_completed_flag = (rt or {}).get("grt_completed")
    if disk_sub["has_substage_log"] and disk_sub["grt_checkpoint_verified"] is False:
        grt_completed_flag = False
    if cts_state in (CheckState.FAIL, CheckState.TIMEOUT):
        grt_state = CheckState.NOT_REACHED
    elif grt_rc == 0 and grt_completed_flag is not False:
        grt_state = CheckState.CLEAN
    elif grt_rc in _TIMEOUT_EXIT_CODES:
        grt_state = CheckState.TIMEOUT
    elif grt_rc is not None and grt_rc != 0:
        grt_state = CheckState.FAIL
    elif grt_completed_flag is True:
        grt_state = CheckState.CLEAN
    elif grt_completed_flag is False and grt_rc is None:
        grt_state = CheckState.NOT_REACHED

    if rt is not None:
        if "final_route_drc_rpt_present" in rt and rt.get("final_route_drc_rpt_present") is not None:
            final_drc_rpt_present = bool(rt.get("final_route_drc_rpt_present"))
            if disk_sub["final_drc_present"] is False:
                final_drc_rpt_present = False
        drt_budget_s = _parse_float_or_none(rt.get("drt_timeout_s"))
        drt_elapsed_s = _parse_float_or_none(rt.get("drt_elapsed_s"))
        if isinstance(rt.get("drt_timed_out"), bool):
            drt_timed_out = bool(rt["drt_timed_out"])
        drt_term_reason = str(rt.get("drt_termination_reason", "")).strip()
        artificial_timeout = bool(rt.get("artificial_timeout", False))
        termination_reason = str(rt.get("termination_reason", "")).strip()
        drt_entry_ev = str(rt.get("drt_entry_evidence", "")).strip()

        rt_run_ids = [
            str(x).strip()
            for x in (
                rt.get("run_tag"),
                rt.get("backend_run"),
                (rt.get("provenance") or {}).get("run_tag") if isinstance(rt.get("provenance"), dict) else None,
            )
            if isinstance(x, str) and x.strip()
        ]
        if len(set(rt_run_ids)) > 1:
            route_run_id_mismatch = True
        if (
            resolved_run_dir is not None
            and resolved_run_dir.is_dir()
            and rt_run_ids
            and resolved_run_dir.name not in rt_run_ids
        ):
            route_run_id_mismatch = True

    on_disk_drt_timeout_verified = False
    if "drt" in disk_sub["substages"]:
        d_sub = disk_sub["substages"]["drt"]
        g_sub = disk_sub["substages"].get("grt") or {}
        disk_budget = _parse_float_or_none(d_sub.get("timeout_s"))
        disk_elapsed = _parse_float_or_none(d_sub.get("elapsed_s"))
        if drt_budget_s is None:
            drt_budget_s = disk_budget
        elif disk_budget is not None:
            drt_budget_s = min(drt_budget_s, disk_budget)
        if drt_elapsed_s is None:
            drt_elapsed_s = disk_elapsed
        elif disk_elapsed is not None:
            drt_elapsed_s = min(drt_elapsed_s, disk_elapsed)
        if isinstance(d_sub.get("timed_out"), bool):
            if d_sub["timed_out"] is False:
                drt_timed_out = False
            elif drt_timed_out is None:
                drt_timed_out = bool(d_sub["timed_out"])
        if bool(d_sub.get("artificial_timeout", False)):
            artificial_timeout = True
        disk_d_term = str(d_sub.get("termination_reason", "")).strip()
        if disk_d_term and not drt_term_reason:
            drt_term_reason = disk_d_term
        if disk_d_term and (not termination_reason or "nonzero_exit" in disk_d_term):
            termination_reason = f"drt_{disk_d_term}" if not disk_d_term.startswith("drt_") else disk_d_term

        on_disk_drt_timeout_verified = bool(
            resolved_run_dir is not None
            and resolved_run_dir.is_dir()
            and not route_run_id_mismatch
            and disk_sub["has_run_bound_drt_entry"]
            and g_sub.get("run_id") == resolved_run_dir.name
            and d_sub.get("run_id") == resolved_run_dir.name
            and _parse_int_or_none(g_sub.get("status")) == 0
            and _parse_int_or_none(d_sub.get("status")) == 124
            and d_sub.get("timed_out") is True
            and not bool(d_sub.get("artificial_timeout", False))
            and disk_d_term == "budget_timeout"
            and disk_budget is not None
            and disk_budget >= _MIN_QUALIFIED_DRT_BUDGET_S
            and disk_elapsed is not None
            and disk_elapsed >= max(_MIN_QUALIFIED_DRT_BUDGET_S, disk_budget) - _DRT_TIMEOUT_ELAPSED_TOL_S
        )

    if drt_budget_s is not None and drt_budget_s < _MIN_QUALIFIED_DRT_BUDGET_S:
        artificial_timeout = True
    if disk_sub["drt_entry_evidence"]:
        # Prefer on-disk verified evidence when bound to a live run_dir
        drt_entry_ev = str(disk_sub["drt_entry_evidence"])
    if route_run_id_mismatch:
        blockers.append("route_run_id_mismatch")

    # Never infer `drt_timed_out=True` from summary `termination_reason` alone!
    self_exit_without_timer = bool(
        drt_timed_out is False
        or "nonzero_exit" in termination_reason
        or "nonzero_exit" in drt_term_reason
        or "killed_sigkill" in termination_reason
        or "killed_sigkill" in drt_term_reason
    )

    route_v: int | None = None
    route_exit: int | None = None
    pre_route_failed = bool(
        orfs_complete is False
        and orfs_fail_stage is not None
        and orfs_fail_stage.lower() in _PRE_ROUTE_STAGES
    )
    grt_pre_drt_failed = grt_state in (CheckState.TIMEOUT, CheckState.FAIL, CheckState.ABORT)

    if pre_route_failed or cts_state in (CheckState.FAIL, CheckState.TIMEOUT):
        route_state = CheckState.NOT_REACHED
        drt_entered = False
        fail_lbl = (orfs_fail_stage or "cts").lower()
        blockers.append(f"pre_route_abort_{fail_lbl}")
    elif grt_pre_drt_failed:
        route_state = CheckState.NOT_REACHED
        drt_entered = False
        blockers.append("pre_drt_grt_timeout" if grt_state == CheckState.TIMEOUT else "pre_drt_grt_failed")
    elif rt is None:
        if orfs_complete is False and (orfs_fail_stage or "").lower() == "route":
            route_state = CheckState.ABORT
            blockers.append("route_aborted_without_report")
        else:
            route_state = CheckState.MISSING
            blockers.append("route_report_missing")
    else:
        st_raw = str(rt.get("status", "unknown")).strip().lower()
        if "final_route_drc_violations" in rt and rt.get("final_route_drc_violations") is not None:
            route_v = _parse_int_or_none(rt.get("final_route_drc_violations"))
        else:
            route_v = _extract_violation_count(rt)
        if disk_sub["final_drc_present"] is True and disk_sub["final_drc_count"] is not None:
            route_v = int(disk_sub["final_drc_count"])

        route_exit = _parse_int_or_none(rt.get("drt_status", rt.get("route_stage_status")))
        completed_flag = rt.get("drt_completed", rt.get("completed"))

        raw_drt_entered = rt.get("drt_entered")
        if raw_drt_entered is False or route_run_id_mismatch:
            drt_entered = False
        elif raw_drt_entered is True:
            # Fail-closed: require GRT completion + dual entry evidence (`stamp` + `log`) + on-disk match
            grt_ok = grt_state == CheckState.CLEAN or rt.get("grt_completed") is True
            disk_ok = (disk_sub["has_drt_entry"] is not False)
            drt_entered = bool(grt_ok and _has_dual_drt_entry_evidence(drt_entry_ev) and disk_ok)
        elif disk_sub["has_drt_entry"] is not None:
            drt_entered = bool(disk_sub["has_drt_entry"])

        if (st_raw == "timeout" or route_exit in _TIMEOUT_EXIT_CODES) and not self_exit_without_timer:
            route_state = CheckState.TIMEOUT
            blockers.append("route_timeout")
        elif (st_raw == "timeout" or route_exit in _TIMEOUT_EXIT_CODES) and self_exit_without_timer:
            route_state = CheckState.ABORT
            blockers.append("drt_self_exit_without_timer")
        elif st_raw in ("unknown", "not_reached") and route_exit is None and route_v is None:
            # Upstream `extract_route.py` writes `status="unknown", completed=False, route_stage_status=None`
            # whenever `stage_log.jsonl` has no `route` stage entry (abort was at synth/floorplan/place/cts).
            route_state = CheckState.NOT_REACHED
            drt_entered = False
            blockers.append("route_not_reached")
        elif st_raw == "missing":
            route_state = CheckState.MISSING
            blockers.append("route_report_missing")
        elif route_exit is not None and route_exit != 0:
            route_state = CheckState.ABORT
            blockers.append("route_incomplete")
        elif completed_flag is False:
            route_state = CheckState.ABORT
            blockers.append("route_incomplete")
        elif drt_entered is False:
            route_state = CheckState.UNVERIFIED
            blockers.append("drt_entry_not_verified")
        elif (
            st_raw == "clean"
            and completed_flag is True
            and (route_exit in (None, 0))
            and route_v == 0
            and final_drc_rpt_present is not False
        ):
            route_state = CheckState.CLEAN
            if drt_entered is None:
                drt_entered = True
        elif (
            completed_flag is True
            and (route_exit in (None, 0))
            and route_v is not None
            and route_v > 0
            and final_drc_rpt_present is not False
        ):
            route_state = CheckState.FAIL
            if drt_entered is None:
                drt_entered = True
            blockers.append("route_residual_violations")
        elif (route_v is not None and route_v > 0) or st_raw in ("fail", "dirty", "violations"):
            # Non-completed or missing explicit final report -> ABORT / UNVERIFIED so binary target stays masked!
            if final_drc_rpt_present is False or completed_flag is not True:
                route_state = CheckState.ABORT
                blockers.append("route_incomplete")
            else:
                route_state = CheckState.FAIL
                if drt_entered is None:
                    drt_entered = True
                blockers.append("route_residual_violations")
        else:
            route_state = CheckState.UNVERIFIED
            blockers.append(f"route_unverified_{st_raw}")

    # 3. Parasitic Extraction RCX state (`rcx.json`)
    spef_sha = ""
    if rcx is None:
        rcx_state = CheckState.MISSING
        blockers.append("rcx_report_missing")
    else:
        rcx_st = str(rcx.get("status", "unknown")).strip().lower()
        exec_doc = rcx.get("execution") if isinstance(rcx.get("execution"), dict) else {}
        exec_rc = _parse_int_or_none(exec_doc.get("exit_code"))
        rcx_errs = rcx.get("log_info", {}).get("errors") if isinstance(rcx.get("log_info"), dict) else None
        spef_sha = str(exec_doc.get("spef_sha256") or rcx.get("spef_sha256") or "").strip().lower()
        if not spef_sha and isinstance(rcx.get("spef_file"), str) and rcx["spef_file"].strip():
            spef_sha = _sha256_file_if_exists(Path(rcx["spef_file"].strip()))
        spef_bytes = _parse_int_or_none(rcx.get("spef_size_bytes"))
        net_cnt = _parse_int_or_none(rcx.get("net_count"))
        has_payload = (spef_bytes is not None and spef_bytes > 0) or (net_cnt is not None and net_cnt > 0)
        if rcx_errs:
            rcx_state = CheckState.ERROR
            blockers.append("rcx_log_errors")
        elif rcx_st == "complete" and (exec_rc in (None, 0)) and is_valid_sha256(spef_sha) and has_payload:
            rcx_state = CheckState.CLEAN
        elif rcx_st in ("no_spef", "missing"):
            rcx_state = CheckState.MISSING
            blockers.append("rcx_no_spef")
        elif rcx_st in ("fail", "failed", "error") or (exec_rc is not None and exec_rc != 0):
            rcx_state = CheckState.ERROR
            blockers.append("rcx_execution_failed")
        else:
            rcx_state = CheckState.UNVERIFIED
            blockers.append(f"rcx_unverified_{rcx_st}")

    # 4. Signoff DRC state (`drc.json`)
    drc_v: int | None = None
    drc_deck_sha = ""
    if drc is None:
        drc_state = CheckState.MISSING
        blockers.append("drc_report_missing")
    else:
        st_raw = str(drc.get("status", "unknown")).strip().lower()
        drc_v = _extract_violation_count(drc)
        drc_deck_sha = str(drc.get("deck_sha256", "")).strip().lower()
        exit_c = _parse_int_or_none(drc.get("exit_code"))
        drc_mode = str(drc.get("drc_mode", "full")).strip().lower()
        if exit_c in _TIMEOUT_EXIT_CODES or st_raw == "timeout":
            drc_state = CheckState.TIMEOUT
            blockers.append("drc_timeout")
        elif st_raw == "skipped":
            drc_state = CheckState.SKIPPED
            blockers.append("drc_skipped_not_strict")
        elif st_raw == "error" or (exit_c is not None and exit_c != 0 and (drc_v is None or drc_v < 0)):
            drc_state = CheckState.ERROR
            blockers.append("drc_tool_error")
        elif drc_v is not None and drc_v > 0:
            drc_state = CheckState.FAIL
            blockers.append("drc_violations")
        elif st_raw == "clean" and drc_v == 0 and (exit_c in (None, 0)) and drc_mode == "full":
            drc_state = CheckState.CLEAN
        elif st_raw in ("clean", "clean_beol") and drc_v == 0:
            drc_state = CheckState.CLEAN_BEOL
            caveats.append("drc_beol_only")
        elif st_raw in ("dirty", "fail", "violations"):
            drc_state = CheckState.FAIL
            blockers.append("drc_dirty")
        else:
            drc_state = CheckState.UNVERIFIED
            blockers.append(f"drc_unverified_{st_raw}")

    # 5. Signoff LVS state (`lvs.json`)
    lvs_mm: int | None = None
    lvs_rule_sha = ""
    if lvs is None:
        lvs_state = CheckState.MISSING
        blockers.append("lvs_report_missing")
    else:
        st_raw = str(lvs.get("status", "unknown")).strip().lower()
        lvs_mm = _parse_int_or_none(lvs.get("mismatch_count"))
        lvs_rule_sha = str(lvs.get("rule_sha256", "")).strip().lower()
        if st_raw == "timeout":
            lvs_state = CheckState.TIMEOUT
            blockers.append("lvs_timeout")
        elif st_raw == "clean" and lvs_mm == 0:
            lvs_state = CheckState.CLEAN
        elif st_raw == "skipped":
            lvs_state = CheckState.SKIPPED
            blockers.append("lvs_skipped_not_strict")
        elif st_raw in ("mismatch", "fail") or (lvs_mm is not None and lvs_mm > 0):
            lvs_state = CheckState.MISMATCH
            blockers.append("lvs_mismatch")
        elif st_raw == "error":
            lvs_state = CheckState.NOT_EXECUTED
            blockers.append("lvs_not_executed")
        else:
            lvs_state = CheckState.UNVERIFIED
            blockers.append("lvs_unverified")

    # 6. Timing + DRV + Endpoint state
    if hit_unconstrained or (unconstrained_ep is not None and unconstrained_ep > 0):
        timing_state = CheckState.UNVERIFIED
        blockers.append("timing_unconstrained_sentinel")
    elif setup_wns is None:
        timing_state = CheckState.MISSING
        blockers.append("setup_slack_missing")
    elif (
        setup_wns < 0.0
        or (setup_tns is not None and setup_tns < 0.0)
        or (hold_wns is not None and hold_wns < 0.0)
        or (hold_tns is not None and hold_tns < 0.0)
        or (drv_total is not None and drv_total > 0)
    ):
        timing_state = CheckState.FAIL
        blockers.append("timing_or_drv_violation")
    else:
        timing_state = CheckState.CLEAN
        if hold_wns is None:
            blockers.append("hold_slack_missing")
        if drv_total is None:
            blockers.append("drv_evidence_missing")

    if tchk is None:
        blockers.append("timing_check_report_missing")
    else:
        t_tier = str(tchk.get("tier", "")).strip().lower()
        if t_tier != "clean":
            blockers.append(f"timing_check_tier_{t_tier or 'unknown'}")

    if endpoints_total is not None and endpoints_total <= 0:
        blockers.append("zero_timing_endpoints")

    # 7. Upstream `signoff_gate.json` & `signoff_manifest.json` consistency
    upstream_gate_status = "missing"
    if sgate is None:
        blockers.append("signoff_gate_missing")
    else:
        upstream_gate_status = str(sgate.get("status", "unknown")).strip().lower()
        if upstream_gate_status == "pass":
            pass
        elif upstream_gate_status == "pass_with_caveats":
            caveats.append("upstream_signoff_gate_pass_with_caveats")
            for c in sgate.get("caveats", []) or []:
                caveats.append(f"gate_caveat:{c}")
        else:
            blockers.append(f"upstream_signoff_gate_{upstream_gate_status}")
            for b in sgate.get("blockers", []) or []:
                blockers.append(f"gate_blocker:{b}")

    if sman is not None and isinstance(sman.get("confirming_run"), dict):
        crun = sman["confirming_run"]
        if crun.get("consensus") is False or crun.get("conflict"):
            blockers.append("manifest_run_conflict")

    # 8. Cryptographic provenance binding across ALL checker reports & on-disk layout
    def _doc_run_tag(doc: Mapping[str, Any] | None) -> str:
        if not isinstance(doc, dict):
            return ""
        prov = doc.get("provenance")
        if isinstance(prov, dict) and prov.get("run_tag"):
            return str(prov["run_tag"]).strip()
        if doc.get("run_tag"):
            return str(doc["run_tag"]).strip()
        if doc.get("backend_run"):
            return str(doc["backend_run"]).strip()
        return ""

    report_tags: Dict[str, str] = {}
    for rname, rdoc in (("drc", drc), ("lvs", lvs), ("route", rt), ("timing_check", tchk)):
        tag = _doc_run_tag(rdoc)
        if tag:
            report_tags[rname] = tag

    if ppa is not None and isinstance(ppa.get("run_dir"), str) and ppa["run_dir"].strip():
        report_tags["ppa"] = Path(ppa["run_dir"].strip()).name

    gds_shas_by_report: Dict[str, str] = {}
    def_shas: set[str] = set()
    for rname, rdoc in (("drc", drc), ("lvs", lvs)):
        if not isinstance(rdoc, dict):
            continue
        prov = rdoc.get("provenance") if isinstance(rdoc.get("provenance"), dict) else {}
        g_sha = str(rdoc.get("gds_sha256") or prov.get("gds_sha256") or "").strip().lower()
        if g_sha:
            gds_shas_by_report[rname] = g_sha
        d_sha = str(rdoc.get("def_sha256") or prov.get("def_sha256") or "").strip().lower()
        if d_sha:
            def_shas.add(d_sha)

    if sgate is not None and isinstance(sgate.get("checks"), dict):
        sg_checks = sgate["checks"]
        bfp = sg_checks.get("binding", {}).get("def_fingerprint", {})
        if isinstance(bfp, dict) and bfp.get("sha256"):
            def_shas.add(str(bfp["sha256"]).strip().lower())
        adig = sg_checks.get("artifact_digest", {})
        if isinstance(adig, dict) and adig.get("actual_gds_sha256"):
            gds_shas_by_report["signoff_gate"] = str(adig["actual_gds_sha256"]).strip().lower()

    uniq_tags = set(report_tags.values())
    uniq_gds = set(gds_shas_by_report.values())

    all_four_attributed = all(k in report_tags for k in ("drc", "lvs", "route", "timing_check"))
    gds_valid = (
        "drc" in gds_shas_by_report
        and "lvs" in gds_shas_by_report
        and len(uniq_gds) == 1
        and is_valid_sha256(next(iter(uniq_gds)))
    )
    def_valid = len(def_shas) == 1 and is_valid_sha256(next(iter(def_shas)))
    spef_valid = is_valid_sha256(spef_sha)

    provenance_bound = bool(
        all_four_attributed
        and len(uniq_tags) == 1
        and gds_valid
        and def_valid
        and spef_valid
    )

    if sgate is not None and isinstance(sgate.get("checks"), dict):
        sg_checks = sgate["checks"]
        for bkey in ("binding", "report_binding", "artifact_digest"):
            if sg_checks.get(bkey, {}).get("status") not in ("bound",):
                provenance_bound = False

    # If `run_dir` is provided on disk, verify actual file digests match report digests!
    if resolved_run_dir is not None and resolved_run_dir.is_dir():
        if uniq_tags and resolved_run_dir.name not in uniq_tags:
            provenance_bound = False
            blockers.append("run_dir_tag_mismatch")
        res_sub = (
            resolved_run_dir / "results"
            if (resolved_run_dir / "results").is_dir()
            else resolved_run_dir
        )
        disk_gds = _sha256_file_if_exists(res_sub / "6_final.gds")
        disk_def = _sha256_file_if_exists(res_sub / "6_final.def")
        disk_spef = _sha256_file_if_exists(res_sub / "6_final.spef")
        if not disk_spef and rdir.parent.is_dir():
            disk_spef = _sha256_file_if_exists(rdir.parent / "rcx" / "6_final.spef")
        if not disk_gds or (uniq_gds and disk_gds not in uniq_gds):
            provenance_bound = False
            blockers.append("on_disk_gds_digest_mismatch")
        if not disk_def or (def_shas and disk_def not in def_shas):
            provenance_bound = False
            blockers.append("on_disk_def_digest_mismatch")
        if not disk_spef or (spef_sha and disk_spef != spef_sha):
            provenance_bound = False
            blockers.append("on_disk_spef_digest_mismatch")

    if not provenance_bound:
        blockers.append("provenance_unbound")

    # 9. Overall Strict Signoff Verdict
    if all(x is None for x in (ppa, rt, rcx, drc, lvs, tchk, sgate)):
        strict_verdict = StrictSignoffVerdict.MISSING
    elif blockers:
        hard_dirty = any(
            b in blockers
            for b in (
                "route_timeout",
                "route_incomplete",
                "drt_self_exit_without_timer",
                "route_residual_violations",
                "pre_drt_grt_timeout",
                "pre_drt_grt_failed",
                "drc_violations",
                "drc_dirty",
                "drc_timeout",
                "lvs_timeout",
                "lvs_mismatch",
                "timing_or_drv_violation",
                "orfs_incomplete",
                "upstream_signoff_gate_dirty",
            )
            or b.startswith("pre_route_abort_")
        )
        strict_verdict = StrictSignoffVerdict.DIRTY if hard_dirty else StrictSignoffVerdict.UNVERIFIED
    elif caveats:
        strict_verdict = StrictSignoffVerdict.PASS_WITH_CAVEATS
    else:
        strict_verdict = StrictSignoffVerdict.STRICT_PASS

    return SignoffOutcomeRecord(
        orfs_complete=orfs_complete,
        orfs_fail_stage=orfs_fail_stage,
        route_state=route_state,
        route_total_violations=route_v,
        route_exit_code=route_exit,
        rcx_state=rcx_state,
        spef_sha256=spef_sha,
        drc_state=drc_state,
        drc_total_violations=drc_v,
        drc_deck_sha256=drc_deck_sha,
        lvs_state=lvs_state,
        lvs_mismatch_count=lvs_mm,
        lvs_rule_sha256=lvs_rule_sha,
        timing_state=timing_state,
        setup_wns_ns=setup_wns,
        setup_tns_ns=setup_tns,
        hold_wns_ns=hold_wns,
        hold_tns_ns=hold_tns,
        drv_violations=drv_total,
        endpoints_total=endpoints_total,
        unconstrained_endpoints=unconstrained_ep,
        routed_stdcell_area_um2=routed_area,
        upstream_gate_status=upstream_gate_status,
        provenance_bound=provenance_bound,
        run_tag=next(iter(uniq_tags), ""),
        def_sha256=next(iter(def_shas), ""),
        gds_sha256=next(iter(uniq_gds), ""),
        strict_verdict=strict_verdict,
        blockers=tuple(dict.fromkeys(blockers)),
        caveats=tuple(dict.fromkeys(caveats)),
        cts_state=cts_state,
        grt_state=grt_state,
        drt_entered=drt_entered,
        drt_entry_evidence=drt_entry_ev,
        artificial_timeout=artificial_timeout,
        drt_budget_s=drt_budget_s,
        drt_elapsed_s=drt_elapsed_s,
        drt_timed_out=drt_timed_out,
        on_disk_drt_timeout_verified=on_disk_drt_timeout_verified,
        final_route_drc_rpt_present=final_drc_rpt_present,
        termination_reason=termination_reason,
    )
