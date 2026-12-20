"""Unified staged ORFS execution, `3_place` online graph export, checker signoff, and backfill harness.

Drives all canonical flow outcomes across all five pilot PDKs (`gf180`, `sky130hd`, `sky130hs`,
`nangate45`, `asap7`) through the **exact same** export, substage supervisor, backfill, and
attestation entrypoints:
1. Full strict signoff closure (`3_place` export -> `cts` -> `grt` (`5_1_grt`) -> `drt` (`5_2_route`
   with verified `detailed_route` entry) -> `route` (`5_3_fillcell`) -> `finish` -> DRC + LVS + RCX +
   dynamic OpenSTA endpoints + Yosys equivalence proof + `signoff_gate` -> SPEF backfill ->
   `derive_run_signoff_attestation` -> `FlowCostLedger.record_verified_signoff`),
2. Post-`3_place` Detailed Route nonzero residual (`total_violations > 0` in `5_route_drc.rpt`) or
   verified full-budget (`>= 1,200 s`) DRT timeout after completed GRT (`route_fail=1, valid=1`),
3. Pre-DRT failures (`cts` abort, `grt` failure/timeout) and forced short timeout controls
   (`artificial_timeout=True` or missing DRT-entry evidence -> visible execution record,
   `route_fail_valid=0` masked from binary supervision).
"""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

from ..data.report_outcomes import (
     SignoffOutcomeRecord,
    _DRT_LOG_ENTRY_RE,
    _MIN_QUALIFIED_DRT_BUDGET_S,
)
from ..orchestrator.ledger import (
    FlowCostLedger,
    SignoffAttestation,
    derive_run_signoff_attestation,
    hash_rtl_sources,
)
from .online_stage_probe import (
    BackfillResult,
    OnlineCutoffBundle,
    _build_pinned_env,
    _detect_top_module,
    backfill_post_route_labels,
    export_cutoff_feature_graphs,
)
from .workspace_paths import BoundPaths

_ROUTE_TRANSFER_ONLY_PLATFORMS = frozenset({"asap7"})
_NETGEN_LVS_PLATFORMS = frozenset({"sky130hd", "sky130hs", "gf180"})

_DRT_ENTRY_HOOK_TCL = """\
if { [info commands _cr2g_orig_detailed_route] eq "" } {
  rename detailed_route _cr2g_orig_detailed_route
  proc detailed_route { args } {
    set stamp_path "$::env(RESULTS_DIR)/5_2_drt_entry_stamp.json"
    set fp [open $stamp_path "w"]
    set ts [expr { [info commands clock] ne "" ? [clock seconds] : 0 }]
    set rid [expr { [info exists ::env(CR2G_RUN_ID)] ? $::env(CR2G_RUN_ID) : "" }]
    puts $fp "{\\"command\\":\\"detailed_route\\",\\"called\\":true,\\"run_id\\":\\"$rid\\",\\"timestamp_epoch_s\\":$ts}"
    close $fp
    puts "CR2G_DRT_ENTERED detailed_route run_id=$rid"
    flush stdout
    return [uplevel 1 [list _cr2g_orig_detailed_route {*}$args]]
  }
}
"""

# GF180 `setRC.tcl` sets `set_layer_rc -via Via1..Via4` for `WC` (16.845 ohm) and `BC` (4.23 ohm),
# leaving `TC` cut-layer RC at 0.0 (nominal 4.5 ohm is on `VIA` statements in LEF, not `LAYER Via*`),
# which causes PDNSim (`analyze_power_grid` in `final_report.tcl`) to abort with `PSM-0021`.
_GF180_TC_FINAL_HOOK_TCL = """\
if { [info exists ::env(CORNER)] && $::env(CORNER) eq "TC" } {
  foreach _cr2g_via_layer {Via1 Via2 Via3 Via4 Via5} {
    catch { set_layer_rc -via $_cr2g_via_layer -resistance 4.5 }
  }
}
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class SubstageExecutionRecord:
    """Bounded execution receipt for one ORFS substage (`synth`..`grt`/`drt`/`finish`)."""

    substage: str
    status: int
    elapsed_s: float
    timeout_s: float | None
    timed_out: bool
    artificial_timeout: bool
    termination_reason: str
    stdout_path: str
    stderr_path: str


@dataclass(frozen=True)
class StagedFlowExecutionResult:
    """Complete audit record for one staged (`3_place` cutoff -> post-route) backend run."""

    run_id: str
    run_dir: Path
    cutoff_bundle: OnlineCutoffBundle
    backfill: BackfillResult
    attestation: SignoffAttestation
    ledger_accepted: bool
    ledger_reasons: List[str]
    wall_s: float
    cutoff_export_s: float = 0.0
    substage_records: Tuple[SubstageExecutionRecord, ...] = ()


@dataclass(frozen=True)
class StagedFlowEarlyStop:
    """A stopped trajectory has a cutoff and a cost receipt, but no signoff outcome."""

    run_id: str
    run_dir: Path
    cutoff_bundle: OnlineCutoffBundle
    action: str
    wall_s: float
    cutoff_export_s: float
    substage_records: Tuple[SubstageExecutionRecord, ...]


def _append_stage_log(run_dir: Path, stage: str, status: int, elapsed_s: float) -> None:
    row = {"stage": stage, "status": int(status), "elapsed_s": round(float(elapsed_s), 3)}
    with (run_dir / "stage_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _append_substage_log(run_dir: Path, rec: SubstageExecutionRecord) -> None:
    row = {
        "run_id": run_dir.name,
        "substage": rec.substage,
        "status": int(rec.status),
        "elapsed_s": round(float(rec.elapsed_s), 3),
        "timeout_s": round(float(rec.timeout_s), 3) if rec.timeout_s is not None else None,
        "timed_out": bool(rec.timed_out),
        "artificial_timeout": bool(rec.artificial_timeout),
        "termination_reason": rec.termination_reason,
        "stdout_path": rec.stdout_path,
        "stderr_path": rec.stderr_path,
    }
    with (run_dir / "substage_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _kill_process_group(pgid: int, grace_s: float = 3.0) -> None:
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.perf_counter() + max(0.2, grace_s)
    while time.perf_counter() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return


def _run_bounded_substage(
    *,
    run_dir: Path,
    substage: str,
    cmd: Sequence[str],
    env: Mapping[str, str],
    timeout_s: float | None = None,
    artificial_timeout: bool = False,
    grace_s: float = 3.0,
) -> SubstageExecutionRecord:
    """Execute `cmd` in its own session, preserving stdout/stderr and reaping descendants on timeout."""
    stdio_dir = run_dir / "substage_stdio"
    stdio_dir.mkdir(parents=True, exist_ok=True)
    out_p = stdio_dir / f"{substage}.stdout.log"
    err_p = stdio_dir / f"{substage}.stderr.log"

    t0 = time.perf_counter()
    timed_out = False
    rc = -1
    with out_p.open("wb") as out_f, err_p.open("wb") as err_f:
        proc = subprocess.Popen(
            list(cmd),
            stdout=out_f,
            stderr=err_f,
            env=dict(env),
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_group(proc.pid, grace_s=grace_s)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
            rc = 124
        finally:
            if proc.poll() is None:
                _kill_process_group(proc.pid, grace_s=0.5)
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass

    elapsed = round(time.perf_counter() - t0, 3)
    if timed_out:
        reason = "artificial_timeout" if artificial_timeout else "budget_timeout"
    elif rc == 0:
        reason = "completed"
    elif rc in (137, -9):
        reason = "killed_sigkill_or_oom"
    else:
        reason = f"nonzero_exit_{rc}"

    rec = SubstageExecutionRecord(
        substage=substage,
        status=int(rc),
        elapsed_s=elapsed,
        timeout_s=timeout_s,
        timed_out=timed_out,
        artificial_timeout=artificial_timeout,
        termination_reason=reason,
        stdout_path=str(out_p.relative_to(run_dir)),
        stderr_path=str(err_p.relative_to(run_dir)),
    )
    _append_substage_log(run_dir, rec)
    return rec


_CANONICAL_STAGE_ARTIFACTS: Dict[str, str] = {
    "synth": "1_synth.odb",
    "floorplan": "2_floorplan.odb",
    "place": "3_place.odb",
    "cts": "4_cts.odb",
    "route": "5_route.odb",
    "finish": "6_final.odb",
}


def _sync_orfs_tree_to_run_dir(
    orfs_work_home: Path,
    platform: str,
    design_name: str,
    variant: str,
    run_dir: Path,
) -> None:
    res_src = orfs_work_home / "results" / platform / design_name / variant
    log_src = orfs_work_home / "logs" / platform / design_name / variant
    rpt_src = orfs_work_home / "reports" / platform / design_name / variant
    obj_src = orfs_work_home / "objects" / platform / design_name / variant

    if res_src.is_dir():
        dst = run_dir / "results"
        dst.mkdir(parents=True, exist_ok=True)
        for p in res_src.iterdir():
            if p.is_file():
                shutil.copy2(p, dst / p.name)
        if not (dst / "1_synth.odb").is_file() and (dst / "2_floorplan.odb").is_file():
            shutil.copy2(dst / "2_floorplan.odb", dst / "1_synth.odb")

        # Write R2G `stage_artifact_manifest.jsonl` (contract_version=2) for preserved stage `.odb`s
        rows: List[str] = []
        for stg, art_name in _CANONICAL_STAGE_ARTIFACTS.items():
            odb_p = dst / art_name
            if odb_p.is_file():
                rows.append(
                    json.dumps(
                        {
                            "stage": stg,
                            "artifact": art_name,
                            "sha256": _sha256_file(odb_p),
                            "size": odb_p.stat().st_size,
                            "contract_version": 2,
                        }
                    )
                )
        if rows:
            (run_dir / "stage_artifact_manifest.jsonl").write_text(
                "\n".join(rows) + "\n", encoding="utf-8"
            )

    if log_src.is_dir():
        dst_l = run_dir / "logs"
        shutil.rmtree(dst_l, ignore_errors=True)
        shutil.copytree(log_src, dst_l)

    if rpt_src.is_dir():
        dst_r = run_dir / "reports_orfs"
        shutil.rmtree(dst_r, ignore_errors=True)
        shutil.copytree(rpt_src, dst_r)

    if (obj_src / "lib").is_dir():
        dst_o = run_dir / "objects" / "lib"
        shutil.rmtree(dst_o, ignore_errors=True)
        dst_o.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(obj_src / "lib", dst_o)


def _parse_final_route_drc_rpt(run_dir: Path) -> Tuple[bool, int | None]:
    rpt = run_dir / "reports_orfs" / "5_route_drc.rpt"
    if not rpt.is_file():
        return False, None
    txt = rpt.read_text(encoding="utf-8", errors="ignore")
    if not txt.strip():
        return True, 0
    markers = re.findall(r"violation type", txt, flags=re.IGNORECASE)
    if markers:
        return True, len(markers)
    return True, sum(1 for ln in txt.splitlines() if ln.strip())


def _inspect_drt_entry_evidence(run_dir: Path, grt_completed: bool) -> Tuple[bool, str]:
    if not grt_completed:
        return False, ""
    ev_parts: List[str] = []
    has_stamp = False
    stamp_p = run_dir / "results" / "5_2_drt_entry_stamp.json"
    if stamp_p.is_file():
        try:
            sdoc = json.loads(stamp_p.read_text(encoding="utf-8"))
            stamp_rid = str(sdoc.get("run_id") or "").strip()
            if (
                sdoc.get("called") is True
                and sdoc.get("command") == "detailed_route"
                and (not stamp_rid or stamp_rid == run_dir.name)
            ):
                has_stamp = True
                ev_parts.append("5_2_drt_entry_stamp.json")
        except (OSError, ValueError):
            pass

    has_log = False
    drt_logs = sorted(run_dir.glob("logs/**/5_2_route.log"))
    if drt_logs:
        ltxt = drt_logs[-1].read_text(encoding="utf-8", errors="ignore")
        m_rid = re.search(r"^CR2G_DRT_ENTERED\s+detailed_route\s+run_id=(\S+)", ltxt, flags=re.M)
        log_rid_ok = (m_rid is None) or (not m_rid.group(1).strip()) or (m_rid.group(1).strip() == run_dir.name)
        if log_rid_ok and _DRT_LOG_ENTRY_RE.search(ltxt):
            has_log = True
            ev_parts.append("5_2_route.log")

    ev = "+".join(ev_parts)
    return bool(has_stamp and has_log), ev


def _write_checker_timeout(
    proj_dir: Path,
    run_dir: Path,
    check: str,
    checker: str,
    timeout_s: float,
    *,
    rule: Path | None = None,
    evidence: Mapping[str, Any],
) -> None:
    gds = run_dir / "results/6_final.gds"
    final_def = run_dir / "results/6_final.def"
    rule_key = "deck" if check == "drc" else "rule"
    count_key = "total_violations" if check == "drc" else "mismatch_count"
    doc = {
        "status": "timeout",
        "checker": checker,
        "timeout_s": timeout_s,
        "exit_code": None,
        count_key: None,
        "run_tag": run_dir.name,
        "gds_path": str(gds),
        "gds_sha256": _sha256_file(gds),
        "timeout_evidence": dict(evidence),
    }
    if rule is not None:
        doc.update({f"{rule_key}_path": str(rule), f"{rule_key}_sha256": _sha256_file(rule)})
    doc["provenance"] = {
        "run_tag": run_dir.name,
        "run_dir": str(run_dir),
        "source": "signoff_record",
        "gds_sha256": doc["gds_sha256"],
        "def_sha256": _sha256_file(final_def) if final_def.is_file() else "",
    }
    report = proj_dir / "reports" / f"{check}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _run_klayout_checker(
    command: list[str], *, proj_dir: Path, run_dir: Path, check: str,
    rule: Path, log: Path, timeout_s: int, env: Mapping[str, str],
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, env=env,
                              timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as exc:
        outputs = (part.decode(errors="replace") if isinstance(part, bytes) else part or ""
                   for part in (exc.stdout, exc.stderr))
        log.write_text("\n".join(outputs), encoding="utf-8")
        _write_checker_timeout(
            proj_dir, run_dir, check, "klayout_direct", exc.timeout, rule=rule,
            evidence={"source": "subprocess_supervisor", "command": command, "log": str(log)},
        )
        return None


def _run_platform_drc(
    *,
    proj_dir: Path,
    run_dir: Path,
    platform: str,
    top_module: str,
    flow_dir: Path,
    pins: Mapping[str, str],
    sl_scripts: Path,
    sl_extract: Path,
    env: Mapping[str, str],
    drc_timeout_s: int = 1800,
) -> None:
    res_dir = run_dir / "results"
    gds_file = res_dir / "6_final.gds"
    def_file = res_dir / "6_final.def"
    drc_dir = proj_dir / "drc"
    drc_dir.mkdir(parents=True, exist_ok=True)
    rdir = proj_dir / "reports"
    rdir.mkdir(parents=True, exist_ok=True)
    if not gds_file.is_file():
        return

    gds_sha = _sha256_file(gds_file)
    def_sha = _sha256_file(def_file) if def_file.is_file() else ""
    plat = platform.lower()

    if plat in _ROUTE_TRANSFER_ONLY_PLATFORMS:
        skip_doc = {
            "status": "skipped",
            "reason": "asap7_route_transfer_cohort_no_authoritative_open_deck",
            "total_violations": None,
            "drc_mode": "skipped",
            "run_tag": run_dir.name,
            "gds_path": str(gds_file),
            "gds_sha256": gds_sha,
            "provenance": {
                "run_tag": run_dir.name,
                "run_dir": str(run_dir),
                "source": "signoff_record",
                "gds_sha256": gds_sha,
                "def_sha256": def_sha,
            },
        }
        (drc_dir / "drc_result.json").write_text(json.dumps(skip_doc, indent=2) + "\n", encoding="utf-8")
        (rdir / "drc.json").write_text(json.dumps(skip_doc, indent=2) + "\n", encoding="utf-8")
        return

    if plat == "gf180":
        pdk_root = pins.get("PDK_ROOT", "")
        gf180_py = sl_scripts / "flow" / "gf180_drc.py"
        drc_env = dict(env)
        drc_env["R2G_GF180_DRC_NO_FALLBACK"] = "1"
        subprocess.run(
            [
                "python3",
                str(gf180_py),
                "--project",
                str(proj_dir),
                "--gds",
                str(gds_file),
                "--top",
                top_module,
                "--pdk",
                pdk_root,
                "--klayout",
                pins["KLAYOUT_CMD"],
                "--timeout",
                str(drc_timeout_s),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=drc_env,
            check=False,
        )
        subprocess.run(
            [
                "python3",
                str(sl_extract / "extract_drc.py"),
                str(proj_dir),
                str(rdir / "drc.json"),
                "--run-dir",
                str(run_dir),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=drc_env,
            check=True,
        )
        drc_doc = json.loads((rdir / "drc.json").read_text(encoding="utf-8"))
        prov = dict(drc_doc.get("provenance") or {})
        prov.update(
            {
                "run_tag": run_dir.name,
                "run_dir": str(run_dir),
                "source": "signoff_record",
                "gds_sha256": gds_sha,
                "def_sha256": def_sha,
            }
        )
        drc_doc["provenance"] = prov
        drc_doc["run_tag"] = run_dir.name
        drc_doc["gds_sha256"] = gds_sha
        drc_doc.setdefault("drc_mode", "full")
        (rdir / "drc.json").write_text(json.dumps(drc_doc, indent=2) + "\n", encoding="utf-8")
        return

    pdir = flow_dir / "platforms" / plat
    lydrc_cands = sorted(list(pdir.glob("drc/*.lydrc")) + list(pdir.glob("*.lydrc")))
    if not lydrc_cands and plat == "sky130hs":
        sib = flow_dir / "platforms" / "sky130hd" / "drc" / "sky130hd.lydrc"
        if sib.is_file():
            lydrc_cands = [sib]
    if not lydrc_cands:
        return

    deck = lydrc_cands[0]
    rpt_lyrdb = drc_dir / "6_drc.lyrdb"
    t0 = time.perf_counter()
    proc = _run_klayout_checker(
        [
            pins["KLAYOUT_CMD"],
            "-b",
            "-rd",
            f"in_gds={gds_file}",
            "-rd",
            f"input={gds_file}",
            "-rd",
            f"report_file={rpt_lyrdb}",
            "-rd",
            f"report={rpt_lyrdb}",
            "-r",
            str(deck),
        ],
        proj_dir=proj_dir, run_dir=run_dir, check="drc", rule=deck,
        log=drc_dir / "drc.log", timeout_s=drc_timeout_s, env=env,
    )
    if proc is None:
        return
    wall = round(time.perf_counter() - t0, 3)
    (drc_dir / "drc.log").write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")

    raw_txt = rpt_lyrdb.read_text(encoding="utf-8", errors="ignore") if rpt_lyrdb.is_file() else ""
    item_cnt = len(re.findall(r"<item>", raw_txt))
    deck_sha = _sha256_file(deck)

    drc_doc = {
        "status": "clean" if (proc.returncode == 0 and rpt_lyrdb.is_file() and item_cnt == 0) else "dirty",
        "total_violations": item_cnt if rpt_lyrdb.is_file() else None,
        "raw_marker_count": item_cnt if rpt_lyrdb.is_file() else None,
        "categories": {},
        "log_info": {"elapsed_seconds": wall},
        "exit_code": proc.returncode,
        "drc_mode": "full",
        "checker": "klayout_direct",
        "run_tag": run_dir.name,
        "gds_path": str(gds_file),
        "gds_sha256": gds_sha,
        "deck_path": str(deck),
        "deck_sha256": deck_sha,
        "provenance": {
            "run_tag": run_dir.name,
            "run_dir": str(run_dir),
            "source": "signoff_record",
            "gds_sha256": gds_sha,
            "def_sha256": def_sha,
        },
    }
    (rdir / "drc.json").write_text(json.dumps(drc_doc, indent=2) + "\n", encoding="utf-8")


def _run_platform_lvs(
    *,
    proj_dir: Path,
    run_dir: Path,
    platform: str,
    design_name: str,
    flow_variant: str,
    flow_dir: Path,
    pins: Mapping[str, str],
    sl_scripts: Path,
    sl_extract: Path,
    env: Mapping[str, str],
    lvs_timeout_s: int = 1200,
) -> None:
    res_dir = run_dir / "results"
    odb_file = res_dir / "6_final.odb"
    gds_file = res_dir / "6_final.gds"
    def_file = res_dir / "6_final.def"
    lvs_dir = proj_dir / "lvs"
    lvs_dir.mkdir(parents=True, exist_ok=True)
    rdir = proj_dir / "reports"
    rdir.mkdir(parents=True, exist_ok=True)
    if not gds_file.is_file():
        return

    gds_sha = _sha256_file(gds_file)
    def_sha = _sha256_file(def_file) if def_file.is_file() else ""
    plat = platform.lower()

    if plat in _ROUTE_TRANSFER_ONLY_PLATFORMS:
        skip_doc = {
            "status": "skipped",
            "reason": "asap7_route_transfer_cohort_no_lvs_deck",
            "mismatch_count": None,
            "run_tag": run_dir.name,
            "gds_path": str(gds_file),
            "gds_sha256": gds_sha,
            "provenance": {
                "run_tag": run_dir.name,
                "run_dir": str(run_dir),
                "source": "signoff_record",
                "gds_sha256": gds_sha,
                "def_sha256": def_sha,
            },
        }
        (lvs_dir / "lvs_result.json").write_text(json.dumps(skip_doc, indent=2) + "\n", encoding="utf-8")
        (rdir / "lvs.json").write_text(json.dumps(skip_doc, indent=2) + "\n", encoding="utf-8")
        return

    if plat in _NETGEN_LVS_PLATFORMS:
        # `run_netgen_lvs.sh` reads `$FLOW_DIR/results/<platform>/<design>/<variant>`;
        # stage from `run_dir/results` into the variant-isolated slot and clean up after.
        staged_res = flow_dir / "results" / plat / design_name / flow_variant
        staged_obj = flow_dir / "objects" / plat / design_name / flow_variant
        try:
            staged_res.mkdir(parents=True, exist_ok=True)
            for p in res_dir.iterdir():
                if p.is_file():
                    shutil.copy2(p, staged_res / p.name)
            if (run_dir / "objects" / "lib").is_dir():
                (staged_obj / "lib").mkdir(parents=True, exist_ok=True)
                for p in (run_dir / "objects" / "lib").iterdir():
                    if p.is_file():
                        shutil.copy2(p, staged_obj / "lib" / p.name)

            lvs_env = dict(env)
            lvs_env["NETGEN_TIMEOUT"] = str(lvs_timeout_s)
            wrapper = subprocess.run(
                [
                    "bash",
                    str(sl_scripts / "flow" / "run_netgen_lvs.sh"),
                    str(proj_dir),
                    plat,
                    flow_variant,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=lvs_env,
                check=False,
            )
            result_path = lvs_dir / "netgen_lvs_result.json"
            result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
            reason = result.get("reason")
            if wrapper.returncode != 0 and reason == "Magic SPICE extraction timeout":
                _write_checker_timeout(
                    proj_dir, run_dir, "lvs", "magic_netgen", lvs_timeout_s,
                    evidence={"source": "netgen_wrapper", "reason": reason, "report": str(result_path)},
                )
                return
            subprocess.run(
                [
                    "python3",
                    str(sl_extract / "extract_lvs.py"),
                    str(proj_dir),
                    str(rdir / "lvs.json"),
                    "--run-dir",
                    str(run_dir),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=lvs_env,
                check=True,
            )
            pdk_root = Path(pins.get("PDK_ROOT", ""))
            setup_file = (
                pdk_root / "gf180mcuC" / "libs.tech" / "netgen" / "gf180mcuC_setup.tcl"
                if plat == "gf180"
                else pdk_root / "sky130A" / "libs.tech" / "netgen" / "sky130A_setup.tcl"
            )
            rule_sha = _sha256_file(setup_file) if setup_file.is_file() else ""
            lvs_doc = json.loads((rdir / "lvs.json").read_text(encoding="utf-8"))
            prov = dict(lvs_doc.get("provenance") or {})
            prov.update(
                {
                    "run_tag": run_dir.name,
                    "run_dir": str(run_dir),
                    "gds_sha256": gds_sha,
                    "def_sha256": def_sha,
                }
            )
            lvs_doc["provenance"] = prov
            lvs_doc["run_tag"] = run_dir.name
            lvs_doc["gds_sha256"] = gds_sha
            lvs_doc["rule_sha256"] = rule_sha
            (rdir / "lvs.json").write_text(json.dumps(lvs_doc, indent=2) + "\n", encoding="utf-8")
        finally:
            shutil.rmtree(staged_res, ignore_errors=True)
            shutil.rmtree(staged_obj, ignore_errors=True)
        return

    pdir = flow_dir / "platforms" / plat
    cdl_cands = sorted(list(pdir.glob("cdl/*.cdl")) + list(pdir.glob("*.cdl")))
    lylvs_cands = sorted(list(pdir.glob("lvs/*.lylvs")) + list(pdir.glob("*.lylvs")))
    if not (odb_file.is_file() and cdl_cands and lylvs_cands):
        return

    masters_cdl = cdl_cands[0]
    lvs_rule = lylvs_cands[0]
    tcl_p = lvs_dir / "write_cdl.tcl"
    cdl_out = lvs_dir / "6_final.cdl"
    tcl_p.write_text(
        f"read_db {odb_file}\nwrite_cdl -masters {masters_cdl} {cdl_out}\n",
        encoding="utf-8",
    )
    subprocess.run(
        [pins["OPENROAD_EXE"], "-no_init", "-exit", str(tcl_p)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        check=True,
    )
    concat_cdl = lvs_dir / "6_final_concat.cdl"
    concat_cdl.write_text(
        cdl_out.read_text(encoding="utf-8") + "\n" + masters_cdl.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    lvsdb_p = lvs_dir / "6_lvs.lvsdb"
    proc = _run_klayout_checker(
        [
            pins["KLAYOUT_CMD"],
            "-b",
            "-rd",
            f"in_gds={gds_file}",
            "-rd",
            f"cdl_file={concat_cdl}",
            "-rd",
            f"report_file={lvsdb_p}",
            "-r",
            str(lvs_rule),
        ],
        proj_dir=proj_dir, run_dir=run_dir, check="lvs", rule=lvs_rule,
        log=lvs_dir / "6_lvs.log", timeout_s=lvs_timeout_s, env=env,
    )
    if proc is None:
        return
    combined_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    (lvs_dir / "6_lvs.log").write_text(combined_log, encoding="utf-8")
    (lvs_dir / "lvs_run.log").write_text(combined_log, encoding="utf-8")

    rule_sha = _sha256_file(lvs_rule)
    (lvs_dir / "lvs_provenance.json").write_text(
        json.dumps(
            {
                "engine": "klayout",
                "run_tag": run_dir.name,
                "gds_path": str(gds_file),
                "gds_sha256": gds_sha,
                "rule_path": str(lvs_rule),
                "rule_sha256": rule_sha,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "python3",
            str(sl_extract / "extract_lvs.py"),
            str(proj_dir),
            str(rdir / "lvs.json"),
            "--run-dir",
            str(run_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        check=True,
    )
    lvs_doc = json.loads((rdir / "lvs.json").read_text(encoding="utf-8"))
    prov = dict(lvs_doc.get("provenance") or {})
    prov.update(
        {
            "run_tag": run_dir.name,
            "run_dir": str(run_dir),
            "gds_sha256": gds_sha,
            "def_sha256": def_sha,
        }
    )
    lvs_doc["provenance"] = prov
    lvs_doc["run_tag"] = run_dir.name
    lvs_doc["gds_sha256"] = gds_sha
    lvs_doc["rule_sha256"] = rule_sha
    (rdir / "lvs.json").write_text(json.dumps(lvs_doc, indent=2) + "\n", encoding="utf-8")


def _run_dynamic_endpoint_and_equiv_checks(
    *,
    proj_dir: Path,
    run_dir: Path,
    top_module: str,
    liberty_files: Sequence[Path],
    frozen_parent_rtl_files: Sequence[Path],
    candidate_rtl_files: Sequence[Path],
    pins: Mapping[str, str],
    env: Mapping[str, str],
    equiv_timeout_s: int = 60,
) -> None:
    res_dir = run_dir / "results"
    rdir = proj_dir / "reports"
    rdir.mkdir(parents=True, exist_ok=True)

    # 1. Dynamic OpenSTA post-route endpoint & unconstrained check
    sta_tcl = rdir / "post_route_endpoints.tcl"
    read_libs = "\n".join(f"read_liberty {lp}" for lp in liberty_files)
    sta_tcl.write_text(
        f"{read_libs}\n"
        f"read_db {res_dir / '6_final.odb'}\n"
        f"read_sdc {res_dir / '6_final.sdc'}\n"
        f"read_spef {res_dir / '6_final.spef'}\n"
        "puts CR2G_SETUP_BEGIN\n"
        "check_setup -verbose -unconstrained_endpoints -no_clock -loops -generated_clocks\n"
        "puts CR2G_SETUP_END\n"
        'puts "CR2G_EP_TOTAL [llength [sta::endpoints]]"\n',
        encoding="utf-8",
    )
    p_sta = subprocess.run(
        [pins["OPENROAD_EXE"], "-no_init", "-exit", str(sta_tcl)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        check=False,
    )
    sta_log = (p_sta.stdout or "") + "\n" + (p_sta.stderr or "")
    m_ep = re.search(r"^CR2G_EP_TOTAL (\d+)", sta_log, re.M)
    ep_tot = int(m_ep.group(1)) if m_ep else 0
    unc_ep = sum(int(n) for n in re.findall(r"There (?:is|are) (\d+) unconstrained endpoint", sta_log))
    ep_ok = p_sta.returncode == 0 and ep_tot > 0 and unc_ep == 0
    (rdir / "endpoint_coverage.json").write_text(
        json.dumps(
            {
                "status": "VALID" if ep_ok else "UNKNOWN",
                "run_tag": run_dir.name,
                "endpoints_total": ep_tot,
                "unconstrained_endpoints": unc_ep,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. Yosys formal equivalence proof binding `frozen_parent_rtl_files` <-> `1_2_yosys.v`
    synth_v = res_dir / "1_2_yosys.v"
    if not synth_v.is_file():
        return
    ref_rtl_sha = hash_rtl_sources(frozen_parent_rtl_files)
    cand_rtl_sha = hash_rtl_sources(candidate_rtl_files)
    synth_v_sha = _sha256_file(synth_v)
    lib_sig = hashlib.sha256(
        "|".join(_sha256_file(lp) for lp in liberty_files if lp.is_file()).encode("utf-8")
    ).hexdigest()
    cache_key = hashlib.sha256(
        f"{top_module}:{ref_rtl_sha}:{cand_rtl_sha}:{synth_v_sha}:{lib_sig}:{equiv_timeout_s}".encode("utf-8")
    ).hexdigest()
    equiv_cache_dir = proj_dir.parent / "_equiv_proof_cache"
    cached_log = equiv_cache_dir / f"{cache_key}.log"
    cached_meta = equiv_cache_dir / f"{cache_key}.json"
    eq_log = rdir / "equivalence_proof.log"
    if cached_log.is_file() and cached_meta.is_file():
        shutil.copy2(cached_log, eq_log)
        cdoc = json.loads(cached_meta.read_text(encoding="utf-8"))
        cdoc["proof_artifact_sha256"] = _sha256_file(eq_log)
        (rdir / "equivalence_proof.json").write_text(json.dumps(cdoc, indent=2) + "\n", encoding="utf-8")
        return

    tmp_lib_dir = rdir / "_tmp_equiv_libs"
    shutil.rmtree(tmp_lib_dir, ignore_errors=True)
    yosys_libs: List[Path] = []
    try:
        for lp in liberty_files:
            if lp.suffix == ".gz":
                tmp_lib_dir.mkdir(parents=True, exist_ok=True)
                out_lib = tmp_lib_dir / lp.stem
                with gzip.open(lp, "rb") as gzf, out_lib.open("wb") as outf:
                    shutil.copyfileobj(gzf, outf)
                yosys_libs.append(out_lib)
            else:
                yosys_libs.append(lp)

        eq_ys = rdir / "equivalence_proof.ys"
        lib_reads_ys = "\n".join(f"read_liberty -ignore_miss_func {lp}" for lp in yosys_libs)
        gold_reads = "\n".join(f"read_verilog -sv {p}" for p in frozen_parent_rtl_files)
        eq_ys.write_text(
            f"{lib_reads_ys}\n"
            f"{gold_reads}\n"
            f"prep -top {top_module} -flatten\n"
            "design -stash gold\n"
            "design -reset\n"
            f"{lib_reads_ys}\n"
            f"read_verilog {synth_v}\n"
            f"prep -top {top_module} -flatten\n"
            "design -stash gate\n"
            f"design -copy-from gold -as gold {top_module}\n"
            f"design -copy-from gate -as gate {top_module}\n"
            "equiv_make gold gate equiv\n"
            "prep -top equiv\n"
            "opt_clean -purge\n"
            "equiv_simple -seq 2\n"
            "equiv_induct -seq 2\n"
            "equiv_status -assert\n",
            encoding="utf-8",
        )
        try:
            p_eq = subprocess.run(
                [pins["YOSYS_EXE"], "-s", str(eq_ys)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                timeout=equiv_timeout_s,
                check=False,
            )
            eq_out_txt = (p_eq.stdout or "") + "\n" + (p_eq.stderr or "")
            proven = p_eq.returncode == 0
        except subprocess.TimeoutExpired as tex:
            eq_out_txt = f"Yosys equivalence check timed out after {equiv_timeout_s}s: {tex}\n"
            proven = False
        eq_log.write_text(eq_out_txt, encoding="utf-8")
        eq_doc = {
            "status": "PASS" if proven else "FAIL",
            "proven": proven,
            "method": "yosys_equiv_induct_rtl_to_synth_netlist",
            "timeout_s": equiv_timeout_s,
            "reference_rtl_sha256": ref_rtl_sha,
            "candidate_rtl_sha256": cand_rtl_sha,
            "verified_netlist_sha256": synth_v_sha,
            "proof_log_path": "reports/equivalence_proof.log",
            "proof_artifact_sha256": _sha256_file(eq_log),
        }
        (rdir / "equivalence_proof.json").write_text(json.dumps(eq_doc, indent=2) + "\n", encoding="utf-8")
        try:
            equiv_cache_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(eq_log, cached_log)
            cached_meta.write_text(json.dumps(eq_doc, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
    finally:
        shutil.rmtree(tmp_lib_dir, ignore_errors=True)


def execute_staged_orfs_and_backfill(
    *,
    project_dir: str | Path,
    out_bundle_dir: str | Path,
    platform: str,
    design_name: str,
    flow_variant: str,
    frozen_parent_rtl_files: Iterable[str | Path],
    frozen_sdc_path: str | Path,
    ledger: FlowCostLedger,
    candidate_rtl_files: Iterable[str | Path] | None = None,
    design_family: str = "",
    case_id: str = "",
    work_home: str | Path | None = None,
    cts_make_overrides: Mapping[str, str] | None = None,
    drt_make_overrides: Mapping[str, str] | None = None,
    pre_cutoff_timeout_s: float = 600.0,
    cts_timeout_s: float = 600.0,
    grt_timeout_s: float = 600.0,
    drt_timeout_s: float = 1200.0,
    finish_timeout_s: float = 600.0,
    drc_timeout_s: int = 1800,
    lvs_timeout_s: int = 1200,
    equiv_timeout_s: int = 60,
    route_timeout_s: float | None = None,
    artificial_drt_timeout: bool = False,
    cleanup_work_home: bool = False,
    run_signoff_checkers: bool = True,
    bound_paths: BoundPaths | None = None,
    on_place_cutoff: Callable[[OnlineCutoffBundle], str | None] | None = None,
) -> StagedFlowExecutionResult | StagedFlowEarlyStop:
    """Run `synth->floorplan->place`, snapshot `3_place` graphs, continue `cts->grt->drt->finish`, backfill, and attest."""
    if not all(type(t) is int and t > 0 for t in (drc_timeout_s, lvs_timeout_s, equiv_timeout_s)):
        raise ValueError("Checker budgets must be positive integer seconds")
    t_start = time.perf_counter()
    bound = bound_paths or BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    orfs_root = Path(pins["ORFS_ROOT"])
    flow_dir = orfs_root / "flow"
    plat = platform.lower()

    proj_p = Path(project_dir).resolve()
    out_p = Path(out_bundle_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    work_home_p = Path(work_home).resolve() if work_home is not None else (proj_p / "orfs")
    work_home_p.mkdir(parents=True, exist_ok=True)

    cfg_mk = proj_p / "constraints" / "config.mk"
    parent_files = [Path(p).resolve() for p in frozen_parent_rtl_files]
    cand_files = (
        [Path(p).resolve() for p in candidate_rtl_files]
        if candidate_rtl_files is not None
        else list(parent_files)
    )
    parent_sha = hash_rtl_sources(parent_files)
    cand_sha = hash_rtl_sources(cand_files)

    run_id = f"RUN_{time.strftime('%Y-%m-%d_%H-%M-%S')}_{os.getpid()}_{random.randint(1000, 9999)}"
    run_dir = proj_p / "backend" / run_id
    (run_dir / "results").mkdir(parents=True, exist_ok=True)
    (run_dir / "run-meta.json").write_text(
        json.dumps(
            {
                "design_name": design_name,
                "platform": plat,
                "flow_variant": flow_variant,
                "case_id": case_id,
                "config_mk": str(cfg_mk),
                "work_home": str(work_home_p),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (proj_p / ".signoff_record.json").write_text(
        json.dumps({"run_tag": run_id, "run_dir": str(run_dir)}, indent=2) + "\n",
        encoding="utf-8",
    )

    tmp_dir = out_p / "_tmp"
    lock_dir = out_p / "_locks"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    lock_dir.mkdir(parents=True, exist_ok=True)
    env = _build_pinned_env(bound, pins, tmp_dir)
    env["R2G_LOCK_DIR"] = str(lock_dir)
    if cfg_mk.is_file():
        for line in cfg_mk.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = re.match(r"^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)\s*[?:]?=\s*(.*?)\s*$", line)
            if m and m.group(1) not in ("DESIGN_CONFIG", "WORK_HOME", "FLOW_VARIANT", "SCRIPTS_DIR"):
                env.setdefault(m.group(1), m.group(2))

    orfs_res = work_home_p / "results" / plat / design_name / flow_variant
    orfs_log = work_home_p / "logs" / plat / design_name / flow_variant
    orfs_rpt = work_home_p / "reports" / plat / design_name / flow_variant
    orfs_obj = work_home_p / "objects" / plat / design_name / flow_variant
    for d in (orfs_res, orfs_log, orfs_rpt, orfs_obj):
        shutil.rmtree(d, ignore_errors=True)

    drt_hook_tcl = run_dir / "drt_entry_hook.tcl"
    drt_hook_tcl.write_text(_DRT_ENTRY_HOOK_TCL, encoding="utf-8")
    env["CR2G_RUN_ID"] = run_id

    # Resolve legacy `route_timeout_s` vs separate `grt_timeout_s` / `drt_timeout_s`
    eff_grt_timeout_s = float(grt_timeout_s)
    eff_drt_timeout_s = float(drt_timeout_s)
    is_artificial_timeout = bool(
        artificial_drt_timeout or eff_drt_timeout_s < _MIN_QUALIFIED_DRT_BUDGET_S
    )
    if route_timeout_s is not None:
        eff_grt_timeout_s = min(eff_grt_timeout_s, float(route_timeout_s))
        eff_drt_timeout_s = min(eff_drt_timeout_s, float(route_timeout_s))
        if float(route_timeout_s) < _MIN_QUALIFIED_DRT_BUDGET_S:
            is_artificial_timeout = True

    substage_records: List[SubstageExecutionRecord] = []

    def _base_make_args() -> List[str]:
        return [
            "make",
            "-C",
            str(flow_dir),
            f"DESIGN_CONFIG={cfg_mk}",
            f"WORK_HOME={work_home_p}",
            f"FLOW_VARIANT={flow_variant}",
        ]

    try:
        # 1. Pre-cutoff stages: `synth -> floorplan -> place`
        for stg in ("synth", "floorplan", "place"):
            rec = _run_bounded_substage(
                run_dir=run_dir,
                substage=stg,
                cmd=[*_base_make_args(), stg],
                env=env,
                timeout_s=pre_cutoff_timeout_s,
            )
            substage_records.append(rec)
            _append_stage_log(run_dir, stg, rec.status, rec.elapsed_s)
            if rec.status != 0:
                err_tail = (run_dir / rec.stderr_path).read_text(encoding="utf-8", errors="ignore")[-2000:]
                out_tail = (run_dir / rec.stdout_path).read_text(encoding="utf-8", errors="ignore")[-2000:]
                raise RuntimeError(f"Pre-cutoff stage {stg!r} failed (rc={rec.status}):\n{err_tail or out_tail}")

        _sync_orfs_tree_to_run_dir(work_home_p, plat, design_name, flow_variant, run_dir)

        # 2. Snapshot `3_place` stage-cutoff feature graphs (`floorplan` + `cts`) BEFORE `cts`!
        t_cut0 = time.perf_counter()
        cutoff_bundle = export_cutoff_feature_graphs(
            design_name=design_name,
            platform=plat,
            yosys_netlist=run_dir / "results" / "1_2_yosys.v",
            out_dir=out_p,
            cutoff_stage="place",
            run_id=run_id,
            parent_rtl_sha256=parent_sha,
            candidate_rtl_sha256=cand_sha,
            design_family=design_family or design_name,
            place_def_or_odb=run_dir / "results" / "3_place.odb",
            floorplan_def_or_odb=run_dir / "results" / "2_floorplan.odb",
            sdc_path=run_dir / "results" / "3_place.sdc",
            config_mk_path=cfg_mk,
            bound_paths=bound,
        )
        cutoff_export_s = round(time.perf_counter() - t_cut0, 4)

        if on_place_cutoff is not None:
            action = on_place_cutoff(cutoff_bundle)
            if action is not None:
                wall_s = round(time.perf_counter() - t_start, 3)
                ledger.record_place_early_stop(wall_s, action)
                (run_dir / "early_stop.json").write_text(json.dumps({
                    "run_id": run_id, "cutoff_stage": "place", "action": action, "wall_s": wall_s,
                }, indent=2) + "\n", encoding="utf-8")
                return StagedFlowEarlyStop(
                    run_id, run_dir, cutoff_bundle, action, wall_s, cutoff_export_s, tuple(substage_records),
                )

        # 3a. Continue `cts`
        cts_cmd = _base_make_args()
        for k, v in (cts_make_overrides or {}).items():
            cts_cmd.append(f"{k}={v}")
        cts_cmd.append("cts")
        r_cts = _run_bounded_substage(
            run_dir=run_dir,
            substage="cts",
            cmd=cts_cmd,
            env=env,
            timeout_s=cts_timeout_s,
        )
        substage_records.append(r_cts)
        _append_stage_log(run_dir, "cts", r_cts.status, r_cts.elapsed_s)

        r_grt: SubstageExecutionRecord | None = None
        r_drt: SubstageExecutionRecord | None = None
        r_rt_fin: SubstageExecutionRecord | None = None
        r_fin: SubstageExecutionRecord | None = None
        grt_completed = False

        if r_cts.status == 0 and (orfs_res / "4_cts.odb").is_file():
            # 3b. Separate Global Route (`grt` -> `5_1_grt.odb`) with its own timeout
            r_grt = _run_bounded_substage(
                run_dir=run_dir,
                substage="grt",
                cmd=[*_base_make_args(), "grt"],
                env=env,
                timeout_s=eff_grt_timeout_s,
                artificial_timeout=(route_timeout_s is not None and eff_grt_timeout_s < 600.0),
            )
            substage_records.append(r_grt)
            grt_odb_live = orfs_res / "5_1_grt.odb"
            grt_completed = bool(
                r_grt.status == 0 and grt_odb_live.is_file() and grt_odb_live.stat().st_size > 0
            )

            if grt_completed:
                # 3c. Separate Detailed Route (`5_2_route`) — DRT clock starts ONLY AFTER verified GRT completion!
                rem_drt_timeout = eff_drt_timeout_s
                if route_timeout_s is not None:
                    rem_drt_timeout = max(0.02, float(route_timeout_s) - r_grt.elapsed_s)
                drt_cmd = [
                    *_base_make_args(),
                    f"PRE_DETAIL_ROUTE_TCL={drt_hook_tcl}",
                ]
                for k, v in (drt_make_overrides or {}).items():
                    drt_cmd.append(f"{k}={v}")
                drt_cmd.append("5_2_route")
                r_drt = _run_bounded_substage(
                    run_dir=run_dir,
                    substage="drt",
                    cmd=drt_cmd,
                    env=env,
                    timeout_s=rem_drt_timeout,
                    artificial_timeout=is_artificial_timeout,
                )
                substage_records.append(r_drt)

                if r_drt.status == 0 and (orfs_res / "5_2_route.odb").is_file():
                    # 3d. Finalize `route` (`5_3_fillcell` + `5_route.odb` + `5_route.sdc`)
                    r_rt_fin = _run_bounded_substage(
                        run_dir=run_dir,
                        substage="route_finalize",
                        cmd=[*_base_make_args(), "route"],
                        env=env,
                        timeout_s=300.0,
                    )
                    substage_records.append(r_rt_fin)

            # Aggregate canonical ORFS `route` stage status for `stage_log.jsonl`
            route_wall = (
                (r_grt.elapsed_s if r_grt else 0.0)
                + (r_drt.elapsed_s if r_drt else 0.0)
                + (r_rt_fin.elapsed_s if r_rt_fin else 0.0)
            )
            if not grt_completed:
                agg_route_rc = r_grt.status if (r_grt and r_grt.status != 0) else 1
            elif r_drt is None or r_drt.status != 0:
                agg_route_rc = r_drt.status if r_drt is not None else 1
            elif r_rt_fin is None or r_rt_fin.status != 0:
                agg_route_rc = r_rt_fin.status if r_rt_fin is not None else 1
            else:
                agg_route_rc = 0
            _append_stage_log(run_dir, "route", agg_route_rc, route_wall)

            # 3e. Continue `finish` (`600 s` budget) when `route` completed cleanly (including nonzero DRT residual)
            if agg_route_rc == 0 and (orfs_res / "5_route.odb").is_file():
                fin_cmd = _base_make_args()
                if plat == "gf180":
                    gf180_fin_hook = run_dir / "gf180_tc_final_hook.tcl"
                    gf180_fin_hook.write_text(_GF180_TC_FINAL_HOOK_TCL, encoding="utf-8")
                    fin_cmd.append(f"PRE_FINAL_REPORT_TCL={gf180_fin_hook}")
                fin_cmd.append("finish")
                r_fin = _run_bounded_substage(
                    run_dir=run_dir,
                    substage="finish",
                    cmd=fin_cmd,
                    env=env,
                    timeout_s=finish_timeout_s,
                )
                substage_records.append(r_fin)
                _append_stage_log(run_dir, "finish", r_fin.status, r_fin.elapsed_s)

        _sync_orfs_tree_to_run_dir(work_home_p, plat, design_name, flow_variant, run_dir)

        # 4. Extract backend reports & enrich `reports/route.json` with substage + DRT-entry evidence
        sl_scripts = bound.signoff_loop_skill / "scripts"
        sl_extract = sl_scripts / "extract"
        dg_flow = bound.def_graph_skill / "scripts" / "flow"
        rdir = proj_p / "reports"
        rdir.mkdir(parents=True, exist_ok=True)

        subprocess.run(
            ["python3", str(sl_extract / "extract_ppa.py"), str(proj_p), str(rdir / "ppa.json")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            check=True,
        )
        subprocess.run(
            ["python3", str(sl_extract / "extract_route.py"), str(proj_p), str(rdir / "route.json")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            check=True,
        )

        drt_entered, drt_entry_ev = _inspect_drt_entry_evidence(run_dir, grt_completed)
        final_drc_present, final_drc_v = _parse_final_route_drc_rpt(run_dir)
        grt_odb_disk = run_dir / "results" / "5_1_grt.odb"
        drt_completed = bool(
            r_drt is not None
            and r_drt.status == 0
            and (run_dir / "results" / "5_2_route.odb").is_file()
        )
        if r_cts.status != 0:
            overall_term = f"cts_{r_cts.termination_reason}"
        elif r_grt is not None and not grt_completed:
            overall_term = f"grt_{r_grt.termination_reason}"
        elif r_drt is not None and r_drt.status != 0:
            overall_term = f"drt_{r_drt.termination_reason}"
        elif r_rt_fin is not None and r_rt_fin.status != 0:
            overall_term = f"route_finalize_{r_rt_fin.termination_reason}"
        elif r_fin is not None and r_fin.status != 0:
            overall_term = f"finish_{r_fin.termination_reason}"
        else:
            overall_term = "completed"

        rt_doc = json.loads((rdir / "route.json").read_text(encoding="utf-8"))
        rt_doc.update(
            {
                "run_tag": run_id,
                "cts_status": r_cts.status,
                "grt_status": r_grt.status if r_grt is not None else None,
                "grt_completed": grt_completed,
                "grt_odb_sha256": _sha256_file(grt_odb_disk) if (grt_completed and grt_odb_disk.is_file()) else "",
                "drt_status": r_drt.status if r_drt is not None else None,
                "drt_completed": drt_completed,
                "drt_entered": drt_entered,
                "drt_entry_evidence": drt_entry_ev,
                "drt_timeout_s": rem_drt_timeout if r_drt is not None else eff_drt_timeout_s,
                "drt_elapsed_s": r_drt.elapsed_s if r_drt is not None else None,
                "drt_timed_out": bool(r_drt.timed_out) if r_drt is not None else None,
                "drt_termination_reason": r_drt.termination_reason if r_drt is not None else "",
                "artificial_timeout": is_artificial_timeout,
                "final_route_drc_rpt_present": final_drc_present,
                "final_route_drc_violations": final_drc_v,
                "termination_reason": overall_term,
                "provenance": {
                    "run_tag": run_id,
                    "run_dir": str(run_dir),
                    "source": "signoff_record",
                },
            }
        )
        if r_cts.status != 0 or not grt_completed:
            rt_doc["status"] = "not_reached"
            rt_doc["completed"] = False
        elif r_drt is not None and r_drt.timed_out:
            rt_doc["status"] = "timeout"
            rt_doc["completed"] = False
        elif r_drt is not None and r_drt.status != 0:
            # Non-zero exit without supervisor timer expiration (including self-exit 124) is an abort, not timeout!
            rt_doc["status"] = "abort"
            rt_doc["completed"] = False
        elif not drt_entered:
            rt_doc["status"] = "unverified"
            rt_doc["completed"] = False
        elif drt_completed and final_drc_present and final_drc_v == 0:
            rt_doc["status"] = "clean"
            rt_doc["total_violations"] = 0
            rt_doc["completed"] = True
        elif drt_completed and final_drc_present and final_drc_v is not None and final_drc_v > 0:
            rt_doc["status"] = "fail"
            rt_doc["total_violations"] = final_drc_v
            rt_doc["completed"] = True
        else:
            rt_doc["status"] = "abort"
            rt_doc["completed"] = False
        (rdir / "route.json").write_text(json.dumps(rt_doc, indent=2) + "\n", encoding="utf-8")

        # 5. Post-finish RCX, platform-aware DRC/LVS, dynamic OpenSTA endpoints, Yosys equivalence & signoff_gate
        fin_ok = r_fin is not None and r_fin.status == 0 and (run_dir / "results" / "6_final.gds").is_file()
        if fin_ok:
            spef_src = run_dir / "results" / "6_final.spef"
            if spef_src.is_file():
                (proj_p / "rcx").mkdir(parents=True, exist_ok=True)
                shutil.copy2(spef_src, proj_p / "rcx" / "6_final.spef")
                subprocess.run(
                    ["python3", str(sl_extract / "extract_rcx.py"), str(proj_p), str(rdir / "rcx.json")],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    check=True,
                )
                rcx_doc = json.loads((rdir / "rcx.json").read_text(encoding="utf-8"))
                rcx_doc["execution"] = {
                    "status": "complete",
                    "exit_code": 0,
                    "spef_sha256": _sha256_file(spef_src),
                }
                (rdir / "rcx.json").write_text(json.dumps(rcx_doc, indent=2) + "\n", encoding="utf-8")

            top_mod = _detect_top_module(run_dir / "results" / "1_2_yosys.v")
            cfg_json = json.loads(cutoff_bundle.config_path.read_text(encoding="utf-8"))
            libs = [Path(p) for p in cfg_json.get("lib", []) if Path(p).is_file()]

            if run_signoff_checkers:
                _run_platform_drc(
                    drc_timeout_s=drc_timeout_s,
                    proj_dir=proj_p,
                    run_dir=run_dir,
                    platform=plat,
                    top_module=top_mod,
                    flow_dir=flow_dir,
                    pins=pins,
                    sl_scripts=sl_scripts,
                    sl_extract=sl_extract,
                    env=env,
                )
                _run_platform_lvs(
                    lvs_timeout_s=lvs_timeout_s,
                    proj_dir=proj_p,
                    run_dir=run_dir,
                    platform=plat,
                    design_name=design_name,
                    flow_variant=flow_variant,
                    flow_dir=flow_dir,
                    pins=pins,
                    sl_scripts=sl_scripts,
                    sl_extract=sl_extract,
                    env=env,
                )

            subprocess.run(
                ["python3", str(sl_scripts / "reports" / "check_timing.py"), str(proj_p)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                check=False,
            )
            if (rdir / "timing_check.json").is_file():
                tchk_doc = json.loads((rdir / "timing_check.json").read_text(encoding="utf-8"))
                tchk_doc["run_tag"] = run_id
                (rdir / "timing_check.json").write_text(json.dumps(tchk_doc, indent=2) + "\n", encoding="utf-8")

            _run_dynamic_endpoint_and_equiv_checks(
                equiv_timeout_s=equiv_timeout_s,
                proj_dir=proj_p,
                run_dir=run_dir,
                top_module=top_mod,
                liberty_files=libs,
                frozen_parent_rtl_files=parent_files,
                candidate_rtl_files=cand_files,
                pins=pins,
                env=env,
            )

            subprocess.run(
                [
                    "python3",
                    str(dg_flow / "signoff_gate.py"),
                    str(proj_p),
                    "--run-dir",
                    str(run_dir),
                    "--def",
                    str(run_dir / "results" / "6_final.def"),
                    "--mode",
                    "warn",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                check=True,
            )
        else:
            subprocess.run(
                [
                    "python3",
                    str(dg_flow / "signoff_gate.py"),
                    str(proj_p),
                    "--run-dir",
                    str(run_dir),
                    "--mode",
                    "warn",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                check=True,
            )

        # 6. Unified post-route backfill by `run_id`
        backfill = backfill_post_route_labels(
            project_dir=proj_p,
            run_dir=run_dir,
            out_dir=out_p,
            platform=plat,
            cutoff_bundle_dir=cutoff_bundle.sample_dir,
            expected_run_id=run_id,
            signoff_gate_mode="warn",
            bound_paths=bound,
        )

        # Persist case_id, cutoff_export_s, and per-substage timings in sample `metadata.json`
        meta_path = backfill.sample_dir / "metadata.json"
        if meta_path.is_file():
            mdoc: Dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
            if case_id:
                mdoc["case_id"] = case_id
            mdoc["cutoff_export_s"] = cutoff_export_s
            mdoc["substage_timings_s"] = {s.substage: s.elapsed_s for s in substage_records}
            mdoc["termination_reason"] = overall_term
            meta_path.write_text(json.dumps(mdoc, indent=2) + "\n", encoding="utf-8")

        # 7. Derive artifact-bound `SignoffAttestation` and record in `FlowCostLedger`
        wall_s = round(time.perf_counter() - t_start, 3)
        attestation = derive_run_signoff_attestation(
            project_dir=proj_p,
            run_dir=run_dir,
            frozen_parent_rtl_files=parent_files,
            frozen_sdc_path=Path(frozen_sdc_path),
            candidate_rtl_files=cand_files,
        )
        ok, reasons = ledger.record_verified_signoff(wall_s, attestation)
        return StagedFlowExecutionResult(
            run_id=run_id,
            run_dir=run_dir,
            cutoff_bundle=cutoff_bundle,
            backfill=backfill,
            attestation=attestation,
            ledger_accepted=ok,
            ledger_reasons=reasons,
            wall_s=wall_s,
            cutoff_export_s=cutoff_export_s,
            substage_records=tuple(substage_records),
        )
    finally:
        if cleanup_work_home:
            for d in (orfs_res, orfs_log, orfs_rpt, orfs_obj):
                shutil.rmtree(d, ignore_errors=True)
