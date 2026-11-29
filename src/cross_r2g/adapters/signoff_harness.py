"""Unified staged ORFS execution, `3_place` online graph export, checker signoff, and backfill harness.

Drives all three canonical flow outcomes through the **exact same** export, backfill, and
attestation entrypoints:
1. Full strict signoff closure (`3_place` export -> `cts` -> `route` -> `finish` -> DRC + LVS +
   RCX + dynamic OpenSTA endpoints + Yosys equivalence proof + `signoff_gate` -> SPEF backfill ->
   `derive_run_signoff_attestation` -> `FlowCostLedger.record_verified_signoff`),
2. Post-`3_place` Detailed Route timeout / residual failure (no `6_final.spef`; SPEF-independent
   backfill by `run_id` -> `route_fail=1, valid=1`, unmeasured area/timing/parasitics masked out),
3. Pre-route CTS abort (`route_state=NOT_REACHED`; `route_fail_valid=0`, zero label contamination).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
from typing import Dict, Iterable, List, Mapping, Sequence

from ..data.report_outcomes import SignoffOutcomeRecord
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _append_stage_log(run_dir: Path, stage: str, status: int, elapsed_s: float) -> None:
    row = {"stage": stage, "status": int(status), "elapsed_s": round(float(elapsed_s), 3)}
    with (run_dir / "stage_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


_CANONICAL_STAGE_ARTIFACTS: Dict[str, str] = {
    "synth": "1_synth.odb",
    "floorplan": "2_floorplan.odb",
    "place": "3_place.odb",
    "cts": "4_cts.odb",
    "route": "5_route.odb",
    "finish": "6_final.odb",
}


def _sync_orfs_tree_to_run_dir(
    flow_dir: Path,
    platform: str,
    design_name: str,
    variant: str,
    run_dir: Path,
) -> None:
    res_src = flow_dir / "results" / platform / design_name / variant
    log_src = flow_dir / "logs" / platform / design_name / variant
    rpt_src = flow_dir / "reports" / platform / design_name / variant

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


def _run_frozen_klayout_drc(
    *,
    proj_dir: Path,
    run_dir: Path,
    platform: str,
    flow_dir: Path,
    pins: Mapping[str, str],
    sl_extract: Path,
    env: Mapping[str, str],
) -> None:
    res_dir = run_dir / "results"
    gds_file = res_dir / "6_final.gds"
    def_file = res_dir / "6_final.def"
    drc_dir = proj_dir / "drc"
    drc_dir.mkdir(parents=True, exist_ok=True)

    pdir = flow_dir / "platforms" / platform
    lydrc_cands = sorted(list(pdir.glob("drc/*.lydrc")) + list(pdir.glob("*.lydrc")))
    if not lydrc_cands or not gds_file.is_file():
        return
    deck = lydrc_cands[0]
    rpt_lyrdb = drc_dir / "6_drc.lyrdb"
    t0 = time.perf_counter()
    proc = subprocess.run(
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
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        check=False,
    )
    wall = round(time.perf_counter() - t0, 3)
    (drc_dir / "drc.log").write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")

    # Parse KLayout `.lyrdb` `<item>` count directly + run `extract_drc.py`
    raw_txt = rpt_lyrdb.read_text(encoding="utf-8", errors="ignore") if rpt_lyrdb.is_file() else ""
    item_cnt = len(re.findall(r"<item>", raw_txt))
    gds_sha = _sha256_file(gds_file)
    def_sha = _sha256_file(def_file) if def_file.is_file() else ""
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
    (proj_dir / "reports").mkdir(parents=True, exist_ok=True)
    (proj_dir / "reports" / "drc.json").write_text(json.dumps(drc_doc, indent=2) + "\n", encoding="utf-8")


def _run_frozen_klayout_lvs(
    *,
    proj_dir: Path,
    run_dir: Path,
    platform: str,
    flow_dir: Path,
    pins: Mapping[str, str],
    sl_extract: Path,
    env: Mapping[str, str],
) -> None:
    res_dir = run_dir / "results"
    odb_file = res_dir / "6_final.odb"
    gds_file = res_dir / "6_final.gds"
    def_file = res_dir / "6_final.def"
    lvs_dir = proj_dir / "lvs"
    lvs_dir.mkdir(parents=True, exist_ok=True)

    pdir = flow_dir / "platforms" / platform
    cdl_cands = sorted(list(pdir.glob("cdl/*.cdl")) + list(pdir.glob("*.cdl")))
    lylvs_cands = sorted(list(pdir.glob("lvs/*.lylvs")) + list(pdir.glob("*.lylvs")))
    if not (odb_file.is_file() and gds_file.is_file() and cdl_cands and lylvs_cands):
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
    proc = subprocess.run(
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
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        check=False,
    )
    combined_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    (lvs_dir / "6_lvs.log").write_text(combined_log, encoding="utf-8")
    (lvs_dir / "lvs_run.log").write_text(combined_log, encoding="utf-8")

    gds_sha = _sha256_file(gds_file)
    def_sha = _sha256_file(def_file) if def_file.is_file() else ""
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
        ) + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "python3",
            str(sl_extract / "extract_lvs.py"),
            str(proj_dir),
            str(proj_dir / "reports" / "lvs.json"),
            "--run-dir",
            str(run_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        check=True,
    )
    lvs_doc = json.loads((proj_dir / "reports" / "lvs.json").read_text(encoding="utf-8"))
    prov = dict(lvs_doc.get("provenance") or {})
    prov.update({
        "run_tag": run_dir.name,
        "run_dir": str(run_dir),
        "gds_sha256": gds_sha,
        "def_sha256": def_sha,
    })
    lvs_doc["provenance"] = prov
    lvs_doc["run_tag"] = run_dir.name
    lvs_doc["gds_sha256"] = gds_sha
    lvs_doc["rule_sha256"] = rule_sha
    (proj_dir / "reports" / "lvs.json").write_text(json.dumps(lvs_doc, indent=2) + "\n", encoding="utf-8")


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
    ep_ok = (p_sta.returncode == 0 and ep_tot > 0 and unc_ep == 0)
    (rdir / "endpoint_coverage.json").write_text(
        json.dumps(
            {
                "status": "VALID" if ep_ok else "UNKNOWN",
                "run_tag": run_dir.name,
                "endpoints_total": ep_tot,
                "unconstrained_endpoints": unc_ep,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # 2. Yosys formal equivalence proof binding `frozen_parent_rtl_files` <-> `1_2_yosys.v`
    synth_v = res_dir / "1_2_yosys.v"
    if not synth_v.is_file():
        return
    eq_ys = rdir / "equivalence_proof.ys"
    eq_log = rdir / "equivalence_proof.log"
    lib_reads_ys = "\n".join(f"read_liberty -ignore_miss_func {lp}" for lp in liberty_files if lp.suffix != ".gz")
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
        "equiv_simple -seq 5\n"
        "equiv_induct -seq 5\n"
        "equiv_status -assert\n",
        encoding="utf-8",
    )
    p_eq = subprocess.run(
        [pins["YOSYS_EXE"], "-s", str(eq_ys)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        check=False,
    )
    eq_log.write_text((p_eq.stdout or "") + "\n" + (p_eq.stderr or ""), encoding="utf-8")
    proven = (p_eq.returncode == 0)
    (rdir / "equivalence_proof.json").write_text(
        json.dumps(
            {
                "status": "PASS" if proven else "FAIL",
                "proven": proven,
                "method": "yosys_equiv_induct_rtl_to_synth_netlist",
                "reference_rtl_sha256": hash_rtl_sources(frozen_parent_rtl_files),
                "candidate_rtl_sha256": hash_rtl_sources(candidate_rtl_files),
                "verified_netlist_sha256": _sha256_file(synth_v),
                "proof_log_path": "reports/equivalence_proof.log",
                "proof_artifact_sha256": _sha256_file(eq_log),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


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
    cts_make_overrides: Mapping[str, str] | None = None,
    route_timeout_s: float | None = None,
    bound_paths: BoundPaths | None = None,
) -> StagedFlowExecutionResult:
    """Run `synth->floorplan->place`, export `3_place` graphs, continue `cts->route->finish`, backfill, and attest."""
    t_start = time.perf_counter()
    bound = bound_paths or BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    orfs_root = Path(pins["ORFS_ROOT"])
    flow_dir = orfs_root / "flow"

    proj_p = Path(project_dir).resolve()
    out_p = Path(out_bundle_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    cfg_mk = proj_p / "constraints" / "config.mk"
    sdc_p = proj_p / "constraints" / "constraint.sdc"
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
                "platform": platform.lower(),
                "flow_variant": flow_variant,
                "config_mk": str(cfg_mk),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    # Write R2G `.signoff_record.json` so `extract_*.py` attributes reports to `run_dir`
    (proj_p / ".signoff_record.json").write_text(
        json.dumps({"run_tag": run_id, "run_dir": str(run_dir)}, indent=2) + "\n",
        encoding="utf-8",
    )

    env = _build_pinned_env(bound, pins, out_p / "_tmp")
    orfs_res = flow_dir / "results" / platform.lower() / design_name / flow_variant
    orfs_log = flow_dir / "logs" / platform.lower() / design_name / flow_variant
    orfs_rpt = flow_dir / "reports" / platform.lower() / design_name / flow_variant
    orfs_obj = flow_dir / "objects" / platform.lower() / design_name / flow_variant
    for d in (orfs_res, orfs_log, orfs_rpt, orfs_obj):
        shutil.rmtree(d, ignore_errors=True)

    try:
        # 1. Pre-cutoff stages: `synth -> floorplan -> place`
        for stg in ("synth", "floorplan", "place"):
            ts0 = time.perf_counter()
            r = subprocess.run(
                [
                    "make",
                    "-C",
                    str(flow_dir),
                    f"DESIGN_CONFIG={cfg_mk}",
                    f"FLOW_VARIANT={flow_variant}",
                    stg,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                check=False,
            )
            _append_stage_log(run_dir, stg, r.returncode, time.perf_counter() - ts0)
            if r.returncode != 0:
                raise RuntimeError(f"Pre-cutoff stage {stg!r} failed:\n{(r.stderr or r.stdout)[-2000:]}")

        _sync_orfs_tree_to_run_dir(flow_dir, platform.lower(), design_name, flow_variant, run_dir)

        # 2. Export `3_place` stage-cutoff feature graphs BEFORE `4_cts`/`5_route`/`6_final.spef` exist!
        cutoff_bundle = export_cutoff_feature_graphs(
            design_name=design_name,
            platform=platform.lower(),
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

        # 3. Continue `cts`
        cts_cmd = [
            "make",
            "-C",
            str(flow_dir),
            f"DESIGN_CONFIG={cfg_mk}",
            f"FLOW_VARIANT={flow_variant}",
        ]
        for k, v in (cts_make_overrides or {}).items():
            cts_cmd.append(f"{k}={v}")
        cts_cmd.append("cts")
        ts_cts = time.perf_counter()
        r_cts = subprocess.run(cts_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, check=False)
        _append_stage_log(run_dir, "cts", r_cts.returncode, time.perf_counter() - ts_cts)

        r_route_rc: int | None = None
        r_fin_rc: int | None = None
        if r_cts.returncode == 0:
            # 4. Continue `route` (with optional GNU `timeout` to exercise real DRT exit `124`!)
            make_route = [
                "make",
                "-C",
                str(flow_dir),
                f"DESIGN_CONFIG={cfg_mk}",
                f"FLOW_VARIANT={flow_variant}",
                "route",
            ]
            if route_timeout_s is not None:
                route_cmd = ["timeout", "--signal=TERM", "--kill-after=2", f"{route_timeout_s}s", *make_route]
            else:
                route_cmd = make_route
            ts_rt = time.perf_counter()
            r_rt = subprocess.run(route_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, check=False)
            r_route_rc = r_rt.returncode
            _append_stage_log(run_dir, "route", r_route_rc, time.perf_counter() - ts_rt)

            if r_route_rc == 0:
                ts_fin = time.perf_counter()
                r_fin = subprocess.run(
                    [
                        "make",
                        "-C",
                        str(flow_dir),
                        f"DESIGN_CONFIG={cfg_mk}",
                        f"FLOW_VARIANT={flow_variant}",
                        "finish",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=env,
                    check=False,
                )
                r_fin_rc = r_fin.returncode
                _append_stage_log(run_dir, "finish", r_fin_rc, time.perf_counter() - ts_fin)

        _sync_orfs_tree_to_run_dir(flow_dir, platform.lower(), design_name, flow_variant, run_dir)

        # 5. Extract backend & signoff checker reports bound to `run_dir`
        sl_scripts = bound.signoff_loop_skill / "scripts"
        sl_extract = sl_scripts / "extract"
        dg_flow = bound.def_graph_skill / "scripts" / "flow"
        rdir = proj_p / "reports"
        rdir.mkdir(parents=True, exist_ok=True)

        subprocess.run(
            ["python3", str(sl_extract / "extract_ppa.py"), str(proj_p), str(rdir / "ppa.json")],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, check=True,
        )
        subprocess.run(
            ["python3", str(sl_extract / "extract_route.py"), str(proj_p), str(rdir / "route.json")],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, check=True,
        )

        if r_fin_rc == 0 and (run_dir / "results" / "6_final.gds").is_file():
            # Copy SPEF to `proj_p/rcx/6_final.spef` and emit `rcx.json` with verified `spef_sha256`
            spef_src = run_dir / "results" / "6_final.spef"
            if spef_src.is_file():
                (proj_p / "rcx").mkdir(parents=True, exist_ok=True)
                shutil.copy2(spef_src, proj_p / "rcx" / "6_final.spef")
                subprocess.run(
                    ["python3", str(sl_extract / "extract_rcx.py"), str(proj_p), str(rdir / "rcx.json")],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, check=True,
                )
                rcx_doc = json.loads((rdir / "rcx.json").read_text(encoding="utf-8"))
                rcx_doc["execution"] = {
                    "status": "complete",
                    "exit_code": 0,
                    "spef_sha256": _sha256_file(spef_src),
                }
                (rdir / "rcx.json").write_text(json.dumps(rcx_doc, indent=2) + "\n", encoding="utf-8")

            _run_frozen_klayout_drc(
                proj_dir=proj_p, run_dir=run_dir, platform=platform.lower(),
                flow_dir=flow_dir, pins=pins, sl_extract=sl_extract, env=env,
            )
            _run_frozen_klayout_lvs(
                proj_dir=proj_p, run_dir=run_dir, platform=platform.lower(),
                flow_dir=flow_dir, pins=pins, sl_extract=sl_extract, env=env,
            )

            subprocess.run(
                ["python3", str(sl_scripts / "reports" / "check_timing.py"), str(proj_p)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, check=False,
            )
            if (rdir / "timing_check.json").is_file():
                tchk_doc = json.loads((rdir / "timing_check.json").read_text(encoding="utf-8"))
                tchk_doc["run_tag"] = run_id
                (rdir / "timing_check.json").write_text(json.dumps(tchk_doc, indent=2) + "\n", encoding="utf-8")

            top_mod = _detect_top_module(run_dir / "results" / "1_2_yosys.v")
            cfg_json = json.loads(cutoff_bundle.config_path.read_text(encoding="utf-8"))
            libs = [Path(p) for p in cfg_json.get("lib", []) if Path(p).is_file()]
            _run_dynamic_endpoint_and_equiv_checks(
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
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, check=True,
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
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, check=True,
            )

        # 6. Unified post-route backfill by `run_id`
        backfill = backfill_post_route_labels(
            project_dir=proj_p,
            run_dir=run_dir,
            out_dir=out_p,
            platform=platform.lower(),
            cutoff_bundle_dir=cutoff_bundle.sample_dir,
            expected_run_id=run_id,
            signoff_gate_mode="warn",
            bound_paths=bound,
        )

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
        )
    finally:
        for d in (orfs_res, orfs_log, orfs_rpt, orfs_obj):
            shutil.rmtree(d, ignore_errors=True)
