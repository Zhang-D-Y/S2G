#!/usr/bin/env python3
"""Build multi-candidate formally-equivalent parent-rewrite pools on 1.9k-7.9k cell designs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import build_training_dataset as builder
from reprove_training_signoff import prove_combinational_abc

from cross_r2g.adapters.online_stage_probe import _build_pinned_env
from cross_r2g.adapters.signoff_harness import execute_staged_orfs_and_backfill
from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import (
    GateError,
    read_json,
    require,
    run_checked_job,
    run_job,
    sha256_file,
    verify_manifest,
    write_json,
    yosys_quote,
)
from cross_r2g.data.stage_dataset import PairedStageDataset, discover_four_stage_samples
from cross_r2g.frontend.netlist_graph import MappedNetlist, parse_liberty_cells
from cross_r2g.orchestrator.ledger import FlowCostLedger, derive_run_signoff_attestation, hash_rtl_sources
from cross_r2g.verify.combinational import prove_combinational_equiv


PLATFORM = "nangate45"
FLOORPLAN_HOOK = ROOT / "experiments/exp03_stage3_early_stop_triage/min_pdn_core.tcl"

# Ordered ascending by cell count (957 -> 7,876) so all 13 pools finish cleanly:
# 9 development/train pools (disjoint from all holdout tokens) + 4 unseen holdout test pools.
DEFAULT_PARENT_COHORT: Tuple[Tuple[str, str], ...] = (
    ("C03785", "holdout"),      #    957 cells, fp_multiplier (google/bigspicy)
    ("C01794", "development"),  #  1,017 cells, Booth_CLA_Top (saabiq16/radix4-booth-multiplier-cla)
    ("C01896", "development"),  #  1,335 cells, aes_inv_sbox (dineshannayya/security_core)
    ("C02392", "development"),  #  1,911 cells, DRUMk_M_N_s (scale-lab/drum)
    ("C03247", "development"),  #  1,912 cells, MixColsModule (asinghani/crypto-accelerator-chip-v2)
    ("C02396", "development"),  #  2,324 cells, crossmul (tasminkhan/hardware-design)
    ("C02194", "development"),  #  2,614 cells, Arbiter_8 (sungminkim/fpga-zynq)
    ("C01253", "development"),  #  2,625 cells, bias_update (danhlent/pm25-adaptive-bias)
    ("C00445", "holdout"),      #  3,046 cells, alu (mkartsiotis/prometheus_cpu)
    ("C01267", "holdout"),      #  3,634 cells, alu (therockstar2001/parameterized-32-bit-alu)
    ("C00042", "holdout"),      #  4,261 cells, alu (jonathan-gonzalez0/mips-architecture)
    ("C03079", "development"),  #  6,717 cells, module_getControlFlow (bluespec/toooba)
    ("C03861", "development"),  #  7,876 cells, ResponseTree_BRIDGE (pulp-platform/l2_tcdm_hybrid_interco)
)

REWRITE_RECIPES: Dict[str, str] = {
    "golden": "",
    "share_muxpack": (
        "proc; opt_expr -mux_bool; muxpack; pmuxtree; share -aggressive; opt -full; opt_clean -purge"
    ),
    "balanced_aig": (
        "proc; opt -full; techmap; opt -fast; aigmap; "
        "abc -script \"+strash; balance; rewrite -z; balance\"; opt_clean -purge"
    ),
    "dc2_resyn": (
        "proc; opt -full; techmap; opt -fast; aigmap; "
        "abc -script \"+strash; dc2; dc2; balance\"; opt_clean -purge"
    ),
    "and_xor_mux": (
        "proc; opt -full; techmap; opt -fast; abc -g AND,XOR,MUX; opt_clean -purge"
    ),
    "deep_refactor": (
        "proc; wreduce; share -aggressive; opt -full; techmap; "
        "abc -script \"+strash; refactor -z; rewrite -z; refactor -N 12 -z; balance\"; opt_clean -purge"
    ),
}


def _generate_and_verify_candidate_rtl(
    recipe_id: str,
    recipe_cmds: str,
    parent_rtl: Path,
    out_rtl: Path,
    top: str,
    liberty: Path,
    eqy_bin: Path,
    work_dir: Path,
) -> Dict[str, Any] | None:
    if recipe_id == "golden":
        shutil.copy2(parent_rtl, out_rtl)
        return {"recipe": recipe_id, "method": "identity_parent", "rtl_sha256": sha256_file(out_rtl)}

    yosys_bin = eqy_bin.with_name("yosys")
    ys_file = work_dir / f"gen_{recipe_id}.ys"
    ys_file.write_text(
        f"read_verilog -sv {yosys_quote(parent_rtl)}\n"
        f"hierarchy -check -top {top}\n"
        f"prep -top {top} -flatten\n"
        "memory_map\n"
        f"{recipe_cmds}\n"
        "rename -hide\n"
        "check -assert\n"
        f"write_verilog -noattr {yosys_quote(out_rtl)}\n"
    )
    job = run_job([yosys_bin, "-s", ys_file], work_dir, work_dir / f"gen_{recipe_id}.log", timeout=180)
    if job["exit_code"] != 0 or not out_rtl.is_file():
        return None

    proof_dest = work_dir / f"rtl_proof_{recipe_id}"
    proof_dest.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=f"rcec-{recipe_id}-", dir=work_dir) as tmp:
        # Fast ABC CEC first (seconds even on 20k cells); fall back to Yosys equiv_induct for x-don't-cares
        tpath = Path(tmp)
        port_maps = []
        abc_ok = True
        for tag, src_v in (("gold", parent_rtl), ("cand", out_rtl)):
            js, aig, pmap = (tpath / f"{tag}.{s}" for s in ("json", "aig", "map"))
            sc = tpath / f"{tag}.ys"
            sc.write_text(
                f"read_verilog -sv {yosys_quote(src_v)}\nhierarchy -simcheck -top {top}\n"
                f"prep -top {top} -flatten\nmemory_map\nopt\ntechmap\nopt\naigmap\ncheck -assert\n"
                f"write_json {yosys_quote(js)}\nwrite_aiger -symbols -map {pmap.name} {aig.name}\n"
            )
            j = run_job([yosys_bin, "-s", sc], tpath, tpath / f"{tag}.log", timeout=90)
            if j["exit_code"] != 0:
                abc_ok = False
                break
            mod = read_json(js)["modules"][top]
            pvals = [p["bits"] for p in mod["ports"].values()]
            cvals = [bits for c in mod["cells"].values() for bits in c["connections"].values()]
            if any(b in ("x", "z") for bits in pvals + cvals for b in bits):
                abc_ok = False
                break
            with aig.open("rb") as st:
                _, _, ni, nl, no, _, *props = st.readline().decode("ascii").split()
            if int(nl) or any(map(int, props)):
                abc_ok = False
                break
            ports = sorted(ln for ln in pmap.read_text().splitlines() if ln.startswith(("input ", "output ")))
            port_maps.append((int(ni), int(no), ports))
        if abc_ok and len(port_maps) == 2 and port_maps[0] == port_maps[1]:
            cec_log = proof_dest / "rtl_cec.log"
            cjob = run_job(
                [eqy_bin.with_name("yosys-abc"), "-c", f'cec -n -T 60 "{tpath / "gold.aig"}" "{tpath / "cand.aig"}"'],
                tpath, cec_log, timeout=75,
            )
            if cjob["exit_code"] == 0 and re.search(r"^Networks are equivalent[. ]", cec_log.read_text(), re.M):
                return {
                    "recipe": recipe_id,
                    "method": "abc_cec_rtl_to_rtl_port_matched",
                    "rtl_sha256": sha256_file(out_rtl),
                    "proof_log_sha256": sha256_file(cec_log),
                }

    try:
        pf = prove_combinational_equiv(
            str(yosys_bin), proof_dest, f"rtl_eq_{recipe_id}",
            parent_rtl, out_rtl, top, liberty, mapped=False, timeout_s=120,
        )
    except (GateError, OSError):
        return None
    if pf.get("status") != "PASS":
        return None
    return {
        "recipe": recipe_id,
        "method": "yosys_combinational_equiv_induct",
        "rtl_sha256": sha256_file(out_rtl),
        "proof_log_sha256": sha256_file(proof_dest / f"rtl_eq_{recipe_id}.log"),
    }


def _synth_fingerprint(
    cand_id: str,
    project_dir: Path,
    parent_rtl: Path,
    top: str,
    bound: BoundPaths,
    pins: Dict[str, str],
    liberty: Path,
    cells: Dict[str, Any],
    eqy_bin: Path,
) -> Dict[str, Any] | None:
    work = project_dir / "synth_qual"
    work.mkdir(exist_ok=True)
    flow = Path(pins["ORFS_ROOT"]) / "flow"
    cfg = project_dir / "constraints/config.mk"
    env = _build_pinned_env(bound, pins, work / "_tmp")
    try:
        run_checked_job(
            ["make", "-C", flow, f"DESIGN_CONFIG={cfg}", f"WORK_HOME={work / 'orfs'}", "FLOW_VARIANT=qual", "synth"],
            project_dir,
            work / "synth.log",
            timeout=900,
            env=env,
        )
    except (GateError, OSError):
        shutil.rmtree(work, ignore_errors=True)
        return None
    mapped = work / "orfs/results" / PLATFORM / top / "qual/1_2_yosys.v"
    if not mapped.is_file():
        shutil.rmtree(work, ignore_errors=True)
        return None

    mapped_json = work / "mapped.json"
    j = run_job(
        [
            eqy_bin.with_name("yosys"),
            "-p",
            f"read_liberty -lib {yosys_quote(liberty)}; read_verilog {yosys_quote(mapped)}; "
            f"hierarchy -check -top {top}; write_json {yosys_quote(mapped_json)}",
        ],
        work,
        work / "mapped_json.log",
        timeout=90,
    )
    if j["exit_code"] != 0 or not mapped_json.is_file():
        shutil.rmtree(work, ignore_errors=True)
        return None

    net = MappedNetlist(read_json(mapped_json), top, cells)
    fp = net.fingerprint()
    area = round(sum(cells[c["type"]]["area"] for c in net.cells.values() if c["type"] in cells and cells[c["type"]]["area"]), 4)
    mapped_sha = sha256_file(mapped)

    pdest = project_dir / "qual_proof"
    pdest.mkdir(exist_ok=True)
    proof_sha = None
    with TemporaryDirectory(prefix="mcec-", dir=work) as tmp:
        cjob = prove_combinational_abc(parent_rtl, mapped, top, liberty, eqy_bin, Path(tmp), pdest, 90)
        if cjob is not None:
            proof_sha = cjob["log_sha256"]
    if proof_sha is None:
        try:
            mpf = prove_combinational_equiv(
                str(eqy_bin.with_name("yosys")), pdest, "orfs_mapped_equiv",
                parent_rtl, mapped, top, liberty, mapped=True, timeout_s=120,
            )
        except (GateError, OSError):
            shutil.rmtree(work, ignore_errors=True)
            return None
        if mpf.get("status") != "PASS":
            shutil.rmtree(work, ignore_errors=True)
            return None
        proof_sha = sha256_file(pdest / "orfs_mapped_equiv.log")

    shutil.rmtree(work, ignore_errors=True)
    return {
        "candidate_id": cand_id,
        "mapped_wl_fingerprint": fp,
        "mapped_sha256": mapped_sha,
        "synth_area_um2": area,
        "synth_gate_count": len(net.cells),
        "mapped_cec_log_sha256": proof_sha,
    }


def build_one_pool(
    case_id: str,
    split_role: str,
    dataset_root: Path,
    out_root: Path,
    bound: BoundPaths,
    pins: Dict[str, str],
    liberty: Path,
    cells: Dict[str, Any],
    dont_use_cells: str,
    eqy_bin: Path,
    max_routed_per_pool: int = 4,
) -> Dict[str, Any]:
    src_case = dataset_root / "samples" / case_id
    sample = read_json(src_case / "sample_receipt.json")
    top = sample["case"]["top"]
    family = sample["case"]["family"]
    parent_src = src_case / "generic.v"
    orig_cfg = src_case / "constraints/config.mk"
    verify_manifest({
        str(parent_src): sample["artifacts_sha256"]["generic.v"],
        str(orig_cfg): sample["artifacts_sha256"]["constraints/config.mk"],
    })

    # Calibrate an active timing target period around 1.18x measured critical path + 0.6ns IO delay
    orig_wns = float(sample["outcome"]["setup_wns_ns"])
    crit_data_ns = max(0.8, 12.0 - 0.6 - orig_wns)
    active_period_ns = round(max(2.0, min(6.0, 1.18 * crit_data_ns + 0.65)), 2)
    active_period_ps = int(round(active_period_ns * 1000))
    io_max_ns = round(min(0.4, 0.12 * active_period_ns), 3)

    m_side = re.search(r"^export STAGE3_MIN_CORE_SIDE_UM = (\d+)", orig_cfg.read_text(), flags=re.M)
    min_side_um = int(m_side.group(1)) if m_side else 40

    pool_dir = out_root / f"{case_id}_{top}"
    if (pool_dir / "report.json").is_file():
        return read_json(pool_dir / "report.json")
    inputs_dir = pool_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    frozen_parent = inputs_dir / "golden.v"
    shutil.copy2(parent_src, frozen_parent)
    frozen_sdc = inputs_dir / "constraints.sdc"
    frozen_sdc.write_text(
        f"create_clock -name core_clk -period {active_period_ns}\n"
        "set data_inputs [all_inputs]\n"
        f"set_input_delay -clock core_clk -max {io_max_ns} $data_inputs\n"
        "set_input_delay -clock core_clk -min 0.05 $data_inputs\n"
        f"set_output_delay -clock core_clk -max {io_max_ns} [all_outputs]\n"
        "set_output_delay -clock core_clk -min 0.05 [all_outputs]\n"
    )
    parent_sha = hash_rtl_sources([frozen_parent])
    sdc_sha = sha256_file(frozen_sdc)

    gen_work = pool_dir / "_rewrite_gen"
    gen_work.mkdir(exist_ok=True)
    qualified: List[Dict[str, Any]] = []
    seen_fps = set()

    for recipe_id, recipe_cmds in REWRITE_RECIPES.items():
        if len(qualified) >= max_routed_per_pool:
            break
        cproj = pool_dir / "candidates" / recipe_id
        (cproj / "constraints").mkdir(parents=True, exist_ok=True)
        cand_rtl = cproj / "generic.v"
        rtl_proof = _generate_and_verify_candidate_rtl(
            recipe_id, recipe_cmds, frozen_parent, cand_rtl, top, liberty, eqy_bin, gen_work
        )
        if rtl_proof is None:
            shutil.rmtree(cproj, ignore_errors=True)
            continue

        cand_sdc = cproj / "constraints/constraint.sdc"
        shutil.copy2(frozen_sdc, cand_sdc)
        cfg_text = (
            f"export DESIGN_NAME = {top}\n"
            f"export PLATFORM = {PLATFORM}\n"
            f"export VERILOG_FILES = {cand_rtl}\n"
            f"export SDC_FILE = {cand_sdc}\n"
            "export CORE_UTILIZATION = 38\n"
            "export CORE_MARGIN = 2\n"
            "export CORE_ASPECT_RATIO = 1\n"
            f"export PRE_FLOORPLAN_TCL = {FLOORPLAN_HOOK}\n"
            f"export STAGE3_MIN_CORE_SIDE_UM = {min_side_um}\n"
            "export PLACE_DENSITY_LB_ADDON = 0.15\n"
            f"export ABC_CLOCK_PERIOD_IN_PS = {active_period_ps}\n"
            "export NUM_CORES = 2\n"
            "export OR_SEED = 17\n"
            f"override export DONT_USE_CELLS = {dont_use_cells}\n"
        )
        (cproj / "constraints/config.mk").write_text(cfg_text)

        qinfo = _synth_fingerprint(recipe_id, cproj, frozen_parent, top, bound, pins, liberty, cells, eqy_bin)
        if qinfo is None or qinfo["mapped_wl_fingerprint"] in seen_fps:
            shutil.rmtree(cproj, ignore_errors=True)
            continue
        seen_fps.add(qinfo["mapped_wl_fingerprint"])
        qualified.append({**qinfo, "rtl_proof": rtl_proof, "project_dir": cproj})

    shutil.rmtree(gen_work, ignore_errors=True)
    if len(qualified) < 2 or qualified[0]["candidate_id"] != "golden":
        return {"case_id": case_id, "top": top, "split": split_role, "status": "insufficient_unique_candidates", "unique_count": len(qualified)}

    measured: List[Dict[str, Any]] = []
    for q in qualified:
        cid = q["candidate_id"]
        cproj: Path = q["project_dir"]
        cand_rtl = cproj / "generic.v"
        cand_sdc = cproj / "constraints/constraint.sdc"
        staging = pool_dir / "samples" / cid
        if (staging / "candidate_done.json").is_file():
            shutil.rmtree(cproj, ignore_errors=True)
            measured.append(read_json(staging / "candidate_done.json"))
            continue
        shutil.rmtree(staging, ignore_errors=True)
        ledger = FlowCostLedger(f"{case_id}_{cid}", PLATFORM, parent_sha, sdc_sha)
        t0 = time.monotonic()
        try:
            res = execute_staged_orfs_and_backfill(
                project_dir=cproj,
                out_bundle_dir=cproj / "cutoff",
                platform=PLATFORM,
                design_name=top,
                flow_variant=f"m4_{cid}",
                frozen_parent_rtl_files=[frozen_parent],
                candidate_rtl_files=[cand_rtl],
                frozen_sdc_path=cand_sdc,
                ledger=ledger,
                design_family=family,
                case_id=f"{case_id}__{cid}",
                pre_cutoff_timeout_s=1800.0,
                cleanup_work_home=True,
                bound_paths=bound,
            )
            mapped_run = res.run_dir / "results/1_2_yosys.v"
            strict_ok = res.ledger_accepted
            strict_reasons = list(res.ledger_reasons)
            att_obj = res.attestation

            if not strict_ok and res.backfill.outcome.strict_verdict.value == "strict_pass" and mapped_run.is_file():
                with TemporaryDirectory(prefix="pcec-", dir=cproj) as tmp:
                    pdest = cproj / "reports/cec_reproof"
                    pdest.mkdir(parents=True, exist_ok=True)
                    cjob = prove_combinational_abc(frozen_parent, mapped_run, top, liberty, eqy_bin, Path(tmp), pdest, 90)
                    if cjob is not None:
                        log_p = pdest / "proof.log"
                        write_json(cproj / "reports/equivalence_proof.json", {
                            "status": "PASS",
                            "proven": True,
                            "method": "abc_cec_state_free_port_matched",
                            "reference_rtl_sha256": parent_sha,
                            "candidate_rtl_sha256": hash_rtl_sources([cand_rtl]),
                            "verified_netlist_sha256": sha256_file(mapped_run),
                            "proof_log_path": str(log_p),
                            "proof_artifact_sha256": sha256_file(log_p),
                        })
                        write_json(cproj / "cutoff/generated/reports/equivalence_proof.json", read_json(cproj / "reports/equivalence_proof.json"))
                        att_obj = derive_run_signoff_attestation(
                            project_dir=cproj,
                            run_dir=res.run_dir,
                            frozen_parent_rtl_files=[frozen_parent],
                            candidate_rtl_files=[cand_rtl],
                            frozen_sdc_path=cand_sdc,
                        )
                        strict_ok, strict_reasons = att_obj.verify_strict_closure()

            sample_gen = builder.compact(cproj, staging, res)
            shutil.copy2(frozen_parent, staging / "parent_golden.v")
            meta = read_json(sample_gen / "metadata.json")
            cutoff_sdc_sha = sha256_file(sample_gen / "constraints/constraint.sdc")
            meta.update(
                source_case_id=case_id,
                candidate_pool_id=case_id,
                candidate_variant=cid,
                split_role=split_role,
                parent_rtl_sha256=parent_sha,
                candidate_rtl_sha256=hash_rtl_sources([cand_rtl]),
                frozen_sdc_sha256=sdc_sha,
                cutoff_sdc_sha256=cutoff_sdc_sha,
                signoff_attested=bool(strict_ok),
            )
            write_json(sample_gen / "metadata.json", meta)
            if strict_ok:
                write_json(staging / "reports/strict_attestation.json", asdict(att_obj))

            recs = discover_four_stage_samples([staging], require_pdk_binding=True)
            require(len(recs) == 1 and not recs[0].pool_group_id.startswith("unverified_singleton:"), "pool binding failed")
            _ = PairedStageDataset(recs, cache_in_memory=False, require_pdk_binding=True)[0]
            oc = recs[0].outcome
            shutil.rmtree(cproj, ignore_errors=True)
            cand_doc = {
                "candidate_id": cid,
                "status": "completed",
                "sample_dir": str(sample_gen),
                "pool_group_id": recs[0].pool_group_id,
                "strict_pass": bool(strict_ok),
                "strict_reasons": strict_reasons,
                "synth_area_um2": q["synth_area_um2"],
                "synth_gate_count": q["synth_gate_count"],
                "routed_area_um2": oc.routed_stdcell_area_um2,
                "setup_wns_ns": oc.setup_wns_ns,
                "hold_wns_ns": oc.hold_wns_ns,
                "mapped_wl_fingerprint": q["mapped_wl_fingerprint"],
                "wall_s": round(time.monotonic() - t0, 2),
            }
            write_json(staging / "candidate_done.json", cand_doc)
            measured.append(cand_doc)
        except Exception as exc:
            shutil.rmtree(cproj, ignore_errors=True)
            measured.append({
                "candidate_id": cid,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}"[-800:],
                "wall_s": round(time.monotonic() - t0, 2),
            })

    completed = [m for m in measured if m["status"] == "completed"]
    golden_area = next((m["routed_area_um2"] for m in completed if m["candidate_id"] == "golden" and m.get("routed_area_um2")), None)
    area_cap = round(golden_area * 1.05, 3) if golden_area else None
    rep = {
        "case_id": case_id,
        "top": top,
        "family": family,
        "split": split_role,
        "period_ns": active_period_ns,
        "parent_rtl_sha256": parent_sha,
        "sdc_sha256": sdc_sha,
        "routed_area_cap_um2": area_cap,
        "completed_candidates": len(completed),
        "strict_pass_candidates": sum(1 for m in completed if m.get("strict_pass")),
        "candidates": measured,
    }
    write_json(pool_dir / "pool_binding.json", {
        "schema": "cross_r2g.candidate_pool_binding.v2",
        "pool_id": case_id,
        "platform": PLATFORM,
        "design_family": family,
        "split": split_role,
        "parent_rtl_sha256": parent_sha,
        "frozen_sdc_sha256": sdc_sha,
        "routed_area_cap_um2": area_cap,
        "candidates": [m["candidate_id"] for m in completed],
    })
    write_json(pool_dir / "report.json", rep)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=ROOT / "data/raw/r2g_ng45_1000_v2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eqy", type=Path, default=Path("/data1/zhangdy/Tools/r2g-env/oss-cad-suite-2025-03-29/bin/eqy"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    bound = BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    flow = Path(pins["ORFS_ROOT"]) / "flow"
    liberty = flow / "platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib"
    cells = parse_liberty_cells(liberty)
    pmk = (flow / "platforms/nangate45/config.mk").read_text()
    m_du = re.search(r"^export DONT_USE_CELLS = (.+)$", pmk, flags=re.M)
    require(m_du is not None, "missing DONT_USE_CELLS in nangate45/config.mk")
    dont_use = f"{m_du.group(1).strip()} OAI221_X4"

    write_json(out / "plan.json", {
        "schema": "cross_r2g.m4_certified_rewrite_pools.v2",
        "cohort": [{"case_id": c, "split": s} for c, s in DEFAULT_PARENT_COHORT],
        "recipes": list(REWRITE_RECIPES.keys()),
        "dont_use_cells": dont_use,
    })

    reports: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                build_one_pool, cid, srole, args.dataset.resolve(), out,
                bound, pins, liberty, cells, dont_use, args.eqy.resolve(),
            ): (cid, srole)
            for cid, srole in DEFAULT_PARENT_COHORT
        }
        for fut in as_completed(futs):
            cid, srole = futs[fut]
            rep = fut.result()
            reports.append(rep)
            print(
                f"[M4 pool {cid} ({srole})] top={rep.get('top')} completed={rep.get('completed_candidates')} "
                f"strict={rep.get('strict_pass_candidates')}",
                flush=True,
            )
            write_json(out / "summary.json", {"pools": sorted(reports, key=lambda r: r["case_id"])})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
