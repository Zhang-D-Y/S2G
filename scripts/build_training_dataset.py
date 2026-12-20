#!/usr/bin/env python3
"""Build resumable, compact R2G2.0 training samples from certified RTL."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict
import fcntl
import gzip
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import files_manifest, read_json, require, sha256_file, verify_manifest, write_json, yosys_quote
from cross_r2g.orchestrator.ledger import FlowCostLedger, derive_run_signoff_attestation

PLATFORM = "nangate45"
PERIOD_PS = 12000
STAGES = ("floorplan", "placement", "cts", "route")
FLOORPLAN_HOOK = ROOT / "experiments/exp03_stage3_early_stop_triage/min_pdn_core.tcl"
MIN_FREE_GIB = 40


def prepare(out, corpus, target, seed, threads):
    import json

    require(not out.exists(), f"batch already exists: {out}")
    inventory = corpus / "metadata/INVENTORY.jsonl"
    candidates = defaultdict(list)
    for line in inventory.read_text().splitlines():
        row = json.loads(line)
        if row["frontend_route"] != "verilog-native" or row["collection"] != "certified":
            continue
        top = row["top_module"]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", top):
            continue
        design = (corpus / row["directory"]).resolve()
        require(design.is_relative_to(corpus / "certified"), "case path leaves corpus")
        meta = read_json(design / "DESIGN.json")
        if not meta["source_files"] or not (design / "synth.ys").is_file():
            continue
        family = row["repository_url"].lower().rstrip("/")
        candidates[family].append({
            "id": row["handoff_id"], "top": top, "directory": str(design), "family": family,
            "design_sha256": sha256_file(design / "DESIGN.json"),
            "script_sha256": sha256_file(design / "synth.ys"),
            "source_fingerprint": row["structural_fingerprint"],
        })
    rng = random.Random(seed)
    families = sorted(candidates)
    rng.shuffle(families)
    for group in candidates.values():
        group.sort(key=lambda x: x["id"])
        rng.shuffle(group)
    queue = []
    for index in range(max(map(len, candidates.values()))):
        queue.extend(candidates[family][index] for family in families if len(candidates[family]) > index)
    require(len(queue) >= target, "insufficient eligible designs")
    require(len(queue) == len({r["id"] for r in queue}) == len({r["source_fingerprint"] for r in queue}),
            "corpus contains duplicate case identities or structural fingerprints")
    bound = BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    flow = Path(pins["ORFS_ROOT"]) / "flow"
    paths = [inventory, __file__, FLOORPLAN_HOOK, flow / "Makefile",
             *[Path(pins[key]) for key in ("YOSYS_EXE", "OPENROAD_EXE", "KLAYOUT_CMD")],
             *(flow / "platforms" / PLATFORM).rglob("*"), *(flow / "scripts").rglob("*"),
             *(ROOT / "src/cross_r2g").rglob("*.py"),
             *(ROOT / "assets/platforms" / PLATFORM).rglob("*"),
             *(bound.def_graph_skill / "scripts").rglob("*.py"),
             *(bound.def_graph_skill / "scripts").rglob("*.sh"),
             *(bound.signoff_loop_skill / "scripts").rglob("*.py")]
    out.mkdir(parents=True)
    write_json(out / "plan.json", {
        "schema": "cross_r2g.compact_training_batch.v1", "target": target, "seed": seed, "threads": threads,
        "platform": PLATFORM, "period_ps": PERIOD_PS, "family_count": len(families), "source_root": str(corpus),
        "tool_versions_scope": "frozen local ORFS and R2G", "frozen_files": files_manifest(paths), "queue": queue,
    })


def certified_frontend_script(row, scratch, plan):
    design = Path(row["directory"])
    require(sha256_file(design / "DESIGN.json") == row["design_sha256"], "source metadata changed")
    require(sha256_file(design / "synth.ys") == row["script_sha256"], "certified synthesis script changed")
    meta = read_json(design / "DESIGN.json")
    root = Path(plan["source_root"])
    source = (design / meta["engineering"]["source_root"]).resolve()
    require(source.is_relative_to(root / "sources"), "source root leaves corpus")
    require(all(c not in str(source) for c in ' \r\n"\\'), "unsupported source path")
    build_context = meta["engineering"].get("build_context", {})
    relative_dependencies = set(build_context.get("read_not_declared", ()))
    for entry in meta["source_files"]:
        path = (design / entry["file"]).resolve()
        require(path.is_relative_to(source) and sha256_file(path) == entry["sha256"], f"source changed: {path}")
        relative = path.relative_to(source)
        if plan.get("large_design_policy") and (
            str(relative) in relative_dependencies or path.suffix.lower() in {".hex", ".mem", ".mif", ".bin", ".dat", ".rom"}
        ):
            copy_evidence(source, scratch, (str(relative),))
    script = (design / "synth.ys").read_text()
    script = script.replace("$SOURCE_ROOT", str(source)).replace("$OUT", str(scratch)).replace("$DESIGN_DIR", str(design))
    return script


def rebuild_generic(row, scratch, plan, pins):
    from cross_r2g.verify.combinational import run_yosys_script

    policy = plan.get("large_design_policy", {})
    yosys = pins["YOSYS_EXE"]
    if "external_rtl_sha256" in row:
        files = row["external_rtl_sha256"]
        verify_manifest(files)
        paths = list(map(Path, row["external_rtl_files"]))
        require(set(map(str, paths)) == files.keys(), "external RTL order and manifest differ")
        includes = " ".join(f"-I{p}" for p in sorted({p.parent for p in paths}))
        sources = " ".join(yosys_quote(p) for p in paths)
        read = f"read_verilog -sv -defer {includes} {sources}"
        if row["id"] in policy.get("slang_frontend_cases", ()):
            yosys = pins["R2G_SLANG_YOSYS"]
            # read_slang treats quotes in Yosys arguments as literal filename characters.
            require(all(re.fullmatch(r"/[A-Za-z0-9_./+-]+", str(p)) for p in paths), "unsafe Slang path")
            sources = " ".join(map(str, paths))
            read = ("plugin -i slang\nread_slang -j 4 --max-constexpr-steps 10000000 "
                    f"--top {row['top']} {includes} {sources}")
        script = (f"{read}\n"
                  f"hierarchy -check -top {row['top']}\nproc\nopt\nmemory -nomap\nopt_clean\n"
                  f"write_verilog -noattr {yosys_quote(scratch / 'generic.v')}\n")
    else:
        script = certified_frontend_script(row, scratch, plan)
    script += f'\nflatten\nopt_clean\nwrite_json "{scratch / "clock_topology.json"}"\n'
    run_yosys_script(yosys, scratch, "frontend", script,
                     timeout_s=policy.get("frontend_timeout_s", 300))
    top = read_json(scratch / "clock_topology.json")["modules"][row["top"]]
    (scratch / "clock_topology.json").unlink()
    require(0 < len(top["cells"]) <= policy.get("max_generic_cells", 100_000), "generic cell count outside batch range")
    pins_count = sum(len(port["bits"]) for port in top["ports"].values())
    require(pins_count <= policy.get("max_pins", 1100), "design exceeds pin budget")
    scalar_inputs = {p["bits"][0]: name for name, p in top["ports"].items()
                     if p["direction"] == "input" and len(p["bits"]) == 1}
    clocks = set()
    for cell in top["cells"].values():
        if re.match(r"^\$(?:[a-z]*dff|.*latch|ff)", cell["type"], re.I):
            clock = cell["connections"].get("CLK", [])
            require(len(clock) == 1, "state uses a latch or an unsupported clock port")
            if clock[0] in ("0", "1"):
                continue
            require(clock[0] in scalar_inputs, "internal or unresolved register clock")
            clocks.add(scalar_inputs[clock[0]])
        elif cell["type"].startswith("$mem"):
            for signal, enabled in (("WR_CLK", "WR_CLK_ENABLE"), ("RD_CLK", "RD_CLK_ENABLE")):
                bits = cell["connections"].get(signal, [])
                flags = cell["parameters"].get(enabled, "").rjust(len(bits), "0")
                for bit, flag in zip(bits, reversed(flags)):
                    if flag == "1" and bit not in ("0", "1"):
                        require(bit in scalar_inputs, "internal or unresolved memory clock")
                        clocks.add(scalar_inputs[bit])
    require(len(clocks) <= 1 or policy.get("allow_multiple_external_clocks") is True,
            "multiple register clocks need a separate clock contract")
    return tuple(sorted(clocks)), pins_count


def write_constraints(row, scratch, clock_ports, pin_count, plan):
    sdc_dir = scratch / "constraints"
    sdc_dir.mkdir()
    sdc = sdc_dir / "constraint.sdc"
    period = plan["period_ps"] / 1000
    if not clock_ports:
        clock_config = f"create_clock -name core_clk -period {period:g}\nset data_inputs [all_inputs]"
    else:
        clock_config = "set data_inputs [all_inputs]"
        for index, clock_port in enumerate(clock_ports):
            require(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", clock_port), f"unsupported clock port: {clock_port}")
            clock_name = "core_clk" if index == 0 else f"core_clk_{index}"
            clock_config += (f"\nset clock_pin [get_ports {{{clock_port}}}]\n"
                             "if {[llength $clock_pin] != 1} { error {Expected one certified clock port} }\n"
                             f"create_clock -name {clock_name} -period {period:g} $clock_pin\n"
                             "set data_inputs [lsearch -all -inline -not -exact $data_inputs [lindex $clock_pin 0]]")
    sdc.write_text(clock_config + "\n"
                   "set_input_delay -clock core_clk -max 0.6 $data_inputs\n"
                   "set_input_delay -clock core_clk -min 0.05 $data_inputs\n"
                   "set_output_delay -clock core_clk -max 0.6 [all_outputs]\n"
                   "set_output_delay -clock core_clk -min 0.05 [all_outputs]\n")
    cfg = sdc_dir / "config.mk"
    directives = {
        "DESIGN_NAME": row["top"], "PLATFORM": PLATFORM, "VERILOG_FILES": scratch / "generic.v",
        "SDC_FILE": sdc, "CORE_UTILIZATION": 32, "CORE_MARGIN": 2,
        "CORE_ASPECT_RATIO": 1, "PRE_FLOORPLAN_TCL": FLOORPLAN_HOOK,
        "STAGE3_MIN_CORE_SIDE_UM": max(32, (pin_count + 3) // 4),
        "PLACE_DENSITY_LB_ADDON": 0.15, "ABC_CLOCK_PERIOD_IN_PS": plan["period_ps"],
        "NUM_CORES": plan["threads"], "OR_SEED": 17,
    }
    memory_bits = plan.get("large_design_policy", {}).get("synth_memory_max_bits")
    if memory_bits is not None:
        directives["SYNTH_MEMORY_MAX_BITS"] = memory_bits
    cfg.write_text("".join(f"export {key} = {value}\n" for key, value in directives.items()))
    return sdc


def copy_evidence(src, dest, names):
    for name in names:
        file = src / name
        if file.is_file():
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)


def compact(root, destination, outcome):
    run, sample = outcome.run_dir, outcome.backfill.sample_dir
    generated = destination / "cutoff/generated"
    files = ["metadata.json", "pdk_binding.json", "four_stage.validation.json", "base_graph/base_graph.pt",
             "constraints/config.mk", "constraints/constraint.sdc"]
    files.extend(f"stages/{stage}/heterograph.pt" for stage in STAGES)
    files.extend(str(p.relative_to(sample)) for p in (sample / "reports").glob("*.json"))
    copy_evidence(sample, generated, files)
    copy_evidence(sample, destination, (p for p in files if p.startswith("reports/")))
    proof = root / "reports/equivalence_proof.log"
    copy_evidence(root, destination, ("reports/equivalence_proof.log", "generic.v",
                                     "constraints/config.mk", "constraints/constraint.sdc"))
    if proof.is_file():
        require(sha256_file(proof) == sha256_file(destination / "reports/equivalence_proof.log"), "proof copy mismatch")
    for stage in STAGES:
        before = sample / f"stages/{stage}/heterograph.pt"
        after = generated / f"stages/{stage}/heterograph.pt"
        require(not before.is_file() or sha256_file(before) == sha256_file(after), f"{stage} copy mismatch")
    evidence = destination / "backend" / outcome.run_id
    copy_evidence(run, evidence, ("run-meta.json", "stage_log.jsonl", "substage_log.jsonl",
        "stage_artifact_manifest.jsonl", "results/5_2_drt_entry_stamp.json", "results/6_final.gds",
        "results/6_final.def", "results/6_final.spef", "results/1_2_yosys.v",
        "logs/5_2_route.log", "reports_orfs/5_route_drc.rpt", "logs/3_5_place_dp.json"))
    grt = run / "results/5_1_grt.odb"
    rt = read_json(sample / "reports/route.json")
    if (grt.is_file() and outcome.backfill.outcome.route_state.value in ("clean", "fail")
            and rt.get("drt_completed") is True and rt.get("drt_timed_out") is False
            and sha256_file(grt) == rt.get("grt_odb_sha256")):
        with grt.open("rb") as original, (evidence / "results/5_1_grt.odb.gz").open("wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0, compresslevel=3) as archive:
                shutil.copyfileobj(original, archive, length=1 << 20)
    else:
        copy_evidence(run, evidence, ("results/5_1_grt.odb",))
    return generated


def retained_attestation(staging, run_id):
    return derive_run_signoff_attestation(
        project_dir=staging, run_dir=staging / "backend" / run_id,
        frozen_parent_rtl_files=[staging / "generic.v"], candidate_rtl_files=[staging / "generic.v"],
        frozen_sdc_path=staging / "constraints/constraint.sdc",
    )


def retry_proof(staging, result, top, policy, doc):
    """Try the independent proof cascade only when equivalence alone blocks closure."""
    from reprove_training_signoff import run_formal_equivalence_cascade

    reports = staging / "reports"
    prior = read_json(reports / "equivalence_proof.json")
    gold = staging / "generic.v"
    mapped = staging / "backend" / result.run_id / "results/1_2_yosys.v"
    require(prior["reference_rtl_sha256"] == prior["candidate_rtl_sha256"] == sha256_file(gold)
            and prior["verified_netlist_sha256"] == sha256_file(mapped), "proof inputs changed")
    shape = read_json(reports / "ppa.json")["geometry"]
    dest = staging.parent / "formal_retry"
    try:
        passed, method, status, count, job = run_formal_equivalence_cascade(
            gold, mapped, top, Path(policy["liberty"]), Path(policy["eqy"]), dest, policy["timeout_s"],
            seq_count=shape.get("sequential_count"), inst_count=shape.get("instance_count"))
    except Exception as exc:
        doc["proof_retry"] = dict(status="tool_error", error=str(exc)[-1200:])
        return
    doc["proof_retry"] = dict(method=method, status=status, partitions=count, job=job)
    log = dest / "proof.log"
    require(sha256_file(log) == job["log_sha256"], "proof retry digest mismatch")
    if not passed:
        shutil.copy2(log, reports / "proof_retry.log")
        job["log"] = "reports/proof_retry.log"
        return
    job["log"] = "reports/equivalence_proof.log"
    (reports / "equivalence_proof.log").rename(reports / "initial_proof.log")
    write_json(reports / "initial_proof.json", prior)
    shutil.copy2(log, reports / "equivalence_proof.log")
    updated = dict(prior, status="PASS", proven=True, method=method, timeout_s=policy["timeout_s"],
                   proof_artifact_sha256=job["log_sha256"], proof_log_path="reports/equivalence_proof.log")
    for folder in (reports, staging / "cutoff/generated/reports"):
        write_json(folder / "equivalence_proof.json", updated)


def retention_status(complete, supervised_route, strict, strict_only):
    if complete:
        return "accepted" if strict or not strict_only else "graph_only"
    return "route_label_only" if supervised_route else "unqualified_labels"


def save_stage_tails(run, dest):
    for log in (run / "substage_stdio").glob("*.log"):
        if log.stat().st_size:
            dest.mkdir(parents=True, exist_ok=True)
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 8192))
                (dest / (log.stem + ".tail")).write_bytes(stream.read())


def execute(row, root, dataset, plan, bound, pins):
    from cross_r2g.adapters.signoff_harness import execute_staged_orfs_and_backfill
    from cross_r2g.data.stage_dataset import PairedStageDataset, discover_four_stage_samples

    cid = row["id"]
    scratch = root / "work" / cid
    staging = scratch / "retained"
    receipt = root / "receipts" / f"{cid}.json"
    require(scratch.parent.resolve() == (root / "work").resolve() and re.fullmatch(r"[CE]\d+", cid), "invalid work path")
    if scratch.exists():
        stamp = read_json(scratch / "owner.json")
        require(stamp == {"batch": str(root), "case": cid}, "refusing to clear unowned work")
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    write_json(scratch / "owner.json", {"batch": str(root), "case": cid})
    started = time.monotonic()
    state = "frontend"
    doc = {"case_id": cid, "family": row["family"], "top": row["top"], "status": "failed"}
    policy = plan.get("large_design_policy", {})
    strict_only = policy.get("strict_only", False)
    try:
        clocks, pins_count = rebuild_generic(row, scratch, plan, pins)
        sdc = write_constraints(row, scratch, clocks, pins_count, plan)
        frozen_sdc = policy.get("prior_sdc_sha256", {}).get(cid)
        if frozen_sdc:
            require(sha256_file(sdc) == frozen_sdc, "reconstructed SDC differs from original")
        state = "staged_orfs"
        rtl = scratch / "generic.v"
        ledger = FlowCostLedger(cid, PLATFORM, sha256_file(rtl), sha256_file(sdc))
        result = execute_staged_orfs_and_backfill(
            project_dir=scratch, out_bundle_dir=scratch / "cutoff", platform=PLATFORM,
            design_name=row["top"], flow_variant="batch", frozen_parent_rtl_files=[rtl],
            candidate_rtl_files=[rtl], frozen_sdc_path=sdc, ledger=ledger, design_family=row["family"],
            case_id=cid, cleanup_work_home=True, bound_paths=bound,
            **plan.get("large_design_policy", {}).get("orfs_timeouts", {}),
        )
        state = "retain"
        sample = compact(scratch, staging, result)
        attestation = result.attestation
        strict = result.ledger_accepted
        if strict_only:
            doc.update(strict_reasons=result.ledger_reasons, strict_pass=False)
            if policy.get("proof_retry") and result.ledger_reasons == ["equivalence_not_proven"]:
                state = "formal_retry"
                retry_proof(staging, result, row["top"], policy["proof_retry"], doc)
                attestation = retained_attestation(staging, result.run_id)
                audit = FlowCostLedger(cid, PLATFORM, sha256_file(rtl), sha256_file(sdc))
                strict, doc["strict_reasons"] = audit.record_verified_signoff(time.monotonic() - started, attestation)
                state = "retain"
        meta = read_json(sample / "metadata.json")
        meta.update(source_case_id=cid, source_design_sha256=row["design_sha256"],
                    clock_scope={0: "benchmark_virtual", 1: "benchmark_single_external"}.get(
                        len(clocks), "benchmark_multiple_external_common_period"),
                    external_clock_ports=list(clocks),
                    signoff_attested=strict)
        write_json(sample / "metadata.json", meta)
        records = discover_four_stage_samples([staging], require_pdk_binding=True)
        require(len(records) == 1 and records[0].pool_group_id, "compacted sample failed discovery")
        state = "validate"
        loaded = PairedStageDataset(records, cache_in_memory=False, require_pdk_binding=True)[0]
        masks = loaded["student"]["graph_y_mask"][0].tolist()
        parsed = records[0].outcome
        require(parsed.to_training_targets() == result.backfill.training_targets,
                "retained evidence changed training labels")
        if strict:
            retained = retained_attestation(staging, result.run_id)
            ok, reasons = retained.verify_strict_closure()
            require(ok, f"retained strict attestation failed: {reasons}")
            if strict_only:
                require(retained.parent_rtl_sha256 == sha256_file(rtl)
                        and retained.frozen_sdc_sha256 == sha256_file(sdc), "retained inputs changed")
                require(read_json(sample / "four_stage.validation.json")["status"] == "PASS"
                        and all((sample / "stages" / s / "heterograph.pt").is_file() for s in STAGES),
                        "strict admission requires all four validated graphs")
                write_json(staging / "strict_attestation.json", asdict(retained))
        accepted = (result.backfill.label_tier == "full_post_route_spef" and all(masks[1:3])
                    and parsed.endpoints_total is not None and parsed.endpoints_total > 0
                    and parsed.unconstrained_endpoints == 0)
        supervised_route = bool(masks[0])
        status = retention_status(accepted, supervised_route, strict, strict_only)
        if accepted or supervised_route:
            dest = (dataset / "samples" if status == "accepted" else root / status) / cid
            dest.parent.mkdir(parents=True, exist_ok=True)
            require(not dest.exists(), f"sample destination exists: {dest}")
            write_json(staging / "sample_receipt.json", {
                "case": row, "run_id": result.run_id, "label_mask": masks, "outcome": result.backfill.outcome.to_dict(),
                "orfs_substages": [asdict(s) for s in result.substage_records],
                "original_attestation": asdict(attestation) if strict else None,
                "artifacts_sha256": {str(p.relative_to(staging)): sha256_file(p)
                                     for p in sorted(staging.rglob("*")) if p.is_file()},
            })
            staging.rename(dest)
            doc.update(status=status, sample=str(dest),
                       route_fail=records[0].graph_targets.get("route_fail"), strict_pass=strict)
        else:
            save_stage_tails(result.run_dir, root / "failures" / cid)
            doc.update(status="unqualified_labels", outcome=parsed.to_dict(), label_mask=masks,
                       orfs_substages=[asdict(s) for s in result.substage_records])
    except Exception as exc:
        doc.update(failure_stage=state, error=f"{type(exc).__name__}: {exc}"[-2500:])
        dest = root / "failures" / cid
        copy_evidence(scratch, dest, ("frontend.log", "frontend.log.job.json", "constraints/config.mk",
                                      "constraints/constraint.sdc", ".signoff_record.json"))
        for run in (scratch / "backend").glob("RUN_*"):
            copy_evidence(run, dest, ("stage_log.jsonl", "substage_log.jsonl"))
            save_stage_tails(run, dest)
    finally:
        doc["wall_s"] = round(time.monotonic() - started, 3)
        write_json(receipt, doc)
        shutil.rmtree(scratch)
    return doc


def verify_run_inputs(root, plan, resume_manifest):
    files = dict(plan["frozen_files"])
    if resume_manifest is not None:
        resume = read_json(resume_manifest)
        require(resume["plan_sha256"] == sha256_file(root / "plan.json"), "resume plan mismatch")
        allowed = {
            "scripts/build_training_dataset.py",
            "src/cross_r2g/data/report_outcomes.py",
            "src/cross_r2g/adapters/signoff_harness.py",
        }
        overrides = resume["runtime_sha256"]
        require(overrides and set(overrides) <= allowed, "unexpected resume source change")
        for name, digest in overrides.items():
            original = str(ROOT / name)
            verify_manifest({str(root / "code_snapshot" / name): files[original]})
            files[original] = digest
    verify_manifest(files)


def prune_stale_work(root, queue):
    work = root / "work"
    planned = {row["id"] for row in queue}
    for path in work.iterdir():
        if path.name not in planned or path.is_symlink() or not path.is_dir():
            continue
        stamp = path / "owner.json"
        if stamp.is_file() and read_json(stamp) == {"batch": str(root), "case": path.name}:
            shutil.rmtree(path)
            print(f"{path.name} removed interrupted work", flush=True)


def run(root, dataset, workers, stop_after, *, resume_manifest=None, prune_interrupted=False):
    import torch

    torch.set_num_threads(1)
    plan = read_json(root / "plan.json")
    policy = plan.get("large_design_policy", {})
    require(0 < workers <= policy.get("max_workers", workers), "worker limit exceeded")
    if policy.get("strict_only"):
        require(resume_manifest is None, "strict admission requires the original frozen runtime")
    verify_run_inputs(root, plan, resume_manifest)
    dataset.mkdir(parents=True, exist_ok=True)
    require(root.stat().st_dev == dataset.stat().st_dev, "atomic commit needs one filesystem")
    marker = dataset / "batch_identity.json"
    identity = {"plan_sha256": sha256_file(root / "plan.json"), "batch_root": str(root)}
    if marker.exists():
        require(read_json(marker) == identity, "dataset belongs to a different plan")
    else:
        require(not any(dataset.iterdir()), "dataset directory needs to be empty")
        write_json(marker, identity)
    (root / "work").mkdir(exist_ok=True)
    (root / "receipts").mkdir(exist_ok=True)
    bound = BoundPaths.load()
    pins = bound.resolve_pinned_tools()
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        known = {p.stem: read_json(p) for p in (root / "receipts").glob("*.json")}
        if policy.get("strict_only"):
            require(known.keys() <= {r["id"] for r in plan["queue"]}, "receipt outside strict cohort")
            for cid, item in known.items():
                if item["status"] == "accepted":
                    require(item.get("strict_pass") is True and
                            (dataset / "samples" / cid / "strict_attestation.json").is_file(),
                            f"{cid}: missing strict evidence")
        # Recover a fully retained sample if interrupted between commit and receipt writing.
        for parent, status in ((dataset / "samples", "accepted"), (root / "route_label_only", "route_label_only"),
                               (root / "graph_only", "graph_only")):
            for p in parent.glob("*/sample_receipt.json"):
                cid = p.parent.name
                if cid not in known:
                    raw = read_json(p)
                    require(raw["case"]["id"] == cid, "invalid recovered receipt")
                    item = {"case_id": cid, "status": status, "sample": str(p.parent), "recovered": True}
                    if policy.get("strict_only"):
                        item["strict_pass"] = False
                        if status == "accepted":
                            verify_manifest({str(p.parent / k): v for k, v in raw["artifacts_sha256"].items()})
                            ok, reasons = retained_attestation(p.parent, raw["run_id"]).verify_strict_closure()
                            require(ok and raw["original_attestation"] and (p.parent / "strict_attestation.json").is_file(),
                                    f"{cid} strict recovery failed: {reasons}")
                            item["strict_pass"] = True
                    known[cid] = item
                    write_json(root / "receipts" / f"{cid}.json", item)
        if prune_interrupted:
            prune_stale_work(root, plan["queue"])
        counts = Counter(row["status"] for row in known.values())
        min_free_gib = plan.get("large_design_policy", {}).get("min_free_gib", MIN_FREE_GIB)
        cap = len(plan["queue"]) if stop_after is None else min(len(plan["queue"]), stop_after)
        pending = iter(r for r in plan["queue"][:cap] if r["id"] not in known)
        active = {}
        exhausted = False
        recent = None

        def progress(status):
            write_json(root / "progress.json", {
                "status": status, "pid": os.getpid(), "target": plan["target"], "counts": dict(counts),
                "completed": sum(counts.values()), "active": sorted(active.values()),
                "allowed_attempts": cap, "queue_size": len(plan["queue"]),
                "free_gib": round(shutil.disk_usage(root).free / 2**30, 2),
                "dataset": str(dataset), "last_result": recent, "updated_epoch": time.time(),
                "resume_manifest_sha256": sha256_file(resume_manifest) if resume_manifest else None,
            })

        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                free = shutil.disk_usage(root).free / 2**30
                while (not exhausted and free >= min_free_gib and len(active) < workers
                       and counts["accepted"] + len(active) < plan["target"]):
                    row = next(pending, None)
                    if row is None:
                        exhausted = True
                        break
                    active[pool.submit(execute, row, root, dataset, plan, bound, pins)] = row["id"]
                if not active:
                    status = ("target_met" if counts["accepted"] >= plan["target"] else
                              "paused_low_disk" if free < min_free_gib else
                              "smoke_finished" if stop_after is not None else "queue_exhausted")
                    progress(status)
                    return
                progress("running" if free >= min_free_gib else "draining_low_disk")
                ready, _ = wait(active, timeout=15, return_when=FIRST_COMPLETED)
                for job in ready:
                    active.pop(job)
                    recent = job.result()
                    counts[recent["status"]] += 1
                    print(f"{recent['case_id']} {recent['status']} {recent.get('wall_s')}s", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    sub = cli.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--corpus", required=True, type=Path)
    prep.add_argument("--target", type=int, default=1000)
    prep.add_argument("--threads", type=int, default=2)
    prep.add_argument("--seed", type=int, default=20261201)
    go = sub.add_parser("run")
    go.add_argument("--dataset", required=True, type=Path)
    go.add_argument("--workers", type=int, default=12)
    go.add_argument("--stop-after", type=int)
    go.add_argument("--smoke-first", type=int)
    go.add_argument("--resume-manifest", type=Path)
    go.add_argument("--prune-interrupted", action="store_true")
    args = cli.parse_args()
    out = args.out.resolve()
    require(re.fullmatch(r"[A-Za-z0-9_./-]+", str(out)), "work path must be ORFS-compatible")
    if args.command == "prepare":
        require(args.target > 0 and args.threads > 0, "target and threads must be positive")
        prepare(out, args.corpus.resolve(), args.target, args.seed, args.threads)
    else:
        require(args.workers > 0, "workers must be positive")
        if args.smoke_first:
            require(args.stop_after is None and args.smoke_first > 0, "invalid smoke-first budget")
            run(out, args.dataset.resolve(), min(args.workers, args.smoke_first), args.smoke_first,
                resume_manifest=args.resume_manifest, prune_interrupted=args.prune_interrupted)
            smoke = read_json(out / "progress.json")
            require(smoke["counts"].get("accepted", 0) > 0, "smoke yielded no loadable samples")
        run(out, args.dataset.resolve(), args.workers, args.stop_after,
            resume_manifest=args.resume_manifest, prune_interrupted=args.prune_interrupted)


if __name__ == "__main__":
    main()
