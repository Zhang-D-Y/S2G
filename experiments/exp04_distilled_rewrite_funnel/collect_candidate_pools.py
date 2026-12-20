#!/usr/bin/env python3
"""Measure every distinct, equivalent candidate in the development rewrite pools."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from run_alu_top1 import prepare_family, synth_job
from run_mul8 import BoundPaths, build_projects, run_physical, synthesis_context
from cross_r2g.core.utils import files_manifest, read_json, require, sha256_file, verify_manifest, write_json
from cross_r2g.orchestrator.ledger import hash_rtl_sources


def prepare_pools(out, archive):
    (out / "mul8").mkdir()
    inputs, projects = build_projects(out / "mul8")
    pools = {"mul8": (inputs, projects, 800.0)}
    manifest = read_json(archive / "contract.json")["files"]
    for family in ("riscv_alu32", "kleine_alu32"):
        source = archive / family / "inputs"
        files = [source / name for name in ("golden.v", "tb.v", "spec.json", "constraints.sdc")]
        verify_manifest({str(p): manifest[str(p)] for p in files})
        with TemporaryDirectory(prefix="crossr2g-fixture-") as path:
            fixture = Path(path)
            for p in files:
                shutil.copy2(p, fixture / ("reference.v" if p.name == "golden.v" else p.name))
            inputs, _, projects, _ = prepare_family(out / family, family, fixture)
        pools[family] = (inputs, projects, 2000.0)
    return pools


def bind_pool_contract(out, report):
    """Group by the fixed input SDC while retaining each emitted cutoff SDC."""
    records = []
    for row in report["candidates"]:
        if row["status"] != "completed":
            continue
        sample = Path(row["sample_dir"]).resolve()
        require(sample.is_relative_to(out / report["family"]), "sample is outside its pool")
        project = sample.parent.parent
        frozen = report["sdc_sha256"]
        require(sha256_file(project / "constraints/constraint.sdc") == frozen, "candidate input SDC changed")
        path = sample / "metadata.json"
        meta = read_json(path)
        snapshot = sha256_file(sample / "constraints/constraint.sdc")
        require(meta["run_id"] == Path(row["run_dir"]).name
                and meta["parent_rtl_sha256"] == report["parent_rtl_sha256"]
                and meta["frozen_sdc_sha256"] in (snapshot, frozen),
                "candidate metadata does not bind to the observed run")
        if row["strict_pass"]:
            att = read_json(project / "reports/strict_attestation.json")
            require(att["frozen_sdc_sha256"] == att["run_sdc_sha256"] == frozen, "attested SDC changed")
        meta.update(frozen_sdc_sha256=frozen, cutoff_sdc_sha256=snapshot)
        write_json(path, meta)
        records.append({"candidate_id": row["candidate_id"], "run_id": meta["run_id"],
                        "metadata_sha256": sha256_file(path), "frozen_sdc_sha256": frozen,
                        "cutoff_sdc_sha256": snapshot})
    write_json(out / report["family"] / "pool_binding.json", {"cases": records})


def measure_pool(family, fixtures, out, bound, context, workers):
    inputs, projects, area_cap = fixtures
    with ThreadPoolExecutor(max_workers=workers) as pool:
        qualified = list(pool.map(lambda item: synth_job(item, bound, context, inputs), projects.items()))
    unique = {}
    seen = set()
    for row, mapped in qualified:
        if mapped is not None:
            fingerprint = row["mapped_wl_fingerprint"]
            row["duplicate"] = fingerprint in seen
            if not row["duplicate"]:
                unique[row["candidate_id"]] = row
                seen.add(fingerprint)
    write_json(out / family / "qualification.json", [row for row, _ in qualified])
    require("golden" in unique and len(unique) > 1, f"{family}: too few distinct equivalent candidates")

    def measure(row):
        name = row["candidate_id"]
        require(shutil.disk_usage(out).free >= 40 * 2**30, "less than 40 GiB free for physical runs")
        project = projects[name]
        observed = run_physical(name, project, inputs, row["mapped_sha256"], bound)
        area = observed.get("routed_area_um2")
        observed["physical_feasible"] = bool(observed.get("strict_pass") and area is not None and area <= area_cap)
        observed.update(rtl_sha256=row["rtl_hash"], mapped_sha256=row["mapped_sha256"],
                        sample_dir=str(project / "cutoff/generated"))
        write_json(project / "measurement.json", observed)
        print(f"{family}/{name} {observed['status']} strict={observed.get('strict_pass')}", flush=True)
        return observed

    with ThreadPoolExecutor(max_workers=workers) as pool:
        measured = list(pool.map(measure, unique.values()))
    report = {
        "family": family, "role": "development", "platform": "nangate45",
        "parent_rtl_sha256": hash_rtl_sources([inputs / "golden.v"]),
        "sdc_sha256": sha256_file(inputs / "constraints.sdc"),
        "routed_area_cap_um2": area_cap, "candidates": measured,
    }
    bind_pool_contract(out, report)
    write_json(out / family / "report.json", report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--alu-archive", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--rebind", action="store_true", help="Validate and bind completed graph metadata to the pool input SDC")
    args = cli.parse_args()
    require(1 <= args.workers <= 4, "worker count must be in [1, 4]")
    out = args.out.resolve()
    if args.rebind:
        for report in read_json(out / "summary.json")["pools"]:
            bind_pool_contract(out, report)
        return
    require(args.alu_archive, "--alu-archive is required for new collection")
    out.mkdir(parents=True)
    pools = prepare_pools(out, args.alu_archive.resolve())
    bound = BoundPaths.load()
    context = synthesis_context(bound)
    write_json(out / "plan.json", {
        "role": "development", "objective": "collect matched candidate measurements",
        "files": files_manifest([__file__, *(p for p in out.rglob("*") if p.is_file())]),
        "families": {family: list(projects) for family, (_, projects, _) in pools.items()},
    })
    reports = [measure_pool(family, fixtures, out, bound, context, args.workers)
               for family, fixtures in pools.items()]
    write_json(out / "summary.json", {"pools": reports})


if __name__ == "__main__":
    main()
