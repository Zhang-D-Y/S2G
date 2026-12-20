#!/usr/bin/env python3
"""Freeze the >50k standard-cell cohort and the external 100k-instance queue."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

from build_training_dataset import prepare, read_json, require, sha256_file, write_json


def observed_standard_cells(rtl_root):
    evidence = defaultdict(dict)
    yangao = rtl_root / "yangao"

    def add(cid, stage, count):
        if isinstance(count, (int, float)) and count > 0:
            evidence[cid][stage] = max(int(count), evidence[cid].get(stage, 0))

    for archive in (yangao / "sky130hd_init", rtl_root / "test/sky130hd_init"):
        for filename, stage in (("1_synth.json", "synth"), ("6_report.json", "finish")):
            for report in archive.rglob(filename):
                cid = report.relative_to(archive).parts[0].split("__")[0]
                add(cid, f"sky130hd_{stage}", read_json(report).get(f"{stage}__design__instance__count__stdcell"))
    selection = read_json(yangao / "SELECTION_20261115.json")
    for row in selection["selected"] + selection["excluded"]:
        for metric in row.get("cell_count_evidence", []):
            if metric["kind"] in ("r2g_final_stdcell_count", "baseline_synth_cells"):
                add(row["id"].split("_")[-1], f"{row['platform']}_{metric['kind']}", metric["value"])
    for platform in ("nangate45", "sky130hd", "gf180"):
        for report in (yangao / platform).rglob("ppa.json"):
            cid = report.relative_to(yangao / platform).parts[0].split("_")[-1]
            add(cid, f"{platform}_finish", read_json(report).get("geometry", {}).get("stdcell_count"))
    return {cid: metrics for cid, metrics in evidence.items() if max(metrics.values()) > 50_000}


def external_cases(root):
    summary = root / "ppa_10ns_baseline_FINAL_20260701.csv"
    with summary.open(newline="", encoding="utf-8") as stream:
        candidates = [r for r in csv.DictReader(stream) if r["status"] == "ok"
                      and r["instance_count"].isdigit() and int(r["instance_count"]) >= 100_000]
    with (root / "summary.csv").open(newline="", encoding="utf-8") as stream:
        provenance = {r["design"]: r for r in csv.DictReader(stream)}
    require(len(candidates) == 25, "external shortlist changed from 25 candidates")
    cases = []
    for index, row in enumerate(sorted(candidates, key=lambda r: r["design"]), start=1):
        source = (root / row["design"]).resolve()
        metadata = source / "design_meta.json"
        meta = read_json(metadata)
        manifest = source / "src_manifest.txt"
        files = [(source / item.strip()).resolve() for item in manifest.read_text().splitlines() if item.strip()]
        require(source.parent == root and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$]*", row["top"]), "invalid external design metadata")
        require(files and len(files) == len(set(files)) and all(
            file.is_relative_to(source) and re.fullmatch(r"[A-Za-z0-9_./+-]+", str(file))
            and file.suffix in (".v", ".sv") and file.is_file() for file in files), "invalid external RTL manifest")
        if meta["top"] != row["top"]:
            declaration = re.compile(rf"(?m)^\s*module\s+{re.escape(row['top'])}\b")
            require(any(declaration.search(file.read_text(errors="replace")) for file in files),
                    f"historical top {row['top']} is absent from the manifested RTL")
        notes = provenance[row["design"]]["notes"]
        family = re.search(r"(?:^|;\s*)repo=([^;]+)", notes)
        cases.append({"id": f"E{index:03d}", "top": row["top"], "name": row["design"], "directory": str(source),
                      "family": family.group(1) if family else provenance[row["design"]]["source_path"].split(";")[0],
                      "design_sha256": sha256_file(metadata), "source_fingerprint": meta["rtl_signature"],
                      "external_rtl_files": [str(file) for file in files],
                      "external_rtl_sha256": {str(file): sha256_file(file) for file in files},
                      "historical_nangate45_total_instances": int(row["instance_count"])})
    require(len({case["source_fingerprint"] for case in cases}) == len(cases), "duplicate external RTL")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtl-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rtl = args.rtl_root.resolve()
    out = args.out.resolve()
    handoff = rtl / "yangao/rtl-certified-handoff-0002"
    external = rtl / "external_benchmarks_nangate45_expand_success_rtl_2026-04-12"
    standard = observed_standard_cells(rtl)
    outside = external_cases(external)
    prepare(out, handoff, len(standard), seed=20261209, threads=2)
    plan_path = out / "plan.json"
    plan = read_json(plan_path)
    primary = [dict(row, standard_cell_evidence=standard[row["id"]]) for row in plan["queue"] if row["id"] in standard]
    require({row["id"] for row in primary} == standard.keys(), "large handoff design is missing from eligible RTL")
    primary.sort(key=lambda row: (not any(k.startswith("nangate45_") and v > 50_000
                                         for k, v in row["standard_cell_evidence"].items()),
                                  max(row["standard_cell_evidence"].values()), row["id"]))
    plan.update(queue=primary + outside, target=len(primary) + len(outside),
                family_count=len({row["family"] for row in primary + outside}),
                selection={"strict_minimum_standard_cells": 50_000, "handoff_cases": len(primary),
                           "external_cases": len(outside), "external_minimum_historical_total_instances": 100_000},
                large_design_policy={"allow_multiple_external_clocks": True, "max_generic_cells": 1_500_000,
                                     "max_pins": 16384, "frontend_timeout_s": 1200,
                                     "min_free_gib": 100, "synth_memory_max_bits": 262144,
                                     "orfs_timeouts": {"pre_cutoff_timeout_s": 1800, "cts_timeout_s": 1200,
                                                       "grt_timeout_s": 2400, "drt_timeout_s": 3600,
                                                       "finish_timeout_s": 1800}})
    snapshots = [Path(__file__).resolve(), external / "summary.csv", external / "ppa_10ns_baseline_FINAL_20260701.csv",
                 rtl / "yangao/SELECTION_20261115.json"]
    plan["frozen_files"].update({str(p): sha256_file(p) for p in snapshots})
    write_json(plan_path, plan)
    print(json.dumps({"handoff": len(primary), "external": len(outside), "total": len(plan["queue"]),
                      "first_eight": [row["id"] for row in primary[:8]], "path": str(plan_path)}))


if __name__ == "__main__":
    main()
