#!/usr/bin/env python3
"""Single-core recursive multi-module census for `MUX <-> Add/Sub` and `MUX <-> Shifter`.

Scans the 578 multi-module designs across `r2g_ng45_1000_v2` and `r2g_ng45_large_v2`,
strictly separating top-level matches from newly unlocked submodule matches, and deduplicating
by design family label. Does NOT touch ORFS or any running jobs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import read_json, sha256_file, utc_stamp, write_json
from cross_r2g.rewrites.mux_arithmetic import match_hierarchical_arithmetic_regions
from cross_r2g.rewrites.mux_shifter_region import elaborate_to_rtlil_json, match_mux_shifter_regions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-report", type=Path, default=ROOT / "runs/step1_arithmetic_v1/report.json")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/step1_arithmetic_v2/hier_census.json")
    args = ap.parse_args()

    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    yosys = Path(BoundPaths.load().resolve_pinned_tools()["YOSYS_EXE"])
    base = read_json(args.base_report.resolve())
    multi_rows = [r for r in base["samples"] if r.get("module_count", 1) > 1]
    existing_arith_fams = {r["family"] for r in base["samples"] if r.get("regions")}
    existing_shift_fams = {r["family"] for r in base["samples"] if r.get("shift_regions")}

    t0 = time.monotonic()
    print(f"[Hier Census] Scanning {len(multi_rows)} multi-module designs...", flush=True)

    sub_arith_hits: List[Dict[str, Any]] = []
    sub_shift_hits: List[Dict[str, Any]] = []
    failures = 0
    sub_arith_fams: set[str] = set()
    sub_shift_fams: set[str] = set()
    sub_arith_ops: Counter[str] = Counter()

    with tempfile.TemporaryDirectory(prefix="cr2g_hier_") as tmp:
        work = Path(tmp)
        for idx, row in enumerate(multi_rows, 1):
            v = ROOT / "data/raw" / row["corpus"] / "samples" / row["case_id"] / "generic.v"
            top = row["top"]
            jpath = work / "m.json"
            try:
                doc = elaborate_to_rtlil_json(yosys, [v], top, jpath, work, timeout_s=60)
                hregs = match_hierarchical_arithmetic_regions(doc, top, include_top=False)
                if hregs:
                    sub_arith_fams.add(row["family"])
                    for hr in hregs:
                        sub_arith_ops[hr.region.operation] += 1
                    sub_arith_hits.append({
                        "corpus": row["corpus"],
                        "case_id": row["case_id"],
                        "family": row["family"],
                        "top": top,
                        "module_count": len(doc.get("modules", {})),
                        "sha256": sha256_file(v),
                        "submodule_regions": [hr.to_metadata() for hr in hregs[:16]],
                        "submodule_regions_total": len(hregs),
                    })
                # Also scan non-top submodules for strict `MUX <-> Shifter`
                s_found = []
                for mname, mod in sorted(doc.get("modules", {}).items()):
                    if mname.lstrip("\\") == top.lstrip("\\"):
                        continue
                    if any(c.get("type") in ("$shl", "$shr") for c in mod.get("cells", {}).values()):
                        sregs = match_mux_shifter_regions({"modules": {mname: mod}}, mname)
                        for sr in sregs:
                            s_found.append({"submodule": mname, **sr.to_metadata()})
                if s_found:
                    sub_shift_fams.add(row["family"])
                    sub_shift_hits.append({
                        "corpus": row["corpus"],
                        "case_id": row["case_id"],
                        "family": row["family"],
                        "top": top,
                        "submodule_shift_regions": s_found,
                    })
            except Exception:
                failures += 1
            finally:
                if jpath.is_file():
                    jpath.unlink()
            if idx % 100 == 0 or idx == len(multi_rows):
                print(
                    f"  [{idx}/{len(multi_rows)}] sub_arith_cases={len(sub_arith_hits)} "
                    f"new_fams={len(sub_arith_fams - existing_arith_fams)} "
                    f"sub_shift_cases={len(sub_shift_hits)} fail={failures} ({time.monotonic()-t0:.1f}s)",
                    flush=True,
                )

    combined_arith_fams = existing_arith_fams | sub_arith_fams
    combined_shift_fams = existing_shift_fams | sub_shift_fams
    report = {
        "schema": "cross_r2g.mux_arithmetic.hier_census.v1",
        "generated_at": utc_stamp(),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "multi_module_scanned": len(multi_rows),
        "elaborate_failures": failures,
        "mux_arithmetic_summary": {
            "top_only_families": len(existing_arith_fams),
            "submodule_hit_cases": len(sub_arith_hits),
            "submodule_hit_families": len(sub_arith_fams),
            "submodule_regions_total": sum(x["submodule_regions_total"] for x in sub_arith_hits),
            "submodule_ops": dict(sub_arith_ops),
            "newly_unlocked_families": len(sub_arith_fams - existing_arith_fams),
            "combined_unique_families": len(combined_arith_fams),
        },
        "mux_shifter_summary": {
            "top_only_families": len(existing_shift_fams),
            "submodule_hit_cases": len(sub_shift_hits),
            "submodule_hit_families": len(sub_shift_fams),
            "newly_unlocked_families": len(sub_shift_fams - existing_shift_fams),
            "combined_unique_families": len(combined_shift_fams),
        },
        "submodule_arithmetic_hits": sub_arith_hits,
        "submodule_shift_hits": sub_shift_hits,
    }
    write_json(args.out.resolve(), report)
    print("\n=== HIERARCHICAL SUMMARY ===")
    print(f"MUX<->Add/Sub: top={len(existing_arith_fams)} + new_sub={len(sub_arith_fams - existing_arith_fams)} => combined={len(combined_arith_fams)} families (ops={dict(sub_arith_ops)})")
    print(f"MUX<->Shifter: top={len(existing_shift_fams)} + new_sub={len(sub_shift_fams - existing_shift_fams)} => combined={len(combined_shift_fams)} families")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
