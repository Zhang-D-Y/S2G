#!/usr/bin/env python3
"""Aggregate the four matched, strict-signoff CrossR2G experiment arms."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
from statistics import geometric_mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cross_r2g.core.utils import canonical_identity, read_json, write_json


ARMS = ("reactive_backend", "synth_guided", "direct_pnr_to_rtl", "crossr2g")


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def summarize(plan, receipts):
    """Check receipt coverage and summarize qualified closures for the complete paired cohort."""
    cases = {row["case_id"]: row for row in plan["cases"]}
    if not cases or len(cases) != len(plan["cases"]):
        raise ValueError("Expected at least one case and unique case IDs")
    for case_id, row in cases.items():
        if row["qualification"] != "strict_signoff":
            raise ValueError(f"Strict closure report requires a qualified platform for {case_id}")
        for name in ("parent_rtl_sha256", "sdc_sha256", "platform_contract_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", row[name]):
                raise ValueError(f"Invalid {name} for {case_id}")
        if not finite(row["area_cap_um2"]) or row["area_cap_um2"] <= 0:
            raise ValueError(f"Invalid area cap for {case_id}")
    budget = plan["budgets"]
    for name in ("flow_launches", "drt_entries"):
        if type(budget[name]) is not int or budget[name] < 1:
            raise ValueError(f"Invalid {name} budget")
    if not finite(budget["wall_s"]) or budget["wall_s"] <= 0:
        raise ValueError("Invalid wall time budget")
    plan_id = canonical_identity(plan)
    indexed = {}
    for receipt in receipts:
        cid, arm = receipt["case_id"], receipt["arm"]
        key = (cid, arm)
        if key in indexed or cid not in cases or arm not in ARMS:
            raise ValueError(f"Duplicate or unexpected receipt {key}")
        if receipt["plan_sha256"] != plan_id:
            raise ValueError(f"Run plan does not match receipt {key}")
        wall, launches, drt = (receipt[k] for k in ("wall_s", "flow_launches", "drt_entries"))
        if type(launches) is not int or type(drt) is not int or not finite(wall):
            raise ValueError(f"Invalid cost values on {key}")
        if not 0 < wall <= budget["wall_s"] or not 0 <= drt <= launches <= budget["flow_launches"] or drt > budget["drt_entries"]:
            raise ValueError(f"Budget violation on {key}")
        outcome = receipt.get("verified_outcome")
        closed = False
        if outcome is not None:
            if not re.fullmatch(r"[0-9a-f]{64}", outcome["attestation_sha256"]):
                raise ValueError(f"Invalid attestation reference for {key}")
            area, slack = outcome["routed_area_um2"], outcome["setup_slack_ns"]
            if not finite(area) or area <= 0 or not finite(slack) or slack < 0 or drt == 0:
                raise ValueError(f"Invalid strict-pass measurements for {key}")
            closed = area <= cases[cid]["area_cap_um2"]
        indexed[key] = (receipt, closed)
    missing = {(cid, arm) for cid in cases for arm in ARMS} - indexed.keys()
    if missing:
        raise ValueError(f"Missing matched arm receipts: {sorted(missing)}")

    arms = {}
    for arm in ARMS:
        rows = [indexed[cid, arm] for cid in cases]
        closures = sum(closed for _, closed in rows)
        routes = sum(r["drt_entries"] for r, _ in rows)
        arms[arm] = {
            "cases": len(rows), "closures": closures, "closure_rate": closures / len(rows),
            "total_drt_entries": routes, "drt_entries_per_closure": routes / closures if closures else None,
            "total_flow_launches": sum(r["flow_launches"] for r, _ in rows),
            "total_wall_s": math.fsum(r["wall_s"] for r, _ in rows),
        }
    paired = {}
    for baseline in ARMS[:-1]:
        pairs = [(indexed[cid, baseline], indexed[cid, "crossr2g"]) for cid in cases]
        joint = [(b, t) for (b, b_ok), (t, t_ok) in pairs if b_ok and t_ok]
        area_deltas, slack_deltas = [], []
        for b, t in joint:
            b_out, t_out = b["verified_outcome"], t["verified_outcome"]
            area_deltas.append(t_out["routed_area_um2"] - b_out["routed_area_um2"])
            slack_deltas.append(t_out["setup_slack_ns"] - b_out["setup_slack_ns"])
        paired[baseline] = {
            "joint_closures": len(joint),
            "crossr2g_only_closures": sum(not b_ok and t_ok for (_, b_ok), (_, t_ok) in pairs),
            "baseline_only_closures": sum(b_ok and not t_ok for (_, b_ok), (_, t_ok) in pairs),
            "wall_speedup_on_joint_closures": geometric_mean(b["wall_s"] / t["wall_s"] for b, t in joint) if joint else None,
            "median_routed_area_delta_um2": median(area_deltas) if joint else None,
            "median_setup_slack_delta_ns": median(slack_deltas) if joint else None,
        }
    return {"plan_sha256": plan_id, "arms": arms, "crossr2g_paired_comparisons": paired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True, help="JSON list of prevalidated arm receipts")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, summarize(read_json(args.plan), read_json(args.receipts)))


if __name__ == "__main__":
    main()
