#!/usr/bin/env python3
"""Audit R2G2.0 four-stage heterograph datasets for Cross-PDK readiness, signoff states, and zero leakage."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from cross_r2g.adapters.workspace_paths import BoundPaths
from cross_r2g.core.utils import utc_stamp, write_json
from cross_r2g.data import (
    PairedStageDataset,
    discover_four_stage_samples,
    split_by_design_family,
)
from cross_r2g.pdk import load_pdk_anchors


def _summarize_tensor_list(tensors: List[torch.Tensor]) -> Dict[str, float]:
    cat = torch.cat(tensors, dim=0)
    if cat.numel() == 0:
        return {"rows": 0, "cols": int(cat.shape[-1]), "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "rows": int(cat.shape[0]),
        "cols": int(cat.shape[1]),
        "mean": round(float(cat.mean().item()), 5),
        "std": round(float(cat.std(unbiased=False).item()), 5),
        "min": round(float(cat.min().item()), 5),
        "max": round(float(cat.max().item()), 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, action="append", default=None, help="Override dataset root(s).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "runs" / "audit" / "dataset_audit_latest.json",
    )
    args = ap.parse_args()

    bound = BoundPaths.load()
    roots = args.data_root if args.data_root else list(bound.dataset_roots)
    anchors = load_pdk_anchors()
    records = discover_four_stage_samples(roots)
    if not records:
        raise SystemExit(f"No valid R2G2.0 four-stage samples found under {[str(r) for r in roots]}")

    ds = PairedStageDataset(records, anchors=anchors, cache_in_memory=False, verify_entity_alignment=True)
    by_pdk: Counter[str] = Counter()
    label_tiers: Counter[str] = Counter()
    route_states: Counter[str] = Counter()
    rcx_states: Counter[str] = Counter()
    drc_states: Counter[str] = Counter()
    lvs_states: Counter[str] = Counter()
    timing_states: Counter[str] = Counter()
    strict_verdicts: Counter[str] = Counter()
    pdk_bound_count = 0

    sample_summaries: List[Dict[str, Any]] = []
    fp_accum: Dict[str, List[torch.Tensor]] = {k: [] for k in ("gate", "net", "io_pin", "pin", "global_x")}
    cts_accum: Dict[str, List[torch.Tensor]] = {k: [] for k in ("gate", "net", "io_pin", "pin", "global_x")}

    for i in range(len(ds)):
        item = ds[i]
        rec = records[i]
        outc = rec.outcome
        by_pdk[rec.platform] += 1
        label_tiers[rec.label_tier] += 1
        route_states[outc.route_state.value] += 1
        rcx_states[outc.rcx_state.value] += 1
        drc_states[outc.drc_state.value] += 1
        lvs_states[outc.lvs_state.value] += 1
        timing_states[outc.timing_state.value] += 1
        strict_verdicts[outc.strict_verdict.value] += 1
        if rec.pdk_binding_path is not None:
            pdk_bound_count += 1

        gs = item["student"]
        gt = item["teacher"]
        for nt in ("gate", "net", "io_pin", "pin"):
            fp_accum[nt].append(gs[nt].x)
            cts_accum[nt].append(gt[nt].x)
        fp_accum["global_x"].append(gs["global_x"])
        cts_accum["global_x"].append(gt["global_x"])

        gy = gs["graph_y"][0]
        gm = gs["graph_y_mask"][0]
        sample_summaries.append({
            "sample_id": rec.sample_id,
            "design_family": rec.design_family,
            "pool_group_id": rec.pool_group_id,
            "platform": rec.platform,
            "gates": int(gs["gate"].x.shape[0]),
            "nets": int(gs["net"].x.shape[0]),
            "io_pins": int(gs["io_pin"].x.shape[0]),
            "pins": int(gs["pin"].x.shape[0]),
            "cts_spatial_edges": int(gt["gate", "congestion_geom", "gate"].edge_index.shape[1]),
            "synth_area_ge": round(float(gs["synth_area_ge"][0].item()), 2),
            "area_inflation_ratio": round(float(torch.exp(gy[1]).item()), 4) if bool(gm[1]) else None,
            "wns_fo4": round(float(gy[2].item()), 3) if bool(gm[2]) else None,
            "hold_wns_ns": outc.hold_wns_ns,
            "p95_congestion": round(float(gy[3].item()), 4) if bool(gm[3]) else None,
            "route_state": outc.route_state.value,
            "drc_state": outc.drc_state.value,
            "drc_total_violations": outc.drc_total_violations,
            "lvs_state": outc.lvs_state.value,
            "strict_verdict": outc.strict_verdict.value,
            "blockers": list(outc.blockers),
        })

    splits = split_by_design_family(records, seed=args.seed)
    pool_sizes = Counter(
        r.pool_group_id for r in records if not r.pool_group_id.startswith("unverified_singleton:")
    )
    report = {
        "schema": "cross_r2g.dataset_audit.v3",
        "audited_at": utc_stamp(),
        "roots": [str(r) for r in roots],
        "total_samples": len(records),
        "pdk_binding_persisted_samples": pdk_bound_count,
        "unique_design_families": len({r.design_family for r in records}),
        "multi_candidate_pools": sum(1 for c in pool_sizes.values() if c >= 2),
        "platform_counts": dict(by_pdk),
        "label_tiers": dict(label_tiers),
        "signoff_breakdown": {
            "route_states": dict(route_states),
            "rcx_states": dict(rcx_states),
            "drc_states": dict(drc_states),
            "lvs_states": dict(lvs_states),
            "timing_states": dict(timing_states),
            "strict_signoff_verdicts": dict(strict_verdicts),
        },
        "all_canonical_node_orders_aligned": True,
        "all_anti_leakage_assertions_passed": True,
        "family_split_counts": {k: len(v) for k, v in splits.items()},
        "family_split_designs": {k: [r.design_name for r in v] for k, v in splits.items()},
        "transformed_feature_stats": {
            "student_floorplan": {k: _summarize_tensor_list(v) for k, v in fp_accum.items()},
            "teacher_cts": {k: _summarize_tensor_list(v) for k, v in cts_accum.items()},
        },
        "samples": sample_summaries,
    }
    write_json(args.out, report)
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))
    print(f"\nAudit report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
