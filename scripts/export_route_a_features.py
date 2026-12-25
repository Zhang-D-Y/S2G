#!/usr/bin/env python3
"""Route A Step 1: Export cutoff-clean 4-stage tabular features & strict family-grouped splits.

Reads ONLY the two frozen Nangate45 corpora:
- data/raw/r2g_ng45_1000_v2 (1,000 samples)
- data/raw/r2g_ng45_large_v2 (91 samples)

Strict anti-leakage guarantees:
1. Never reads node `y`, `y_valid_mask`, edge `edge_y`, `edge_y_mask`, or `supervision` edges.
2. Drops platform-coupled IDs/constants: `dbu_per_um`, `v_nom`, `cell_type_id`, `orientation_id`,
   `clock_domain_id`, `pin_layer_id`, `pin_type_id`, `cell_leakage_power`, `graph_id`.
3. Computes statistics strictly over finite / `*_valid == 1` masked entries, recording explicit
   valid fractions so missing early-stage physical features are never confused with physical 0.
4. Assigns `group_id` via connected components over (`family`, `design_sha256`, `source_fingerprint`)
   and builds a deterministic stratified 5-fold Group split with zero cross-fold overlap.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
CORPORA = ("r2g_ng45_1000_v2", "r2g_ng45_large_v2")
STAGES = ("floorplan", "placement", "cts", "route")

# Explicitly dropped columns (platform-specific IDs, leakage risk, or non-portable units)
DROP_GLOBAL = {"dbu_per_um", "v_nom"}


def _col_idx(schema: List[str]) -> Dict[str, int]:
    return {name: i for i, name in enumerate(schema)}


def _safe_stats(
    vals: np.ndarray,
    prefix: str,
    valid_mask: Optional[np.ndarray] = None,
    include_sum: bool = False,
    percentiles: Tuple[int, ...] = (50, 90, 95),
    include_min: bool = False,
    include_std: bool = False,
) -> Dict[str, float]:
    n = int(vals.shape[0])
    out: Dict[str, float] = {}
    if n == 0:
        out[f"{prefix}_valid_frac"] = 0.0
        for s in ["mean", "max"] + (["sum"] if include_sum else []) + (["min"] if include_min else []) + (["std"] if include_std else []) + [f"p{p}" for p in percentiles]:
            out[f"{prefix}_{s}"] = math.nan
        return out
    finite = np.isfinite(vals)
    mask = finite if valid_mask is None else (finite & valid_mask)
    vf = float(mask.mean())
    out[f"{prefix}_valid_frac"] = vf
    v = vals[mask]
    if v.size == 0:
        for s in ["mean", "max"] + (["sum"] if include_sum else []) + (["min"] if include_min else []) + (["std"] if include_std else []) + [f"p{p}" for p in percentiles]:
            out[f"{prefix}_{s}"] = math.nan
        return out
    out[f"{prefix}_mean"] = float(np.mean(v))
    out[f"{prefix}_max"] = float(np.max(v))
    if include_sum:
        out[f"{prefix}_sum"] = float(np.sum(v))
    if include_min:
        out[f"{prefix}_min"] = float(np.min(v))
    if include_std:
        out[f"{prefix}_std"] = float(np.std(v))
    for p in percentiles:
        out[f"{prefix}_p{p}"] = float(np.percentile(v, p))
    return out


def _safe_frac(vals: np.ndarray, name: str, valid_mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    if vals.shape[0] == 0:
        return {f"{name}_frac": 0.0, f"{name}_sum": 0.0}
    finite = np.isfinite(vals)
    mask = finite if valid_mask is None else (finite & valid_mask)
    v = vals[mask]
    if v.size == 0:
        return {f"{name}_frac": math.nan, f"{name}_sum": 0.0}
    return {f"{name}_frac": float(np.mean(v > 0.5)), f"{name}_sum": float(np.sum(v > 0.5))}


def _extract_stage_features(pt_path: Path) -> Dict[str, float]:
    g = torch.load(pt_path, map_location="cpu", weights_only=False)
    feats: Dict[str, float] = {}

    # 1. Global features (strictly drop dbu_per_um, v_nom)
    gf = g.global_features.detach().cpu().numpy().reshape(-1).astype(np.float64)
    g_schema = list(g.global_feature_schema)
    for name, val in zip(g_schema, gf):
        if name in DROP_GLOBAL:
            continue
        feats[f"glob_{name}"] = float(val) if np.isfinite(val) else math.nan

    # Derived global ratios (purely from stage-visible global features)
    abc_a = feats.get("glob_abc_area", math.nan)
    die_a = feats.get("glob_die_area_um2", math.nan)
    if np.isfinite(abc_a) and np.isfinite(die_a) and die_a > 0:
        feats["glob_abc_to_die_ratio"] = abc_a / die_a
    else:
        feats["glob_abc_to_die_ratio"] = math.nan
    n_cells = feats.get("glob_num_logical_cells", math.nan)
    n_ios = feats.get("glob_num_ios", math.nan)
    if np.isfinite(n_cells) and n_cells > 0 and np.isfinite(n_ios):
        feats["glob_io_per_cell"] = n_ios / n_cells
    else:
        feats["glob_io_per_cell"] = math.nan

    # 2. Gate node features (NEVER read gate.y / gate.y_valid_mask)
    gx = g["gate"].x.detach().cpu().numpy().astype(np.float64)
    gs = _col_idx(list(g["gate"].x_schema))
    n_gate = int(gx.shape[0])
    feats["gate_count"] = float(n_gate)
    for col in ["is_sequential_cell", "is_buffer_cell", "is_inverter_cell", "is_clock_buffer_cell", "is_clock_gate_cell"]:
        feats.update(_safe_frac(gx[:, gs[col]], f"gate_{col}"))
    feats.update(_safe_stats(gx[:, gs["drive_strength"]], "gate_drive", percentiles=(50, 90)))
    feats.update(_safe_stats(gx[:, gs["cell_area_um2"]], "gate_area", include_sum=True, percentiles=(50, 90)))

    tlv = gx[:, gs["timing_level_valid"]] > 0.5
    feats.update(_safe_stats(gx[:, gs["timing_forward_level"]], "gate_fwd_lvl", tlv, percentiles=(50, 95)))
    feats.update(_safe_stats(gx[:, gs["timing_reverse_level"]], "gate_rev_lvl", tlv, percentiles=(50, 95)))

    plv = gx[:, gs["placement_valid"]] > 0.5
    feats["gate_placement_valid_frac"] = float(plv.mean()) if n_gate > 0 else 0.0
    feats.update(_safe_stats(gx[:, gs["center_x_normalized"]], "gate_cxn", plv, percentiles=(), include_std=True))
    feats.update(_safe_stats(gx[:, gs["center_y_normalized"]], "gate_cyn", plv, percentiles=(), include_std=True))

    cv = gx[:, gs["congestion_feature_valid"]] > 0.5
    feats["gate_cong_valid_frac"] = float(cv.mean()) if n_gate > 0 else 0.0
    for col, short in [
        ("congestion_pin_density", "cong_pin"),
        ("congestion_cell_density", "cong_cell"),
        ("congestion_net_density", "cong_net"),
        ("congestion_rudy", "cong_rudy"),
        ("congestion_rudy_pin", "cong_rudy_pin"),
    ]:
        feats.update(_safe_stats(gx[:, gs[col]], f"gate_{short}", cv, percentiles=(50, 95)))

    # 3. Net node features (NEVER read net.y / net.y_valid_mask)
    nx = g["net"].x.detach().cpu().numpy().astype(np.float64)
    ns = _col_idx(list(g["net"].x_schema))
    n_net = int(nx.shape[0])
    feats["net_count"] = float(n_net)
    feats.update(_safe_stats(nx[:, ns["pin_count"]], "net_pincnt", percentiles=(90, 95)))
    fo = nx[:, ns["fanout"]]
    feats.update(_safe_stats(fo, "net_fanout", percentiles=(50, 90, 95)))
    fo_fin = np.isfinite(fo)
    if fo_fin.any():
        fov = fo[fo_fin]
        feats["net_fanout_gt16_cnt"] = float(np.sum(fov > 16))
        feats["net_fanout_gt64_cnt"] = float(np.sum(fov > 64))
        feats["net_fanout_gt16_frac"] = float(np.mean(fov > 16))
    else:
        feats["net_fanout_gt16_cnt"] = 0.0
        feats["net_fanout_gt64_cnt"] = 0.0
        feats["net_fanout_gt16_frac"] = math.nan
    feats["net_macro_cnt"] = float(np.nansum(nx[:, ns["connects_macro_flag"]] > 0.5)) if n_net > 0 else 0.0
    feats["net_clock_cnt"] = float(np.nansum(nx[:, ns["is_clock_net"]] > 0.5)) if n_net > 0 else 0.0
    feats.update(_safe_stats(nx[:, ns["total_sink_cap_fF"]], "net_sink_cap", include_sum=True, percentiles=(50, 95)))

    hv = nx[:, ns["hpwl_valid"]] > 0.5
    feats["net_hpwl_valid_frac"] = float(hv.mean()) if n_net > 0 else 0.0
    feats.update(_safe_stats(nx[:, ns["hpwl_um"]], "net_hpwl", hv, include_sum=True, percentiles=(50, 95)))
    feats.update(_safe_stats(nx[:, ns["net_bbox_width_um"]], "net_bbox_w", hv, percentiles=(95,)))
    feats.update(_safe_stats(nx[:, ns["net_bbox_height_um"]], "net_bbox_h", hv, percentiles=(95,)))

    sav = nx[:, ns["stage_net_alignment_valid"]] > 0.5
    slv = nx[:, ns["stage_lineage_valid"]] > 0.5
    shv = nx[:, ns["stage_segment_hpwl_valid"]] > 0.5
    feats["net_stage_align_valid_frac"] = float(sav.mean()) if n_net > 0 else 0.0
    feats["net_stage_lineage_valid_frac"] = float(slv.mean()) if n_net > 0 else 0.0
    feats.update(_safe_stats(nx[:, ns["stage_net_count"]], "net_stage_cnt", sav, include_sum=True, percentiles=()))
    feats.update(_safe_stats(nx[:, ns["stage_inferred_backend_net_count"]], "net_inferred_cnt", sav, include_sum=True, percentiles=()))
    feats.update(_safe_frac(nx[:, ns["stage_net_split_flag"]], "net_split", slv))
    feats.update(_safe_frac(nx[:, ns["stage_net_renamed_flag"]], "net_renamed", slv))
    feats.update(_safe_frac(nx[:, ns["stage_lineage_ambiguous_flag"]], "net_ambig", slv))
    feats.update(_safe_stats(nx[:, ns["stage_net_anchor_coverage"]], "net_anchor_cov", sav, include_min=True, percentiles=()))
    feats.update(_safe_stats(nx[:, ns["stage_segment_total_hpwl_um"]], "net_seg_tot_hpwl", shv, include_sum=True, percentiles=(95,)))
    feats.update(_safe_stats(nx[:, ns["stage_segment_max_hpwl_um"]], "net_seg_max_hpwl", shv, percentiles=(95,)))

    # 4. Pin node features (NEVER read pin.y / pin.y_valid_mask)
    px = g["pin"].x.detach().cpu().numpy().astype(np.float64)
    ps = _col_idx(list(g["pin"].x_schema))
    n_pin = int(px.shape[0])
    feats["pin_count"] = float(n_pin)
    feats.update(_safe_stats(px[:, ps["pin_cap_fF"]], "pin_cap", percentiles=(50, 95)))
    feats.update(_safe_stats(px[:, ps["pin_max_transition_ns"]], "pin_max_tran", include_min=True, percentiles=(5, 50)))
    feats.update(_safe_stats(px[:, ps["pin_max_capacitance_fF"]], "pin_max_cap", include_min=True, percentiles=(5, 50)))
    # Ratio pin_cap / pin_max_capacitance where both valid and denom > 0
    pcap = px[:, ps["pin_cap_fF"]]
    pmaxc = px[:, ps["pin_max_capacitance_fF"]]
    rmask = np.isfinite(pcap) & np.isfinite(pmaxc) & (pmaxc > 1e-9)
    feats.update(_safe_stats(np.where(rmask, pcap / np.where(rmask, pmaxc, 1.0), math.nan), "pin_cap_util", rmask, percentiles=(95,)))
    feats.update(_safe_stats(px[:, ps["owner_drive_strength"]], "pin_drv", include_min=True, percentiles=(10, 50)))
    for col in ["is_clock_pin", "is_reset_pin", "is_enable_pin", "is_timing_startpoint", "is_timing_endpoint"]:
        feats.update(_safe_frac(px[:, ps[col]], f"pin_{col}"))
    ccv = px[:, ps["clock_constraint_valid"]] > 0.5
    feats.update(_safe_stats(px[:, ps["clock_period_ns"]], "pin_clk_per", ccv, include_min=True, percentiles=()))
    feats.update(_safe_stats(px[:, ps["clock_uncertainty_ns"]], "pin_clk_unc", ccv, percentiles=()))
    ptlv = px[:, ps["timing_level_valid"]] > 0.5
    feats.update(_safe_stats(px[:, ps["timing_forward_level"]], "pin_fwd_lvl", ptlv, percentiles=(95,)))
    feats.update(_safe_stats(px[:, ps["timing_reverse_level"]], "pin_rev_lvl", ptlv, percentiles=(95,)))
    feats["pin_pos_valid_frac"] = float((px[:, ps["pin_position_valid"]] > 0.5).mean()) if n_pin > 0 else 0.0

    # 5. IO pin node features (NEVER read io_pin.y / io_pin.y_valid_mask)
    ix = g["io_pin"].x.detach().cpu().numpy().astype(np.float64)
    is_ = _col_idx(list(g["io_pin"].x_schema))
    n_io = int(ix.shape[0])
    feats["io_count"] = float(n_io)
    if n_io > 0:
        feats["io_pos_valid_frac"] = float((ix[:, is_["pin_position_valid"]] > 0.5).mean())
        for col in ["is_clock_port", "is_driver_pin", "is_sink_pin", "is_timing_startpoint", "is_timing_endpoint"]:
            feats.update(_safe_frac(ix[:, is_[col]], f"io_{col}"))
        iocv = ix[:, is_["io_constraint_valid"]] > 0.5
        feats.update(_safe_stats(ix[:, is_["input_delay_ns"]], "io_in_delay", iocv, percentiles=(95,)))
        feats.update(_safe_stats(ix[:, is_["output_delay_ns"]], "io_out_delay", iocv, percentiles=(95,)))
        feats.update(_safe_stats(ix[:, is_["nearest_tap_distance_um"]], "io_tap_dist", percentiles=(95,)))
    else:
        feats["io_pos_valid_frac"] = 0.0

    # 6. Optional spatial geometry edge stats (ONLY message-passing geom edges; NEVER timing_path / rc_*)
    geom_et = ("gate", "congestion_geom", "gate")
    if geom_et in g.edge_types:
        ea = g[geom_et].edge_attr.detach().cpu().numpy().reshape(-1).astype(np.float64)
        feats["geom_edge_count"] = float(ea.shape[0])
        feats["geom_edges_per_gate"] = float(ea.shape[0]) / max(n_gate, 1)
        feats.update(_safe_stats(ea, "geom_dist_um", include_min=True, percentiles=(10, 50, 90)))
    else:
        feats["geom_edge_count"] = 0.0
        feats["geom_edges_per_gate"] = 0.0
        feats.update(_safe_stats(np.array([], dtype=np.float64), "geom_dist_um", include_min=True, percentiles=(10, 50, 90)))

    return feats


def _process_one_sample(args: Tuple[str, str]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]:
    corpus, sample_dir_s = args
    sdir = Path(sample_dir_s)
    r = json.loads((sdir / "sample_receipt.json").read_text(encoding="utf-8"))
    case = r["case"]
    out = r["outcome"]
    ppa_p = sdir / "reports" / "ppa.json"
    ppa = json.loads(ppa_p.read_text(encoding="utf-8")) if ppa_p.is_file() else {}
    ts = (ppa.get("summary") or {}).get("timing_staged") or {}
    t_sum = (ppa.get("summary") or {}).get("timing") or {}
    geom = ppa.get("geometry") or {}

    stage_feats: Dict[str, Dict[str, float]] = {}
    for st in STAGES:
        pt = sdir / "cutoff/generated/stages" / st / "heterograph.pt"
        stage_feats[st] = _extract_stage_features(pt)

    abc_area = stage_feats["floorplan"].get("glob_abc_area", math.nan)
    synth_gate_area = stage_feats["floorplan"].get("gate_area_sum", math.nan)
    routed_area = out.get("routed_stdcell_area_um2")
    area_denom = abc_area if (np.isfinite(abc_area) and abc_area > 0) else synth_gate_area
    area_infl = (
        float(routed_area) / float(area_denom)
        if (isinstance(routed_area, (int, float)) and np.isfinite(area_denom) and area_denom > 0 and routed_area > 0)
        else math.nan
    )

    drc_state = str(out.get("drc_state", "unknown"))
    drc_viols = out.get("drc_total_violations")
    if drc_state == "clean" and (drc_viols is None or drc_viols == 0):
        drc_fail: Optional[float] = 0.0
    elif drc_state == "fail" and isinstance(drc_viols, (int, float)) and drc_viols > 0:
        drc_fail = 1.0
    else:
        # timeout / unverified / inconsistent -> strictly excluded!
        drc_fail = math.nan

    drv_v = out.get("drv_violations")
    drv_fail = float(drv_v > 0) if isinstance(drv_v, (int, float)) else math.nan

    t_state = str(out.get("timing_state", "unknown"))
    if t_state == "clean":
        timing_fail = 0.0
    elif t_state == "fail":
        timing_fail = 1.0
    else:
        timing_fail = math.nan

    meta: Dict[str, Any] = {
        "sample_key": f"{corpus}:{case['id']}",
        "corpus": corpus,
        "case_id": case["id"],
        "family": str(case["family"]),
        "top": str(case["top"]),
        "design_sha256": str(case.get("design_sha256", "")),
        "source_fingerprint": str(case.get("source_fingerprint", "")),
        "run_id": str(r.get("run_id", "")),
        "strict_verdict": str(out.get("strict_verdict", "")),
        "route_state": str(out.get("route_state", "")),
        "drc_state": drc_state,
        "lvs_state": str(out.get("lvs_state", "")),
        "timing_state": t_state,
        "setup_wns_ns": float(out["setup_wns_ns"]) if isinstance(out.get("setup_wns_ns"), (int, float)) else math.nan,
        "hold_wns_ns": float(out["hold_wns_ns"]) if isinstance(out.get("hold_wns_ns"), (int, float)) else math.nan,
        "setup_tns_ns": float(out["setup_tns_ns"]) if isinstance(out.get("setup_tns_ns"), (int, float)) else math.nan,
        "hold_tns_ns": float(out["hold_tns_ns"]) if isinstance(out.get("hold_tns_ns"), (int, float)) else math.nan,
        "drv_violations": float(drv_v) if isinstance(drv_v, (int, float)) else math.nan,
        "drc_total_violations": float(drc_viols) if isinstance(drc_viols, (int, float)) else math.nan,
        "routed_stdcell_area_um2": float(routed_area) if isinstance(routed_area, (int, float)) else math.nan,
        "abc_area_um2": float(abc_area) if np.isfinite(abc_area) else math.nan,
        "area_inflation_ratio": area_infl,
        "drv_fail": drv_fail,
        "timing_fail": timing_fail,
        "drc_fail": drc_fail,
        # External staged STA reference (NOT fed into GBDT/MLP graph features!)
        "ref_floorplan_setup_ws": float(ts["floorplan_setup_ws"]) if isinstance(ts.get("floorplan_setup_ws"), (int, float)) else math.nan,
        "ref_place_setup_ws": float(ts["place_setup_ws"]) if isinstance(ts.get("place_setup_ws"), (int, float)) else math.nan,
        "ref_finish_setup_ws": float(ts["finish_setup_ws"]) if isinstance(ts.get("finish_setup_ws"), (int, float)) else math.nan,
        "ref_max_cap_viols": float(t_sum["max_cap_violations"]) if isinstance(t_sum.get("max_cap_violations"), (int, float)) else math.nan,
        "ref_max_slew_viols": float(t_sum["max_slew_violations"]) if isinstance(t_sum.get("max_slew_violations"), (int, float)) else math.nan,
        "ref_stdcell_count": float(geom["stdcell_count"]) if isinstance(geom.get("stdcell_count"), (int, float)) else math.nan,
    }
    return meta, stage_feats


def _assign_group_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """Connected-component groups over (family, design_sha256, source_fingerprint), greedy stratified."""
    parent: Dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    row_keys: List[str] = []
    for _, row in df.iterrows():
        sk = f"s:{row['sample_key']}"
        row_keys.append(sk)
        if row["family"]:
            union(sk, f"fam:{row['family']}")
        if row["design_sha256"]:
            union(sk, f"dsha:{row['design_sha256']}")
        if row["source_fingerprint"]:
            union(sk, f"sfp:{row['source_fingerprint']}")

    roots = [find(k) for k in row_keys]
    unique_roots = sorted(set(roots))
    root_to_gid = {rt: f"G{i:04d}" for i, rt in enumerate(unique_roots)}
    df = df.copy()
    df["group_id"] = [root_to_gid[rt] for rt in roots]

    # Aggregate counts per group for balanced stratified assignment
    g_rows = []
    for gid, sub in df.groupby("group_id"):
        g_rows.append({
            "group_id": gid,
            "n": len(sub),
            "n_large": int((sub["corpus"] == "r2g_ng45_large_v2").sum()),
            "n_drc": int(np.nansum(sub["drc_fail"] == 1.0)),
            "n_drv": int(np.nansum(sub["drv_fail"] == 1.0)),
            "n_tim": int(np.nansum(sub["timing_fail"] == 1.0)),
        })
    gdf = pd.DataFrame(g_rows)
    rng = np.random.default_rng(seed)
    gdf["tie"] = rng.random(len(gdf))
    # Place rarest positives & largest groups first
    gdf = gdf.sort_values(by=["n_drv", "n_tim", "n_drc", "n_large", "n", "tie"], ascending=[False, False, False, False, False, True])

    tot_n = np.zeros(n_folds)
    tot_large = np.zeros(n_folds)
    tot_drc = np.zeros(n_folds)
    tot_drv = np.zeros(n_folds)
    tot_tim = np.zeros(n_folds)

    mean_n = max(1.0, gdf["n"].sum() / n_folds)
    mean_large = max(1.0, gdf["n_large"].sum() / n_folds)
    mean_drc = max(1.0, gdf["n_drc"].sum() / n_folds)
    mean_drv = max(1.0, gdf["n_drv"].sum() / n_folds)
    mean_tim = max(1.0, gdf["n_tim"].sum() / n_folds)

    g_to_fold: Dict[str, int] = {}
    for _, gr in gdf.iterrows():
        # Minimize normalized squared imbalance cost
        costs = (
            ((tot_n + gr["n"]) / mean_n) * 0.5
            + ((tot_large + gr["n_large"]) / mean_large) * 0.8
            + ((tot_drc + gr["n_drc"]) / mean_drc) * 1.2
            + ((tot_drv + gr["n_drv"]) / mean_drv) * 2.0
            + ((tot_tim + gr["n_tim"]) / mean_tim) * 1.5
        )
        # Prefer fold with smallest normalized load on active attributes
        if gr["n_drv"] == 0 and gr["n_tim"] == 0 and gr["n_drc"] == 0 and gr["n_large"] == 0:
            f = int(np.argmin(tot_n))
        else:
            f = int(np.argmin(costs))
        g_to_fold[gr["group_id"]] = f
        tot_n[f] += gr["n"]
        tot_large[f] += gr["n_large"]
        tot_drc[f] += gr["n_drc"]
        tot_drv[f] += gr["n_drv"]
        tot_tim[f] += gr["n_tim"]

    df["fold"] = df["group_id"].map(g_to_fold).astype(int)

    # Hard zero-leakage verification assertions
    for f1 in range(n_folds):
        s1 = df[df["fold"] == f1]
        for f2 in range(f1 + 1, n_folds):
            s2 = df[df["fold"] == f2]
            assert set(s1["group_id"]).isdisjoint(set(s2["group_id"])), "group_id leakage!"
            assert set(s1["family"]).isdisjoint(set(s2["family"])), "family leakage!"
            d1 = set(s1["design_sha256"]) - {""}
            d2 = set(s2["design_sha256"]) - {""}
            assert d1.isdisjoint(d2), "design_sha256 leakage!"
            fp1 = set(s1["source_fingerprint"]) - {""}
            fp2 = set(s2["source_fingerprint"]) - {""}
            assert fp1.isdisjoint(fp2), "source_fingerprint leakage!"
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/route_a_stage_baselines_v1")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.monotonic()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[str, str]] = []
    for corpus in CORPORA:
        sdir = ROOT / "data/raw" / corpus / "samples"
        for d in sorted(p for p in sdir.iterdir() if p.is_dir()):
            if (d / "sample_receipt.json").is_file():
                jobs.append((corpus, str(d)))

    print(f"Extracting cutoff-clean 4-stage features from {len(jobs)} samples with {args.workers} workers...", flush=True)
    metas: List[Dict[str, Any]] = []
    by_stage: Dict[str, List[Dict[str, float]]] = {st: [] for st in STAGES}

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for meta, sfeats in pool.map(_process_one_sample, jobs, chunksize=8):
            metas.append(meta)
            for st in STAGES:
                by_stage[st].append(sfeats[st])

    labels_df = pd.DataFrame(metas)
    labels_df = _assign_group_folds(labels_df, n_folds=args.n_folds, seed=args.seed)
    labels_df = labels_df.sort_values("sample_key").reset_index(drop=True)

    # Reorder stage feature tables to exact same sample_key order
    orig_keys = [m["sample_key"] for m in metas]
    labels_df.to_csv(out_dir / "samples_labels.csv", index=False)

    stage_col_counts: Dict[str, int] = {}
    for st in STAGES:
        fdf = pd.DataFrame(by_stage[st])
        fdf.insert(0, "sample_key", orig_keys)
        fdf = fdf.sort_values("sample_key").reset_index(drop=True)
        assert list(fdf["sample_key"]) == list(labels_df["sample_key"])
        fdf.to_csv(out_dir / f"features_{st}.csv", index=False)
        stage_col_counts[st] = int(fdf.shape[1] - 1)

    fold_summary = {}
    for f in range(args.n_folds):
        sub = labels_df[labels_df["fold"] == f]
        fold_summary[str(f)] = {
            "n_samples": int(len(sub)),
            "n_groups": int(sub["group_id"].nunique()),
            "n_large": int((sub["corpus"] == "r2g_ng45_large_v2").sum()),
            "n_drv_pos": int((sub["drv_fail"] == 1.0).sum()),
            "n_timing_pos": int((sub["timing_fail"] == 1.0).sum()),
            "n_drc_pos": int((sub["drc_fail"] == 1.0).sum()),
            "n_drc_valid": int(sub["drc_fail"].notna().sum()),
        }

    manifest = {
        "schema": "cross_r2g.route_a_features_manifest.v1",
        "elapsed_s": round(time.monotonic() - t0, 2),
        "corpora": list(CORPORA),
        "stages": list(STAGES),
        "total_samples": int(len(labels_df)),
        "unique_families": int(labels_df["family"].nunique()),
        "unique_groups": int(labels_df["group_id"].nunique()),
        "zero_leakage_verified": True,
        "dropped_global_cols": sorted(DROP_GLOBAL),
        "feature_counts_per_stage": stage_col_counts,
        "label_counts": {
            "setup_wns_valid": int(labels_df["setup_wns_ns"].notna().sum()),
            "hold_wns_valid": int(labels_df["hold_wns_ns"].notna().sum()),
            "area_inflation_valid": int(labels_df["area_inflation_ratio"].notna().sum()),
            "drv_fail_pos": int((labels_df["drv_fail"] == 1.0).sum()),
            "drv_fail_valid": int(labels_df["drv_fail"].notna().sum()),
            "timing_fail_pos": int((labels_df["timing_fail"] == 1.0).sum()),
            "timing_fail_valid": int(labels_df["timing_fail"].notna().sum()),
            "drc_fail_pos": int((labels_df["drc_fail"] == 1.0).sum()),
            "drc_fail_valid": int(labels_df["drc_fail"].notna().sum()),
            "drc_timeout_excluded": int((labels_df["drc_state"] == "timeout").sum()),
        },
        "fold_summary": fold_summary,
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
