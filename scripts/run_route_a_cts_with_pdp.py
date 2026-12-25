#!/usr/bin/env python3
"""Route A Step 1b: Re-run 3_place (`cts`) GBDT + MLP with `3_5_place_dp.json` STA/DRV & Δslack targets."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_route_a_baselines import (
    HistGBDT,
    _auroc,
    _cls_metrics,
    _reg_metrics,
    _select_active_features,
    _train_mlp_fold,
)

TARGETS_REG = ("area_inflation_ratio", "delta_setup_wns_ns", "delta_hold_wns_ns")
TARGETS_CLS = ("drv_fail", "timing_fail", "drc_fail")


def _sub_metrics(y: np.ndarray, p: np.ndarray, mask: np.ndarray, task: str) -> Dict[str, Any]:
    m = mask & np.isfinite(y) & np.isfinite(p)
    if m.sum() < 5:
        return {"n": int(m.sum())}
    if task == "reg":
        return {"n": int(m.sum()), **_reg_metrics(y[m], p[m])}
    pos = int((y[m] == 1).sum())
    if pos == 0 or pos == int(m.sum()):
        return {"n": int(m.sum()), "n_pos": pos}
    return {"n": int(m.sum()), "n_pos": pos, **_cls_metrics(y[m], p[m])}


def main() -> int:
    t0 = time.monotonic()
    ddir = ROOT / "runs/route_a_stage_baselines_v1"
    lbl = pd.read_csv(ddir / "samples_labels.csv")
    cts = pd.read_csv(ddir / "features_cts.csv")
    pdp = pd.read_csv(ddir / "place_dp_features.csv")
    assert list(lbl["sample_key"]) == list(cts["sample_key"]) == list(pdp["sample_key"])

    # Strictly exclude target residual columns from model inputs!
    pdp_feat_cols = [c for c in pdp.columns if c not in ("sample_key", "delta_setup_wns_ns", "delta_hold_wns_ns")]
    cts_feat_cols = [c for c in cts.columns if c != "sample_key"]

    X_df = pd.concat([cts[cts_feat_cols], pdp[pdp_feat_cols]], axis=1)
    X_all, feat_names = _select_active_features(X_df.to_numpy(dtype=np.float64), list(X_df.columns))

    # Merge target table
    targets_df = lbl[["sample_key", "corpus", "group_id", "fold", "area_inflation_ratio", "drv_fail", "timing_fail", "drc_fail"]].copy()
    targets_df["delta_setup_wns_ns"] = pdp["delta_setup_wns_ns"]
    targets_df["delta_hold_wns_ns"] = pdp["delta_hold_wns_ns"]

    folds = targets_df["fold"].to_numpy()
    is_large = (targets_df["corpus"] == "r2g_ng45_large_v2").to_numpy()
    is_1000 = (targets_df["corpus"] == "r2g_ng45_1000_v2").to_numpy()

    out: Dict[str, Any] = {
        "schema": "cross_r2g.route_a_cts_plus_pdp_baselines.v1",
        "feature_set": "cts_graph_summary + 3_5_place_dp.json",
        "active_features": len(feat_names),
        "pdp_input_cols": pdp_feat_cols,
        "targets": {},
    }
    oof = targets_df[["sample_key", "corpus", "group_id", "fold"]].copy()

    print(f"Running cts + 3_5_place_dp (active_features={len(feat_names)}) across 5 strict folds...\n", flush=True)
    for tgt in TARGETS_REG + TARGETS_CLS:
        task = "reg" if tgt in TARGETS_REG else "cls"
        y_all = targets_df[tgt].to_numpy(dtype=np.float64)
        valid = np.isfinite(y_all)
        pred_naive = np.full(len(y_all), math.nan)
        pred_gbdt = np.full(len(y_all), math.nan)
        pred_mlp = np.full(len(y_all), math.nan)
        gain_acc = np.zeros(len(feat_names), dtype=np.float64)

        for te_f in range(5):
            va_f = (te_f + 1) % 5
            tr_m = valid & (folds != te_f) & (folds != va_f)
            va_m = valid & (folds == va_f)
            te_m = valid & (folds == te_f)
            assert set(targets_df.loc[tr_m, "group_id"]).isdisjoint(set(targets_df.loc[te_m, "group_id"]))
            assert set(targets_df.loc[va_m, "group_id"]).isdisjoint(set(targets_df.loc[te_m, "group_id"]))

            if tgt.startswith("delta_"):
                pred_naive[te_m] = 0.0  # Direct place STA pass-through (zero residual)
            else:
                pred_naive[te_m] = float(np.median(y_all[tr_m | va_m]) if task == "reg" else np.mean(y_all[tr_m | va_m]))

            gbdt = HistGBDT(
                task=task,
                n_estimators=260,
                lr=0.045,
                max_depth=4,
                min_child_hess=(3.0 if task == "reg" else 2.0),
                reg_lambda=2.5,
                colsample=0.65,
                subsample=0.85,
                max_bins=32,
                patience=35,
                seed=42 + te_f * 17,
            )
            gbdt.fit(X_all[tr_m], y_all[tr_m], X_all[va_m], y_all[va_m])
            pred_gbdt[te_m] = gbdt.predict(X_all[te_m])
            if gbdt.feat_gain is not None:
                gain_acc += gbdt.feat_gain

            pred_mlp[te_m] = _train_mlp_fold(
                X_all[tr_m], y_all[tr_m], X_all[va_m], y_all[va_m], X_all[te_m], task=task, seed=42 + te_f * 31
            )

        top_idx = np.argsort(-gain_acc)[:8]
        tot_g = float(gain_acc.sum()) or 1.0
        top_feats = [{"feature": feat_names[i], "gain_share": round(float(gain_acc[i] / tot_g), 4)} for i in top_idx if gain_acc[i] > 0]

        rec = {
            "task": task,
            "all_naive": _sub_metrics(y_all, pred_naive, valid, task),
            "all_gbdt": _sub_metrics(y_all, pred_gbdt, valid, task),
            "all_mlp": _sub_metrics(y_all, pred_mlp, valid, task),
            "large_gbdt": _sub_metrics(y_all, pred_gbdt, valid & is_large, task),
            "large_mlp": _sub_metrics(y_all, pred_mlp, valid & is_large, task),
            "c1000_gbdt": _sub_metrics(y_all, pred_gbdt, valid & is_1000, task),
            "top_features_gbdt": top_feats,
        }
        out["targets"][tgt] = rec
        oof[f"y_{tgt}"] = y_all
        oof[f"{tgt}__gbdt_pdp"] = pred_gbdt
        oof[f"{tgt}__mlp_pdp"] = pred_mlp

        if task == "reg":
            print(
                f"{tgt:22s} | ALL naive MAE={rec['all_naive']['mae']:.4f} | "
                f"GBDT MAE={rec['all_gbdt']['mae']:.4f} R2={rec['all_gbdt']['r2']:.3f} rho={rec['all_gbdt']['spearman']:.3f} | "
                f"MLP MAE={rec['all_mlp']['mae']:.4f} R2={rec['all_mlp']['r2']:.3f} rho={rec['all_mlp']['spearman']:.3f}",
                flush=True,
            )
            if "mae" in rec["large_gbdt"]:
                print(
                    f"  -> large_v2 (n={rec['large_gbdt']['n']:2d}) | GBDT MAE={rec['large_gbdt']['mae']:.4f} R2={rec['large_gbdt']['r2']:.3f} | "
                    f"MLP MAE={rec['large_mlp']['mae']:.4f} R2={rec['large_mlp']['r2']:.3f}",
                    flush=True,
                )
        else:
            print(
                f"{tgt:22s} | ALL GBDT AUROC={rec['all_gbdt']['auroc']:.3f} AP={rec['all_gbdt']['pr_auc']:.3f} | "
                f"MLP AUROC={rec['all_mlp']['auroc']:.3f} AP={rec['all_mlp']['pr_auc']:.3f}",
                flush=True,
            )
            if "auroc" in rec["large_gbdt"]:
                print(
                    f"  -> large_v2 (n={rec['large_gbdt']['n']:2d}, pos={rec['large_gbdt']['n_pos']:2d}) | "
                    f"GBDT AUROC={rec['large_gbdt']['auroc']:.3f} AP={rec['large_gbdt']['pr_auc']:.3f} | "
                    f"MLP AUROC={rec['large_mlp']['auroc']:.3f} AP={rec['large_mlp']['pr_auc']:.3f}",
                    flush=True,
                )

    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    out_p = ddir / "cts_plus_pdp_metrics.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    oof.to_csv(ddir / "oof_cts_plus_pdp.csv", index=False)
    print(f"\nDone in {out['elapsed_s']}s -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
