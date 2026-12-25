#!/usr/bin/env python3
"""Route A Step 1c: 5-fold zero-leakage evaluation of the repo's ACTUAL HeteroGNN on `cts` (3_place).

Uses the exact CrossR2G architecture:
- `CrossPDKTensorTransform` (`expected_stage='cts'`, `include_spatial_edges=True`, `allow_unlabeled=True`)
- `CrossPDKHeteroBackbone` (`MeanMaxEdgeMPConv` + `ResidualFiLMLayer` + Jumping Knowledge)
- `AttentiveExtremalGraphPool` (attention-weighted mean + extremal max pooling over gate/net/pin)

Evaluates TWO clean variants on the exact same 5 strict family-grouped folds as GBDT/MLP:
1. `graph_only`: Pure `cts` (`3_place`) heterograph input (apples-to-apples vs GBDT graph-summary)
2. `graph_plus_pdp`: Same HeteroGNN readout fused with train-fold-standardized `3_5_place_dp.json`
   STA/DRV/wirelength/displacement vector (apples-to-apples vs GBDT + `3_5_place_dp.json`)

Multi-task heads predict all 6 targets simultaneously:
- Regression (Huber): `area_inflation_ratio`, `delta_setup_wns_ns`, `delta_hold_wns_ns`
- Classification (weighted BCEWithLogits): `drv_fail`, `timing_fail`, `drc_fail` (110 DRC timeouts masked!)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Batch, HeteroData

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cross_r2g.models.hetero_backbone import CrossPDKHeteroBackbone
from cross_r2g.models.teacher_student import AttentiveExtremalGraphPool
from cross_r2g.pdk.extractor import discover_orfs_platform_collateral, extract_pdk_anchor_from_collateral
from cross_r2g.pdk.tensor_transform import CrossPDKTensorTransform, TRANSFORMED_GLOBAL_DIM
from run_route_a_baselines import _cls_metrics, _reg_metrics, _sigmoid

REG_TARGETS = ("area_inflation_ratio", "delta_setup_wns_ns", "delta_hold_wns_ns")
CLS_TARGETS = ("drv_fail", "timing_fail", "drc_fail")
ALL_TARGETS = REG_TARGETS + CLS_TARGETS


class RouteAGraphPredictor(nn.Module):
    """Wraps the repo's exact `CrossPDKHeteroBackbone` + `AttentiveExtremalGraphPool`."""

    def __init__(self, *, hidden_dim: int = 64, num_layers: int = 3, dropout: float = 0.15, pdp_dim: int = 0) -> None:
        super().__init__()
        self.pdp_dim = pdp_dim
        self.backbone = CrossPDKHeteroBackbone(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            include_spatial_edges=True,
            use_film=True,
            image_in_channels=0,
        )
        self.pool = AttentiveExtremalGraphPool(hidden_dim, node_types=("gate", "net", "pin"))
        in_dim = self.pool.out_dim + TRANSFORMED_GLOBAL_DIM + 6 + pdp_dim
        self.head = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, len(ALL_TARGETS)),
        )

    def forward(self, batch: HeteroData, pdp_x: torch.Tensor | None = None) -> torch.Tensor:
        h_dict, b_dict = self.backbone(batch)
        bsz = batch["global_x"].shape[0]
        pooled = self.pool(h_dict, b_dict, batch_size=bsz)
        parts = [pooled, batch["global_x"], batch["z_pdk"]]
        if self.pdp_dim > 0:
            assert pdp_x is not None
            parts.append(pdp_x)
        return self.head(torch.cat(parts, dim=-1))  # [B, 6]


def _transform_one(args: Tuple[str, str, str]) -> Tuple[int, str, HeteroData]:
    idx, sample_key, pt_path = args
    # Build anchor lazily once per worker via global cache
    global _WORKER_TRANSFORM
    if _WORKER_TRANSFORM is None:
        col = discover_orfs_platform_collateral(
            "/data1/zhangdy/Tools/r2g-env/OpenROAD-flow-scripts/flow/platforms", "nangate45"
        )
        anchor = extract_pdk_anchor_from_collateral(
            "nangate45", col["liberty"], col["tech_lef"], set_rc_path=col["set_rc"]
        )
        _WORKER_TRANSFORM = CrossPDKTensorTransform(
            anchor, expected_stage="cts", include_spatial_edges=True, allow_unlabeled=True
        )
    raw = torch.load(pt_path, map_location="cpu", weights_only=False)
    g = _WORKER_TRANSFORM(raw)
    # Strip any unused/label tensors or metadata strings to keep RAM tiny & batching fast
    clean = HeteroData()
    clean["global_x"] = g["global_x"].clone()
    clean["z_pdk"] = g["z_pdk"].clone()
    for nt in ("gate", "net", "io_pin", "pin"):
        clean[nt].x = g[nt].x.clone()
    for et in g.edge_types:
        if et in _WORKER_TRANSFORM_EDGE_TYPES:
            clean[et].edge_index = g[et].edge_index.clone()
            clean[et].edge_attr = g[et].edge_attr.clone()
    return idx, sample_key, clean


_WORKER_TRANSFORM = None
_WORKER_TRANSFORM_EDGE_TYPES = {
    ("gate", "has", "pin"),
    ("pin", "rev_has", "gate"),
    ("pin", "connects_to", "net"),
    ("net", "rev_connects_to", "pin"),
    ("io_pin", "connects_to", "net"),
    ("net", "rev_connects_to_io", "io_pin"),
    ("gate", "congestion_geom", "gate"),
}


def _prep_pdp_fold(
    X: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = X.shape[1]
    med = np.zeros(p, dtype=np.float64)
    for j in range(p):
        fin = np.isfinite(X[tr_idx, j])
        med[j] = float(np.median(X[tr_idx, j][fin])) if fin.any() else 0.0

    def fill(sub: np.ndarray) -> np.ndarray:
        c = sub.copy()
        for j in range(p):
            bad = ~np.isfinite(c[:, j])
            if bad.any():
                c[bad, j] = med[j]
        return c

    A, B, C = fill(X[tr_idx]), fill(X[va_idx]), fill(X[te_idx])
    mu = np.mean(A, axis=0)
    sd = np.std(A, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (
        np.clip((A - mu) / sd, -8.0, 8.0).astype(np.float32),
        np.clip((B - mu) / sd, -8.0, 8.0).astype(np.float32),
        np.clip((C - mu) / sd, -8.0, 8.0).astype(np.float32),
    )


def _train_one_fold(args: Dict[str, Any]) -> Dict[str, Any]:
    te_f: int = args["fold"]
    variant: str = args["variant"]
    cache_path: Path = args["cache_path"]
    y_mat: np.ndarray = args["y_mat"]
    folds: np.ndarray = args["folds"]
    pdp_X: np.ndarray = args["pdp_X"]
    epochs: int = args["epochs"]
    batch_size: int = args["batch_size"]
    hidden_dim: int = args["hidden_dim"]
    num_layers: int = args["num_layers"]
    lr: float = args["lr"]
    threads: int = args["threads"]
    seed: int = args["seed"]

    torch.set_num_threads(threads)
    torch.manual_seed(seed + te_f * 101)
    np.random.seed(seed + te_f * 101)

    t0 = time.monotonic()
    graphs: List[HeteroData] = torch.load(cache_path, map_location="cpu", weights_only=False)

    va_f = (te_f + 1) % 5
    tr_idx = np.where((folds != te_f) & (folds != va_f))[0]
    va_idx = np.where(folds == va_f)[0]
    te_idx = np.where(folds == te_f)[0]

    use_pdp = variant == "graph_plus_pdp"
    if use_pdp:
        p_tr, p_va, p_te = _prep_pdp_fold(pdp_X, tr_idx, va_idx, te_idx)
        p_tr_map = {int(tr_idx[i]): p_tr[i] for i in range(len(tr_idx))}
        p_va_map = {int(va_idx[i]): p_va[i] for i in range(len(va_idx))}
        p_te_map = {int(te_idx[i]): p_te[i] for i in range(len(te_idx))}
        pdp_dim = pdp_X.shape[1]
    else:
        pdp_dim = 0

    # Regression standardization strictly on train fold
    y_mu = np.zeros(len(REG_TARGETS), dtype=np.float32)
    y_sd = np.ones(len(REG_TARGETS), dtype=np.float32)
    for k in range(len(REG_TARGETS)):
        v = y_mat[tr_idx, k]
        fin = np.isfinite(v)
        y_mu[k] = float(np.mean(v[fin]))
        sd = float(np.std(v[fin]))
        y_sd[k] = sd if sd > 1e-6 else 1.0

    # Positive class weights (mild sqrt balancing to preserve probability calibration)
    pos_w = []
    for k in range(len(REG_TARGETS), len(ALL_TARGETS)):
        v = y_mat[tr_idx, k]
        fin = np.isfinite(v)
        pc = max(1.0, float((v[fin] == 1.0).sum()))
        nc = max(1.0, float((v[fin] == 0.0).sum()))
        pos_w.append(min(6.0, math.sqrt(nc / pc)))

    model = RouteAGraphPredictor(hidden_dim=hidden_dim, num_layers=num_layers, dropout=0.15, pdp_dim=pdp_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    def make_batch(idxs: List[int], pmap: Dict[int, np.ndarray] | None) -> Tuple[HeteroData, torch.Tensor | None]:
        b = Batch.from_data_list([graphs[i] for i in idxs])
        px = torch.tensor(np.stack([pmap[i] for i in idxs]), dtype=torch.float32) if pmap is not None else None
        return b, px

    def compute_loss(preds: torch.Tensor, idxs: List[int], weighted: bool = True) -> torch.Tensor:
        ys = y_mat[idxs]
        total = preds.new_zeros(())
        for k in range(len(REG_TARGETS)):
            col = ys[:, k]
            fin = np.isfinite(col)
            if not fin.any():
                continue
            yt = torch.tensor((col[fin] - y_mu[k]) / y_sd[k], dtype=torch.float32)
            pr = preds[torch.tensor(fin, dtype=torch.bool), k]
            total = total + 0.6 * F.huber_loss(pr, yt, delta=1.5)
        for ci, k in enumerate(range(len(REG_TARGETS), len(ALL_TARGETS))):
            col = ys[:, k]
            fin = np.isfinite(col)
            if not fin.any():
                continue
            yt = torch.tensor(col[fin], dtype=torch.float32)
            pr = preds[torch.tensor(fin, dtype=torch.bool), k]
            pw = torch.tensor([pos_w[ci]], dtype=torch.float32) if weighted else None
            total = total + 1.0 * F.binary_cross_entropy_with_logits(pr, yt, pos_weight=pw)
        return total

    def predict_indices(idxs: np.ndarray, pmap: Dict[int, np.ndarray] | None) -> np.ndarray:
        model.eval()
        out_arr = np.zeros((len(idxs), len(ALL_TARGETS)), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(idxs), batch_size * 2):
                chunk = idxs[s : s + batch_size * 2].tolist()
                b, px = make_batch(chunk, pmap)
                pr = model(b, px).numpy().astype(np.float64)
                out_arr[s : s + len(chunk)] = pr
        for k in range(len(REG_TARGETS)):
            out_arr[:, k] = out_arr[:, k] * y_sd[k] + y_mu[k]
        for k in range(len(REG_TARGETS), len(ALL_TARGETS)):
            out_arr[:, k] = _sigmoid(out_arr[:, k])
        return out_arr

    # Group mini-batches loosely by gate count to reduce padding/stragglers? PyG concatenates graphs directly!
    rng = np.random.default_rng(seed + te_f * 101)
    best_vl = math.inf
    best_ep = 0
    best_state = None
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), batch_size):
            chunk = perm[s : s + batch_size].tolist()
            b, px = make_batch(chunk, p_tr_map if use_pdp else None)
            opt.zero_grad()
            pr = model(b, px)
            loss = compute_loss(pr, chunk, weighted=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        vloss_sum = 0.0
        vcnt = 0
        with torch.no_grad():
            for s in range(0, len(va_idx), batch_size * 2):
                chunk = va_idx[s : s + batch_size * 2].tolist()
                b, px = make_batch(chunk, p_va_map if use_pdp else None)
                pr = model(b, px)
                vloss_sum += float(compute_loss(pr, chunk, weighted=False).item()) * len(chunk)
                vcnt += len(chunk)
        vl = vloss_sum / max(vcnt, 1)
        if vl < best_vl - 1e-4:
            best_vl = vl
            best_ep = ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 14:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    te_preds = predict_indices(te_idx, p_te_map if use_pdp else None)
    wall = round(time.monotonic() - t0, 1)
    print(f"  [{variant:14s} fold={te_f}] best_ep={best_ep:2d}/{epochs} val_loss={best_vl:.4f} wall={wall}s", flush=True)
    return {"fold": te_f, "te_idx": te_idx.tolist(), "te_preds": te_preds.tolist(), "best_ep": best_ep, "wall_s": wall}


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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "runs/route_a_stage_baselines_v1")
    ap.add_argument("--cache-path", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads-per-fold", type=int, default=6)
    ap.add_argument("--prep-workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.monotonic()
    ddir = args.data_dir.resolve()
    lbl = pd.read_csv(ddir / "samples_labels.csv")
    pdp = pd.read_csv(ddir / "place_dp_features.csv")
    assert list(lbl["sample_key"]) == list(pdp["sample_key"])

    # 1. Transform & cache all 1,091 cts graphs ONCE (zero label leakage!)
    cache_p = args.cache_path.resolve()
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    if not cache_p.is_file():
        print(f"Transforming {len(lbl)} cts (3_place) heterographs via CrossPDKTensorTransform...", flush=True)
        jobs = [
            (
                i,
                r["sample_key"],
                str(ROOT / "data/raw" / r["corpus"] / "samples" / r["case_id"] / "cutoff/generated/stages/cts/heterograph.pt"),
            )
            for i, r in lbl.iterrows()
        ]
        graphs: List[HeteroData | None] = [None] * len(lbl)
        with ProcessPoolExecutor(max_workers=args.prep_workers) as pool:
            for idx, sk, g in pool.map(_transform_one, jobs, chunksize=8):
                assert sk == lbl.iloc[idx]["sample_key"]
                graphs[idx] = g
        torch.save(graphs, cache_p)
        mb = cache_p.stat().st_size / (1024 * 1024)
        print(f"Cached {len(graphs)} transformed graphs -> {cache_p} ({mb:.1f} MiB) in {time.monotonic()-t0:.1f}s", flush=True)
    else:
        print(f"Reusing cached transformed graphs: {cache_p}", flush=True)

    # 2. Prepare targets & strict fold indices
    y_df = pd.DataFrame({
        "area_inflation_ratio": lbl["area_inflation_ratio"],
        "delta_setup_wns_ns": pdp["delta_setup_wns_ns"],
        "delta_hold_wns_ns": pdp["delta_hold_wns_ns"],
        "drv_fail": lbl["drv_fail"],
        "timing_fail": lbl["timing_fail"],
        "drc_fail": lbl["drc_fail"],
    })
    y_mat = y_df[list(ALL_TARGETS)].to_numpy(dtype=np.float64)
    folds = lbl["fold"].to_numpy()
    pdp_cols = [c for c in pdp.columns if c not in ("sample_key", "delta_setup_wns_ns", "delta_hold_wns_ns")]
    pdp_X = pdp[pdp_cols].to_numpy(dtype=np.float64)
    is_large = (lbl["corpus"] == "r2g_ng45_large_v2").to_numpy()
    is_1000 = (lbl["corpus"] == "r2g_ng45_1000_v2").to_numpy()

    out: Dict[str, Any] = {
        "schema": "cross_r2g.route_a_heterognn_cts.v1",
        "backbone": "CrossPDKHeteroBackbone (MeanMaxEdgeMPConv + ResidualFiLMLayer + JK + AttentiveExtremalGraphPool)",
        "stage": "cts (post-3_place)",
        "hyperparams": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "lr": args.lr,
            "seed": args.seed,
        },
        "pdp_input_cols": pdp_cols,
        "variants": {},
    }
    oof = lbl[["sample_key", "corpus", "group_id", "fold"]].copy()
    for tgt in ALL_TARGETS:
        oof[f"y_{tgt}"] = y_df[tgt]

    for variant in ("graph_only", "graph_plus_pdp"):
        print(f"\n=== Training HeteroGNN ({variant}) — 5 folds in parallel ===", flush=True)
        fold_jobs = [
            {
                "fold": f,
                "variant": variant,
                "cache_path": cache_p,
                "y_mat": y_mat,
                "folds": folds,
                "pdp_X": pdp_X,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "lr": args.lr,
                "threads": args.threads_per_fold,
                "seed": args.seed,
            }
            for f in range(5)
        ]
        pred_mat = np.full_like(y_mat, math.nan)
        fold_meta = []
        with ProcessPoolExecutor(max_workers=5) as pool:
            for res in pool.map(_train_one_fold, fold_jobs):
                idxs = np.array(res["te_idx"], dtype=int)
                pred_mat[idxs] = np.array(res["te_preds"], dtype=np.float64)
                fold_meta.append({"fold": res["fold"], "best_ep": res["best_ep"], "wall_s": res["wall_s"]})

        vrec: Dict[str, Any] = {"fold_meta": fold_meta, "targets": {}}
        for k, tgt in enumerate(ALL_TARGETS):
            task = "reg" if tgt in REG_TARGETS else "cls"
            yv = y_mat[:, k]
            pv = pred_mat[:, k]
            valid = np.isfinite(yv)
            rec = {
                "task": task,
                "all": _sub_metrics(yv, pv, valid, task),
                "large_v2": _sub_metrics(yv, pv, valid & is_large, task),
                "c1000": _sub_metrics(yv, pv, valid & is_1000, task),
            }
            vrec["targets"][tgt] = rec
            oof[f"{variant}__{tgt}"] = pv
            if task == "reg":
                print(
                    f"  {tgt:22s} | ALL MAE={rec['all']['mae']:.4f} R2={rec['all']['r2']:.3f} rho={rec['all']['spearman']:.3f}",
                    flush=True,
                )
            else:
                la = rec["large_v2"].get("auroc", math.nan)
                lap = rec["large_v2"].get("pr_auc", math.nan)
                print(
                    f"  {tgt:22s} | ALL AUROC={rec['all']['auroc']:.3f} AP={rec['all']['pr_auc']:.3f} Brier={rec['all']['brier']:.4f} | "
                    f"large_v2 AUROC={la:.3f} AP={lap:.3f}",
                    flush=True,
                )
        out["variants"][variant] = vrec

    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    out_p = ddir / "heterognn_cts_metrics.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    oof.to_csv(ddir / "oof_heterognn_cts.csv", index=False)
    print(f"\nDone in {out['elapsed_s']}s -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
