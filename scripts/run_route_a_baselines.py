#!/usr/bin/env python3
"""Route A Step 1: Run zero-leakage 5-fold GBDT + PyTorch MLP baselines across 4 stages.

Zero external sklearn/lightgbm dependency:
- Second-order Histogram GBDT (exact XGBoost-style gradient/hessian gain, NaN-aware default
  missing-value routing, L2 leaf regularization, column subsampling, inner-val early stopping).
- PyTorch MLP (train-fold-only median imputation + standardization + missingness indicators,
  Linear -> LayerNorm -> SiLU -> Dropout, AdamW, Huber / class-weighted BCEWithLogits, inner-val
  early stopping).
- Naive train-fold baseline & same-stage OpenROAD STA reference for `setup_wns_ns`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("floorplan", "placement", "cts", "route")
REG_TARGETS = ("setup_wns_ns", "hold_wns_ns", "area_inflation_ratio")
CLS_TARGETS = ("drv_fail", "timing_fail", "drc_fail")


# ---------- Metrics (pure NumPy) ----------

def _spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 3 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return math.nan
    rt = pd.Series(y_true).rank(method="average").to_numpy()
    rp = pd.Series(y_pred).rank(method="average").to_numpy()
    c = np.corrcoef(rt, rp)[0, 1]
    return float(c)


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else math.nan
    return {"mae": round(mae, 5), "rmse": round(rmse, 5), "r2": round(r2, 4), "spearman": round(_spearman(y_true, y_pred), 4)}


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = pd.Series(y_score).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return math.nan
    order = np.argsort(-y_score, kind="mergesort")
    yt = y_true[order]
    tp = np.cumsum(yt == 1)
    prec = tp / np.arange(1, len(yt) + 1)
    return float(np.sum(prec[yt == 1]) / n_pos)


def _cls_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((p - y_true) ** 2))
    logloss = float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
    return {
        "auroc": round(_auroc(y_true, p), 4),
        "pr_auc": round(_ap(y_true, p), 4),
        "brier": round(brier, 5),
        "logloss": round(logloss, 5),
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


# ---------- Exact Second-Order Histogram GBDT (NaN-aware) ----------

class _TreeNode:
    __slots__ = ("feat", "thresh", "nan_left", "value", "left", "right")

    def __init__(self, value: float = 0.0):
        self.feat = -1
        self.thresh = 0.0
        self.nan_left = True
        self.value = value
        self.left: _TreeNode | None = None
        self.right: _TreeNode | None = None


class HistGBDT:
    def __init__(
        self,
        task: str = "reg",
        n_estimators: int = 250,
        lr: float = 0.05,
        max_depth: int = 4,
        min_child_hess: float = 3.0,
        reg_lambda: float = 2.0,
        colsample: float = 0.7,
        subsample: float = 0.85,
        max_bins: int = 32,
        patience: int = 30,
        seed: int = 42,
    ):
        self.task = task
        self.n_estimators = n_estimators
        self.lr = lr
        self.max_depth = max_depth
        self.min_child_hess = min_child_hess
        self.reg_lambda = reg_lambda
        self.colsample = colsample
        self.subsample = subsample
        self.max_bins = max_bins
        self.patience = patience
        self.seed = seed
        self.base_score = 0.0
        self.trees: List[_TreeNode] = []
        self.feat_gain: np.ndarray | None = None

    def _build_bins(self, X: np.ndarray) -> List[np.ndarray]:
        edges: List[np.ndarray] = []
        qs = np.linspace(0, 1, self.max_bins + 1)[1:-1]
        for j in range(X.shape[1]):
            col = X[:, j]
            v = col[np.isfinite(col)]
            if v.size <= 1:
                edges.append(np.empty(0, dtype=np.float64))
            else:
                e = np.unique(np.quantile(v, qs))
                edges.append(e)
        return edges

    def _fit_node(
        self,
        X: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        idx: np.ndarray,
        depth: int,
        edges: List[np.ndarray],
        feat_subset: np.ndarray,
    ) -> _TreeNode:
        G_tot = float(g[idx].sum())
        H_tot = float(h[idx].sum())
        node = _TreeNode(value=-G_tot / (H_tot + self.reg_lambda))
        if depth >= self.max_depth or idx.size < 6 or H_tot < 2.0 * self.min_child_hess:
            return node

        base_score = (G_tot * G_tot) / (H_tot + self.reg_lambda)
        best_gain = 1e-6
        best_feat = -1
        best_thr = 0.0
        best_nan_left = True

        for f in feat_subset:
            e = edges[f]
            if e.size == 0:
                continue
            vals = X[idx, f]
            nan_m = ~np.isfinite(vals)
            G_nan = float(g[idx][nan_m].sum())
            H_nan = float(h[idx][nan_m].sum())
            valid = ~nan_m
            if valid.sum() < 2:
                continue
            vv = vals[valid]
            gv = g[idx][valid]
            hv = h[idx][valid]
            bins = np.searchsorted(e, vv, side="right")  # 0..len(e)
            nb = e.size + 1
            bg = np.bincount(bins, weights=gv, minlength=nb)
            bh = np.bincount(bins, weights=hv, minlength=nb)
            cg = np.cumsum(bg)[:-1]
            ch = np.cumsum(bh)[:-1]

            # Option A: NaN -> left
            GL_a = cg + G_nan
            HL_a = ch + H_nan
            GR_a = G_tot - GL_a
            HR_a = H_tot - HL_a
            ok_a = (HL_a >= self.min_child_hess) & (HR_a >= self.min_child_hess)
            if ok_a.any():
                gains_a = (GL_a ** 2) / (HL_a + self.reg_lambda) + (GR_a ** 2) / (HR_a + self.reg_lambda) - base_score
                gains_a = np.where(ok_a, gains_a, -np.inf)
                k = int(np.argmax(gains_a))
                if gains_a[k] > best_gain:
                    best_gain = float(gains_a[k])
                    best_feat = int(f)
                    best_thr = float(e[k])
                    best_nan_left = True

            # Option B: NaN -> right
            if nan_m.any():
                GL_b = cg
                HL_b = ch
                GR_b = G_tot - GL_b
                HR_b = H_tot - HL_b
                ok_b = (HL_b >= self.min_child_hess) & (HR_b >= self.min_child_hess)
                if ok_b.any():
                    gains_b = (GL_b ** 2) / (HL_b + self.reg_lambda) + (GR_b ** 2) / (HR_b + self.reg_lambda) - base_score
                    gains_b = np.where(ok_b, gains_b, -np.inf)
                    k = int(np.argmax(gains_b))
                    if gains_b[k] > best_gain:
                        best_gain = float(gains_b[k])
                        best_feat = int(f)
                        best_thr = float(e[k])
                        best_nan_left = False

        if best_feat < 0:
            return node

        vals = X[idx, best_feat]
        fin = np.isfinite(vals)
        go_left = (fin & (vals <= best_thr)) | ((~fin) & best_nan_left)
        li = idx[go_left]
        ri = idx[~go_left]
        if li.size == 0 or ri.size == 0:
            return node

        node.feat = best_feat
        node.thresh = best_thr
        node.nan_left = best_nan_left
        if self.feat_gain is not None:
            self.feat_gain[best_feat] += best_gain
        node.left = self._fit_node(X, g, h, li, depth + 1, edges, feat_subset)
        node.right = self._fit_node(X, g, h, ri, depth + 1, edges, feat_subset)
        return node

    @staticmethod
    def _pred_node(node: _TreeNode, X: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if node.feat < 0 or idx.size == 0:
            out[idx] = node.value
            return
        vals = X[idx, node.feat]
        fin = np.isfinite(vals)
        go_left = (fin & (vals <= node.thresh)) | ((~fin) & node.nan_left)
        HistGBDT._pred_node(node.left, X, idx[go_left], out)  # type: ignore[arg-type]
        HistGBDT._pred_node(node.right, X, idx[~go_left], out)  # type: ignore[arg-type]

    def _pred_tree(self, node: _TreeNode, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=np.float64)
        self._pred_node(node, X, np.arange(X.shape[0]), out)
        return out

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray) -> "HistGBDT":
        rng = np.random.default_rng(self.seed)
        n, p = X_tr.shape
        self.feat_gain = np.zeros(p, dtype=np.float64)
        edges = self._build_bins(X_tr)

        if self.task == "reg":
            self.base_score = float(np.mean(y_tr))
        else:
            pr = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
            self.base_score = math.log(pr / (1.0 - pr))

        pred_tr = np.full(n, self.base_score, dtype=np.float64)
        pred_va = np.full(X_va.shape[0], self.base_score, dtype=np.float64)
        best_val = math.inf
        best_round = 0
        no_imp = 0
        n_sub = max(2, int(round(self.subsample * n)))
        n_col = max(2, int(round(self.colsample * p)))
        self.trees = []

        for t in range(self.n_estimators):
            if self.task == "reg":
                g = pred_tr - y_tr
                h = np.ones(n, dtype=np.float64)
            else:
                prob = _sigmoid(pred_tr)
                g = prob - y_tr
                h = np.maximum(prob * (1.0 - prob), 1e-5)

            idx = rng.choice(n, size=n_sub, replace=False)
            fsub = rng.choice(p, size=n_col, replace=False)
            tree = self._fit_node(X_tr, g, h, idx, 0, edges, fsub)
            self.trees.append(tree)
            pred_tr += self.lr * self._pred_tree(tree, X_tr)
            pred_va += self.lr * self._pred_tree(tree, X_va)

            if self.task == "reg":
                vl = float(np.mean((pred_va - y_va) ** 2))
            else:
                pv = np.clip(_sigmoid(pred_va), 1e-6, 1.0 - 1e-6)
                vl = float(-np.mean(y_va * np.log(pv) + (1.0 - y_va) * np.log(1.0 - pv)))

            if vl < best_val - 1e-6:
                best_val = vl
                best_round = t + 1
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= self.patience:
                    break

        self.trees = self.trees[:max(1, best_round)]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = np.full(X.shape[0], self.base_score, dtype=np.float64)
        for tr in self.trees:
            raw += self.lr * self._pred_tree(tr, X)
        return raw if self.task == "reg" else _sigmoid(raw)


# ---------- PyTorch MLP (strict train-fold imputation & scaling) ----------

def _prep_mlp(
    X_tr: np.ndarray, X_va: np.ndarray, X_te: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = X_tr.shape[1]
    med = np.zeros(p, dtype=np.float64)
    has_nan_col = np.isnan(X_tr).any(axis=0)
    for j in range(p):
        col = X_tr[:, j]
        fin = np.isfinite(col)
        med[j] = float(np.median(col[fin])) if fin.any() else 0.0

    def tf(X: np.ndarray) -> np.ndarray:
        Xc = X.copy()
        ind = (~np.isfinite(Xc[:, has_nan_col])).astype(np.float32) if has_nan_col.any() else None
        for j in range(p):
            bad = ~np.isfinite(Xc[:, j])
            if bad.any():
                Xc[bad, j] = med[j]
        return np.hstack([Xc, ind]) if ind is not None else Xc

    A, B, C = tf(X_tr), tf(X_va), tf(X_te)
    # Signed log1p compression for heavy-tailed counts/areas before z-score
    mu = np.mean(A, axis=0)
    sd = np.std(A, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    A = np.clip((A - mu) / sd, -8.0, 8.0).astype(np.float32)
    B = np.clip((B - mu) / sd, -8.0, 8.0).astype(np.float32)
    C = np.clip((C - mu) / sd, -8.0, 8.0).astype(np.float32)
    return A, B, C


def _train_mlp_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    task: str,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    np.random.seed(seed)
    A, B, C = _prep_mlp(X_tr, X_va, X_te)
    d = A.shape[1]
    model = nn.Sequential(
        nn.Linear(d, 128),
        nn.LayerNorm(128),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(128, 64),
        nn.LayerNorm(64),
        nn.SiLU(),
        nn.Dropout(0.20),
        nn.Linear(64, 1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)

    if task == "reg":
        ymu = float(np.mean(y_tr))
        ysd = float(np.std(y_tr))
        if ysd < 1e-8:
            ysd = 1.0
        yt_t = torch.tensor((y_tr - ymu) / ysd, dtype=torch.float32)
        yv_t = torch.tensor((y_va - ymu) / ysd, dtype=torch.float32)
        loss_fn: nn.Module = nn.HuberLoss(delta=1.5)
    else:
        pos_cnt = max(1.0, float(y_tr.sum()))
        neg_cnt = max(1.0, float((1.0 - y_tr).sum()))
        pos_w = torch.tensor([min(10.0, math.sqrt(neg_cnt / pos_cnt))], dtype=torch.float32)
        yt_t = torch.tensor(y_tr, dtype=torch.float32)
        yv_t = torch.tensor(y_va, dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        loss_eval = nn.BCEWithLogitsLoss()

    Xt = torch.tensor(A, dtype=torch.float32)
    Xv = torch.tensor(B, dtype=torch.float32)
    Xte = torch.tensor(C, dtype=torch.float32)

    best_vl = math.inf
    best_state = None
    no_imp = 0
    n = Xt.shape[0]
    bs = 64

    for ep in range(180):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            bidx = perm[i : i + bs]
            opt.zero_grad()
            pred = model(Xt[bidx]).squeeze(-1)
            loss = loss_fn(pred, yt_t[bidx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            vp = model(Xv).squeeze(-1)
            vl = float((loss_fn(vp, yv_t) if task == "reg" else loss_eval(vp, yv_t)).item())
        if vl < best_vl - 1e-5:
            best_vl = vl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 25:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tp = model(Xte).squeeze(-1).numpy().astype(np.float64)
    return (tp * ysd + ymu) if task == "reg" else _sigmoid(tp)


def _select_active_features(X: np.ndarray, feat_names: List[str]) -> Tuple[np.ndarray, List[str]]:
    keep = []
    for j in range(X.shape[1]):
        col = X[:, j]
        fin = np.isfinite(col)
        if fin.sum() < 10:
            continue
        if np.std(col[fin]) < 1e-12:
            continue
        keep.append(j)
    return X[:, keep], [feat_names[j] for j in keep]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "runs/route_a_stage_baselines_v1")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.monotonic()
    ddir = args.data_dir.resolve()
    labels_df = pd.read_csv(ddir / "samples_labels.csv")
    folds = labels_df["fold"].to_numpy()
    assert sorted(set(folds.tolist())) == list(range(args.n_folds))

    results: Dict[str, Any] = {
        "schema": "cross_r2g.route_a_stage_baselines.v1",
        "n_folds": args.n_folds,
        "seed": args.seed,
        "total_samples": int(len(labels_df)),
        "models": ["naive", "gbdt", "mlp"],
        "stages": {},
        "summary_table": [],
    }

    oof_rows = labels_df[["sample_key", "corpus", "group_id", "fold"]].copy()
    for tgt in REG_TARGETS + CLS_TARGETS:
        oof_rows[f"y_{tgt}"] = labels_df[tgt]

    for st in STAGES:
        fdf = pd.read_csv(ddir / f"features_{st}.csv")
        assert list(fdf["sample_key"]) == list(labels_df["sample_key"])
        raw_cols = [c for c in fdf.columns if c != "sample_key"]
        X_all, feat_names = _select_active_features(fdf[raw_cols].to_numpy(dtype=np.float64), raw_cols)
        print(f"\n=== Stage: {st} (active_features={len(feat_names)}/{len(raw_cols)}) ===", flush=True)
        results["stages"][st] = {"active_features": len(feat_names), "targets": {}}

        for tgt in REG_TARGETS + CLS_TARGETS:
            task = "reg" if tgt in REG_TARGETS else "cls"
            y_all = labels_df[tgt].to_numpy(dtype=np.float64)
            valid = np.isfinite(y_all)
            n_val = int(valid.sum())
            n_pos = int((y_all[valid] == 1.0).sum()) if task == "cls" else None

            pred_naive = np.full(len(labels_df), math.nan)
            pred_gbdt = np.full(len(labels_df), math.nan)
            pred_mlp = np.full(len(labels_df), math.nan)
            gain_acc = np.zeros(len(feat_names), dtype=np.float64)

            for te_f in range(args.n_folds):
                va_f = (te_f + 1) % args.n_folds
                tr_m = valid & (folds != te_f) & (folds != va_f)
                va_m = valid & (folds == va_f)
                te_m = valid & (folds == te_f)
                # Double-check zero group overlap
                assert set(labels_df.loc[tr_m, "group_id"]).isdisjoint(set(labels_df.loc[te_m, "group_id"]))
                assert set(labels_df.loc[va_m, "group_id"]).isdisjoint(set(labels_df.loc[te_m, "group_id"]))

                # Fit naive baseline on train+val (folds != te_f)
                tv_m = tr_m | va_m
                pred_naive[te_m] = float(np.median(y_all[tv_m]) if task == "reg" else np.mean(y_all[tv_m]))

                # GBDT (early stop strictly on va_m)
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
                    seed=args.seed + te_f * 17,
                )
                gbdt.fit(X_all[tr_m], y_all[tr_m], X_all[va_m], y_all[va_m])
                pred_gbdt[te_m] = gbdt.predict(X_all[te_m])
                if gbdt.feat_gain is not None:
                    gain_acc += gbdt.feat_gain

                # MLP (early stop & scaling strictly on tr_m / va_m)
                pred_mlp[te_m] = _train_mlp_fold(
                    X_all[tr_m], y_all[tr_m], X_all[va_m], y_all[va_m], X_all[te_m], task=task, seed=args.seed + te_f * 31
                )

            yt = y_all[valid]
            if task == "reg":
                m_naive = _reg_metrics(yt, pred_naive[valid])
                m_gbdt = _reg_metrics(yt, pred_gbdt[valid])
                m_mlp = _reg_metrics(yt, pred_mlp[valid])
            else:
                m_naive = _cls_metrics(yt, pred_naive[valid])
                m_gbdt = _cls_metrics(yt, pred_gbdt[valid])
                m_mlp = _cls_metrics(yt, pred_mlp[valid])

            # Same-stage OpenROAD STA reference for setup_wns_ns ONLY
            sta_ref = None
            if tgt == "setup_wns_ns":
                ref_col = "ref_floorplan_setup_ws" if st in ("floorplan", "placement") else "ref_place_setup_ws"
                rv = labels_df[ref_col].to_numpy(dtype=np.float64)
                rm = valid & np.isfinite(rv)
                if rm.sum() > 20:
                    sta_ref = {"ref_col": ref_col, "n": int(rm.sum()), **_reg_metrics(y_all[rm], rv[rm])}

            top_idx = np.argsort(-gain_acc)[:8]
            tot_g = float(gain_acc.sum()) or 1.0
            top_feats = [{"feature": feat_names[i], "gain_share": round(float(gain_acc[i] / tot_g), 4)} for i in top_idx if gain_acc[i] > 0]

            rec = {
                "task": task,
                "n_valid": n_val,
                "n_pos": n_pos,
                "base_rate": round(float(n_pos / n_val), 4) if n_pos is not None else None,
                "naive": m_naive,
                "gbdt": m_gbdt,
                "mlp": m_mlp,
                "same_stage_sta_ref": sta_ref,
                "top_features_gbdt": top_feats,
            }
            results["stages"][st]["targets"][tgt] = rec
            oof_rows[f"{st}__{tgt}__gbdt"] = pred_gbdt
            oof_rows[f"{st}__{tgt}__mlp"] = pred_mlp

            if task == "reg":
                print(
                    f"  {tgt:22s} | n={n_val:4d} | naive MAE={m_naive['mae']:.3f} | "
                    f"GBDT MAE={m_gbdt['mae']:.3f} R2={m_gbdt['r2']:.3f} rho={m_gbdt['spearman']:.3f} | "
                    f"MLP MAE={m_mlp['mae']:.3f} R2={m_mlp['r2']:.3f} rho={m_mlp['spearman']:.3f}",
                    flush=True,
                )
                results["summary_table"].append({
                    "stage": st, "target": tgt, "task": task, "n_valid": n_val,
                    "gbdt_mae": m_gbdt["mae"], "gbdt_r2": m_gbdt["r2"], "gbdt_rho": m_gbdt["spearman"],
                    "mlp_mae": m_mlp["mae"], "mlp_r2": m_mlp["r2"], "mlp_rho": m_mlp["spearman"],
                    "naive_mae": m_naive["mae"],
                })
            else:
                print(
                    f"  {tgt:22s} | n={n_val:4d} (pos={n_pos:3d}, {100*n_pos/n_val:.1f}%) | "
                    f"GBDT AUROC={m_gbdt['auroc']:.3f} AP={m_gbdt['pr_auc']:.3f} Brier={m_gbdt['brier']:.4f} | "
                    f"MLP AUROC={m_mlp['auroc']:.3f} AP={m_mlp['pr_auc']:.3f} Brier={m_mlp['brier']:.4f}",
                    flush=True,
                )
                results["summary_table"].append({
                    "stage": st, "target": tgt, "task": task, "n_valid": n_val, "n_pos": n_pos,
                    "gbdt_auroc": m_gbdt["auroc"], "gbdt_ap": m_gbdt["pr_auc"], "gbdt_brier": m_gbdt["brier"],
                    "mlp_auroc": m_mlp["auroc"], "mlp_ap": m_mlp["pr_auc"], "mlp_brier": m_mlp["brier"],
                    "naive_brier": m_naive["brier"],
                })

    results["elapsed_s"] = round(time.monotonic() - t0, 2)
    (ddir / "baseline_metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    oof_rows.to_csv(ddir / "oof_predictions.csv", index=False)
    print(f"\nDone in {results['elapsed_s']}s -> {ddir / 'baseline_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
