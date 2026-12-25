#!/usr/bin/env python3
"""Full-power GPU 5-fold trainer for CrossR2G's ACTUAL HeteroGNN (`hd=64, nl=3`) on `cts` (3_place).

Key design guarantees:
- Streams & transforms all 1,091 `cts` heterographs directly into RAM in ~40s (ZERO disk cache!).
- Uses the exact repo `CrossPDKTensorTransform(expected_stage='cts', include_spatial_edges=True)`
  + `CrossPDKHeteroBackbone(hidden_dim=64, num_layers=3, use_film=True)`
  + `AttentiveExtremalGraphPool`.
- Dynamic edge-budget batching (`max_edges_per_batch=3_000_000`) keeps peak VRAM small & respectful
  on shared GPUs while training ALL 108.5M edges with zero edge dropping.
- Strictly evaluates BOTH `graph_plus_pdp` and `graph_only` on the exact same 5 family-grouped
  zero-leakage folds as `baseline_metrics.json` & `cts_plus_pdp_metrics.json`.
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
from cross_r2g.pdk.normalizer import PDKAnchor
from cross_r2g.pdk.tensor_transform import CrossPDKTensorTransform, TRANSFORMED_GLOBAL_DIM

REG_TARGETS = ("area_inflation_ratio", "delta_setup_wns_ns", "delta_hold_wns_ns")
CLS_TARGETS = ("drv_fail", "timing_fail", "drc_fail")
ALL_TARGETS = REG_TARGETS + CLS_TARGETS

ALLOWED_EDGE_TYPES = {
    ("gate", "has", "pin"),
    ("pin", "rev_has", "gate"),
    ("pin", "connects_to", "net"),
    ("net", "rev_connects_to", "pin"),
    ("io_pin", "connects_to", "net"),
    ("net", "rev_connects_to_io", "io_pin"),
    ("gate", "congestion_geom", "gate"),
}

_WORKER_TR = None


def _transform_one(args: Tuple[int, str, str, str]) -> Tuple[int, str, HeteroData, int]:
    idx, sk, pt_path, anchor_json_path = args
    global _WORKER_TR
    if _WORKER_TR is None:
        aj = Path(anchor_json_path) if anchor_json_path else None
        if aj is not None and aj.is_file():
            anchor = PDKAnchor(**json.loads(aj.read_text(encoding="utf-8")))
        else:
            col = discover_orfs_platform_collateral(
                "/data1/zhangdy/Tools/r2g-env/OpenROAD-flow-scripts/flow/platforms", "nangate45"
            )
            anchor = extract_pdk_anchor_from_collateral(
                "nangate45", col["liberty"], col["tech_lef"], set_rc_path=col["set_rc"]
            )
        _WORKER_TR = CrossPDKTensorTransform(
            anchor, expected_stage="cts", include_spatial_edges=True, allow_unlabeled=True
        )
    raw = torch.load(pt_path, map_location="cpu", weights_only=False)
    g = _WORKER_TR(raw)
    clean = HeteroData()
    clean["global_x"] = g["global_x"].clone()
    clean["z_pdk"] = g["z_pdk"].clone()
    for nt in ("gate", "net", "io_pin", "pin"):
        clean[nt].x = g[nt].x.clone()
    n_edges = 0
    for et in g.edge_types:
        if et in ALLOWED_EDGE_TYPES:
            ei = g[et].edge_index.clone()
            clean[et].edge_index = ei
            clean[et].edge_attr = g[et].edge_attr.clone()
            n_edges += int(ei.shape[1])
    return idx, sk, clean, n_edges


# ---------- Pure NumPy/Pandas metrics ----------

def _spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 3 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return math.nan
    rt = pd.Series(y_true).rank(method="average").to_numpy()
    rp = pd.Series(y_pred).rank(method="average").to_numpy()
    return float(np.corrcoef(rt, rp)[0, 1])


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
    np_, nn_ = int(pos.sum()), int(neg.sum())
    if np_ == 0 or nn_ == 0:
        return math.nan
    ranks = pd.Series(y_score).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - np_ * (np_ + 1) / 2.0) / (np_ * nn_))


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
    ll = float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
    return {"auroc": round(_auroc(y_true, p), 4), "pr_auc": round(_ap(y_true, p), 4), "brier": round(brier, 5), "logloss": round(ll, 5)}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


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


class RouteAGraphPredictor(nn.Module):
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
        return self.head(torch.cat(parts, dim=-1))


def _make_edge_budget_batches(idxs: np.ndarray, edge_counts: np.ndarray, max_edges: int, max_graphs: int, rng: np.random.Generator, shuffle: bool) -> List[List[int]]:
    order = rng.permutation(idxs) if shuffle else idxs
    batches: List[List[int]] = []
    cur: List[int] = []
    cur_e = 0
    for gi in order.tolist():
        ge = int(edge_counts[gi])
        if cur and (cur_e + ge > max_edges or len(cur) >= max_graphs):
            batches.append(cur)
            cur = []
            cur_e = 0
        cur.append(gi)
        cur_e += ge
    if cur:
        batches.append(cur)
    return batches


def _prep_pdp_fold(X: np.ndarray, tr_idx: np.ndarray, va_idx: np.ndarray, te_idx: np.ndarray) -> np.ndarray:
    out = np.zeros_like(X, dtype=np.float32)
    p = X.shape[1]
    med = np.zeros(p, dtype=np.float64)
    for j in range(p):
        fin = np.isfinite(X[tr_idx, j])
        med[j] = float(np.median(X[tr_idx, j][fin])) if fin.any() else 0.0
    A = X[tr_idx].copy()
    for j in range(p):
        bad = ~np.isfinite(A[:, j])
        if bad.any():
            A[bad, j] = med[j]
    mu = np.mean(A, axis=0)
    sd = np.std(A, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    for idxs in (tr_idx, va_idx, te_idx):
        sub = X[idxs].copy()
        for j in range(p):
            bad = ~np.isfinite(sub[:, j])
            if bad.any():
                sub[bad, j] = med[j]
        out[idxs] = np.clip((sub - mu) / sd, -8.0, 8.0).astype(np.float32)
    return out


def _loss_batch(
    preds: torch.Tensor,
    ys_np: np.ndarray,
    y_mu: np.ndarray,
    y_sd: np.ndarray,
    pos_w: List[float],
    device: torch.device,
    weighted: bool,
) -> torch.Tensor:
    total = preds.new_zeros(())
    for k in range(len(REG_TARGETS)):
        col = ys_np[:, k]
        fin = np.isfinite(col)
        if fin.any():
            mask = torch.tensor(fin, dtype=torch.bool, device=device)
            yt = torch.tensor((col[fin] - y_mu[k]) / y_sd[k], dtype=torch.float32, device=device)
            total = total + 0.6 * F.huber_loss(preds[mask, k], yt, delta=1.5, reduction="sum")
    for ci, k in enumerate(range(len(REG_TARGETS), len(ALL_TARGETS))):
        col = ys_np[:, k]
        fin = np.isfinite(col)
        if fin.any():
            mask = torch.tensor(fin, dtype=torch.bool, device=device)
            yt = torch.tensor(col[fin], dtype=torch.float32, device=device)
            pw = torch.tensor([pos_w[ci]], dtype=torch.float32, device=device) if weighted else None
            total = total + 1.0 * F.binary_cross_entropy_with_logits(preds[mask, k], yt, pos_weight=pw, reduction="sum")
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "runs/route_a_stage_baselines_v1")
    ap.add_argument("--pdk-anchor-json", type=Path, default=None, help="Optional pre-extracted PDKAnchor JSON (no ORFS needed)")
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=14)
    ap.add_argument("--max-edges-per-batch", type=int, default=3_000_000)
    ap.add_argument("--max-graphs-per-batch", type=int, default=32)
    ap.add_argument("--prep-workers", type=int, default=12)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variants", type=str, default="graph_plus_pdp,graph_only")
    args = ap.parse_args()

    t0 = time.monotonic()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(f"  GPU: {props.name} | cc={props.major}.{props.minor} | total={props.total_memory/1024**3:.1f} GiB", flush=True)

    ddir = args.data_dir.resolve()
    lbl = pd.read_csv(ddir / "samples_labels.csv")
    pdp = pd.read_csv(ddir / "place_dp_features.csv")
    assert list(lbl["sample_key"]) == list(pdp["sample_key"])

    print(f"Transforming {len(lbl)} cts (3_place) heterographs in RAM ({args.prep_workers} workers, zero disk cache)...", flush=True)
    anchor_json = args.pdk_anchor_json.resolve() if args.pdk_anchor_json else (ddir / "nangate45_pdk_anchor.json")
    anchor_s = str(anchor_json) if anchor_json.is_file() else ""
    if anchor_s:
        print(f"Using pre-extracted PDKAnchor JSON: {anchor_s}", flush=True)
    jobs = [
        (
            i,
            r["sample_key"],
            str(ROOT / "data/raw" / r["corpus"] / "samples" / r["case_id"] / "cutoff/generated/stages/cts/heterograph.pt"),
            anchor_s,
        )
        for i, r in lbl.iterrows()
    ]
    graphs: List[HeteroData] = [None] * len(lbl)  # type: ignore[list-item]
    edge_counts = np.zeros(len(lbl), dtype=np.int64)
    with ProcessPoolExecutor(max_workers=args.prep_workers) as pool:
        for idx, sk, g, ne in pool.map(_transform_one, jobs, chunksize=8):
            assert sk == lbl.iloc[idx]["sample_key"]
            graphs[idx] = g
            edge_counts[idx] = ne
    print(f"Ready: {len(graphs)} graphs, {edge_counts.sum():,} edges in {time.monotonic()-t0:.1f}s", flush=True)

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
        "schema": "cross_r2g.route_a_heterognn_gpu.v1",
        "backbone": "CrossPDKHeteroBackbone (MeanMaxEdgeMPConv + ResidualFiLMLayer + JK + AttentiveExtremalGraphPool)",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "stage": "cts (post-3_place)",
        "hyperparams": {
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "epochs": args.epochs,
            "lr": args.lr,
            "patience": args.patience,
            "max_edges_per_batch": args.max_edges_per_batch,
            "max_graphs_per_batch": args.max_graphs_per_batch,
            "seed": args.seed,
        },
        "pdp_input_cols": pdp_cols,
        "variants": {},
    }
    oof = lbl[["sample_key", "corpus", "group_id", "fold"]].copy()
    for tgt in ALL_TARGETS:
        oof[f"y_{tgt}"] = y_df[tgt]

    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        use_pdp = variant == "graph_plus_pdp"
        pdp_dim = pdp_X.shape[1] if use_pdp else 0
        pred_mat = np.full_like(y_mat, math.nan)
        fold_meta = []
        print(f"\n=== HeteroGNN ({variant}) | hd={args.hidden_dim} nl={args.num_layers} on {device} ===", flush=True)

        for te_f in range(5):
            tf0 = time.monotonic()
            va_f = (te_f + 1) % 5
            tr_idx = np.where((folds != te_f) & (folds != va_f))[0]
            va_idx = np.where(folds == va_f)[0]
            te_idx = np.where(folds == te_f)[0]
            assert set(lbl.loc[tr_idx, "group_id"]).isdisjoint(set(lbl.loc[te_idx, "group_id"]))
            assert set(lbl.loc[va_idx, "group_id"]).isdisjoint(set(lbl.loc[te_idx, "group_id"]))

            pdp_norm = _prep_pdp_fold(pdp_X, tr_idx, va_idx, te_idx) if use_pdp else None

            y_mu = np.zeros(len(REG_TARGETS), dtype=np.float32)
            y_sd = np.ones(len(REG_TARGETS), dtype=np.float32)
            for k in range(len(REG_TARGETS)):
                v = y_mat[tr_idx, k]
                fin = np.isfinite(v)
                y_mu[k] = float(np.mean(v[fin]))
                sd = float(np.std(v[fin]))
                y_sd[k] = sd if sd > 1e-6 else 1.0

            pos_w = []
            for k in range(len(REG_TARGETS), len(ALL_TARGETS)):
                v = y_mat[tr_idx, k]
                fin = np.isfinite(v)
                pc = max(1.0, float((v[fin] == 1.0).sum()))
                nc = max(1.0, float((v[fin] == 0.0).sum()))
                pos_w.append(min(6.0, math.sqrt(nc / pc)))

            torch.manual_seed(args.seed + te_f * 101)
            np.random.seed(args.seed + te_f * 101)
            rng = np.random.default_rng(args.seed + te_f * 101)
            model = RouteAGraphPredictor(hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=0.15, pdp_dim=pdp_dim).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

            va_batches = _make_edge_budget_batches(va_idx, edge_counts, args.max_edges_per_batch, args.max_graphs_per_batch, rng, shuffle=False)
            te_batches = _make_edge_budget_batches(te_idx, edge_counts, args.max_edges_per_batch, args.max_graphs_per_batch, rng, shuffle=False)

            best_vl = math.inf
            best_ep = 0
            best_state = None
            no_imp = 0

            for ep in range(1, args.epochs + 1):
                model.train()
                tr_batches = _make_edge_budget_batches(tr_idx, edge_counts, args.max_edges_per_batch, args.max_graphs_per_batch, rng, shuffle=True)
                tr_l_sum = 0.0
                for bi in tr_batches:
                    batch = Batch.from_data_list([graphs[i] for i in bi]).to(device, non_blocking=False)
                    px = torch.tensor(pdp_norm[bi], dtype=torch.float32, device=device) if pdp_norm is not None else None
                    opt.zero_grad(set_to_none=True)
                    pr = model(batch, px)
                    loss = _loss_batch(pr, y_mat[bi], y_mu, y_sd, pos_w, device, weighted=True) / len(bi)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    tr_l_sum += float(loss.item()) * len(bi)
                sched.step()
                tr_l = tr_l_sum / max(len(tr_idx), 1)

                model.eval()
                vl_sum = 0.0
                with torch.no_grad():
                    for bi in va_batches:
                        batch = Batch.from_data_list([graphs[i] for i in bi]).to(device, non_blocking=False)
                        px = torch.tensor(pdp_norm[bi], dtype=torch.float32, device=device) if pdp_norm is not None else None
                        pr = model(batch, px)
                        vl_sum += float(_loss_batch(pr, y_mat[bi], y_mu, y_sd, pos_w, device, weighted=False).item())
                vl = vl_sum / max(len(va_idx), 1)

                if vl < best_vl - 1e-4:
                    best_vl = vl
                    best_ep = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                if ep == 1 or ep % 10 == 0 or no_imp >= args.patience:
                    mem_gb = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
                    print(f"    fold={te_f} ep={ep:2d}/{args.epochs} tr={tr_l:.4f} va={vl:.4f} best={best_vl:.4f}@{best_ep} t={time.monotonic()-tf0:.1f}s vram={mem_gb:.1f}G", flush=True)
                if no_imp >= args.patience:
                    break

            assert best_state is not None
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            model.eval()
            with torch.no_grad():
                for bi in te_batches:
                    batch = Batch.from_data_list([graphs[i] for i in bi]).to(device, non_blocking=False)
                    px = torch.tensor(pdp_norm[bi], dtype=torch.float32, device=device) if pdp_norm is not None else None
                    arr = model(batch, px).cpu().numpy().astype(np.float64)
                    for k in range(len(REG_TARGETS)):
                        arr[:, k] = arr[:, k] * y_sd[k] + y_mu[k]
                    for k in range(len(REG_TARGETS), len(ALL_TARGETS)):
                        arr[:, k] = _sigmoid(arr[:, k])
                    pred_mat[bi] = arr
            wall = round(time.monotonic() - tf0, 1)
            fold_meta.append({"fold": te_f, "best_ep": best_ep, "best_val_loss": round(best_vl, 4), "wall_s": wall})
            print(f"  [DONE {variant} fold={te_f}] best_ep={best_ep} val={best_vl:.4f} wall={wall}s", flush=True)

        vrec: Dict[str, Any] = {"fold_meta": fold_meta, "targets": {}}
        for k, tgt in enumerate(ALL_TARGETS):
            task = "reg" if tgt in REG_TARGETS else "cls"
            yv, pv = y_mat[:, k], pred_mat[:, k]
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
                    f"  {tgt:22s} | ALL MAE={rec['all']['mae']:.4f} R2={rec['all']['r2']:.3f} rho={rec['all']['spearman']:.3f} | "
                    f"large MAE={rec['large_v2'].get('mae', math.nan):.4f} R2={rec['large_v2'].get('r2', math.nan):.3f}",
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
    out_p = ddir / "heterognn_gpu_hd64_nl3_metrics.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    oof.to_csv(ddir / "oof_heterognn_gpu_hd64_nl3.csv", index=False)
    print(f"\nDone in {out['elapsed_s']}s -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
