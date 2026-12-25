#!/usr/bin/env python3
"""Fast, exact fork-parallel 5-fold trainer for the repo's ACTUAL HeteroGNN on `cts` (3_place).

Uses Linux `fork()` copy-on-write so `cts_1091.pt` (18.4 GiB, 108.5M edges) is loaded ONCE in RAM
and shared across edge-balanced synchronous data-parallel workers. Zero edge dropping, zero
approximation — mathematically identical synchronous AdamW over the full `CrossPDKHeteroBackbone`
(all 4 node types + all 7 edge types incl. `gate|congestion_geom|gate` + `ResidualFiLMLayer` + JK
+ `AttentiveExtremalGraphPool`).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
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
from cross_r2g.pdk.tensor_transform import TRANSFORMED_GLOBAL_DIM
from run_route_a_baselines import _cls_metrics, _reg_metrics, _sigmoid

REG_TARGETS = ("area_inflation_ratio", "delta_setup_wns_ns", "delta_hold_wns_ns")
CLS_TARGETS = ("drv_fail", "timing_fail", "drc_fail")
ALL_TARGETS = REG_TARGETS + CLS_TARGETS

# Read-only globals inherited across fork() via copy-on-write
_G_GRAPHS: List[HeteroData] = []
_G_EDGES: np.ndarray = np.empty(0, dtype=np.int64)
_G_MODEL: nn.Module | None = None
_G_THREADS: int = 4


class RouteAGraphPredictor(nn.Module):
    def __init__(self, *, hidden_dim: int = 32, num_layers: int = 2, dropout: float = 0.15, pdp_dim: int = 0) -> None:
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


def _edge_balanced_shards(idxs: np.ndarray, n_shards: int) -> List[List[int]]:
    """Greedy bin-packing by edge count so all workers finish together."""
    if len(idxs) == 0:
        return []
    k = min(n_shards, len(idxs))
    order = idxs[np.argsort(-_G_EDGES[idxs])]
    bins: List[List[int]] = [[] for _ in range(k)]
    loads = [0] * k
    for i in order.tolist():
        bi = int(np.argmin(loads))
        bins[bi].append(i)
        loads[bi] += int(_G_EDGES[i])
    return [b for b in bins if b]


def _worker_init(threads: int, hidden_dim: int, num_layers: int, pdp_dim: int) -> None:
    global _G_MODEL, _G_THREADS
    _G_THREADS = threads
    torch.set_num_threads(threads)
    _G_MODEL = RouteAGraphPredictor(hidden_dim=hidden_dim, num_layers=num_layers, dropout=0.15, pdp_dim=pdp_dim)


def _worker_grad(payload: Tuple[Any, ...]) -> Tuple[List[np.ndarray], float, int]:
    state_dict, shard_idxs, ys, pdp_arr, y_mu, y_sd, pos_w, seed_step, mode = payload
    assert _G_MODEL is not None
    torch.manual_seed(seed_step)
    _G_MODEL.load_state_dict(state_dict)
    n_local = len(shard_idxs)
    batch = Batch.from_data_list([_G_GRAPHS[i] for i in shard_idxs])
    px = torch.tensor(pdp_arr, dtype=torch.float32) if pdp_arr is not None else None

    if mode == "train":
        _G_MODEL.train()
        _G_MODEL.zero_grad(set_to_none=True)
        preds = _G_MODEL(batch, px)
        # Per-sample summed loss so parent can average cleanly across shards!
        total = preds.new_zeros(())
        for k in range(len(REG_TARGETS)):
            col = ys[:, k]
            fin = np.isfinite(col)
            if fin.any():
                yt = torch.tensor((col[fin] - y_mu[k]) / y_sd[k], dtype=torch.float32)
                pr = preds[torch.tensor(fin, dtype=torch.bool), k]
                total = total + 0.6 * F.huber_loss(pr, yt, delta=1.5, reduction="sum")
        for ci, k in enumerate(range(len(REG_TARGETS), len(ALL_TARGETS))):
            col = ys[:, k]
            fin = np.isfinite(col)
            if fin.any():
                yt = torch.tensor(col[fin], dtype=torch.float32)
                pr = preds[torch.tensor(fin, dtype=torch.bool), k]
                pw = torch.tensor([pos_w[ci]], dtype=torch.float32)
                total = total + 1.0 * F.binary_cross_entropy_with_logits(pr, yt, pos_weight=pw, reduction="sum")
        total.backward()
        grads = [
            (p.grad.detach().numpy().copy() if p.grad is not None else np.zeros(p.shape, dtype=np.float32))
            for p in _G_MODEL.parameters()
        ]
        return grads, float(total.item()), n_local
    else:
        _G_MODEL.eval()
        with torch.no_grad():
            preds = _G_MODEL(batch, px)
            # Return unweighted val loss sum & raw predictions for eval
            vloss = preds.new_zeros(())
            for k in range(len(REG_TARGETS)):
                col = ys[:, k]
                fin = np.isfinite(col)
                if fin.any():
                    yt = torch.tensor((col[fin] - y_mu[k]) / y_sd[k], dtype=torch.float32)
                    pr = preds[torch.tensor(fin, dtype=torch.bool), k]
                    vloss = vloss + 0.6 * F.huber_loss(pr, yt, delta=1.5, reduction="sum")
            for k in range(len(REG_TARGETS), len(ALL_TARGETS)):
                col = ys[:, k]
                fin = np.isfinite(col)
                if fin.any():
                    yt = torch.tensor(col[fin], dtype=torch.float32)
                    pr = preds[torch.tensor(fin, dtype=torch.bool), k]
                    vloss = vloss + 1.0 * F.binary_cross_entropy_with_logits(pr, yt, reduction="sum")
        return [preds.numpy().copy()], float(vloss.item()), n_local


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


def _run_variant(
    variant: str,
    y_mat: np.ndarray,
    folds: np.ndarray,
    pdp_X: np.ndarray,
    is_large: np.ndarray,
    is_1000: np.ndarray,
    *,
    hidden_dim: int,
    num_layers: int,
    epochs: int,
    steps_per_epoch: int,
    lr: float,
    patience: int,
    n_workers: int,
    threads: int,
    seed: int,
) -> Tuple[Dict[str, Any], np.ndarray]:
    use_pdp = variant == "graph_plus_pdp"
    pdp_dim = pdp_X.shape[1] if use_pdp else 0
    ctx = mp.get_context("fork")
    pred_mat = np.full_like(y_mat, math.nan)
    fold_meta = []

    print(f"\n=== HeteroGNN ({variant}) | hd={hidden_dim} nl={num_layers} workers={n_workers}x{threads}th ===", flush=True)
    with ctx.Pool(processes=n_workers, initializer=_worker_init, initargs=(threads, hidden_dim, num_layers, pdp_dim)) as pool:
        for te_f in range(5):
            tf0 = time.monotonic()
            va_f = (te_f + 1) % 5
            tr_idx = np.where((folds != te_f) & (folds != va_f))[0]
            va_idx = np.where(folds == va_f)[0]
            te_idx = np.where(folds == te_f)[0]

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

            torch.manual_seed(seed + te_f * 101)
            rng = np.random.default_rng(seed + te_f * 101)
            model = RouteAGraphPredictor(hidden_dim=hidden_dim, num_layers=num_layers, dropout=0.15, pdp_dim=pdp_dim)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

            va_shards = _edge_balanced_shards(va_idx, n_workers)
            te_shards = _edge_balanced_shards(te_idx, n_workers)

            best_vl = math.inf
            best_ep = 0
            best_state = None
            no_imp = 0

            for ep in range(1, epochs + 1):
                perm = rng.permutation(tr_idx)
                chunks = [c for c in np.array_split(perm, steps_per_epoch) if len(c) > 0]
                ep_loss = 0.0
                ep_n = 0
                for si, ch in enumerate(chunks):
                    sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    shards = _edge_balanced_shards(ch, n_workers)
                    payloads = [
                        (
                            sd_cpu,
                            sh,
                            y_mat[sh],
                            pdp_norm[sh] if pdp_norm is not None else None,
                            y_mu,
                            y_sd,
                            pos_w,
                            seed + te_f * 10000 + ep * 100 + si * 31 + wi,
                            "train",
                        )
                        for wi, sh in enumerate(shards)
                    ]
                    res = pool.map(_worker_grad, payloads)
                    tot_n = sum(r[2] for r in res)
                    tot_l = sum(r[1] for r in res)
                    ep_loss += tot_l
                    ep_n += tot_n
                    opt.zero_grad(set_to_none=True)
                    params = list(model.parameters())
                    for pi, p in enumerate(params):
                        g_sum = sum(r[0][pi] for r in res) / max(tot_n, 1)
                        p.grad = torch.from_numpy(g_sum.astype(np.float32))
                    torch.nn.utils.clip_grad_norm_(params, 2.0)
                    opt.step()
                sched.step()

                # Validation eval across workers
                sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                v_payloads = [
                    (sd_cpu, sh, y_mat[sh], pdp_norm[sh] if pdp_norm is not None else None, y_mu, y_sd, pos_w, 0, "eval")
                    for sh in va_shards
                ]
                vres = pool.map(_worker_grad, v_payloads)
                vl = sum(r[1] for r in vres) / max(sum(r[2] for r in vres), 1)
                if vl < best_vl - 1e-4:
                    best_vl = vl
                    best_ep = ep
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                if ep == 1 or ep % 5 == 0 or no_imp >= patience:
                    print(f"    fold={te_f} ep={ep:2d}/{epochs} tr_loss={ep_loss/max(ep_n,1):.4f} val_loss={vl:.4f} best={best_vl:.4f}@{best_ep}", flush=True)
                if no_imp >= patience:
                    break

            # Test prediction with best validation checkpoint
            assert best_state is not None
            te_payloads = [
                (best_state, sh, y_mat[sh], pdp_norm[sh] if pdp_norm is not None else None, y_mu, y_sd, pos_w, 0, "eval")
                for sh in te_shards
            ]
            tres = pool.map(_worker_grad, te_payloads)
            for sh, r in zip(te_shards, tres):
                arr = r[0][0].astype(np.float64)
                for k in range(len(REG_TARGETS)):
                    arr[:, k] = arr[:, k] * y_sd[k] + y_mu[k]
                for k in range(len(REG_TARGETS), len(ALL_TARGETS)):
                    arr[:, k] = _sigmoid(arr[:, k])
                pred_mat[sh] = arr
            wall = round(time.monotonic() - tf0, 1)
            fold_meta.append({"fold": te_f, "best_ep": best_ep, "best_val_loss": round(best_vl, 4), "wall_s": wall})
            print(f"  [DONE {variant} fold={te_f}] best_ep={best_ep} val={best_vl:.4f} wall={wall}s", flush=True)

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
    return vrec, pred_mat


def main() -> int:
    global _G_GRAPHS, _G_EDGES
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "runs/route_a_stage_baselines_v1")
    ap.add_argument("--cache-path", type=Path, required=True)
    ap.add_argument("--hidden-dim", type=int, default=32)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--steps-per-epoch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variants", type=str, default="graph_plus_pdp,graph_only")
    args = ap.parse_args()

    t0 = time.monotonic()
    ddir = args.data_dir.resolve()
    lbl = pd.read_csv(ddir / "samples_labels.csv")
    pdp = pd.read_csv(ddir / "place_dp_features.csv")
    assert list(lbl["sample_key"]) == list(pdp["sample_key"])

    print(f"Loading cached transformed graphs ONCE: {args.cache_path}...", flush=True)
    _G_GRAPHS = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    _G_EDGES = np.array([sum(g[et].edge_index.shape[1] for et in g.edge_types) for g in _G_GRAPHS], dtype=np.int64)
    print(f"Loaded {len(_G_GRAPHS)} graphs (edges={_G_EDGES.sum():,}) in {time.monotonic()-t0:.1f}s", flush=True)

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
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "epochs": args.epochs,
            "steps_per_epoch": args.steps_per_epoch,
            "lr": args.lr,
            "patience": args.patience,
            "seed": args.seed,
            "fork_workers": args.workers,
            "threads_per_worker": args.threads,
        },
        "pdp_input_cols": pdp_cols,
        "variants": {},
    }
    oof = lbl[["sample_key", "corpus", "group_id", "fold"]].copy()
    for tgt in ALL_TARGETS:
        oof[f"y_{tgt}"] = y_df[tgt]

    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        vrec, pmat = _run_variant(
            variant, y_mat, folds, pdp_X, is_large, is_1000,
            hidden_dim=args.hidden_dim, num_layers=args.num_layers,
            epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
            lr=args.lr, patience=args.patience,
            n_workers=args.workers, threads=args.threads, seed=args.seed,
        )
        out["variants"][variant] = vrec
        for k, tgt in enumerate(ALL_TARGETS):
            oof[f"{variant}__{tgt}"] = pmat[:, k]

    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    out_p = ddir / "heterognn_cts_metrics.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    oof.to_csv(ddir / "oof_heterognn_cts.csv", index=False)
    print(f"\nDone in {out['elapsed_s']}s -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
