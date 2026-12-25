#!/usr/bin/env python3
"""Deadlock-free `spawn` shard-parallel 5-fold trainer for CrossR2G's ACTUAL HeteroGNN.

Each of `N_SHARDS` spawned workers owns ONE disjoint edge-balanced shard of the 1,091 `cts`
(`3_place`) transformed graphs (~1.1 GiB RAM each => ~18 GiB total, ZERO `fork()` OpenMP deadlock,
ZERO reloading across folds!). Mathematically exact synchronous AdamW over the full
`CrossPDKHeteroBackbone` (all 4 node types + all 7 edge types incl. `gate|congestion_geom|gate`
+ `ResidualFiLMLayer` + JK + `AttentiveExtremalGraphPool`).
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


def _split_cache_to_shards(cache_path: Path, shard_dir: Path, n_shards: int, delete_cache: bool) -> Path:
    idx_path = shard_dir / "shard_index.json"
    if idx_path.is_file():
        return idx_path
    shard_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    print(f"Splitting {cache_path} into {n_shards} edge-balanced shards...", flush=True)
    graphs: List[HeteroData] = torch.load(cache_path, map_location="cpu", weights_only=False)
    edges = np.array([sum(g[et].edge_index.shape[1] for et in g.edge_types) for g in graphs], dtype=np.int64)
    # Assign graphs to shards greedily balancing edge count (keep global indices)
    order = np.argsort(-edges)
    bins: List[List[int]] = [[] for _ in range(n_shards)]
    loads = [0] * n_shards
    for i in order.tolist():
        bi = int(np.argmin(loads))
        bins[bi].append(i)
        loads[bi] += int(edges[i])

    shard_meta = []
    for wi, gidxs in enumerate(bins):
        sp = shard_dir / f"shard_{wi:02d}.pt"
        torch.save({"global_indices": gidxs, "graphs": [graphs[i] for i in gidxs]}, sp)
        shard_meta.append({"shard_id": wi, "path": str(sp), "n_graphs": len(gidxs), "edges": loads[wi]})
    del graphs
    if delete_cache and cache_path.is_file():
        cache_path.unlink()
        print(f"Deleted original cache {cache_path} to free disk space.", flush=True)
    idx_path.write_text(json.dumps({"n_shards": n_shards, "shards": shard_meta}, indent=2) + "\n", encoding="utf-8")
    print(f"Created {n_shards} shards in {time.monotonic()-t0:.1f}s (max_shard_edges={max(loads):,}, min={min(loads):,})", flush=True)
    return idx_path


def _shard_worker(shard_path: str, threads: int, conn: Any) -> None:
    torch.set_num_threads(threads)
    blob = torch.load(shard_path, map_location="cpu", weights_only=False)
    gidxs: List[int] = blob["global_indices"]
    local_graphs: List[HeteroData] = blob["graphs"]
    g_to_l = {gi: li for li, gi in enumerate(gidxs)}
    conn.send(("ready", len(gidxs)))

    model: nn.Module | None = None
    while True:
        msg = conn.recv()
        cmd = msg[0]
        if cmd == "stop":
            break
        elif cmd == "init":
            _, hidden_dim, num_layers, pdp_dim = msg
            model = RouteAGraphPredictor(hidden_dim=hidden_dim, num_layers=num_layers, dropout=0.15, pdp_dim=pdp_dim)
            conn.send(("inited",))
        elif cmd == "step":
            _, state_dict, active_global, ys, pdp_arr, y_mu, y_sd, pos_w, seed_step, mode = msg
            assert model is not None
            sel_local = [g_to_l[gi] for gi in active_global]
            if not sel_local:
                conn.send((None, 0.0, 0, []))
                continue
            torch.manual_seed(seed_step)
            model.load_state_dict(state_dict)
            batch = Batch.from_data_list([local_graphs[li] for li in sel_local])
            px = torch.tensor(pdp_arr, dtype=torch.float32) if pdp_arr is not None else None
            n_loc = len(sel_local)

            if mode == "train":
                model.train()
                model.zero_grad(set_to_none=True)
                preds = model(batch, px)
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
                    for p in model.parameters()
                ]
                conn.send((grads, float(total.item()), n_loc, active_global))
            else:
                model.eval()
                with torch.no_grad():
                    preds = model(batch, px)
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
                conn.send((preds.numpy().copy(), float(vloss.item()), n_loc, active_global))
    conn.close()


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "runs/route_a_stage_baselines_v1")
    ap.add_argument("--cache-path", type=Path, required=True)
    ap.add_argument("--shard-dir", type=Path, required=True)
    ap.add_argument("--delete-cache", action="store_true")
    ap.add_argument("--n-shards", type=int, default=16)
    ap.add_argument("--threads-per-worker", type=int, default=4)
    ap.add_argument("--hidden-dim", type=int, default=32)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--lr", type=float, default=8e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variants", type=str, default="graph_plus_pdp,graph_only")
    args = ap.parse_args()

    t0 = time.monotonic()
    ddir = args.data_dir.resolve()
    lbl = pd.read_csv(ddir / "samples_labels.csv")
    pdp = pd.read_csv(ddir / "place_dp_features.csv")
    assert list(lbl["sample_key"]) == list(pdp["sample_key"])

    idx_path = _split_cache_to_shards(args.cache_path.resolve(), args.shard_dir.resolve(), args.n_shards, args.delete_cache)
    sidx = json.loads(idx_path.read_text())
    shards_info = sidx["shards"]

    # Map global index -> shard id
    n_samples = len(lbl)
    shard_glists: List[List[int]] = []
    for sh in shards_info:
        b = torch.load(sh["path"], map_location="cpu", weights_only=False)
        shard_glists.append(list(b["global_indices"]))
        del b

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

    # Spawn persistent workers ONCE (each loads its ~1.1 GiB shard once!)
    ctx = mp.get_context("spawn")
    conns = []
    procs = []
    print(f"Spawning {len(shards_info)} workers ({args.threads_per_worker} threads each)...", flush=True)
    for sh in shards_info:
        parent_c, child_c = ctx.Pipe()
        p = ctx.Process(target=_shard_worker, args=(sh["path"], args.threads_per_worker, child_c))
        p.start()
        child_c.close()
        conns.append(parent_c)
        procs.append(p)
    ready_cnt = sum(c.recv()[1] for c in conns)
    assert ready_cnt == n_samples, f"Expected {n_samples}, got {ready_cnt}"
    print(f"All {len(procs)} workers ready ({ready_cnt} graphs loaded) in {time.monotonic()-t0:.1f}s", flush=True)

    out: Dict[str, Any] = {
        "schema": "cross_r2g.route_a_heterognn_cts.v1",
        "backbone": "CrossPDKHeteroBackbone (MeanMaxEdgeMPConv + ResidualFiLMLayer + JK + AttentiveExtremalGraphPool)",
        "stage": "cts (post-3_place)",
        "hyperparams": {
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "epochs": args.epochs,
            "lr": args.lr,
            "patience": args.patience,
            "n_shards": len(shards_info),
            "threads_per_worker": args.threads_per_worker,
            "seed": args.seed,
        },
        "pdp_input_cols": pdp_cols,
        "variants": {},
    }
    oof = lbl[["sample_key", "corpus", "group_id", "fold"]].copy()
    for tgt in ALL_TARGETS:
        oof[f"y_{tgt}"] = y_df[tgt]

    try:
        for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
            use_pdp = variant == "graph_plus_pdp"
            pdp_dim = pdp_X.shape[1] if use_pdp else 0
            for c in conns:
                c.send(("init", args.hidden_dim, args.num_layers, pdp_dim))
            for c in conns:
                c.recv()

            pred_mat = np.full_like(y_mat, math.nan)
            fold_meta = []
            print(f"\n=== HeteroGNN ({variant}) | hd={args.hidden_dim} nl={args.num_layers} ===", flush=True)

            for te_f in range(5):
                tf0 = time.monotonic()
                va_f = (te_f + 1) % 5
                tr_idx = np.where((folds != te_f) & (folds != va_f))[0]
                va_idx = np.where(folds == va_f)[0]
                te_idx = np.where(folds == te_f)[0]
                tr_set, va_set, te_set = set(tr_idx.tolist()), set(va_idx.tolist()), set(te_idx.tolist())
                tr_per_sh = [[gi for gi in gl if gi in tr_set] for gl in shard_glists]
                va_per_sh = [[gi for gi in gl if gi in va_set] for gl in shard_glists]
                te_per_sh = [[gi for gi in gl if gi in te_set] for gl in shard_glists]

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
                model = RouteAGraphPredictor(hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=0.15, pdp_dim=pdp_dim)
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

                best_vl = math.inf
                best_ep = 0
                best_state = None
                no_imp = 0

                for ep in range(1, args.epochs + 1):
                    sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    for wi, c in enumerate(conns):
                        act = tr_per_sh[wi]
                        c.send((
                            "step", sd_cpu, act, y_mat[act],
                            pdp_norm[act] if pdp_norm is not None else None,
                            y_mu, y_sd, pos_w, args.seed + te_f * 10000 + ep * 100 + wi, "train",
                        ))
                    res = [c.recv() for c in conns]
                    tot_n = sum(r[2] for r in res)
                    tr_loss = sum(r[1] for r in res) / max(tot_n, 1)
                    opt.zero_grad(set_to_none=True)
                    params = list(model.parameters())
                    for pi, p in enumerate(params):
                        g_acc = np.zeros(p.shape, dtype=np.float32)
                        for r in res:
                            if r[0] is not None:
                                g_acc += r[0][pi]
                        p.grad = torch.from_numpy(g_acc / max(tot_n, 1))
                    torch.nn.utils.clip_grad_norm_(params, 2.0)
                    opt.step()
                    sched.step()

                    # Val eval
                    sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    for wi, c in enumerate(conns):
                        act = va_per_sh[wi]
                        c.send((
                            "step", sd_cpu, act, y_mat[act],
                            pdp_norm[act] if pdp_norm is not None else None,
                            y_mu, y_sd, pos_w, 0, "eval",
                        ))
                    vres = [c.recv() for c in conns]
                    vl = sum(r[1] for r in vres) / max(sum(r[2] for r in vres), 1)
                    if vl < best_vl - 1e-4:
                        best_vl = vl
                        best_ep = ep
                        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        no_imp = 0
                    else:
                        no_imp += 1
                    if ep == 1 or ep % 5 == 0 or no_imp >= args.patience:
                        print(f"    fold={te_f} ep={ep:2d}/{args.epochs} tr={tr_loss:.4f} va={vl:.4f} best={best_vl:.4f}@{best_ep} t={time.monotonic()-tf0:.0f}s", flush=True)
                    if no_imp >= args.patience:
                        break

                assert best_state is not None
                for wi, c in enumerate(conns):
                    act = te_per_sh[wi]
                    c.send((
                        "step", best_state, act, y_mat[act],
                        pdp_norm[act] if pdp_norm is not None else None,
                        y_mu, y_sd, pos_w, 0, "eval",
                    ))
                tres = [c.recv() for c in conns]
                for arr, _, n_loc, act in tres:
                    if n_loc == 0:
                        continue
                    a = arr.astype(np.float64)
                    for k in range(len(REG_TARGETS)):
                        a[:, k] = a[:, k] * y_sd[k] + y_mu[k]
                    for k in range(len(REG_TARGETS), len(ALL_TARGETS)):
                        a[:, k] = _sigmoid(a[:, k])
                    pred_mat[act] = a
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
                    print(f"  {tgt:22s} | ALL MAE={rec['all']['mae']:.4f} R2={rec['all']['r2']:.3f} rho={rec['all']['spearman']:.3f}", flush=True)
                else:
                    la = rec["large_v2"].get("auroc", math.nan)
                    lap = rec["large_v2"].get("pr_auc", math.nan)
                    print(f"  {tgt:22s} | ALL AUROC={rec['all']['auroc']:.3f} AP={rec['all']['pr_auc']:.3f} Brier={rec['all']['brier']:.4f} | large_v2 AUROC={la:.3f} AP={lap:.3f}", flush=True)
            out["variants"][variant] = vrec
    finally:
        for c in conns:
            try:
                c.send(("stop",))
                c.close()
            except Exception:
                pass
        for p in procs:
            p.join(timeout=5)

    out["elapsed_s"] = round(time.monotonic() - t0, 2)
    out_p = ddir / "heterognn_cts_metrics.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    oof.to_csv(ddir / "oof_heterognn_cts.csv", index=False)
    print(f"\nDone in {out['elapsed_s']}s -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
