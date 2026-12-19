#!/usr/bin/env python3
"""
Task 3A & 3C:
  - Task 3A (R3 Protocol A): Lightweight Zero-Learning Public Backbone (Raw High-Breakdown Robust
    Standardized Sliding Windows, W=96) on [tr:mid] -> [mid:T] (U_Eva 270 + M_Eva 144), full 14 baselines,
    evaluated strictly via official upstream TSB-AD VUS-PR + 5,000-resample cluster Bootstrap 95% CI.
  - Task 3C (Public 4-Scaler Poisoning Study): Independent verification on M_Eva (144) R3 raw windows
    comparing 4 public scalers fitted on dirty D_train vs clean normal points (OrCB_SameScaler vs OrCB_CleanScaler)
    plus silent-channel collapse statistics:
      1) StandardScaler (z-score + 1e-8)
      2) RobustScaler_sklearn (IQR=0 -> scale=1.0)
      3) MAD_std005 (max(1.4826*MAD, 0.05*std, 1e-8))
      4) HighBreakdown (max(1.4826*MAD, IQR/1.349, 1e-3*(1+|med|)))
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import MiniBatchKMeans

ROOT = Path(__file__).resolve().parent.parent
T3A_OUT = ROOT / "results" / "task3_r3_protoA"
T3C_OUT = ROOT / "results" / "task3_scaler_poisoning"
CLEAN_MANIFEST = ROOT / "data" / "CLEAN_MANIFEST.json"
R1_DIR = ROOT / "results" / "task1_r1_paano"
PYTHON_BIN = sys.executable

sys.path.insert(0, str(ROOT / "src"))
from paths import resolve_csv_path  # noqa: E402
from tsbad_eval import (  # noqa: E402
    cluster_bootstrap_ci,
    distribute_patch_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)

WINDOW = 96


def fit_scaler(x_fit: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x_fit, dtype=np.float64)
    if kind == "StandardScaler":
        loc = np.mean(x, axis=0, keepdims=True)
        sc = np.std(x, axis=0, keepdims=True) + 1e-8
        return loc, sc
    elif kind == "RobustScaler_sklearn":
        loc = np.median(x, axis=0, keepdims=True)
        q75 = np.percentile(x, 75.0, axis=0, keepdims=True)
        q25 = np.percentile(x, 25.0, axis=0, keepdims=True)
        iqr = q75 - q25
        sc = np.where(iqr > 0.0, iqr, 1.0)
        return loc, sc
    elif kind == "MAD_std005":
        loc = np.median(x, axis=0, keepdims=True)
        mad = 1.4826 * np.median(np.abs(x - loc), axis=0, keepdims=True)
        sd = np.std(x, axis=0, keepdims=True)
        sc = np.maximum(mad, np.maximum(0.05 * sd, 1e-8))
        return loc, sc
    elif kind == "HighBreakdown":
        loc = np.median(x, axis=0, keepdims=True)
        mad = 1.4826 * np.median(np.abs(x - loc), axis=0, keepdims=True)
        q75 = np.percentile(x, 75.0, axis=0, keepdims=True)
        q25 = np.percentile(x, 25.0, axis=0, keepdims=True)
        iqr_s = (q75 - q25) / 1.349
        floor = 1e-3 * (1.0 + np.abs(loc))
        sc = np.maximum(mad, np.maximum(iqr_s, floor))
        return loc, sc
    raise ValueError(kind)


def flatten_windows_at(Z: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Extract flattened (N, C*W) raw windows scaled by 1/sqrt(C*W) in float32."""
    view = np.lib.stride_tricks.sliding_window_view(Z, WINDOW, axis=0)  # (N_all, C, W)
    C = Z.shape[1]
    arr = np.ascontiguousarray(view[starts], dtype=np.float32).reshape(len(starts), C * WINDOW)
    arr *= (1.0 / math.sqrt(float(C * WINDOW)))
    return arr


def gpu_event_knn_chunk(d_mat, tr_t, delta_t: int, max_events: int = 5):
    import torch
    work = d_mat.clone()
    ev_list = []
    prev_val = None
    for _ in range(max_events):
        mval, midx = work.min(dim=1)
        if prev_val is not None:
            mval = torch.where(torch.isinf(mval), prev_val, mval)
        ev_list.append(mval)
        prev_val = mval
        sel_t = tr_t[midx]
        excl = torch.abs(tr_t[None, :] - sel_t[:, None]) < delta_t
        work = work.masked_fill(excl, float("inf"))
    return torch.stack(ev_list, dim=1)


def compute_lof_from_dist_matrix(D: np.ndarray, k: int = 20, excl_mask: np.ndarray | None = None) -> np.ndarray:
    R = D.shape[0]
    D_work = D.astype(np.float64, copy=True)
    if excl_mask is not None:
        valid_counts = np.sum(~excl_mask, axis=1)
        if int(np.min(valid_counts)) >= max(3, min(k, R - 1)):
            D_work[excl_mask] = np.inf
        else:
            np.fill_diagonal(D_work, np.inf)
    else:
        np.fill_diagonal(D_work, np.inf)
    k_eff = max(2, min(k, int(np.min(np.sum(np.isfinite(D_work), axis=1)))))
    nn_idx = np.argpartition(D_work, k_eff - 1, axis=1)[:, :k_eff]
    rows = np.arange(R)[:, None]
    nn_d = D_work[rows, nn_idx]
    k_dist = np.max(nn_d, axis=1)
    reach = np.maximum(k_dist[nn_idx], nn_d)
    lrd = 1.0 / np.maximum(np.mean(reach, axis=1), 1e-12)
    lof = np.mean(lrd[nn_idx], axis=1) / np.maximum(lrd, 1e-12)
    return np.nan_to_num(lof, nan=1.0, posinf=10.0, neginf=1.0)


def compute_norma_from_features(X_fit: np.ndarray, t_fit: np.ndarray, L_tr: int, X_ev: np.ndarray, seed: int = 2027) -> np.ndarray:
    N_fit, N_ev = len(X_fit), len(X_ev)
    if N_fit < 8 or np.allclose(X_fit, X_fit[0]):
        return np.zeros(N_ev, dtype=np.float64)
    K = min(20, max(2, N_fit // 16))
    km = MiniBatchKMeans(n_clusters=K, random_state=seed, batch_size=1024, n_init=3, max_iter=100)
    labels = km.fit_predict(X_fit.astype(np.float32))
    centers = km.cluster_centers_.astype(np.float64)
    uniq = np.unique(labels)
    centers = centers[uniq]
    K_eff = len(uniq)
    if K_eff == 1:
        diff = X_ev.astype(np.float64) - centers[0]
        return np.sqrt(np.maximum(np.sum(diff * diff, axis=1), 0.0))
    c_norm = np.sum(centers * centers, axis=1)
    c_d = np.sqrt(np.maximum(c_norm[:, None] + c_norm[None, :] - 2.0 * (centers @ centers.T), 0.0))
    np.fill_diagonal(c_d, 0.0)
    avg_inter = np.maximum(np.sum(c_d, axis=1) / max(1, K_eff - 1), 1e-6)
    avg_inter = np.maximum(avg_inter, np.median(avg_inter) * 0.1 + 1e-6)
    n_blocks = 16
    block_ids = np.clip((t_fit * n_blocks) // max(1, L_tr), 0, n_blocks - 1)
    weights = np.zeros(K_eff, dtype=np.float64)
    for idx_k, orig_k in enumerate(uniq):
        m = labels == orig_k
        freq = float(np.mean(m))
        b_cov = float(len(np.unique(block_ids[m]))) / n_blocks
        span = float(np.max(t_fit[m]) - np.min(t_fit[m])) / max(1.0, float(L_tr))
        weights[idx_k] = (freq * freq * (0.5 * (b_cov + span) + 1e-3)) / avg_inter[idx_k]
    w_sum = float(np.sum(weights))
    weights = weights / w_sum if w_sum > 1e-12 else np.ones(K_eff) / K_eff
    scores = np.empty(N_ev, dtype=np.float64)
    c_norm_row = c_norm[None, :]
    for s in range(0, N_ev, 4096):
        e = min(s + 4096, N_ev)
        xb = X_ev[s:e].astype(np.float64, copy=False)
        x_norm = np.sum(xb * xb, axis=1)[:, None]
        d = np.sqrt(np.maximum(x_norm + c_norm_row - 2.0 * (xb @ centers.T), 0.0))
        scores[s:e] = d @ weights
    return scores


def make_block_slices(R: int, B: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, R, B + 1, dtype=np.int64)
    return [(int(edges[b]), int(edges[b + 1])) for b in range(B) if edges[b + 1] > edges[b]]


def rank_norm(s: np.ndarray) -> np.ndarray:
    return rankdata(np.nan_to_num(s, nan=0.0), method="average") / max(1, len(s))


def score_r3_full_suite(
    Z_tr: np.ndarray,
    Z_ev: np.ndarray,
    dirty_ref_ids: np.ndarray,
    clean_ref_ids: np.ndarray,
    n_dirty_in_bank: int,
    L_tr: int,
    L_ev: int,
    device,
    seed: int = 2027,
) -> dict[str, np.ndarray]:
    """Run all 14 memory-bank baselines on flattened raw standardized windows (W=96)."""
    import torch

    R = len(dirty_ref_ids)
    Rc = len(clean_ref_ids)
    C = Z_tr.shape[1]
    N_ev = L_ev - WINDOW + 1
    D_w = C * WINDOW

    br_np = flatten_windows_at(Z_tr, dirty_ref_ids)
    bc_np = flatten_windows_at(Z_tr, clean_ref_ids)
    br_g = torch.from_numpy(br_np).to(device=device, dtype=torch.float32)
    bc_g = torch.from_numpy(bc_np).to(device=device, dtype=torch.float32)
    tr_t = torch.tensor(dirty_ref_ids, dtype=torch.int64, device=device)

    bs8 = make_block_slices(R, 8)
    bs10 = make_block_slices(R, 10)
    excl_w = np.abs(dirty_ref_ids[:, None] - dirty_ref_ids[None, :]) < WINDOW

    with torch.inference_mode():
        rr_d = torch.cdist(br_g, br_g, compute_mode="donot_use_mm_for_euclid_dist")
        rr_np = rr_d.cpu().numpy().astype(np.float64)

        rr_ev = gpu_event_knn_chunk(rr_d, tr_t, delta_t=2 * WINDOW, max_events=3)[:, 2].cpu().numpy()
        keep_st = rr_ev <= float(np.quantile(rr_ev, 0.90))
        if int(keep_st.sum()) < 5:
            keep_st = np.ones(R, dtype=bool)
        keep_st_g = torch.tensor(keep_st, dtype=torch.bool, device=device)

        lof_vals = compute_lof_from_dist_matrix(rr_np, k=20, excl_mask=excl_w)
        keep_lof = lof_vals <= float(np.quantile(lof_vals, 0.90))
        if int(keep_lof.sum()) < 5:
            keep_lof = np.ones(R, dtype=bool)
        w_lof_g = torch.tensor(np.clip(lof_vals[keep_lof], 1.0, 5.0), dtype=torch.float32, device=device)
        keep_lof_g = torch.tensor(keep_lof, dtype=torch.bool, device=device)

        B_eff = len(bs8)
        min_to_blk = torch.empty((R, B_eff), dtype=torch.float32, device=device)
        own_blk = torch.empty(R, dtype=torch.int64, device=device)
        for b, (lo, hi) in enumerate(bs8):
            min_to_blk[:, b] = rr_d[:, lo:hi].min(dim=1).values
            own_blk[lo:hi] = b
        min_to_blk[torch.arange(R, device=device), own_blk] = float("inf")
        s_cons = torch.sort(min_to_blk, dim=1).values[:, min(2, max(0, B_eff - 2))].cpu().numpy()
        med_c = float(np.median(s_cons))
        mad_c = 1.4826 * float(np.median(np.abs(s_cons - med_c)))
        scale_c = max(mad_c, float(np.std(s_cons)) * 0.25, 1e-8)
        keep_mad25 = s_cons <= max(med_c + 2.5 * scale_c, float(np.quantile(s_cons, 0.65)))
        if int(keep_mad25.sum()) < 5:
            keep_mad25 = np.ones(R, dtype=bool)
        keep_mad25_g = torch.tensor(keep_mad25, dtype=torch.bool, device=device)
        keep_trim20 = s_cons <= float(np.quantile(s_cons, 0.80))
        if int(keep_trim20.sum()) < 5:
            keep_trim20 = np.ones(R, dtype=bool)
        keep_trim20_g = torch.tensor(keep_trim20, dtype=torch.bool, device=device)

        # Deterministic JL projection for NormA when D_w > 512
        if D_w <= 512:
            proj_g = None
            br_norma = br_np
        else:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
            proj_g = torch.randn((D_w, 128), generator=gen, device=device, dtype=torch.float32) / math.sqrt(128.0)
            br_norma = torch.matmul(br_g, proj_g).cpu().numpy()
        del rr_d

    keys = [
        "dirty_3nn", "order_k5", "order_k10", "order_k20",
        "b1_w2_ev5th", "b1_selftrim_w2_10", "softpatch_excl_lof",
        "p3a_B10_m4", "p3a_B10_m34", "p3b_B8_m3_mad25", "p3b_B8_m3_trim20",
        "oracle_exact_rhok_m3", "oracle_cb",
    ]
    p_out = {k: np.empty(N_ev, dtype=np.float64) for k in keys}
    norma_ev_chunks = []

    exact_k = 3 if n_dirty_in_bank == 0 else min(R, max(3, int(n_dirty_in_bank) + 3))
    k3_d, k3_c = min(3, R), min(3, Rc)
    r5 = min(max(2, int(round(0.05 * R))), R - 1)
    r10 = min(max(3, int(round(0.10 * R))), R - 1)
    r20 = min(max(3, int(round(0.20 * R))), R - 1)

    view_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, WINDOW, axis=0)
    inv_sqrt_dw = 1.0 / math.sqrt(float(D_w))
    chunk = max(128, min(1024, 32768 // max(1, C)))

    with torch.inference_mode():
        for s in range(0, N_ev, chunk):
            e = min(s + chunk, N_ev)
            q_np = np.ascontiguousarray(view_ev[s:e], dtype=np.float32).reshape(e - s, D_w) * inv_sqrt_dw
            q_g = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)

            if proj_g is None:
                norma_ev_chunks.append(q_np)
            else:
                norma_ev_chunks.append(torch.matmul(q_g, proj_g).cpu().numpy())

            dj = torch.cdist(q_g, br_g, compute_mode="donot_use_mm_for_euclid_dist")
            dc = torch.cdist(q_g, bc_g, compute_mode="donot_use_mm_for_euclid_dist")

            p_out["oracle_cb"][s:e] = torch.topk(dc, k3_c, largest=False).values.mean(dim=1).cpu().numpy()
            sj = torch.sort(dj, dim=1).values
            p_out["dirty_3nn"][s:e] = sj[:, :k3_d].mean(dim=1).cpu().numpy()
            p_out["order_k5"][s:e] = sj[:, max(0, r5 - 1):min(R, r5 + 2)].mean(dim=1).cpu().numpy()
            p_out["order_k10"][s:e] = sj[:, max(0, r10 - 1):min(R, r10 + 2)].mean(dim=1).cpu().numpy()
            p_out["order_k20"][s:e] = sj[:, max(0, r20 - 1):min(R, r20 + 2)].mean(dim=1).cpu().numpy()
            p_out["oracle_exact_rhok_m3"][s:e] = sj[:, max(0, exact_k - 3):exact_k].mean(dim=1).cpu().numpy()

            p_out["b1_w2_ev5th"][s:e] = gpu_event_knn_chunk(dj, tr_t, delta_t=2 * WINDOW, max_events=5)[:, 4].cpu().numpy()
            d_st = dj[:, keep_st_g]
            p_out["b1_selftrim_w2_10"][s:e] = torch.topk(d_st, min(3, d_st.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
            d_lof = dj[:, keep_lof_g] * w_lof_g[None, :]
            p_out["softpatch_excl_lof"][s:e] = torch.topk(d_lof, min(3, d_lof.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()

            b10_mins = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
            sb10 = torch.sort(b10_mins, dim=1).values
            p_out["p3a_B10_m4"][s:e] = sb10[:, min(3, sb10.shape[1] - 1)].cpu().numpy()
            p_out["p3a_B10_m34"][s:e] = 0.5 * (sb10[:, min(2, sb10.shape[1] - 1)] + sb10[:, min(3, sb10.shape[1] - 1)]).cpu().numpy()

            d_m25 = dj[:, keep_mad25_g]
            p_out["p3b_B8_m3_mad25"][s:e] = torch.topk(d_m25, min(3, d_m25.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
            d_t20 = dj[:, keep_trim20_g]
            p_out["p3b_B8_m3_trim20"][s:e] = torch.topk(d_t20, min(3, d_t20.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()

    ev_norma = np.vstack(norma_ev_chunks)
    p_out["norma_feat"] = compute_norma_from_features(br_norma, dirty_ref_ids, L_tr, ev_norma, seed=seed)

    pts = {k: distribute_patch_scores_to_points(arr, WINDOW, L_ev) for k, arr in p_out.items()}
    pts["b2_rank_median"] = np.median(
        np.vstack([rank_norm(pts[k]) for k in ("dirty_3nn", "order_k5", "order_k10", "order_k20")]),
        axis=0,
    )
    pts.pop("order_k5", None)
    del br_g, bc_g
    return pts


def score_scaler_poisoning_one(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
    y_tr: np.ndarray,
    dirty_ref_ids: np.ndarray,
    clean_ref_ids: np.ndarray,
    L_ev: int,
    scaler_kind: str,
    device,
) -> tuple[dict[str, np.ndarray], dict]:
    """Evaluate 1 public scaler on M_Eva R3 raw windows: Dirty_3NN, Macro_3a, OrCB_SameScaler, OrCB_CleanScaler."""
    import torch

    loc_d, sc_d = fit_scaler(X_tr, scaler_kind)
    clean_pts = X_tr[y_tr == 0]
    if len(clean_pts) >= 10:
        loc_c, sc_c = fit_scaler(clean_pts, scaler_kind)
        std_clean = np.std(clean_pts, axis=0)
    else:
        loc_c, sc_c = loc_d, sc_d
        std_clean = np.std(X_tr, axis=0)

    silent_mask = std_clean < 1e-6
    ratio = (sc_d.squeeze(0) / np.maximum(sc_c.squeeze(0), 1e-12))
    poisoned_silent = silent_mask & (ratio > 10.0)
    max_scale_ratio_silent = float(np.max(ratio[silent_mask])) if np.any(silent_mask) else 1.0

    def run_pair(Z_tr, Z_ev, want_dirty: bool):
        R, Rc = len(dirty_ref_ids), len(clean_ref_ids)
        C = Z_tr.shape[1]
        N_ev = L_ev - WINDOW + 1
        D_w = C * WINDOW
        inv_s = 1.0 / math.sqrt(float(D_w))
        bc_g = torch.from_numpy(flatten_windows_at(Z_tr, clean_ref_ids)).to(device=device, dtype=torch.float32)
        br_g = torch.from_numpy(flatten_windows_at(Z_tr, dirty_ref_ids)).to(device=device, dtype=torch.float32) if want_dirty else None
        bs10 = make_block_slices(R, 10)
        k3_d, k3_c = min(3, R), min(3, Rc)

        out = {"orcb": np.empty(N_ev, dtype=np.float64)}
        if want_dirty:
            out["dirty_3nn"] = np.empty(N_ev, dtype=np.float64)
            out["p3a_B10_m4"] = np.empty(N_ev, dtype=np.float64)

        view_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, WINDOW, axis=0)
        chunk = max(128, min(1024, 32768 // max(1, C)))
        with torch.inference_mode():
            for s in range(0, N_ev, chunk):
                e = min(s + chunk, N_ev)
                q_np = np.ascontiguousarray(view_ev[s:e], dtype=np.float32).reshape(e - s, D_w) * inv_s
                q_g = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
                dc = torch.cdist(q_g, bc_g, compute_mode="donot_use_mm_for_euclid_dist")
                out["orcb"][s:e] = torch.topk(dc, k3_c, largest=False).values.mean(dim=1).cpu().numpy()
                if want_dirty:
                    dj = torch.cdist(q_g, br_g, compute_mode="donot_use_mm_for_euclid_dist")
                    out["dirty_3nn"][s:e] = torch.topk(dj, k3_d, largest=False).values.mean(dim=1).cpu().numpy()
                    b10 = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
                    out["p3a_B10_m4"][s:e] = torch.sort(b10, dim=1).values[:, min(3, b10.shape[1] - 1)].cpu().numpy()
        del bc_g, br_g
        return {k: distribute_patch_scores_to_points(v, WINDOW, L_ev) for k, v in out.items()}

    Z_tr_d = np.clip((X_tr - loc_d) / sc_d, -1e6, 1e6)
    Z_ev_d = np.clip((X_ev - loc_d) / sc_d, -1e6, 1e6)
    res_d = run_pair(Z_tr_d, Z_ev_d, want_dirty=True)

    Z_tr_c = np.clip((X_tr - loc_c) / sc_c, -1e6, 1e6)
    Z_ev_c = np.clip((X_ev - loc_c) / sc_c, -1e6, 1e6)
    res_c = run_pair(Z_tr_c, Z_ev_c, want_dirty=False)

    scores = {
        "dirty_3nn": res_d["dirty_3nn"],
        "p3a_B10_m4": res_d["p3a_B10_m4"],
        "orcb_same_scaler": res_d["orcb"],
        "orcb_clean_scaler": res_c["orcb"],
    }
    diag = {
        "n_channels": int(X_tr.shape[1]),
        "n_silent_clean_ch": int(silent_mask.sum()),
        "n_poisoned_silent_ch": int(poisoned_silent.sum()),
        "max_scale_ratio_silent": max_scale_ratio_silent,
    }
    return scores, diag


def _eval_one(args):
    key, y_ev, sc, period = args
    return key, evaluate_score_official_tsbad(y_ev, sc, period, thre=250)


def run_worker_shard(split_key: str, shard_id: int, num_shards: int, gpu_id: int, eval_procs: int) -> None:
    import torch
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    valid_set = set(pd.read_csv(R1_DIR / f"{split_key}_r1_paano_3seed.csv")["file"].unique())
    records = sorted([r for r in manifest["splits"][split_key] if r["file"] in valid_set], key=lambda r: r["length"] * r["channels"], reverse=True)
    my_records = [r for idx, r in enumerate(records) if idx % num_shards == shard_id]

    t3a_dir = T3A_OUT / "runs" / split_key
    t3a_dir.mkdir(parents=True, exist_ok=True)
    t3c_dir = T3C_OUT / "runs" / split_key
    if split_key == "M_Eva":
        t3c_dir.mkdir(parents=True, exist_ok=True)

    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    try:
        for i, rec in enumerate(my_records, 1):
            fn = rec["file"]
            stem = Path(fn).stem
            f_a = t3a_dir / f"{stem}.json"
            f_c = t3c_dir / f"{stem}.json"
            need_a = not f_a.exists()
            need_c = (split_key == "M_Eva") and (not f_c.exists())
            if not need_a and not need_c:
                continue

            t0 = time.monotonic()
            df = pd.read_csv(resolve_csv_path(rec))
            raw = df.iloc[:, :-1].to_numpy(dtype=np.float64)
            if raw.ndim == 1:
                raw = raw[:, None]
            if not np.isfinite(raw).all():
                raw = pd.DataFrame(raw).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
            labels = df.iloc[:, -1].to_numpy(dtype=np.int64)
            T, C = raw.shape
            tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
            mid = tr + (T - tr) // 2

            X_tr, y_tr = raw[tr:mid], labels[tr:mid]
            X_ev, y_ev = raw[mid:T], labels[mid:T]
            L_tr, L_ev = len(y_tr), len(y_ev)
            N_tr = L_tr - WINDOW + 1
            win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr, WINDOW).max(axis=1) > 0
            clean_idx = np.flatnonzero(~win_dirty)
            R = min(2048, N_tr)
            dirty_ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
            if len(clean_idx) >= 5:
                clean_ref_ids = clean_idx[np.linspace(0, len(clean_idx) - 1, min(2048, len(clean_idx)), dtype=np.int64)]
                oracle_fb = False
            else:
                clean_ref_ids = dirty_ref_ids
                oracle_fb = True
            n_dirty_in_bank = int(win_dirty[dirty_ref_ids].sum())
            edges8 = np.linspace(0, N_tr, 9, dtype=np.int64)
            n_dirty_blocks = int(sum(1 for b in range(8) if np.any(win_dirty[edges8[b]:edges8[b + 1]])))
            period = find_length_rank_official(X_ev[:, 0], rank=1)

            if need_a:
                loc, sc = fit_scaler(X_tr, "HighBreakdown")
                Z_tr = (X_tr - loc) / sc
                Z_ev = (X_ev - loc) / sc
                pts = score_r3_full_suite(Z_tr, Z_ev, dirty_ref_ids, clean_ref_ids, n_dirty_in_bank, L_tr, L_ev, device, seed=2027)
                jobs = [(k, y_ev, v, period) for k, v in pts.items()]
                res_list = list(pool.map(_eval_one, jobs)) if pool else [_eval_one(j) for j in jobs]
                payload_a = {
                    "file": fn, "split": split_key, "source_group": rec["source_group"],
                    "L_tr": L_tr, "L_ev": L_ev, "C": C, "R": R,
                    "train_pos": int(y_tr.sum()), "rho_win": float(win_dirty.mean()),
                    "n_dirty_in_bank": n_dirty_in_bank, "n_dirty_blocks": n_dirty_blocks,
                    "oracle_fallback": oracle_fb, "elapsed_sec": round(time.monotonic() - t0, 2),
                    "metrics": {k: v for k, v in res_list},
                }
                tmp = f_a.with_suffix(".tmp.json")
                tmp.write_text(json.dumps(payload_a, indent=2))
                tmp.replace(f_a)

            if need_c:
                jobs_c = []
                diags_c = {}
                for sk in ("StandardScaler", "RobustScaler_sklearn", "MAD_std005", "HighBreakdown"):
                    sc_map, diag = score_scaler_poisoning_one(X_tr, X_ev, y_tr, dirty_ref_ids, clean_ref_ids, L_ev, sk, device)
                    diags_c[sk] = diag
                    for mk, arr in sc_map.items():
                        jobs_c.append(((sk, mk), y_ev, arr, period))
                res_c = list(pool.map(_eval_one, jobs_c)) if pool else [_eval_one(j) for j in jobs_c]
                metrics_c = {}
                for (sk, mk), mv in res_c:
                    metrics_c.setdefault(sk, {})[mk] = mv
                payload_c = {
                    "file": fn, "source_group": rec["source_group"], "C": C,
                    "train_pos": int(y_tr.sum()), "rho_win": float(win_dirty.mean()),
                    "n_dirty_blocks": n_dirty_blocks, "oracle_fallback": oracle_fb,
                    "diagnostics": diags_c, "metrics": metrics_c,
                }
                tmp = f_c.with_suffix(".tmp.json")
                tmp.write_text(json.dumps(payload_c, indent=2))
                tmp.replace(f_c)

            torch.cuda.empty_cache()
            if i % 15 == 0 or i == len(my_records):
                print(f"[T3AC {split_key} sh={shard_id}] {i}/{len(my_records)} {fn} ({time.monotonic()-t0:.1f}s)", flush=True)
            gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def summarize_t3a_t3c() -> None:
    # 1) Summarize Task 3A (R3 Protocol A)
    methods = [
        ("dirty_3nn", "Dirty 3-NN（脏下界）"),
        ("order_k10", "Order-k 10%"),
        ("order_k20", "Order-k 20%"),
        ("b1_w2_ev5th", "B1 Event-5th (±2W)"),
        ("b1_selftrim_w2_10", "B1-SelfTrim 10%"),
        ("b2_rank_median", "B2 多k秩中位数"),
        ("norma_feat", "NormA (VLDB'21)"),
        ("softpatch_excl_lof", "SoftPatch-LOF (NeurIPS'22)"),
        ("p3a_B10_m4", "**Macro 3a (`B10_m4`)**"),
        ("p3a_B10_m34", "**Macro 3a (`B10_m34`)**"),
        ("p3b_B8_m3_mad25", "**Macro 3b (`B8_m3_mad25`)**"),
        ("p3b_B8_m3_trim20", "**Macro 3b (`B8_m3_trim20`)**"),
        ("oracle_exact_rhok_m3", "半开天眼 ExactRhoK"),
        ("oracle_cb", "清相册上界 OrCB"),
    ]
    summary_a = {}
    md_a = [
        "# 任务 3A · 底座 R3：原始高崩溃点稳健滑窗（零神经网络训练）`[tr:mid] -> [mid:T]` 终审报告\n",
        "- **表征定义**：仅在 `D_train` 上拟合高崩溃点稳健通道标准化 `max(1.4826·MAD, IQR/1.349, 1e-3·(1+|med|))`，直接切取 `W=96` 原始扁平滑窗构建欧氏距离记忆库（零学习、不拼接任何额外统计特征）。",
        "- **评测**：100% 采用官方上游 `TSB-AD` VUS-PR 实现，配 5,000 次跨源聚类 Bootstrap 95% CI。\n",
    ]
    for sp in ("U_Eva", "M_Eva"):
        rows = []
        for p in sorted((T3A_OUT / "runs" / sp).glob("*.json")):
            d = json.loads(p.read_text())
            row = {k: d[k] for k in ("file", "split", "source_group", "L_tr", "L_ev", "C", "train_pos", "rho_win", "n_dirty_in_bank", "n_dirty_blocks")}
            for mk, mv in d["metrics"].items():
                row[f"{mk}_AP"] = mv["AP"]
                row[f"{mk}_VUS"] = mv["VUS_PR"]
            rows.append(row)
        df = pd.DataFrame(rows)
        df.to_csv(T3A_OUT / f"{sp}_r3_protoA_per_file.csv", index=False)
        rd = df["train_pos"].to_numpy() > 0
        nb = df["n_dirty_blocks"].to_numpy()
        masks = {
            "All-Valid": np.ones(len(df), dtype=bool),
            "Real-Dirty": rd, "Zero-Dirty": ~rd,
            "Low(1-2)": rd & (nb <= 2), "Mid(3-4)": rd & (nb >= 3) & (nb <= 4), "High(5-8)": rd & (nb >= 5),
        }
        summary_a[sp] = {"n": len(df), "counts": {k: int(v.sum()) for k, v in masks.items()}, "table": {}, "ci": []}
        md_a.append(f"## {sp} · R3 原始稳健滑窗 (`n={len(df)}`, `AP / VUS-PR`, `pp`)\n")
        md_a.append("| 方法 | " + " | ".join(f"{b} ({int(m.sum())})" for b, m in masks.items()) + " |")
        md_a.append("| :--- | " + " | ".join([":---:"] * len(masks)) + " |")
        for mk, ml in methods:
            rs = [ml]
            summary_a[sp]["table"][mk] = {}
            for bn, bm in masks.items():
                ap = float(df.loc[bm, f"{mk}_AP"].mean() * 100.0)
                vus = float(df.loc[bm, f"{mk}_VUS"].mean() * 100.0)
                summary_a[sp]["table"][mk][bn] = {"AP": ap, "VUS": vus}
                rs.append(f"`{ap:.2f} / {vus:.2f}`")
            md_a.append("| " + " | ".join(rs) + " |")
        md_a.append("")

        best_trad = max(
            ["order_k10", "order_k20", "b1_w2_ev5th", "b1_selftrim_w2_10", "b2_rank_median", "norma_feat", "softpatch_excl_lof"],
            key=lambda k: summary_a[sp]["table"][k]["All-Valid"]["AP"],
        )
        md_a.append(f"### {sp} · R3 跨源聚类 Bootstrap 95% CI\n")
        md_a.append("| 对比项（A − B） | 队列 | `ΔAP` [95% CI] (正源比) | `ΔVUS-PR` [95% CI] (正源比) |")
        md_a.append("| :--- | :---: | :---: | :---: |")
        for ka, kb, bn, lbl in [
            ("oracle_cb", "dirty_3nn", "All-Valid", "OrCB − Dirty 3-NN（纯库污染损失）"),
            ("oracle_cb", "dirty_3nn", "Real-Dirty", "OrCB − Dirty 3-NN（Real-Dirty）"),
            ("p3a_B10_m4", "dirty_3nn", "All-Valid", "Macro 3a (B10_m4) − Dirty 3-NN"),
            ("p3a_B10_m4", best_trad, "All-Valid", f"Macro 3a (B10_m4) − 最强传统基线 ({best_trad})"),
            ("p3a_B10_m4", "norma_feat", "All-Valid", "Macro 3a (B10_m4) − NormA"),
            ("p3a_B10_m4", "softpatch_excl_lof", "All-Valid", "Macro 3a (B10_m4) − SoftPatch-LOF"),
            ("p3b_B8_m3_mad25", "dirty_3nn", "All-Valid", "Macro 3b (mad25) − Dirty 3-NN"),
            ("p3b_B8_m3_mad25", best_trad, "All-Valid", f"Macro 3b (mad25) − 最强传统基线 ({best_trad})"),
            ("p3b_B8_m3_mad25", "dirty_3nn", "Zero-Dirty", "Macro 3b (mad25) − Dirty 3-NN（干净安全）"),
            ("p3a_B10_m4", "dirty_3nn", "Zero-Dirty", "Macro 3a (B10_m4) − Dirty 3-NN（干净安全）"),
        ]:
            sub = df.loc[masks[bn]]
            da, alo, ahi, apg, ag = cluster_bootstrap_ci(sub, f"{ka}_AP", f"{kb}_AP")
            dv, vlo, vhi, vpg, vg = cluster_bootstrap_ci(sub, f"{ka}_VUS", f"{kb}_VUS")
            md_a.append(f"| {lbl} | `{bn}` | `{da:+.2f} [{alo:+.2f}, {ahi:+.2f}] ({apg}/{ag})` | `{dv:+.2f} [{vlo:+.2f}, {vhi:+.2f}] ({vpg}/{vg})` |")
            summary_a[sp]["ci"].append({"label": lbl, "bucket": bn, "dAP": [da, alo, ahi, apg, ag], "dVUS": [dv, vlo, vhi, vpg, vg]})
        md_a.append("")

    (T3A_OUT / "r3_protoA_summary.json").write_text(json.dumps(summary_a, indent=2))
    (T3A_OUT / "R3_PROTOA_REPORT.md").write_text("\n".join(md_a))

    # 2) Summarize Task 3C (Public 4-Scaler Poisoning Study on M_Eva R3)
    rows_c = []
    for p in sorted((T3C_OUT / "runs" / "M_Eva").glob("*.json")):
        d = json.loads(p.read_text())
        row = {"file": d["file"], "source_group": d["source_group"], "C": d["C"], "train_pos": d["train_pos"], "rho_win": d["rho_win"]}
        for sk in ("StandardScaler", "RobustScaler_sklearn", "MAD_std005", "HighBreakdown"):
            dg = d["diagnostics"][sk]
            row[f"{sk}_n_silent"] = dg["n_silent_clean_ch"]
            row[f"{sk}_n_poisoned"] = dg["n_poisoned_silent_ch"]
            row[f"{sk}_max_ratio"] = dg["max_scale_ratio_silent"]
            for mk, mv in d["metrics"][sk].items():
                row[f"{sk}_{mk}_AP"] = mv["AP"] * 100.0
                row[f"{sk}_{mk}_VUS"] = mv["VUS_PR"] * 100.0
        rows_c.append(row)
    dfc = pd.DataFrame(rows_c)
    dfc.to_csv(T3C_OUT / "M_Eva_scaler_poisoning_per_file.csv", index=False)

    rd = dfc["train_pos"].to_numpy() > 0
    sum_c = {}
    md_c = [
        "# 任务 3C：多变量公开预处理标尺中毒独立验证（`M_Eva`, `n=144`, R3 原始滑窗）\n",
        "- **核心目的**：在完全不依赖任何神经网络或特征拼接的 R3 原始滑窗上，验证 `M_Eva` 多变量序列中广泛存在的**静默通道标尺中毒**现象是公开非高崩溃点缩放器的普遍陷阱。\n",
        "## 一、`M_Eva All-Valid (144)` 与 `Real-Dirty (114)` 四种公开标尺对比（`AP / VUS-PR`, `pp`）\n",
        "| 公开预处理标尺 | 队列 | `Dirty 3-NN` | `Macro 3a (B10_m4)` | `OrCB_SameScaler`（脏拟合标尺） | `OrCB_CleanScaler`（净点拟合标尺） | **`Δ(CleanSc − SameSc)` 标尺中毒差** | 静默通道爆炸文件占比（`>10×`） | 严重畸变文件占比（`|ΔAP|>5pp`） |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sk, slabel in [
        ("StandardScaler", "StandardScaler (`z-score + 1e-8`)"),
        ("RobustScaler_sklearn", "sklearn `RobustScaler` (`IQR=0 → 1`)"),
        ("MAD_std005", "`MAD + 0.05·std` 兜底"),
        ("HighBreakdown", "**高崩溃点 `max(MAD, IQR/1.349, floor)`**"),
    ]:
        sum_c[sk] = {}
        for qname, mask in [("All-Valid (144)", np.ones(len(dfc), dtype=bool)), ("Real-Dirty (114)", rd)]:
            sub = dfc.loc[mask]
            d_a, d_v = sub[f"{sk}_dirty_3nn_AP"].mean(), sub[f"{sk}_dirty_3nn_VUS"].mean()
            m_a, m_v = sub[f"{sk}_p3a_B10_m4_AP"].mean(), sub[f"{sk}_p3a_B10_m4_VUS"].mean()
            os_a, os_v = sub[f"{sk}_orcb_same_scaler_AP"].mean(), sub[f"{sk}_orcb_same_scaler_VUS"].mean()
            oc_a, oc_v = sub[f"{sk}_orcb_clean_scaler_AP"].mean(), sub[f"{sk}_orcb_clean_scaler_VUS"].mean()
            diff_a = oc_a - os_a
            diff_v = oc_v - os_v
            pct_pois = float((sub[f"{sk}_n_poisoned"] > 0).mean() * 100.0)
            n_pois = int((sub[f"{sk}_n_poisoned"] > 0).sum())
            distort = np.abs(sub[f"{sk}_orcb_clean_scaler_AP"] - sub[f"{sk}_orcb_same_scaler_AP"]) > 5.0
            pct_dist = float(distort.mean() * 100.0)
            n_dist = int(distort.sum())
            sum_c[sk][qname] = {
                "dirty": [d_a, d_v], "macro3a": [m_a, m_v],
                "orcb_same": [os_a, os_v], "orcb_clean": [oc_a, oc_v],
                "delta_scaler": [diff_a, diff_v],
                "n_poisoned_files": n_pois, "pct_poisoned_files": pct_pois,
                "n_distort_5pp_files": n_dist, "pct_distort_5pp_files": pct_dist,
            }
            md_c.append(
                f"| {slabel} | `{qname}` | `{d_a:.2f} / {d_v:.2f}` | `{m_a:.2f} / {m_v:.2f}` | "
                f"`{os_a:.2f} / {os_v:.2f}` | `{oc_a:.2f} / {oc_v:.2f}` | **`{diff_a:+.2f} / {diff_v:+.2f}`** | "
                f"`{n_pois}/{len(sub)} ({pct_pois:.1f}%)` | `{n_dist}/{len(sub)} ({pct_dist:.1f}%)` |"
            )
    md_c.append("")
    (T3C_OUT / "scaler_poisoning_summary.json").write_text(json.dumps(sum_c, indent=2))
    (T3C_OUT / "SCALER_POISONING_REPORT.md").write_text("\n".join(md_c))
    print(f"[TASK 3A & 3C WRITTEN] {T3A_OUT / 'R3_PROTOA_REPORT.md'} & {T3C_OUT / 'SCALER_POISONING_REPORT.md'}")


def launch(splits: list[str], gpus: list[int], workers_per_gpu: int, eval_procs: int) -> None:
    log_dir = ROOT / "logs" / "task3_protoA_scalers"
    log_dir.mkdir(parents=True, exist_ok=True)
    num_shards = len(gpus) * workers_per_gpu
    for sp in splits:
        t0 = time.monotonic()
        print(f"=== Task 3A/3C R3 ProtoA + Scalers: {sp} ({num_shards} workers x {eval_procs} CPU eval) ===", flush=True)
        procs = []
        for s_idx in range(num_shards):
            gpu_id = gpus[s_idx % len(gpus)]
            lf = open(log_dir / f"{sp}_sh{s_idx}_gpu{gpu_id}.log", "w")
            cmd = [
                PYTHON_BIN, __file__,
                "--mode", "worker",
                "--split", sp,
                "--shard-id", str(s_idx),
                "--num-shards", str(num_shards),
                "--gpu", str(gpu_id),
                "--eval-procs", str(eval_procs),
            ]
            procs.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT), lf, s_idx))
        for p, lf, s_idx in procs:
            rc = p.wait()
            lf.close()
            if rc != 0:
                raise RuntimeError(f"Worker failed: split={sp} shard={s_idx} rc={rc}")
        print(f"=== Completed Task 3A/3C {sp} in {time.monotonic() - t0:.1f}s ===", flush=True)
    summarize_t3a_t3c()
    print("TASK3AC_ALL_DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["launch", "worker", "summarize"], required=True)
    ap.add_argument("--splits", default="U_Eva,M_Eva")
    ap.add_argument("--gpus", default="6,6,1,3")
    ap.add_argument("--workers-per-gpu", type=int, default=3)
    ap.add_argument("--eval-procs", type=int, default=3)
    ap.add_argument("--split", default="U_Eva")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=6)
    args = ap.parse_args()

    if args.mode == "launch":
        launch(
            [s.strip() for s in args.splits.split(",") if s.strip()],
            [int(g) for g in args.gpus.split(",") if g.strip()],
            args.workers_per_gpu,
            args.eval_procs,
        )
    elif args.mode == "summarize":
        summarize_t3a_t3c()
    else:
        run_worker_shard(args.split, args.shard_id, args.num_shards, args.gpu, args.eval_procs)


if __name__ == "__main__":
    main()
