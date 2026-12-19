#!/usr/bin/env python3
"""
Clean, shared macro-temporal and classical memory-bank scoring primitives
used across Stage 2 benchmark streams.

Zero legacy project dependencies. Supports arbitrary pairwise distance tensors
in PyTorch (Euclidean, chord/cosine, etc.).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.cluster import MiniBatchKMeans

WINDOW = 96


def make_block_slices(R: int, B: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, R, B + 1, dtype=np.int64)
    return [(int(edges[b]), int(edges[b + 1])) for b in range(B) if edges[b + 1] > edges[b]]


def rank_norm(s: np.ndarray) -> np.ndarray:
    return rankdata(np.nan_to_num(s, nan=0.0), method="average") / max(1, len(s))


def compute_macro_3b_keep_mask(
    rr_d,
    B: int = 8,
    m: int = 3,
    kappa: float = 2.5,
    q_floor: float = 0.65,
    scale_mode: str = "iqr",
) -> np.ndarray:
    """
    Compute Macro-3b (coarse macro-block external support pruning) boolean keep mask.

    scale_mode:
      - "iqr": max(1.4826 * MAD(s), IQR(s) / 1.349, 1e-8)   [IQR limits the scale's breakdown point to 25%]
      - "std": max(1.4826 * MAD(s), 0.25 * std(s), 1e-8)     [legacy Listing 1 variant]
    """
    import torch

    R = int(rr_d.shape[0])
    if R < max(8, B):
        return np.ones(R, dtype=bool)
    bs = make_block_slices(R, B)
    B_eff = len(bs)
    if B_eff < 3:
        return np.ones(R, dtype=bool)

    min_to_blk = torch.empty((R, B_eff), dtype=torch.float32, device=rr_d.device)
    own_blk = torch.empty(R, dtype=torch.int64, device=rr_d.device)
    for b, (lo, hi) in enumerate(bs):
        min_to_blk[:, b] = rr_d[:, lo:hi].min(dim=1).values
        own_blk[lo:hi] = b
    min_to_blk[torch.arange(R, device=rr_d.device), own_blk] = float("inf")

    ext_idx = min(max(0, m - 1), max(0, B_eff - 2))
    s_cons = torch.sort(min_to_blk, dim=1).values[:, ext_idx].detach().cpu().numpy().astype(np.float64)

    med_c = float(np.median(s_cons))
    mad_c = 1.4826 * float(np.median(np.abs(s_cons - med_c)))
    if scale_mode == "iqr":
        iqr_c = (float(np.percentile(s_cons, 75.0)) - float(np.percentile(s_cons, 25.0))) / 1.349
        scale_c = max(mad_c, iqr_c, 1e-8)
    elif scale_mode == "std":
        scale_c = max(mad_c, 0.25 * float(np.std(s_cons)), 1e-8)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    thr = max(med_c + float(kappa) * scale_c, float(np.quantile(s_cons, q_floor)))
    keep = s_cons <= thr
    if int(keep.sum()) < 5:
        keep = np.ones(R, dtype=bool)
    return keep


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


def compute_lof_from_dist_matrix(
    D: np.ndarray,
    k: int = 20,
    excl_mask: np.ndarray | None = None,
) -> np.ndarray:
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


def compute_norma_features(
    X_fit: np.ndarray,
    t_fit: np.ndarray,
    L_tr: int,
    X_ev: np.ndarray,
    seed: int = 2027,
    n_clusters: int = 20,
) -> np.ndarray:
    N_fit, N_ev = len(X_fit), len(X_ev)
    if N_fit < 8 or np.allclose(X_fit, X_fit[0]):
        return np.zeros(N_ev, dtype=np.float64)
    K = min(n_clusters, max(2, N_fit // 16))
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
