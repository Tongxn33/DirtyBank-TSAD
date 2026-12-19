#!/usr/bin/env python3
"""
Task 2: Native Pure-Shape PaAno (RevIN, zero scaler) Completion on Official Clean Prefix [0:tr] -> [tr:T].

Strictly zero-overlap clean-room implementation using ONLY:
  - Official PaAno PatchEncoder (use_revin=True, 64-dim unit-sphere cosine distance, NO amplitude concat)
  - Official upstream TSB-AD VUS-PR (TSB_AD.evaluation.basic_metrics.generate_curve)

Computes the 2 missing items for native pure-shape PaAno on U_Eva (315) + M_Eva (160), 3 seeds (2027, 2028, 2029):
  1) Missing 3 comparative columns across all 13 cells (Clean_0 + {2,5,10,20}% x {M1, M2, M3}):
       - norma_feat (NormA clustered directly on pure-shape 64-dim PaAno embeddings)
       - b2_rank_median (multi-k rank median of {dirty_3nn, order_k5, order_k10, order_k20})
       - oracle_exact_rhok_m3 (continuous semi-oracle ExactRhoK)
     plus Clean_0 dirty_3nn parity anchor.
  2) Official [0:tr] rho=20% dirty-retrained PaAno encoder contamination immunity verification (seed 2027):
       CleanEnc+CleanBank vs DirtyEnc+CleanBank vs DirtyEnc+DirtyBank vs DirtyEnc+Macro3a/3b
     evaluated strictly in native pure-shape PaAno with official upstream TSB-AD VUS-PR.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import gc
import hashlib
import importlib.util
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import MiniBatchKMeans

ROOT = Path(__file__).resolve().parent.parent
TASK2_OUT = ROOT / "results" / "task2_b2_paano"
CLEAN_MANIFEST = ROOT / "data" / "CLEAN_MANIFEST.json"
sys.path.insert(0, str(ROOT / "src"))
from paths import get_paano_src_dir, resolve_csv_path  # noqa: E402
PAANO_SRC = get_paano_src_dir()
PYTHON_BIN = sys.executable
from tsbad_eval import (  # noqa: E402
    distribute_patch_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)

WINDOW = 96
RATES = [0.02, 0.05, 0.10, 0.20]
MORPHS = ["M1_SingleLong", "M2_LocalOutbreak", "M3_HighFreqRecur"]


def load_paano_encoder_cls():
    if str(PAANO_SRC) not in sys.path:
        sys.path.insert(0, str(PAANO_SRC))
    spec = importlib.util.spec_from_file_location("clean_paano_model", PAANO_SRC / "model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["clean_paano_model"] = mod
    spec.loader.exec_module(mod)
    return mod.PatchEncoder


def normalize_rows(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x64, axis=1, keepdims=True)
    return x64 / np.maximum(norms, np.finfo(np.float64).eps)


def stable_file_hash(fn: str) -> int:
    return int(hashlib.sha256(fn.encode("utf-8")).hexdigest()[:8], 16) % 99991


def extract_anomaly_segments(X_ev: np.ndarray, y_ev: np.ndarray) -> list[np.ndarray]:
    y = np.asarray(y_ev, dtype=np.int64)
    padded = np.concatenate([[0], y, [0]])
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [X_ev[s:e].copy() for s, e in zip(starts, ends) if e > s]


def make_fault_snippet(
    segs: list[np.ndarray],
    L_seg: int,
    med_clean: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    long_segs = [s for s in segs if len(s) >= min(8, L_seg)]
    pool = long_segs if long_segs else segs
    seg = pool[int(rng.integers(0, len(pool)))]
    n = len(seg)
    if n >= L_seg:
        off = int(rng.integers(0, n - L_seg + 1))
        snip = seg[off : off + L_seg].copy()
    else:
        unit = np.concatenate([seg, seg[::-1]], axis=0) if n > 1 else seg
        reps = int(math.ceil(L_seg / len(unit))) + 1
        tiled = np.tile(unit, (reps, 1))
        off = int(rng.integers(0, max(1, len(unit))))
        snip = tiled[off : off + L_seg].copy()
    scale_j = float(rng.uniform(0.90, 1.10))
    return med_clean + scale_j * (snip - med_clean)


def splice_smooth(X_out: np.ndarray, y_out: np.ndarray, start: int, snip: np.ndarray) -> None:
    L_seg = len(snip)
    end = min(len(X_out), start + L_seg)
    L_eff = end - start
    if L_eff <= 0:
        return
    sn = snip[:L_eff]
    fade = min(6, L_eff // 4)
    if fade >= 2:
        w = 0.5 * (1.0 - np.cos(math.pi * (np.arange(fade, dtype=np.float64) + 0.5) / fade))[:, None]
        X_out[start : start + fade] = (1.0 - w) * X_out[start : start + fade] + w * sn[:fade]
        if L_eff > 2 * fade:
            X_out[start + fade : end - fade] = sn[fade : L_eff - fade]
        X_out[end - fade : end] = w[::-1] * sn[L_eff - fade :] + (1.0 - w[::-1]) * X_out[end - fade : end]
    else:
        X_out[start:end] = sn
    y_out[start:end] = 1


def inject_contamination(
    X_tr_clean: np.ndarray,
    anom_segs: list[np.ndarray],
    rho: float,
    morph: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    L_tr = len(X_tr_clean)
    X_out = X_tr_clean.copy()
    y_out = np.zeros(L_tr, dtype=np.int64)
    if rho <= 0.0:
        return X_out, y_out

    med_clean = np.median(X_tr_clean, axis=0, keepdims=True)
    L_tot = max(16, min(int(round(rho * L_tr)), int(0.40 * L_tr)))

    if morph == "M1_SingleLong":
        lo = int(0.10 * L_tr)
        hi = max(lo + 1, int(0.90 * L_tr) - L_tot)
        st = int(rng.integers(lo, hi))
        splice_smooth(X_out, y_out, st, make_fault_snippet(anom_segs, L_tot, med_clean, rng))

    elif morph == "M2_LocalOutbreak":
        K = 4
        L_seg = max(4, L_tot // K)
        span = max(K * (L_seg + 6), min(int(0.24 * L_tr), int(0.35 * L_tr)))
        span = min(span, L_tr - 20)
        lo_anc = int(0.05 * L_tr)
        hi_anc = max(lo_anc + 1, L_tr - int(0.05 * L_tr) - span)
        anchor = int(rng.integers(lo_anc, hi_anc))
        slot_w = span // K
        for k in range(K):
            s_lo = anchor + k * slot_w
            s_hi = min(L_tr - L_seg, s_lo + max(1, slot_w - L_seg))
            st = int(rng.integers(s_lo, max(s_lo + 1, s_hi)))
            splice_smooth(X_out, y_out, st, make_fault_snippet(anom_segs, L_seg, med_clean, rng))

    elif morph == "M3_HighFreqRecur":
        B = 8
        K = 16
        L_seg = max(3, int(round(L_tot / K)))
        edges = np.linspace(0, L_tr, B + 1, dtype=np.int64)
        for b in range(B):
            blo, bhi = int(edges[b]), int(edges[b + 1])
            mid_b = (blo + bhi) // 2
            for sub_lo, sub_hi in [(blo, mid_b), (mid_b, bhi)]:
                L_eff = min(L_seg, max(2, (sub_hi - sub_lo) // 2))
                s_hi = max(sub_lo + 1, sub_hi - L_eff)
                st = int(rng.integers(sub_lo, s_hi))
                splice_smooth(X_out, y_out, st, make_fault_snippet(anom_segs, L_eff, med_clean, rng))
    else:
        raise ValueError(morph)

    return X_out, y_out


def train_paano_native(X_tr: np.ndarray, PatchEncoderCls, seed: int, device):
    import torch
    import torch.nn.functional as F

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    C = X_tr.shape[1]
    view_tr = np.lib.stride_tricks.sliding_window_view(X_tr, WINDOW, axis=0)
    N_tr = len(view_tr)

    model = PatchEncoderCls(in_channels=C, use_revin=True).to(device)
    model.train()

    num_iter = 100
    batch_size = min(512, N_tr)
    initial_lr = 1e-4
    final_lr = 1e-5
    offsets = np.array([-2, -1, 1, 2], dtype=np.int64)
    num_rand_patches = 5
    rng = np.random.default_rng(seed)

    optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=1e-4)
    criterion_pretext = torch.nn.BCEWithLogitsLoss(reduction="none")
    best_loss = float("inf")
    best_wts = copy.deepcopy(model.state_dict())

    for step in range(1, num_iter + 1):
        lr = final_lr + (initial_lr - final_lr) * 0.5 * (1.0 + math.cos(math.pi * step / num_iter))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        batch_idx = rng.choice(N_tr, size=batch_size, replace=(N_tr < batch_size))
        M = len(batch_idx)
        cand = batch_idx[:, None] + offsets[None, :]
        valid = (cand >= 0) & (cand < N_tr)
        cand_clamped = np.clip(cand, 0, N_tr - 1)
        choice = np.where(valid, rng.random(cand.shape), -1.0).argmax(axis=1)
        pos_idx = cand_clamped[np.arange(M), choice]
        none_valid = valid.sum(axis=1) == 0
        if np.any(none_valid):
            pos_idx[none_valid] = batch_idx[none_valid]

        anchors = torch.from_numpy(np.array(view_tr[batch_idx], dtype=np.float32, order="C", copy=True)).to(device)
        positives = torch.from_numpy(np.array(view_tr[pos_idx], dtype=np.float32, order="C", copy=True)).to(device)

        lambda_pre = (1.0 - step / (num_iter / 5.0)) if step < (num_iter / 5.0) else 0.0
        if lambda_pre > 0.0:
            tgt = batch_idx - WINDOW
            pre_mask_np = (tgt >= 0) & (tgt < N_tr)
            tgt_clamped = np.clip(tgt, 0, N_tr - 1)
            pre_arr = np.array(view_tr[tgt_clamped], dtype=np.float32, order="C", copy=True)
            pre_arr[~pre_mask_np] = 0.0
            pretext_patches = torch.from_numpy(pre_arr).to(device)
            pre_mask = torch.from_numpy(pre_mask_np).to(device)
            all_emb = model.embedding(torch.cat([anchors, positives, pretext_patches], dim=0))
            h_anc, h_pos, h_pre = all_emb[:M], all_emb[M : 2 * M], all_emb[2 * M : 3 * M]
        else:
            all_emb = model.embedding(torch.cat([anchors, positives], dim=0))
            h_anc, h_pos = all_emb[:M], all_emb[M : 2 * M]

        z_anc = F.normalize(model.projection(h_anc), dim=1)
        z_pos = F.normalize(model.projection(h_pos), dim=1)
        sim_ap = z_anc @ z_pos.T
        pos_sims = sim_ap.diag()
        sim_ap_f = sim_ap.clone()
        sim_ap_f.diagonal().fill_(float("inf"))
        hard_neg_dists, _ = torch.max(1.0 - sim_ap_f, dim=1)
        triplet_loss = F.relu((1.0 - pos_sims) - hard_neg_dists + 0.1).mean() / 10.0

        if lambda_pre > 0.0 and bool(pre_mask.any()):
            h_cat_pos = torch.cat([h_anc[pre_mask], h_pre[pre_mask]], dim=1)
            all_i = torch.arange(M, device=device).repeat_interleave(num_rand_patches)
            r_off = torch.randint(1, max(2, M), (M * num_rand_patches,), device=device)
            unadj_i = (all_i + r_off) % M
            h_cat_neg = torch.cat([h_anc.repeat_interleave(num_rand_patches, dim=0), h_anc[unadj_i]], dim=1)
            feats = torch.cat([h_cat_pos, h_cat_neg], dim=0)
            lbls = torch.cat([
                torch.ones(h_cat_pos.size(0), device=device),
                torch.zeros(h_cat_neg.size(0), device=device),
            ])
            ploss = criterion_pretext(model.classification_head(feats).squeeze(1), lbls)
            n_pos = h_cat_pos.size(0)
            pretext_loss = ploss[:n_pos].mean() + ploss[n_pos:].mean()
        else:
            pretext_loss = torch.tensor(0.0, device=device)

        loss = triplet_loss + lambda_pre * pretext_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        loss_val = float(loss.item())
        if math.isfinite(loss_val) and loss_val < best_loss:
            best_loss = loss_val
            best_wts = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_wts)
    model.eval()
    del optimizer, best_wts
    return model


def encode_windows(model, X: np.ndarray, starts: np.ndarray | None, device) -> np.ndarray:
    import torch
    view = np.lib.stride_tricks.sliding_window_view(X, WINDOW, axis=0)
    idx = np.arange(len(view), dtype=np.int64) if starts is None else np.asarray(starts, dtype=np.int64)
    n = len(idx)
    h = np.empty((n, 64), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, n, 2048):
            e = min(s + 2048, n)
            bt = torch.from_numpy(np.array(view[idx[s:e]], dtype=np.float32, order="C", copy=True)).to(device)
            h[s:e] = torch.nan_to_num(model.embedding(bt), nan=0.0, posinf=0.0, neginf=0.0).cpu().numpy()
    return normalize_rows(h)


def compute_norma_shape(zr: np.ndarray, t_fit: np.ndarray, L_tr: int, z_ev: np.ndarray, seed: int) -> np.ndarray:
    N_fit, N_ev = len(zr), len(z_ev)
    if N_fit < 8 or np.allclose(zr, zr[0]):
        return np.zeros(N_ev, dtype=np.float64)
    K = min(20, max(2, N_fit // 16))
    km = MiniBatchKMeans(n_clusters=K, random_state=seed, batch_size=1024, n_init=3, max_iter=100)
    labels = km.fit_predict(zr.astype(np.float32))
    centers = km.cluster_centers_.astype(np.float64)
    uniq = np.unique(labels)
    centers = centers[uniq]
    K_eff = len(uniq)
    if K_eff == 1:
        diff = z_ev - centers[0]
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
        xb = z_ev[s:e].astype(np.float64, copy=False)
        x_norm = np.sum(xb * xb, axis=1)[:, None]
        d = np.sqrt(np.maximum(x_norm + c_norm_row - 2.0 * (xb @ centers.T), 0.0))
        scores[s:e] = d @ weights
    return scores


def make_block_slices(R: int, B: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, R, B + 1, dtype=np.int64)
    return [(int(edges[b]), int(edges[b + 1])) for b in range(B) if edges[b + 1] > edges[b]]


def rank_norm(s: np.ndarray) -> np.ndarray:
    return rankdata(np.nan_to_num(s, nan=0.0), method="average") / max(1, len(s))


def score_missing_and_macro_pure_shape(
    zr_dirty: np.ndarray,
    zr_clean: np.ndarray | None,
    z_ev: np.ndarray,
    ref_ids: np.ndarray,
    n_dirty_in_bank: int,
    L_tr: int,
    L_ev: int,
    seed: int,
    device,
    include_immunity_keys: bool = False,
) -> dict[str, np.ndarray]:
    """Compute missing pure-shape PaAno columns (norma_feat, b2_rank_median, oracle_exact_rhok_m3) + optional immunity keys."""
    import torch

    R = len(ref_ids)
    N_ev = len(z_ev)
    zr_g = torch.tensor(zr_dirty, dtype=torch.float32, device=device)
    zc_g = torch.tensor(zr_clean, dtype=torch.float32, device=device) if zr_clean is not None else None

    bs8 = make_block_slices(R, 8)
    bs10 = make_block_slices(R, 10)
    keep_mad25 = None

    with torch.inference_mode():
        if include_immunity_keys:
            rr = torch.sqrt(torch.clamp(2.0 * (1.0 - (zr_g @ zr_g.T).clamp(max=1.0)), min=0.0))
            B_eff = len(bs8)
            min_to_blk = torch.empty((R, B_eff), dtype=torch.float32, device=device)
            own_blk = torch.empty(R, dtype=torch.int64, device=device)
            for b, (lo, hi) in enumerate(bs8):
                min_to_blk[:, b] = rr[:, lo:hi].min(dim=1).values
                own_blk[lo:hi] = b
            min_to_blk[torch.arange(R, device=device), own_blk] = float("inf")
            s_cons = torch.sort(min_to_blk, dim=1).values[:, min(2, max(0, B_eff - 2))].cpu().numpy()
            med_c = float(np.median(s_cons))
            mad_c = 1.4826 * float(np.median(np.abs(s_cons - med_c)))
            scale_c = max(mad_c, float(np.std(s_cons)) * 0.25, 1e-8)
            km = s_cons <= max(med_c + 2.5 * scale_c, float(np.quantile(s_cons, 0.65)))
            if int(km.sum()) < 5:
                km = np.ones(R, dtype=bool)
            keep_mad25 = torch.tensor(km, dtype=torch.bool, device=device)
            del rr

    keys = ["dirty_3nn", "order_k5", "order_k10", "order_k20", "oracle_exact_rhok_m3"]
    if include_immunity_keys:
        keys += ["p3a_B10_m4", "p3b_B8_m3_mad25", "oracle_cb"]
    p_out = {k: np.empty(N_ev, dtype=np.float64) for k in keys}

    exact_k = 3 if n_dirty_in_bank == 0 else min(R, max(3, int(n_dirty_in_bank) + 3))
    k3_d = min(3, R)
    r5 = min(max(2, int(round(0.05 * R))), R - 1)
    r10 = min(max(3, int(round(0.10 * R))), R - 1)
    r20 = min(max(3, int(round(0.20 * R))), R - 1)

    with torch.inference_mode():
        for s in range(0, N_ev, 1024):
            e = min(s + 1024, N_ev)
            qz = torch.tensor(z_ev[s:e], dtype=torch.float32, device=device)
            dj = torch.sqrt(torch.clamp(2.0 * (1.0 - (qz @ zr_g.T).clamp(max=1.0)), min=0.0))
            sj = torch.sort(dj, dim=1).values
            p_out["dirty_3nn"][s:e] = sj[:, :k3_d].mean(dim=1).cpu().numpy()
            p_out["order_k5"][s:e] = sj[:, max(0, r5 - 1):min(R, r5 + 2)].mean(dim=1).cpu().numpy()
            p_out["order_k10"][s:e] = sj[:, max(0, r10 - 1):min(R, r10 + 2)].mean(dim=1).cpu().numpy()
            p_out["order_k20"][s:e] = sj[:, max(0, r20 - 1):min(R, r20 + 2)].mean(dim=1).cpu().numpy()
            p_out["oracle_exact_rhok_m3"][s:e] = sj[:, max(0, exact_k - 3):exact_k].mean(dim=1).cpu().numpy()
            if include_immunity_keys:
                dc = torch.sqrt(torch.clamp(2.0 * (1.0 - (qz @ zc_g.T).clamp(max=1.0)), min=0.0))
                p_out["oracle_cb"][s:e] = torch.topk(dc, min(3, zc_g.shape[0]), largest=False).values.mean(dim=1).cpu().numpy()
                b10_mins = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
                sb10 = torch.sort(b10_mins, dim=1).values
                p_out["p3a_B10_m4"][s:e] = sb10[:, min(3, sb10.shape[1] - 1)].cpu().numpy()
                d_m = dj[:, keep_mad25]
                p_out["p3b_B8_m3_mad25"][s:e] = torch.topk(d_m, min(3, d_m.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()

    pts = {}
    if include_immunity_keys:
        for k in ("dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_mad25", "oracle_cb"):
            pts[k] = distribute_patch_scores_to_points(p_out[k], WINDOW, L_ev)
    else:
        pts_d = distribute_patch_scores_to_points(p_out["dirty_3nn"], WINDOW, L_ev)
        pts_5 = distribute_patch_scores_to_points(p_out["order_k5"], WINDOW, L_ev)
        pts_10 = distribute_patch_scores_to_points(p_out["order_k10"], WINDOW, L_ev)
        pts_20 = distribute_patch_scores_to_points(p_out["order_k20"], WINDOW, L_ev)
        pts["b2_rank_median"] = np.median(
            np.vstack([rank_norm(pts_d), rank_norm(pts_5), rank_norm(pts_10), rank_norm(pts_20)]),
            axis=0,
        )
        pts["oracle_exact_rhok_m3"] = distribute_patch_scores_to_points(p_out["oracle_exact_rhok_m3"], WINDOW, L_ev)
        p_norma = compute_norma_shape(zr_dirty, ref_ids, L_tr, z_ev, seed=seed)
        pts["norma_feat"] = distribute_patch_scores_to_points(p_norma, WINDOW, L_ev)

    del zr_g, zc_g
    return pts


def _eval_task(args):
    key, y_ev, sc, period = args
    return key, evaluate_score_official_tsbad(y_ev, sc, period, thre=250)


def run_worker_shard(split_key: str, seed: int, shard_id: int, num_shards: int, gpu_id: int, eval_procs: int) -> None:
    import torch

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    records = sorted(manifest["splits"][split_key], key=lambda r: r["length"], reverse=True)
    # Dynamic work-stealing across all records via atomic lockfiles (zero straggler tail!)
    my_records = records

    PatchEncoderCls = load_paano_encoder_cls()
    case_root = TASK2_OUT / "runs" / f"{split_key}_seed{seed}"
    case_root.mkdir(parents=True, exist_ok=True)
    lock_root = TASK2_OUT / "locks" / f"{split_key}_seed{seed}"
    lock_root.mkdir(parents=True, exist_ok=True)

    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    claimed_cnt = 0
    try:
        for i, rec in enumerate(my_records, 1):
            fn = rec["file"]
            stem = Path(fn).stem
            done_file = case_root / f"{stem}.json"
            if done_file.exists():
                continue
            lock_file = lock_root / f"{stem}.lock"
            try:
                fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{shard_id}\n".encode())
                os.close(fd)
            except FileExistsError:
                continue
            claimed_cnt += 1
            if done_file.exists():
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
            tr = int(rec["nominal_tr_index"])

            X_tr_clean, y_tr_clean = raw[:tr], labels[:tr]
            X_ev, y_ev = raw[tr:T], labels[tr:T]
            L_tr, L_ev = len(y_tr_clean), len(y_ev)

            if tr < 500 or L_ev < 128 or int(y_tr_clean.sum()) != 0 or int(y_ev.sum()) == 0 or int(y_ev.sum()) == L_ev:
                continue

            anom_segs = extract_anomaly_segments(X_ev, y_ev)
            if not anom_segs:
                continue

            N_tr = L_tr - WINDOW + 1
            R = min(2048, N_tr)
            ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
            period = find_length_rank_official(X_ev[:, 0], rank=1)

            model_clean = train_paano_native(X_tr_clean, PatchEncoderCls, seed=seed, device=device)
            z_ev = encode_windows(model_clean, X_ev, None, device)
            zr_clean = encode_windows(model_clean, X_tr_clean, ref_ids, device)

            cells_spec = [("Clean_0", 0.0, "Clean")]
            for morph in MORPHS:
                for rho in RATES:
                    cells_spec.append((f"{morph}_r{int(round(rho*100)):02d}", rho, morph))

            # Collect all score vectors first, then evaluate VUS in parallel across CPU workers
            eval_jobs = []
            cell_meta = {}
            fhash = stable_file_hash(fn)

            for cidx, (cname, rho, morph) in enumerate(cells_spec):
                rng = np.random.default_rng(seed * 100003 + fhash + cidx * 97)
                X_tr_d, y_tr_d = inject_contamination(X_tr_clean, anom_segs, rho, morph, rng)
                win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr_d, WINDOW).max(axis=1) > 0
                n_dirty_in_bank = int(win_dirty[ref_ids].sum())
                edges8 = np.linspace(0, N_tr, 9, dtype=np.int64)
                n_dirty_blocks = int(sum(1 for b in range(8) if np.any(win_dirty[edges8[b]:edges8[b + 1]])))
                cell_meta[cname] = {
                    "rho_target": rho,
                    "morph": morph,
                    "rho_pt": float(y_tr_d.mean()),
                    "rho_win": float(win_dirty.mean()),
                    "n_dirty_in_bank": n_dirty_in_bank,
                    "n_dirty_blocks": n_dirty_blocks,
                }
                zr_dirty = zr_clean if rho == 0.0 else encode_windows(model_clean, X_tr_d, ref_ids, device)
                pts_miss = score_missing_and_macro_pure_shape(
                    zr_dirty, None, z_ev, ref_ids, n_dirty_in_bank, L_tr, L_ev, seed, device,
                    include_immunity_keys=False,
                )
                for mk, sc in pts_miss.items():
                    eval_jobs.append((("cell", cname, mk), y_ev, sc, period))

                # Pure-shape PaAno rho=20% Encoder Contamination Immunity Verification (seed 2027)
                if seed == 2027 and abs(rho - 0.20) < 1e-6:
                    # CleanEnc reference on exact same injected X_tr_d
                    pts_ce = score_missing_and_macro_pure_shape(
                        zr_dirty, zr_clean, z_ev, ref_ids, n_dirty_in_bank, L_tr, L_ev, seed, device,
                        include_immunity_keys=True,
                    )
                    for mk, sc in pts_ce.items():
                        eval_jobs.append((("imm_cleanEnc", morph, mk), y_ev, sc, period))

                    # DirtyEnc retrained from scratch on 20%-contaminated X_tr_d
                    model_dirty = train_paano_native(X_tr_d, PatchEncoderCls, seed=seed, device=device)
                    z_ev_d = encode_windows(model_dirty, X_ev, None, device)
                    zr_d_d = encode_windows(model_dirty, X_tr_d, ref_ids, device)
                    zr_c_d = encode_windows(model_dirty, X_tr_clean, ref_ids, device)
                    pts_de = score_missing_and_macro_pure_shape(
                        zr_d_d, zr_c_d, z_ev_d, ref_ids, n_dirty_in_bank, L_tr, L_ev, seed, device,
                        include_immunity_keys=True,
                    )
                    for mk, sc in pts_de.items():
                        eval_jobs.append((("imm_dirtyEnc", morph, mk), y_ev, sc, period))
                    del model_dirty, z_ev_d, zr_d_d, zr_c_d

            del model_clean, z_ev, zr_clean
            torch.cuda.empty_cache()

            if pool is not None:
                results = list(pool.map(_eval_task, eval_jobs))
            else:
                results = [_eval_task(j) for j in eval_jobs]

            cells_out = {cn: {**cm, "metrics": {}} for cn, cm in cell_meta.items()}
            imm_out = {}
            for (kind, tag, mk), res in results:
                if kind == "cell":
                    cells_out[tag]["metrics"][mk] = res
                else:
                    imm_out.setdefault(tag, {}).setdefault(kind, {})[mk] = res

            payload = {
                "file": fn,
                "split": split_key,
                "seed": seed,
                "source_group": rec["source_group"],
                "L_tr": L_tr,
                "L_ev": L_ev,
                "C": C,
                "R": R,
                "elapsed_sec": round(time.monotonic() - t0, 2),
                "cells": cells_out,
                "encoder_immunity_r20": imm_out,
            }
            tmp = done_file.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.replace(done_file)

            if i % 10 == 0 or i == len(my_records):
                print(f"[T2 {split_key} s={seed} sh={shard_id}] {i}/{len(my_records)} {fn} ({payload['elapsed_sec']:.1f}s)", flush=True)
            gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def launch(splits: list[str], seeds: list[int], gpus: list[int], workers_per_gpu: int, eval_procs: int) -> None:
    log_dir = ROOT / "logs" / "task2_b2_paano"
    log_dir.mkdir(parents=True, exist_ok=True)
    TASK2_OUT.mkdir(parents=True, exist_ok=True)
    num_shards = len(gpus) * workers_per_gpu

    for seed in seeds:
        for split_key in splits:
            # Clear stale locks from any interrupted run before launching dynamic workers
            lk_dir = TASK2_OUT / "locks" / f"{split_key}_seed{seed}"
            if lk_dir.exists():
                for lf_p in lk_dir.glob("*.lock"):
                    lf_p.unlink(missing_ok=True)
            t0 = time.monotonic()
            print(f"=== Task 2 B2 Pure-Shape PaAno: {split_key} seed={seed} ({num_shards} workers x {eval_procs} CPU eval) ===", flush=True)
            procs = []
            for s_idx in range(num_shards):
                gpu_id = gpus[s_idx % len(gpus)]
                lf = open(log_dir / f"{split_key}_s{seed}_sh{s_idx}_gpu{gpu_id}.log", "w")
                cmd = [
                    PYTHON_BIN, __file__,
                    "--mode", "worker",
                    "--split", split_key,
                    "--seed", str(seed),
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
                    raise RuntimeError(f"Worker failed: split={split_key} seed={seed} shard={s_idx} rc={rc}")
            print(f"=== Completed Task 2 {split_key} seed={seed} in {time.monotonic() - t0:.1f}s ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["launch", "worker"], required=True)
    ap.add_argument("--splits", default="U_Eva,M_Eva")
    ap.add_argument("--seeds", default="2027,2028,2029")
    ap.add_argument("--gpus", default="6,6,1,3")
    ap.add_argument("--workers-per-gpu", type=int, default=4)
    ap.add_argument("--eval-procs", type=int, default=3)
    ap.add_argument("--split", default="U_Eva")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=6)
    args = ap.parse_args()

    if args.mode == "launch":
        launch(
            [s.strip() for s in args.splits.split(",") if s.strip()],
            [int(s) for s in args.seeds.split(",") if s.strip()],
            [int(g) for g in args.gpus.split(",") if g.strip()],
            args.workers_per_gpu,
            args.eval_procs,
        )
    else:
        run_worker_shard(args.split, args.seed, args.shard_id, args.num_shards, args.gpu, args.eval_procs)


if __name__ == "__main__":
    main()
