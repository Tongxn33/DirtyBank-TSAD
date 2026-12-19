#!/usr/bin/env python3
"""
Stage 2 Stream 4 (Task 2.3): Systems Timing Parity, Real FAISS Scalability (to R=50,000),
Macro-3b Exact O(R^2) vs Linear Prototype Bound, and End-to-End Encoding+Search Latency.

Use an idle GPU for the timing runs. Table 6 uses at least 15 warmups and CUDA
synchronization around timed GPU sections.
"""
from __future__ import annotations

import os
import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT, get_chronos2_dir, resolve_csv_path  # noqa: E402
from macro_defenses import (  # noqa: E402
    WINDOW,
    compute_lof_from_dist_matrix,
    compute_macro_3b_keep_mask,
    compute_norma_features,
    gpu_event_knn_chunk,
    make_block_slices,
)
from task2_b2_paano_complete import encode_windows as encode_paano_windows, load_paano_encoder_cls, train_paano_native  # noqa: E402
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at  # noqa: E402
from tsbad_eval import distribute_patch_scores_to_points, evaluate_score_official_tsbad, find_length_rank_official  # noqa: E402
from run_leakfree_protoB import load_series_csv  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "phase2_experiments" / "stream4_systems_faiss"


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def med_iqr(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 75) - np.percentile(arr, 25))


# ==============================================================================
# 4A: Table 6 PyTorch Operator Timing Parity (R=2048, D=64, N_ev=10,000)
# ==============================================================================
def run_4a_table6_parity(device: torch.device, n_warmup: int = 15, n_repeats: int = 15) -> dict:
    rng = np.random.default_rng(2027)
    R, D, N_ev, L_tr = 2048, 64, 10000, 10000
    bank_np = rng.normal(size=(R, D)).astype(np.float32)
    bank_np /= np.linalg.norm(bank_np, axis=1, keepdims=True)
    q_np = rng.normal(size=(N_ev, D)).astype(np.float32)
    q_np /= np.linalg.norm(q_np, axis=1, keepdims=True)
    ref_ids = np.linspace(0, L_tr - WINDOW, R, dtype=np.int64)
    excl_w = np.abs(ref_ids[:, None] - ref_ids[None, :]) < WINDOW
    bs8 = make_block_slices(R, 8)
    bs10 = make_block_slices(R, 10)
    r10 = min(max(3, int(round(0.10 * R))), R - 1)
    r20 = min(max(3, int(round(0.20 * R))), R - 1)
    r5 = min(max(2, int(round(0.05 * R))), R - 1)
    chunk = 2048

    br = torch.from_numpy(bank_np).to(device=device, dtype=torch.float32)
    q_all = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
    tr_t = torch.from_numpy(ref_ids).to(device=device, dtype=torch.int64)

    methods = [
        "dirty_3nn", "order_k10", "order_k20", "b1_w2_ev5th",
        "b1_selftrim_w2_10", "softpatch_excl_lof", "norma_feat",
        "b2_rank_median", "p3a_B10_m4", "p3b_B8_m3_iqr25",
    ]
    results = {}

    def build_fn(m: str):
        with torch.inference_mode():
            if m in ("dirty_3nn", "order_k10", "order_k20", "b1_w2_ev5th", "b2_rank_median", "p3a_B10_m4"):
                return {"bank": br, "R_eff": R}
            if m == "b1_selftrim_w2_10":
                rr = torch.cdist(br, br, compute_mode="donot_use_mm_for_euclid_dist")
                rr_ev = gpu_event_knn_chunk(rr, tr_t, delta_t=2 * WINDOW, max_events=3)[:, 2]
                keep = rr_ev <= torch.quantile(rr_ev, 0.90)
                if int(keep.sum()) < 5:
                    keep = torch.ones(R, dtype=torch.bool, device=device)
                return {"bank": br[keep].contiguous(), "R_eff": int(keep.sum())}
            if m == "softpatch_excl_lof":
                rr = torch.cdist(br, br, compute_mode="donot_use_mm_for_euclid_dist").cpu().numpy().astype(np.float64)
                lof = compute_lof_from_dist_matrix(rr, k=20, excl_mask=excl_w)
                keep = lof <= float(np.quantile(lof, 0.90))
                if int(keep.sum()) < 5:
                    keep = np.ones(R, dtype=bool)
                kg = torch.from_numpy(keep).to(device)
                w = torch.from_numpy(np.clip(lof[keep], 1.0, 5.0).astype(np.float32)).to(device)
                return {"bank": br[kg].contiguous(), "weights": w, "R_eff": int(kg.sum())}
            if m == "p3b_B8_m3_iqr25":
                rr = torch.cdist(br, br, compute_mode="donot_use_mm_for_euclid_dist")
                km = compute_macro_3b_keep_mask(rr, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="iqr")
                kg = torch.from_numpy(km).to(device)
                return {"bank": br[kg].contiguous(), "R_eff": int(kg.sum())}
            if m == "norma_feat":
                from sklearn.cluster import MiniBatchKMeans
                K = 20
                km = MiniBatchKMeans(n_clusters=K, random_state=2027, batch_size=1024, n_init=3, max_iter=100)
                lbl = km.fit_predict(bank_np)
                ctrs = km.cluster_centers_.astype(np.float32)
                uniq = np.unique(lbl)
                ctrs = ctrs[uniq]
                Ke = len(uniq)
                c64 = ctrs.astype(np.float64)
                cn = np.sum(c64 * c64, axis=1)
                cd = np.sqrt(np.maximum(cn[:, None] + cn[None, :] - 2.0 * (c64 @ c64.T), 0.0))
                np.fill_diagonal(cd, 0.0)
                ai = np.maximum(np.sum(cd, axis=1) / max(1, Ke - 1), 1e-6)
                blk = np.clip((ref_ids * 16) // L_tr, 0, 15)
                w = np.zeros(Ke, dtype=np.float32)
                for ik, ok in enumerate(uniq):
                    mk = lbl == ok
                    freq = float(np.mean(mk))
                    bcov = float(len(np.unique(blk[mk]))) / 16.0
                    span = float(np.max(ref_ids[mk]) - np.min(ref_ids[mk])) / float(L_tr)
                    w[ik] = (freq * freq * (0.5 * (bcov + span) + 1e-3)) / ai[ik]
                w /= max(float(np.sum(w)), 1e-12)
                return {"bank": torch.from_numpy(ctrs).to(device), "weights": torch.from_numpy(w).to(device), "R_eff": Ke}
        raise ValueError(m)

    def infer_fn(m: str, st: dict):
        bu = st["bank"]
        Re = bu.shape[0]
        with torch.inference_mode():
            outs = []
            for s in range(0, N_ev, chunk):
                e = min(s + chunk, N_ev)
                dj = torch.cdist(q_all[s:e], bu, compute_mode="donot_use_mm_for_euclid_dist")
                if m in ("dirty_3nn", "b1_selftrim_w2_10", "p3b_B8_m3_iqr25"):
                    outs.append(torch.topk(dj, min(3, Re), largest=False).values.mean(dim=1))
                elif m == "order_k10":
                    sj = torch.sort(dj, dim=1).values
                    outs.append(sj[:, max(0, r10 - 1) : min(Re, r10 + 2)].mean(dim=1))
                elif m == "order_k20":
                    sj = torch.sort(dj, dim=1).values
                    outs.append(sj[:, max(0, r20 - 1) : min(Re, r20 + 2)].mean(dim=1))
                elif m == "b2_rank_median":
                    sj = torch.sort(dj, dim=1).values
                    s0 = sj[:, :3].mean(dim=1)
                    s5 = sj[:, max(0, r5 - 1) : min(Re, r5 + 2)].mean(dim=1)
                    s10 = sj[:, max(0, r10 - 1) : min(Re, r10 + 2)].mean(dim=1)
                    s20 = sj[:, max(0, r20 - 1) : min(Re, r20 + 2)].mean(dim=1)
                    outs.append((s0, s5, s10, s20))
                elif m == "b1_w2_ev5th":
                    outs.append(gpu_event_knn_chunk(dj, tr_t, delta_t=2 * WINDOW, max_events=5)[:, 4])
                elif m == "softpatch_excl_lof":
                    dw = dj * st["weights"][None, :]
                    outs.append(torch.topk(dw, min(3, Re), largest=False).values.mean(dim=1))
                elif m == "p3a_B10_m4":
                    bm = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
                    outs.append(torch.sort(bm, dim=1).values[:, 3])
                elif m == "norma_feat":
                    outs.append(torch.matmul(dj, st["weights"]))
            if m == "b2_rank_median":
                arrs = [torch.cat([o[i] for o in outs]).cpu().numpy() for i in range(4)]
                from scipy.stats import rankdata
                _ = np.median(np.vstack([rankdata(a, method="average") / N_ev for a in arrs]), axis=0)
            else:
                _ = torch.cat(outs).cpu().numpy()

    for m in methods:
        for _ in range(n_warmup):
            st = build_fn(m)
            infer_fn(m, st)
            _sync(device)
        b_ms, i_ms = [], []
        R_eff = R
        for _ in range(n_repeats):
            _sync(device)
            t0 = time.perf_counter()
            st = build_fn(m)
            _sync(device)
            t1 = time.perf_counter()
            infer_fn(m, st)
            _sync(device)
            t2 = time.perf_counter()
            b_ms.append((t1 - t0) * 1000.0)
            i_ms.append((t2 - t1) * 1000.0)
            R_eff = st["R_eff"]
        bm, bi = med_iqr(b_ms)
        im, ii = med_iqr(i_ms)
        results[m] = {
            "R_eff": R_eff,
            "build_med_ms": bm, "build_iqr_ms": bi,
            "infer_med_ms": im, "infer_iqr_ms": ii,
            "mem_kb": float(R_eff * D * 4) / 1024.0,
        }
        print(f"[4A Parity] {m:20s} R_eff={R_eff:4d} build={bm:7.2f}±{bi:5.2f} ms infer={im:6.2f}±{ii:5.2f} ms", flush=True)

    return results


# ==============================================================================
# 4B: Real FAISS up to R=50,000 + Macro-3b Exact O(R^2) vs Linear Approx
# ==============================================================================
def compute_macro_3b_tiled_exact(br_g: torch.Tensor, B: int = 8, m: int = 3, kappa: float = 2.5, q_floor: float = 0.65, r_chunk: int = 2048) -> tuple[np.ndarray, float]:
    """Memory-bounded exact O(R^2) Macro-3b consensus keep-mask via blockwise cdist tiling."""
    R = int(br_g.shape[0])
    bs = make_block_slices(R, B)
    B_eff = len(bs)
    min_to_blk = torch.empty((R, B_eff), dtype=torch.float32, device=br_g.device)
    own_blk = torch.empty(R, dtype=torch.int64, device=br_g.device)
    with torch.inference_mode():
        for b, (lo, hi) in enumerate(bs):
            own_blk[lo:hi] = b
        for s in range(0, R, r_chunk):
            e = min(s + r_chunk, R)
            qr = br_g[s:e]
            for b, (lo, hi) in enumerate(bs):
                d_sb = torch.cdist(qr, br_g[lo:hi], compute_mode="donot_use_mm_for_euclid_dist")
                min_to_blk[s:e, b] = d_sb.min(dim=1).values
                del d_sb
        min_to_blk[torch.arange(R, device=br_g.device), own_blk] = float("inf")
        s_cons = torch.sort(min_to_blk, dim=1).values[:, min(m - 1, max(0, B_eff - 2))].cpu().numpy()

    med_c = float(np.median(s_cons))
    q75, q25 = np.percentile(s_cons, [75.0, 25.0])
    iqr_sig = float(q75 - q25) / 1.349
    mad_c = 1.4826 * float(np.median(np.abs(s_cons - med_c)))
    scale_c = max(mad_c, iqr_sig, 1e-8)
    thr = max(med_c + kappa * scale_c, float(np.quantile(s_cons, q_floor)))
    keep = s_cons <= thr
    if int(keep.sum()) < 5:
        keep = np.ones(R, dtype=bool)
    return keep, float(thr)


def compute_macro_3b_linear_approx(br_g: torch.Tensor, B: int = 8, m: int = 3, kappa: float = 2.5, q_floor: float = 0.65, m_sub: int = 512) -> tuple[np.ndarray, float]:
    """
    Linear-in-R O(R * B * m_proto) Macro-3b approximation: uniformly subsample <= ceil(m_sub/B)
    prototypes per block (m_sub total prototypes) for consensus distance estimation.
    """
    R = int(br_g.shape[0])
    if R <= m_sub:
        return compute_macro_3b_tiled_exact(br_g, B=B, m=m, kappa=kappa, q_floor=q_floor)
    bs = make_block_slices(R, B)
    B_eff = len(bs)
    per_blk = max(16, m_sub // max(1, B_eff))
    proto_idx_list = []
    blk_proto_ranges = []
    cur = 0
    for lo, hi in bs:
        cnt = min(per_blk, hi - lo)
        idx = np.linspace(lo, hi - 1, cnt, dtype=np.int64)
        proto_idx_list.append(idx)
        blk_proto_ranges.append((cur, cur + cnt))
        cur += cnt
    proto_idx = torch.tensor(np.concatenate(proto_idx_list), dtype=torch.int64, device=br_g.device)
    protos = br_g[proto_idx]

    min_to_blk = torch.empty((R, B_eff), dtype=torch.float32, device=br_g.device)
    own_blk = torch.empty(R, dtype=torch.int64, device=br_g.device)
    with torch.inference_mode():
        for b, (lo, hi) in enumerate(bs):
            own_blk[lo:hi] = b
        for s in range(0, R, 4096):
            e = min(s + 4096, R)
            dp = torch.cdist(br_g[s:e], protos, compute_mode="donot_use_mm_for_euclid_dist")
            for b, (plo, phi) in enumerate(blk_proto_ranges):
                min_to_blk[s:e, b] = dp[:, plo:phi].min(dim=1).values
            del dp
        min_to_blk[torch.arange(R, device=br_g.device), own_blk] = float("inf")
        s_cons = torch.sort(min_to_blk, dim=1).values[:, min(m - 1, max(0, B_eff - 2))].cpu().numpy()

    med_c = float(np.median(s_cons))
    q75, q25 = np.percentile(s_cons, [75.0, 25.0])
    iqr_sig = float(q75 - q25) / 1.349
    mad_c = 1.4826 * float(np.median(np.abs(s_cons - med_c)))
    scale_c = max(mad_c, iqr_sig, 1e-8)
    thr = max(med_c + kappa * scale_c, float(np.quantile(s_cons, q_floor)))
    keep = s_cons <= thr
    if int(keep.sum()) < 5:
        keep = np.ones(R, dtype=bool)
    return keep, float(thr)


def run_4b_faiss_and_macro_scaling(device: torch.device) -> dict:
    rng = np.random.default_rng(2027)
    D = 64
    N_ev = 10000
    R_list = [2048, 8192, 20000, 50000]
    faiss.omp_set_num_threads(8)

    # Clustered synthetic data + queries (realistic recall benchmark)
    centers = rng.normal(size=(40, D)).astype(np.float32)
    q_np = (centers[rng.integers(0, 40, size=N_ev)] + 0.35 * rng.normal(size=(N_ev, D))).astype(np.float32)

    faiss_rows = []
    macro_rows = []
    for R in R_list:
        bank_np = (centers[rng.integers(0, 40, size=R)] + 0.35 * rng.normal(size=(R, D))).astype(np.float32)
        # Inject 10% outlier anomalies into last 10% of bank
        n_out = R // 10
        bank_np[-n_out:] = (rng.normal(size=(n_out, D)) * 2.5 + 3.0).astype(np.float32)
        bank_np = np.ascontiguousarray(bank_np, dtype=np.float32)
        q_c = np.ascontiguousarray(q_np, dtype=np.float32)

        # 1. Exact FlatL2 baseline (ground truth)
        flat = faiss.IndexFlatL2(D)
        t0 = time.perf_counter()
        flat.add(bank_np)
        b_flat = (time.perf_counter() - t0) * 1000.0
        _, gt_idx = flat.search(q_c, 3)  # warmup + gt
        q_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            _, idx_f = flat.search(q_c, 3)
            q_times.append((time.perf_counter() - t0) * 1000.0)
        qm_flat, qi_flat = med_iqr(q_times)
        faiss_rows.append({"R": R, "index": "FAISS-FlatL2", "build_ms": b_flat, "query_med_ms": qm_flat, "query_iqr_ms": qi_flat, "mem_mb": (R * D * 4) / (1024**2), "recall_at_3": 1.0})

        # 2. IVFFlat
        nlist = min(max(32, int(round(4.0 * math.sqrt(R)))), max(32, R // 16))
        quant = faiss.IndexFlatL2(D)
        ivf = faiss.IndexIVFFlat(quant, D, nlist, faiss.METRIC_L2)
        t0 = time.perf_counter()
        ivf.train(bank_np)
        ivf.add(bank_np)
        b_ivf = (time.perf_counter() - t0) * 1000.0
        ivf.nprobe = min(32, nlist)
        _, idx_i = ivf.search(q_c, 3)  # warmup
        qt = []
        for _ in range(5):
            t0 = time.perf_counter()
            _, idx_i = ivf.search(q_c, 3)
            qt.append((time.perf_counter() - t0) * 1000.0)
        qm_i, qi_i = med_iqr(qt)
        rec_ivf = float(np.mean([len(set(gt_idx[i]) & set(idx_i[i])) / 3.0 for i in range(N_ev)]))
        faiss_rows.append({"R": R, "index": f"FAISS-IVFFlat(nl={nlist},np={ivf.nprobe})", "build_ms": b_ivf, "query_med_ms": qm_i, "query_iqr_ms": qi_i, "mem_mb": (R * D * 4 + nlist * D * 4 + R * 8) / (1024**2), "recall_at_3": rec_ivf})

        # 3. HNSWFlat
        M_hnsw = 32
        hnsw = faiss.IndexHNSWFlat(D, M_hnsw)
        hnsw.hnsw.efConstruction = 64
        t0 = time.perf_counter()
        hnsw.add(bank_np)
        b_hnsw = (time.perf_counter() - t0) * 1000.0
        hnsw.hnsw.efSearch = 64
        _, idx_h = hnsw.search(q_c, 3)  # warmup
        qt = []
        for _ in range(5):
            t0 = time.perf_counter()
            _, idx_h = hnsw.search(q_c, 3)
            qt.append((time.perf_counter() - t0) * 1000.0)
        qm_h, qi_h = med_iqr(qt)
        rec_hnsw = float(np.mean([len(set(gt_idx[i]) & set(idx_h[i])) / 3.0 for i in range(N_ev)]))
        faiss_rows.append({"R": R, "index": "FAISS-HNSWFlat(M=32,ef=64)", "build_ms": b_hnsw, "query_med_ms": qm_h, "query_iqr_ms": qi_h, "mem_mb": (R * (D * 4 + M_hnsw * 2 * 4)) / (1024**2), "recall_at_3": rec_hnsw})

        # 4. Macro-3b Exact Tiled O(R^2) vs Linear Approx (m_sub=512) on GPU
        br_g = torch.from_numpy(bank_np).to(device=device, dtype=torch.float32)
        for _ in range(5):
            compute_macro_3b_tiled_exact(br_g)
            compute_macro_3b_linear_approx(br_g, m_sub=512)
            _sync(device)

        torch.cuda.reset_peak_memory_stats(device)
        t_ex = []
        km_ex = None
        for _ in range(5):
            _sync(device)
            t0 = time.perf_counter()
            km_ex, _ = compute_macro_3b_tiled_exact(br_g)
            _sync(device)
            t_ex.append((time.perf_counter() - t0) * 1000.0)
        vram_ex_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

        torch.cuda.reset_peak_memory_stats(device)
        t_ap = []
        km_ap = None
        for _ in range(5):
            _sync(device)
            t0 = time.perf_counter()
            km_ap, _ = compute_macro_3b_linear_approx(br_g, m_sub=512)
            _sync(device)
            t_ap.append((time.perf_counter() - t0) * 1000.0)
        vram_ap_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

        agree = float(np.mean(km_ex == km_ap))
        ex_m, ex_i = med_iqr(t_ex)
        ap_m, ap_i = med_iqr(t_ap)
        macro_rows.append({
            "R": R,
            "exact_O_R2_med_ms": ex_m, "exact_O_R2_iqr_ms": ex_i, "exact_vram_mb": vram_ex_mb,
            "approx_m512_med_ms": ap_m, "approx_m512_iqr_ms": ap_i, "approx_vram_mb": vram_ap_mb,
            "mask_agreement_pct": agree * 100.0,
            "keep_rate_exact_pct": float(km_ex.mean() * 100.0),
            "keep_rate_approx_pct": float(km_ap.mean() * 100.0),
        })
        print(f"[4B R={R:5d}] ExactO(R2)={ex_m:7.2f}ms ({vram_ex_mb:.1f}MB) | Approx(m=512)={ap_m:6.2f}ms ({vram_ap_mb:.1f}MB) agree={agree*100:.2f}%", flush=True)
        del br_g

    # Downstream AP/VUS check on long U_Eva R3 series (L_tr >= 10,000) at R=8192: exact vs approx
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    long_recs = [r for r in manifest["splits"]["U_Eva"] if r["nominal_tr_index"] >= 10000][:10]
    acc_chk = []
    for rec in long_recs:
        raw, labels = load_series_csv(resolve_csv_path(rec))
        T, C = raw.shape
        tr = int(rec["nominal_tr_index"])
        mid = tr + (T - tr) // 2
        X_tr, X_ev, y_ev = raw[tr:mid], raw[mid:T], labels[mid:T]
        loc, sc = fit_scaler(X_tr, "HighBreakdown")
        Z_tr, Z_ev = (X_tr - loc) / sc, (X_ev - loc) / sc
        L_tr, L_ev = len(X_tr), len(X_ev)
        N_tr, N_ev = L_tr - WINDOW + 1, L_ev - WINDOW + 1
        R_u = min(8192, N_tr)
        ref_ids = np.linspace(0, N_tr - 1, R_u, dtype=np.int64)
        br_g = torch.from_numpy(flatten_windows_at(Z_tr, ref_ids)).to(device)
        km_ex, _ = compute_macro_3b_tiled_exact(br_g)
        km_ap, _ = compute_macro_3b_linear_approx(br_g, m_sub=512)
        view_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, WINDOW, axis=0)
        pe, pa = np.empty(N_ev), np.empty(N_ev)
        kex_g, kap_g = torch.from_numpy(km_ex).to(device), torch.from_numpy(km_ap).to(device)
        with torch.inference_mode():
            for s in range(0, N_ev, 2048):
                e = min(s + 2048, N_ev)
                qg = torch.from_numpy(np.ascontiguousarray(view_ev[s:e], dtype=np.float32).reshape(e - s, C * WINDOW) / math.sqrt(C * WINDOW)).to(device)
                dj = torch.cdist(qg, br_g, compute_mode="donot_use_mm_for_euclid_dist")
                pe[s:e] = torch.topk(dj[:, kex_g], 3, largest=False).values.mean(dim=1).cpu().numpy()
                pa[s:e] = torch.topk(dj[:, kap_g], 3, largest=False).values.mean(dim=1).cpu().numpy()
        period = find_length_rank_official(X_ev[:, 0], rank=1)
        me = evaluate_score_official_tsbad(y_ev, distribute_patch_scores_to_points(pe, WINDOW, L_ev), period, thre=250)
        ma = evaluate_score_official_tsbad(y_ev, distribute_patch_scores_to_points(pa, WINDOW, L_ev), period, thre=250)
        acc_chk.append({"file": rec["file"], "agree": float(np.mean(km_ex == km_ap) * 100), "ex_AP": me["AP"] * 100, "ap_AP": ma["AP"] * 100, "ex_VUS": me["VUS_PR"] * 100, "ap_VUS": ma["VUS_PR"] * 100})

    plot_4b_faiss_scaling(faiss_rows, macro_rows)
    return {"faiss_rows": faiss_rows, "macro_scaling_rows": macro_rows, "r8192_r3_accuracy_check": acc_chk}


def plot_4b_faiss_scaling(faiss_rows: list[dict], macro_rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["pdf.fonttype"] = 42

    df_f = pd.DataFrame(faiss_rows)
    df_m = pd.DataFrame(macro_rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    final_r = int(df_f["R"].max())
    approx_end = df_f[(df_f["R"] == final_r) & ~df_f["index"].str.startswith("FAISS-FlatL2")]
    recall_label_height = approx_end["query_med_ms"].max()

    for idx_name, lbl, col, mk in [
        ("FAISS-FlatL2", "FAISS FlatL2 (Exact CPU)", "#d62728", "o"),
        ("FAISS-IVFFlat", "FAISS IVFFlat (nprobe=32)", "#1f77b4", "s"),
        ("FAISS-HNSWFlat", "FAISS HNSWFlat (M=32)", "#2ca02c", "^"),
    ]:
        sub = df_f[df_f["index"].str.startswith(idx_name)]
        ax1.plot(sub["R"] / 1000.0, sub["query_med_ms"], label=lbl, color=col, marker=mk, lw=2.0)
        if idx_name != "FAISS-FlatL2":
            recall = sub.loc[sub["R"] == final_r, "recall_at_3"].iloc[0]
            offset = 8 if idx_name == "FAISS-IVFFlat" else 18
            ax1.annotate(
                f"{recall * 100:.1f}%",
                (final_r / 1000.0, recall_label_height),
                textcoords="offset points", xytext=(0, offset),
                ha="center", va="bottom", fontsize=7.5, color=col,
            )
    ax1.set_title("(a) Query latency and Recall@3 at R = 50k", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Reference Bank Size R (x 1,000 windows)", fontsize=9.5)
    ax1.set_ylabel("Query Latency for N_ev=10,000 (ms)", fontsize=9.5)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.plot(df_m["R"] / 1000.0, df_m["exact_O_R2_med_ms"], label="Macro-3b Exact Tiled O(R²)", color="#d62728", marker="o", lw=2.0)
    ax2.plot(df_m["R"] / 1000.0, df_m["approx_m512_med_ms"], label="Macro-3b Linear Approx (m=512)", color="#1f77b4", marker="s", lw=2.0)
    endpoint = df_m.loc[df_m["R"] == final_r].iloc[0]
    ax2.annotate(
        f"{endpoint['mask_agreement_pct']:.1f}% mask agreement",
        (final_r / 1000.0, endpoint["approx_m512_med_ms"]),
        textcoords="offset points", xytext=(0, 7), ha="right", fontsize=7.5, color="#1f77b4",
    )
    ax2.set_title("(b) Offline Cleaning Time on RTX 4090 (Exact vs Approx)", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Reference Bank Size R (x 1,000 windows)", fontsize=9.5)
    ax2.set_ylabel("Offline Bank Cleaning Time (ms)", fontsize=9.5)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig_vldb_faiss_scalability.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 4C: End-to-End (Encoding + Search) Latency for R1, R2, R3, High-Dim C=30
# ==============================================================================
def run_4c_e2e_latency(gpu_id: int, tsfm_py: str | None) -> dict:
    torch.set_num_threads(1)
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    cpu_dev = torch.device("cpu")
    rng = np.random.default_rng(2027)
    L_ev = 10000
    R = 2048
    out = {}

    # Helper to benchmark search latency for a given D
    def bench_search_ms(D_feat: int, N_q: int, dev: torch.device, n_warm: int = 15, n_rep: int = 10) -> tuple[float, float]:
        br = torch.randn((R, D_feat), device=dev, dtype=torch.float32)
        q = torch.randn((N_q, D_feat), device=dev, dtype=torch.float32)
        for _ in range(n_warm):
            for s in range(0, N_q, 2048):
                dj = torch.cdist(q[s : min(s + 2048, N_q)], br)
                _ = torch.topk(dj, 3, largest=False).values.mean(dim=1)
            _sync(dev)
        ts = []
        for _ in range(n_rep):
            _sync(dev)
            t0 = time.perf_counter()
            for s in range(0, N_q, 2048):
                dj = torch.cdist(q[s : min(s + 2048, N_q)], br)
                _ = torch.topk(dj, 3, largest=False).values.mean(dim=1)
            _sync(dev)
            ts.append((time.perf_counter() - t0) * 1000.0)
        return med_iqr(ts)

    # R3 Raw Robust: C=1 (D=96) and High-Dim C=30 (D=2880) on CPU (1 thread) & GPU
    for tag, C_dim in [("R3_Raw_C1_D96", 1), ("R3_Raw_C30_D2880", 30)]:
        X_syn = rng.normal(size=(L_ev + WINDOW - 1, C_dim)).astype(np.float32)
        D_w = C_dim * WINDOW
        inv_s = 1.0 / math.sqrt(float(D_w))
        for dname, dev, nw, nr in [("RTX4090", device, 15, 10), ("CPU_1T", cpu_dev, 5, 5)]:
            t_enc = []
            for i in range(nw + nr):
                _sync(dev)
                t0 = time.perf_counter()
                loc = np.median(X_syn, axis=0, keepdims=True)
                sc = np.maximum(np.percentile(X_syn, 75, axis=0, keepdims=True) - np.percentile(X_syn, 25, axis=0, keepdims=True), 1e-6)
                Z = (X_syn - loc) / sc
                vw = np.lib.stride_tricks.sliding_window_view(Z, WINDOW, axis=0)
                flat = np.ascontiguousarray(vw, dtype=np.float32).reshape(L_ev, D_w) * inv_s
                if dev.type == "cuda":
                    _ = torch.from_numpy(flat).to(dev)
                _sync(dev)
                if i >= nw:
                    t_enc.append((time.perf_counter() - t0) * 1000.0)
            em, ei = med_iqr(t_enc)
            sm, si = bench_search_ms(D_w, L_ev, dev, n_warm=nw, n_rep=nr)
            out[f"{tag}_{dname}"] = {"encode_med_ms": em, "encode_iqr_ms": ei, "search_med_ms": sm, "search_iqr_ms": si, "e2e_med_ms": em + sm}

    # R1 Native PaAno (C=1, C=19)
    PatchEncoderCls = load_paano_encoder_cls()
    for tag, C_dim in [("R1_PaAno_C1", 1), ("R1_PaAno_C19", 19)]:
        X_tr_syn = rng.normal(size=(3000, C_dim)).astype(np.float64)
        X_ev_syn = rng.normal(size=(L_ev + WINDOW - 1, C_dim)).astype(np.float64)
        model_gpu = train_paano_native(X_tr_syn, PatchEncoderCls, seed=2027, device=device)
        t0 = time.perf_counter()
        _ = train_paano_native(X_tr_syn, PatchEncoderCls, seed=2027, device=device)
        _sync(device)
        train_50ep_ms = (time.perf_counter() - t0) * 1000.0

        # GPU encode
        for _ in range(5):
            _ = encode_paano_windows(model_gpu, X_ev_syn, None, device)
            _sync(device)
        te = []
        for _ in range(10):
            _sync(device)
            t0 = time.perf_counter()
            _ = encode_paano_windows(model_gpu, X_ev_syn, None, device)
            _sync(device)
            te.append((time.perf_counter() - t0) * 1000.0)
        em, ei = med_iqr(te)
        sm, si = bench_search_ms(64, L_ev, device, n_warm=15, n_rep=10)
        out[f"{tag}_RTX4090"] = {"train_50ep_3k_ms": train_50ep_ms, "encode_med_ms": em, "encode_iqr_ms": ei, "search_med_ms": sm, "search_iqr_ms": si, "e2e_infer_ms": em + sm}

        # CPU 1-thread encode
        model_cpu = model_gpu.to(cpu_dev).eval()
        _ = encode_paano_windows(model_cpu, X_ev_syn, None, cpu_dev)
        te_c = []
        for _ in range(3):
            t0 = time.perf_counter()
            _ = encode_paano_windows(model_cpu, X_ev_syn, None, cpu_dev)
            te_c.append((time.perf_counter() - t0) * 1000.0)
        emc, eic = med_iqr(te_c)
        smc, sic = bench_search_ms(64, L_ev, cpu_dev, n_warm=3, n_rep=5)
        out[f"{tag}_CPU_1T"] = {"encode_med_ms": emc, "encode_iqr_ms": eic, "search_med_ms": smc, "search_iqr_ms": sic, "e2e_infer_ms": emc + smc}
        del model_gpu, model_cpu

    # R2 Chronos-2 120M via TSFM_PY helper subprocess (on quiet GPU 5)
    if tsfm_py and Path(tsfm_py).exists():
        c2_code = f"""
import json, math, time, os
import numpy as np
import torch
import torch.nn.functional as F
from chronos import Chronos2Pipeline

torch.set_num_threads(1)
dev_g = torch.device("cuda:{gpu_id}")
pipe = Chronos2Pipeline.from_pretrained({json.dumps(str(get_chronos2_dir()))}, device_map=str(dev_g), dtype=torch.bfloat16)
model = pipe.model.eval()
rng = np.random.default_rng(2027)
L_ev = {L_ev}
W = {WINDOW}

def enc(raw, starts, dev, m, ch_batch=512):
    C = raw.shape[1]
    view = np.lib.stride_tricks.sliding_window_view(raw, W, axis=0)
    wb = max(1, ch_batch // C)
    inv_c = 1.0 / math.sqrt(float(C))
    out_arr = np.empty((len(starts), C * 768), dtype=np.float16)
    with torch.inference_mode():
        for s in range(0, len(starts), wb):
            e = min(s + wb, len(starts))
            arr = np.ascontiguousarray(view[starts[s:e]], dtype=np.float32)
            B = arr.shape[0]
            flat = torch.from_numpy(arr.reshape(B * C, W)).to(dev)
            if dev.type == "cuda":
                g = torch.arange(B * C, device=dev, dtype=torch.long)
                eo, *_ = m.encode(context=flat, group_ids=g)
                tok = F.normalize(eo[0][:, :6, :].float().mean(dim=1), p=2, dim=1) * inv_c
            else:
                g = torch.arange(B * C, device=dev, dtype=torch.long)
                eo, *_ = m.encode(context=flat, group_ids=g)
                tok = F.normalize(eo[0][:, :6, :].float().mean(dim=1), p=2, dim=1) * inv_c
            out_arr[s:e] = tok.view(B, C * 768).to(torch.float16).cpu().numpy()
    return out_arr

res = {{}}
for C_dim in (1, 19):
    X = rng.normal(size=(L_ev + W - 1, C_dim)).astype(np.float32)
    for stride in (16, 1):
        starts = np.arange(0, L_ev, stride, dtype=np.int64)
        for _ in range(3):
            _ = enc(X, starts, dev_g, model)
            torch.cuda.synchronize(dev_g)
        ts = []
        n_r = 5 if stride == 16 else 3
        for _ in range(n_r):
            torch.cuda.synchronize(dev_g)
            t0 = time.perf_counter()
            _ = enc(X, starts, dev_g, model)
            torch.cuda.synchronize(dev_g)
            ts.append((time.perf_counter() - t0) * 1000.0)
        res[f"R2_C{{C_dim}}_stride{{stride}}_RTX4090"] = {{
            "n_windows": int(len(starts)), "D_feat": int(C_dim * 768),
            "encode_med_ms": float(np.median(ts)), "encode_iqr_ms": float(np.percentile(ts, 75) - np.percentile(ts, 25)),
        }}
        if C_dim == 1 and stride == 16:
            pipe_cpu = Chronos2Pipeline.from_pretrained({json.dumps(str(get_chronos2_dir()))}, device_map="cpu", dtype=torch.float32)
            m_c = pipe_cpu.model.eval()
            t0 = time.perf_counter()
            _ = enc(X, starts[:200], torch.device("cpu"), m_c, ch_batch=128)
            cpu_200_ms = (time.perf_counter() - t0) * 1000.0
            res["R2_C1_stride16_CPU_1T_extrap"] = {{
                "n_windows": int(len(starts)), "measured_200w_ms": cpu_200_ms,
                "encode_est_ms": cpu_200_ms * (len(starts) / 200.0),
            }}
print("C2_JSON_START:" + json.dumps(res))
"""
        proc = subprocess.run([tsfm_py, "-u", "-c", c2_code], capture_output=True, text=True, check=True)
        for line in proc.stdout.splitlines():
            if line.startswith("C2_JSON_START:"):
                c2_res = json.loads(line[len("C2_JSON_START:") :])
                for k, v in c2_res.items():
                    D_f = v.get("D_feat", 768)
                    nw_q = v["n_windows"]
                    dev_q = device if "RTX4090" in k else cpu_dev
                    sm, si = bench_search_ms(D_f, nw_q, dev_q, n_warm=10 if dev_q.type == "cuda" else 2, n_rep=8 if dev_q.type == "cuda" else 3)
                    v["search_med_ms"] = sm
                    v["search_iqr_ms"] = si
                    base_enc = v.get("encode_med_ms", v.get("encode_est_ms", 0.0))
                    v["e2e_med_ms"] = base_enc + sm
                    out[k] = v

    return out


def write_report(res_all: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md = ["# Stage 2 · Stream 4 报告：Task 2.3 算子公平重测、真实 FAISS (`R=50k`) 与端到端延迟\n"]

    if "4a_table6_parity" in res_all:
        md.append("## 一、Table 6 同构 PyTorch 算子公平重测 (`R=2048, D=64, N_ev=10,000`, `≥15` Warmups + `cuda.synchronize()`, Median ± IQR)\n")
        md.append("| 方法 | `R_eff` | Build Latency (ms) | Infer Latency (ms) | Reference bank (KiB) |")
        md.append("| :--- | :---: | :---: | :---: | :---: |")
        for m, v in res_all["4a_table6_parity"].items():
            md.append(f"| `{m}` | `{v['R_eff']}` | `{v['build_med_ms']:.2f} ± {v['build_iqr_ms']:.2f}` | `{v['infer_med_ms']:.2f} ± {v['infer_iqr_ms']:.2f}` | `{v['mem_kb']:.1f}` |")
        md.append("")

    if "4b_faiss_scaling" in res_all:
        md.append("## 二、真实 `FAISS` 索引可扩展性 (`R = 2,048 .. 50,000`, `D=64, N_ev=10,000`)\n")
        md.append("CPU 使用 8 线程。参考向量和查询来自合成聚类工作负载，召回率以同批 FlatL2 的前三名为准。索引内存为结构估算。\n")
        md.append("| `R` | FAISS 索引 | Build (ms) | 10k Query Median ± IQR (ms) | Estimated index (MiB) | `Recall@3` |")
        md.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
        for r in res_all["4b_faiss_scaling"]["faiss_rows"]:
            md.append(f"| `{r['R']}` | `{r['index']}` | `{r['build_ms']:.2f}` | `{r['query_med_ms']:.2f} ± {r['query_iqr_ms']:.2f}` | `{r['mem_mb']:.2f}` | `{r['recall_at_3']*100:.2f}%` |")
        md.append("")
        md.append("## 三、`Macro-3b` 离线洗库边界：精确分块 `O(R²)` vs 线性原型 `Macro-3b-Approx` (`m_sub=512`)\n")
        md.append("显存列为 PyTorch 峰值已分配显存，包含参考库张量。精确分块实现保留二次时间复杂度。\n")
        md.append("| `R` | Exact `O(R²)` Time (ms) | Exact peak (MiB) | Linear Approx Time (ms) | Approx peak (MiB) | Mask 一致率 |")
        md.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in res_all["4b_faiss_scaling"]["macro_scaling_rows"]:
            md.append(
                f"| `{r['R']}` | `{r['exact_O_R2_med_ms']:.2f} ± {r['exact_O_R2_iqr_ms']:.2f}` | `{r['exact_vram_mb']:.1f}` | "
                f"`{r['approx_m512_med_ms']:.2f} ± {r['approx_m512_iqr_ms']:.2f}` | `{r['approx_vram_mb']:.1f}` | `{r['mask_agreement_pct']:.2f}%` |"
            )
        md.append("")

    if "4c_e2e_latency" in res_all:
        md.append("## 四、端到端（Encoding + Search）延迟全景 (`L_ev=10,000`, `R=2048`)\n")
        md.append("使用合成输入分段计时。合计为编码与检索两段的中位数之和。吞吐按各配置实际编码的窗数计算。`CPU_1T_extrap` 的 Chronos-2 编码时间由 200 窗实测外推。\n")
        md.append("| 表征与配置 | 窗数 | Encode (ms) | Search (ms) | 合计 (ms) | 千窗/秒 |")
        md.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for k, v in res_all["4c_e2e_latency"].items():
            enc_v = v.get("encode_med_ms", v.get("encode_est_ms", 0.0))
            e2e_v = v.get("e2e_med_ms", v.get("e2e_infer_ms", enc_v + v.get("search_med_ms", 0.0)))
            n_windows = v.get("n_windows", 10_000)
            md.append(f"| `{k}` | {n_windows:,} | {enc_v:.2f} | {v['search_med_ms']:.2f} | {e2e_v:.2f} | {n_windows / e2e_v:.2f} |")
        md.append("")

    (OUT_DIR / "stream4_summary.json").write_text(json.dumps(res_all, indent=2))
    (OUT_DIR / "STREAM4_REPORT.md").write_text("\n".join(md))
    print(f"[STREAM 4 REPORT WRITTEN] {OUT_DIR / 'STREAM4_REPORT.md'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=5)
    ap.add_argument("--tsfm-py", default="")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    res_all = {
        "4a_table6_parity": run_4a_table6_parity(device),
        "4b_faiss_scaling": run_4b_faiss_and_macro_scaling(device),
        "4c_e2e_latency": run_4c_e2e_latency(args.gpu, args.tsfm_py or None),
    }
    write_report(res_all)


if __name__ == "__main__":
    main()
