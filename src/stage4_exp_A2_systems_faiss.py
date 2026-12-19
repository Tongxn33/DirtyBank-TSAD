#!/usr/bin/env python3
"""
Stage 4 Experiment A2: Systems Parity, Real High-Dim FAISS, Same-Kernel Macro-3b-Approx.

1) Table 7 GPU Timing Re-benchmark (Zero-inversion, Real 10%-Block Dirty Embeddings):
   - Real TSB-AD series (171_MITDB_id_2_Medical_tr_50000_1st_88864.csv) with explicit M1 10%
     localized anomaly block encoded by native R1 PaAno (D=64, R=2048, N_ev=10000), so
     Macro-3b-std / Macro-3b-IQR genuinely prune ~8-12% windows.
   - Unified identical 3-NN GPU inference function across dirty_3nn, b1_selftrim, p3b_std, p3b_iqr.
   - 3-second sustained GPU full-load warmup to stabilize clocks before timing.
   - Interleaved / shuffled round-robin over 20 rounds (both GEMM and no-MM), with
     torch.cuda.synchronize() and .cpu().numpy() included.
   - Direct <5% parity check vs E2E R1_PaAno_C1 search timing in the same steady-clock session.

2) High-Dimensional Real-Embedding CPU FAISS (D=64, 768, 2880 up to R=50,000):
   - D=64: real R1 PaAno embeddings from 171_MITDB (L=650,000, C=1)
   - D=768: real R2 Chronos-2 embeddings from 171_MITDB (via TSFM_PY subprocess)
   - D=2880: real R3 High-Breakdown raw windows (W=96, first 30 ch) from 172_SWaT (L=399,919, C=51)
   - CPU FAISS (8 threads): FlatL2, IVFFlat, HNSWFlat across R in {2048, 8192, 20000, 50000}.

3) Same-Kernel GPU GEMM Comparison: Macro-3b Exact Tiled O(R^2) vs Macro-3b-Approx (m_sub=512)
   across R in {2048, 8192, 20000, 50000} for D=64 and D=768.

4) Full Long-Series (N_tr >= 8,192) Downstream Accuracy Audit: Macro-3b-std Exact vs Approx
   (m_sub=512) on ALL valid matched-cohort Protocol A series with N_tr >= 8,192 for R3 (U & M)
   and R1 (U & M, seed 2027), reporting mean, median, IQR, min/max, and worst tail files.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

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
    rank_norm,
)
from tsbad_eval import (  # noqa: E402
    distribute_patch_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)
from task2_b2_paano_complete import (  # noqa: E402
    encode_windows as encode_paano_windows,
    inject_contamination,
    load_paano_encoder_cls,
    train_paano_native,
)
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at  # noqa: E402
from phase2_stream1_protoA_gaps_and_iqr import get_matched_cohort_files, load_series_csv  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "stage4_closure" / "exp_A2_systems"


def med_iqr(vals: list[float]) -> tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    return float(np.median(a)), float(np.percentile(a, 75) - np.percentile(a, 25))


def sustained_gpu_warmup(device: torch.device, seconds: float = 3.0) -> None:
    """Lock GPU boost clocks with sustained FP32 GEMM load for >= seconds."""
    a = torch.randn((2048, 2048), dtype=torch.float32, device=device)
    b = torch.randn((2048, 2048), dtype=torch.float32, device=device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        c = a @ b
    torch.cuda.synchronize(device)
    del a, b, c
    torch.cuda.empty_cache()


def run_unified_3nn_gpu(ze_g: torch.Tensor, bank_g: torch.Tensor, compute_mode: str, chunk_q: int = 4096) -> np.ndarray:
    """Exact identical GPU 3-NN inference path shared by dirty_3nn, b1_selftrim, p3b_std, p3b_iqr."""
    N_ev = ze_g.shape[0]
    k3 = min(3, bank_g.shape[0])
    out = np.empty(N_ev, dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, N_ev, chunk_q):
            e = min(s + chunk_q, N_ev)
            d = torch.cdist(ze_g[s:e], bank_g, compute_mode=compute_mode)
            out[s:e] = torch.topk(d, k3, largest=False).values.mean(dim=1).cpu().numpy()
    return out


def compute_macro_3b_tiled_gemm(
    zr_g: torch.Tensor,
    B: int = 8,
    m: int = 3,
    kappa: float = 2.5,
    q_floor: float = 0.65,
    scale_mode: str = "std",
    tile: int = 2048,
    compute_mode: str = "use_mm_for_euclid_dist_if_necessary",
) -> np.ndarray:
    """Memory-bounded tiled exact O(R^2) Macro-3b keep mask under specified torch.cdist mode."""
    R = int(zr_g.shape[0])
    bs = make_block_slices(R, B)
    B_eff = len(bs)
    min_to_blk = torch.full((R, B_eff), float("inf"), dtype=torch.float32, device=zr_g.device)
    own_blk = torch.empty(R, dtype=torch.int64, device=zr_g.device)
    for b, (lo, hi) in enumerate(bs):
        own_blk[lo:hi] = b

    with torch.inference_mode():
        for i0 in range(0, R, tile):
            i1 = min(i0 + tile, R)
            qi = zr_g[i0:i1]
            for b, (lo, hi) in enumerate(bs):
                for j0 in range(lo, hi, tile):
                    j1 = min(j0 + tile, hi)
                    d = torch.cdist(qi, zr_g[j0:j1], compute_mode=compute_mode)
                    bmin = d.min(dim=1).values
                    min_to_blk[i0:i1, b] = torch.minimum(min_to_blk[i0:i1, b], bmin)
        min_to_blk[torch.arange(R, device=zr_g.device), own_blk] = float("inf")
        ext_idx = min(max(0, m - 1), max(0, B_eff - 2))
        s_cons = torch.sort(min_to_blk, dim=1).values[:, ext_idx].cpu().numpy().astype(np.float64)

    med_c = float(np.median(s_cons))
    mad_c = 1.4826 * float(np.median(np.abs(s_cons - med_c)))
    if scale_mode == "std":
        scale_c = max(mad_c, 0.25 * float(np.std(s_cons)), 1e-8)
    else:
        iqr_c = (float(np.percentile(s_cons, 75.0)) - float(np.percentile(s_cons, 25.0))) / 1.349
        scale_c = max(mad_c, iqr_c, 1e-8)
    thr = max(med_c + float(kappa) * scale_c, float(np.quantile(s_cons, q_floor)))
    keep = s_cons <= thr
    if int(keep.sum()) < 5:
        keep = np.ones(R, dtype=bool)
    return keep


def compute_macro_3b_approx_gemm(
    zr_g: torch.Tensor,
    m_sub: int = 512,
    B: int = 8,
    m: int = 3,
    kappa: float = 2.5,
    q_floor: float = 0.65,
    scale_mode: str = "std",
    tile: int = 4096,
    compute_mode: str = "use_mm_for_euclid_dist_if_necessary",
) -> np.ndarray:
    """Linear O(R * m_sub) prototype-block Macro-3b keep mask under specified torch.cdist mode."""
    R = int(zr_g.shape[0])
    bs = make_block_slices(R, B)
    B_eff = len(bs)
    per_blk = max(4, m_sub // B_eff)
    sub_indices = []
    sub_slices = []
    own_blk = torch.empty(R, dtype=torch.int64, device=zr_g.device)
    cursor = 0
    for b, (lo, hi) in enumerate(bs):
        own_blk[lo:hi] = b
        k_b = min(per_blk, hi - lo)
        idx_b = np.linspace(lo, hi - 1, k_b, dtype=np.int64)
        sub_indices.append(idx_b)
        sub_slices.append((cursor, cursor + k_b))
        cursor += k_b
    sub_idx_t = torch.tensor(np.concatenate(sub_indices), dtype=torch.int64, device=zr_g.device)
    proto_g = zr_g[sub_idx_t]

    min_to_blk = torch.empty((R, B_eff), dtype=torch.float32, device=zr_g.device)
    with torch.inference_mode():
        for i0 in range(0, R, tile):
            i1 = min(i0 + tile, R)
            d = torch.cdist(zr_g[i0:i1], proto_g, compute_mode=compute_mode)
            for b, (slo, shi) in enumerate(sub_slices):
                min_to_blk[i0:i1, b] = d[:, slo:shi].min(dim=1).values
        min_to_blk[torch.arange(R, device=zr_g.device), own_blk] = float("inf")
        ext_idx = min(max(0, m - 1), max(0, B_eff - 2))
        s_cons = torch.sort(min_to_blk, dim=1).values[:, ext_idx].cpu().numpy().astype(np.float64)

    med_c = float(np.median(s_cons))
    mad_c = 1.4826 * float(np.median(np.abs(s_cons - med_c)))
    if scale_mode == "std":
        scale_c = max(mad_c, 0.25 * float(np.std(s_cons)), 1e-8)
    else:
        iqr_c = (float(np.percentile(s_cons, 75.0)) - float(np.percentile(s_cons, 25.0))) / 1.349
        scale_c = max(mad_c, iqr_c, 1e-8)
    thr = max(med_c + float(kappa) * scale_c, float(np.quantile(s_cons, q_floor)))
    keep = s_cons <= thr
    if int(keep.sum()) < 5:
        keep = np.ones(R, dtype=bool)
    return keep


def get_real_embeddings_mitdb_swat(device: torch.device, tsfm_py: str, *, only_table7: bool = False) -> dict[str, Any]:
    """
    Prepare REAL TSB-AD embeddings for A2.1 & A2.2:
      - MITDB 171 (len=650k, C=1):
          * Table 7 real 10%-block dirty R1 PaAno embeddings (R=2048, D=64, N_ev=10000)
          * FAISS D=64 real R1 PaAno embeddings (R_max=50000, N_ev=10000)
          * FAISS D=768 real R2 Chronos-2 embeddings (R_max=50000, N_ev=10000) via TSFM_PY
      - SWaT 172 (len=399,919, C=51 -> first 30 channels, W=96):
          * FAISS D=2880 real R3 High-Breakdown windows (R_max=50000, N_ev=10000)
    """
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    mitdb_rec = next(r for r in manifest["splits"]["U_Eva"] if r["file"].startswith("171_MITDB_id_2"))
    swat_rec = next(r for r in manifest["splits"]["M_Eva"] if r["file"].startswith("172_SWaT_id_2"))

    # 1. Load MITDB 171
    raw_u, y_u = load_series_csv(resolve_csv_path(mitdb_rec))
    tr_u = int(mitdb_rec["nominal_tr_index"])  # 50000
    X_tr_clean_u = raw_u[:tr_u]
    X_ev_u, y_ev_u = raw_u[tr_u:], y_u[tr_u:]

    # Train R1 PaAno on clean prefix [0:tr_u] (seed 2027)
    PatchEncoderCls = load_paano_encoder_cls()
    paano_model = train_paano_native(X_tr_clean_u, PatchEncoderCls, seed=2027, device=device)

    # Inject explicit 10% M1 localized anomaly burst from MITDB's own test anomalies into [0:tr_u]
    # for Table 7 real dirty-bank benchmark (so Macro-3b prunes ~8-12% real anomaly windows)
    from run_leakfree_protoB import get_event_spans
    spans = get_event_spans(y_ev_u)
    donors = [X_ev_u[s:e] for s, e in spans if e - s >= 20]
    X_tr_dirty_10, y_tr_dirty_10 = inject_contamination(
        X_tr_clean_u, donors, rho=0.10, morph="M1_SingleLong", rng=np.random.default_rng(2027)
    )
    N_tr_u = len(X_tr_dirty_10) - WINDOW + 1
    ref_ids_t7 = np.linspace(0, N_tr_u - 1, 2048, dtype=np.int64)
    ev_ids_t7 = np.arange(10000, dtype=np.int64)
    win_dirty_10 = np.lib.stride_tricks.sliding_window_view(y_tr_dirty_10, WINDOW).max(axis=1) > 0
    actual_bank_dirty_pct = float(win_dirty_10[ref_ids_t7].mean() * 100.0)

    zr_t7 = encode_paano_windows(paano_model, X_tr_dirty_10, ref_ids_t7, device).astype(np.float32)
    ze_t7 = encode_paano_windows(paano_model, X_ev_u[: 10000 + WINDOW], ev_ids_t7, device).astype(np.float32)
    if only_table7:
        return dict(zr_t7=zr_t7, ze_t7=ze_t7, t7_ref_ids=ref_ids_t7, t7_L_tr=len(X_tr_dirty_10),
                    t7_source=mitdb_rec["file"], t7_bank_dirty_pct=actual_bank_dirty_pct)

    # Extract 50,000 real R1 PaAno bank windows + 10,000 real query windows from MITDB 171
    # Use [0 : 300,000] for reference bank (50,000 evenly spaced windows) and [350,000 : 360,096] for 10k queries
    ref_ids_50k = np.linspace(0, 300000 - WINDOW, 50000, dtype=np.int64)
    ev_ids_50k = np.arange(350000, 360000, dtype=np.int64)
    zr_d64 = encode_paano_windows(paano_model, raw_u, ref_ids_50k, device).astype(np.float32)
    ze_d64 = encode_paano_windows(paano_model, raw_u, ev_ids_50k, device).astype(np.float32)
    del paano_model
    torch.cuda.empty_cache()

    # 2. Extract 50,000 real R2 Chronos-2 D=768 embeddings from MITDB 171 via TSFM_PY
    c2_cache = OUT_DIR / "tmp_mitdb_r2_d768_50k.npz"
    if not c2_cache.exists():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        gpu_idx = device.index if device.type == "cuda" else 0
        c2_script = f"""
import math, numpy as np, pandas as pd, torch, torch.nn.functional as F
from chronos import Chronos2Pipeline

dev = torch.device("cuda:{gpu_idx}")
pipe = Chronos2Pipeline.from_pretrained({json.dumps(str(get_chronos2_dir()))}, device_map=str(dev), dtype=torch.bfloat16)
model = pipe.model.eval()
df = pd.read_csv({json.dumps(str(resolve_csv_path(mitdb_rec)))})
raw = df.iloc[:, :-1].to_numpy(dtype=np.float32)
if raw.ndim == 1: raw = raw[:, None]
W = {WINDOW}
view = np.lib.stride_tricks.sliding_window_view(raw, W, axis=0)

def enc(starts):
    N = len(starts)
    out = np.empty((N, 768), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, N, 512):
            e = min(s + 512, N)
            arr = np.ascontiguousarray(view[starts[s:e]], dtype=np.float32).reshape(e - s, W)
            x = torch.from_numpy(arr).to(dev, non_blocking=True)
            g = torch.arange(e - s, device=dev, dtype=torch.long)
            eo, *_ = model.encode(context=x, group_ids=g)
            tok = eo[0][:, :6, :].float().mean(dim=1)
            tok = torch.nan_to_num(tok, nan=0.0, posinf=0.0, neginf=0.0)
            tok = F.normalize(tok, p=2, dim=1)
            out[s:e] = tok.cpu().numpy()
    return out

ref_ids = np.linspace(0, 300000 - W, 50000, dtype=np.int64)
ev_ids = np.arange(350000, 360000, dtype=np.int64)
zr = enc(ref_ids)
ze = enc(ev_ids)
np.savez({json.dumps(str(c2_cache))}, zr=zr, ze=ze)
print("SAVED_R2_D768_50K:", zr.shape, ze.shape)
"""
        res = subprocess.run([tsfm_py, "-c", c2_script], check=True, capture_output=True, text=True)
        print(res.stdout.strip(), flush=True)
    d768_npz = np.load(c2_cache)
    zr_d768 = np.ascontiguousarray(d768_npz["zr"], dtype=np.float32)
    ze_d768 = np.ascontiguousarray(d768_npz["ze"], dtype=np.float32)

    # 3. Extract 50,000 real R3 High-Breakdown D=2880 (C=30, W=96) windows from SWaT 172
    raw_m, _ = load_series_csv(resolve_csv_path(swat_rec))
    raw_m30 = raw_m[:, :30]
    loc_m, sc_m = fit_scaler(raw_m30[:200000], "HighBreakdown")
    scaled_m30 = np.clip((raw_m30 - loc_m) / sc_m, -1e6, 1e6).astype(np.float32)
    ref_ids_m = np.linspace(0, 250000 - WINDOW, 50000, dtype=np.int64)
    ev_ids_m = np.arange(300000, 310000, dtype=np.int64)
    zr_d2880 = flatten_windows_at(scaled_m30, ref_ids_m)
    ze_d2880 = flatten_windows_at(scaled_m30, ev_ids_m)

    return {
        "t7_source": mitdb_rec["file"],
        "t7_rho_pt_pct": 10.0,
        "t7_bank_dirty_pct": actual_bank_dirty_pct,
        "t7_ref_ids": ref_ids_t7,
        "t7_L_tr": len(X_tr_dirty_10),
        "zr_t7": zr_t7,
        "ze_t7": ze_t7,
        "d64_source": mitdb_rec["file"],
        "zr_d64": zr_d64,
        "ze_d64": ze_d64,
        "d768_source": mitdb_rec["file"],
        "zr_d768": zr_d768,
        "ze_d768": ze_d768,
        "d2880_source": f"{swat_rec['file']} (first 30/51 channels)",
        "zr_d2880": zr_d2880,
        "ze_d2880": ze_d2880,
    }


def benchmark_table7_steady_clock(data: dict[str, Any], device: torch.device, n_rounds: int = 20,
                                  *, samples: list | None = None) -> dict[str, Any]:
    """Interleaved 20-round Table 7 GPU benchmark on real 10%-block dirty embeddings."""
    zr_np = data["zr_t7"]
    ze_np = data["ze_t7"]
    ref_ids = data["t7_ref_ids"]
    L_tr = data["t7_L_tr"]
    R = len(ref_ids)
    N_ev = len(ze_np)
    zr_g = torch.tensor(zr_np, dtype=torch.float32, device=device)
    ze_g = torch.tensor(ze_np, dtype=torch.float32, device=device)
    tr_t = torch.tensor(ref_ids, dtype=torch.int64, device=device)
    bs10 = make_block_slices(R, 10)
    excl_w = np.abs(ref_ids[:, None] - ref_ids[None, :]) < WINDOW
    r5 = min(max(2, int(round(0.05 * R))), R - 1)
    r10 = min(max(3, int(round(0.10 * R))), R - 1)
    r20 = min(max(3, int(round(0.20 * R))), R - 1)
    L_ev_t7 = N_ev + WINDOW - 1

    def fit_weighted_kmeans_bank(x_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from sklearn.cluster import MiniBatchKMeans
        K = min(20, max(2, len(x_np) // 16))
        km = MiniBatchKMeans(n_clusters=K, random_state=2027, batch_size=1024, n_init=3, max_iter=100)
        labels = km.fit_predict(x_np.astype(np.float32))
        centers = km.cluster_centers_.astype(np.float64)
        uniq = np.unique(labels)
        centers = centers[uniq]
        K_eff = len(uniq)
        if K_eff == 1:
            return centers.astype(np.float32), np.ones(1, dtype=np.float32)
        c_norm = np.sum(centers * centers, axis=1)
        c_d = np.sqrt(np.maximum(c_norm[:, None] + c_norm[None, :] - 2.0 * (centers @ centers.T), 0.0))
        np.fill_diagonal(c_d, 0.0)
        avg_inter = np.maximum(np.sum(c_d, axis=1) / max(1, K_eff - 1), 1e-6)
        avg_inter = np.maximum(avg_inter, np.median(avg_inter) * 0.1 + 1e-6)
        n_blocks = 16
        block_ids = np.clip((ref_ids * n_blocks) // max(1, L_tr), 0, n_blocks - 1)
        weights = np.zeros(K_eff, dtype=np.float64)
        for idx_k, orig_k in enumerate(uniq):
            m = labels == orig_k
            freq = float(np.mean(m))
            b_cov = float(len(np.unique(block_ids[m]))) / n_blocks
            span = float(np.max(ref_ids[m]) - np.min(ref_ids[m])) / max(1.0, float(L_tr))
            weights[idx_k] = (freq * freq * (0.5 * (b_cov + span) + 1e-3)) / avg_inter[idx_k]
        w_sum = float(np.sum(weights))
        weights = weights / w_sum if w_sum > 1e-12 else np.ones(K_eff) / K_eff
        return centers.astype(np.float32), weights.astype(np.float32)

    methods = [
        "dirty_3nn",
        "order_k10",
        "order_k20",
        "b1_w2_ev5th",
        "b1_selftrim_w2_10",
        "softpatch_excl_lof",
        "norma_feat",
        "b2_rank_median",
        "p3a_B10_m4",
        "p3b_B8_m3_std25",
        "p3b_B8_m3_iqr25",
    ]

    results: dict[str, Any] = {
        "source_series": data["t7_source"],
        "contamination": "M1_SingleLong rho_pt=10.0%",
        "actual_bank_dirty_pct": round(data["t7_bank_dirty_pct"], 2),
        "R": R,
        "D": int(zr_np.shape[1]),
        "N_ev": N_ev,
        "n_rounds": n_rounds,
    }

    for mode_tag, c_mode in [
        ("gemm_default", "use_mm_for_euclid_dist_if_necessary"),
        ("exact_nomm", "donot_use_mm_for_euclid_dist"),
    ]:
        print(f"[A2.1] Running 3s steady-clock warmup + {n_rounds} interleaved rounds ({mode_tag})...", flush=True)
        sustained_gpu_warmup(device, seconds=3.0)

        # Precompute masks & R_eff once for inference benchmarking (and also time build per round!)
        with torch.inference_mode():
            rr_d = torch.cdist(zr_g, zr_g, compute_mode=c_mode)
            rr_ev = gpu_event_knn_chunk(rr_d, tr_t, delta_t=2 * WINDOW, max_events=3)[:, 2].cpu().numpy()
            keep_st = rr_ev <= float(np.quantile(rr_ev, 0.90))
            bank_st = zr_g[torch.tensor(keep_st, dtype=torch.bool, device=device)]

            lof_vals = compute_lof_from_dist_matrix(rr_d.cpu().numpy().astype(np.float64), k=20, excl_mask=excl_w)
            keep_lof = lof_vals <= float(np.quantile(lof_vals, 0.90))
            bank_lof = zr_g[torch.tensor(keep_lof, dtype=torch.bool, device=device)]
            w_lof_g = torch.tensor(np.clip(lof_vals[keep_lof], 1.0, 5.0), dtype=torch.float32, device=device)

            keep_std = compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="std")
            bank_std = zr_g[torch.tensor(keep_std, dtype=torch.bool, device=device)]

            keep_iqr = compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="iqr")
            bank_iqr = zr_g[torch.tensor(keep_iqr, dtype=torch.bool, device=device)]
            del rr_d

        # Pre-fit Weighted-kMeans centers & recurrence/span/separation weights for inference timing
        norma_centers_np, norma_w_np = fit_weighted_kmeans_bank(zr_np)
        norma_centers_g = torch.tensor(norma_centers_np, dtype=torch.float32, device=device)
        norma_w_g = torch.tensor(norma_w_np, dtype=torch.float32, device=device)

        r_eff_map = {
            "dirty_3nn": R,
            "order_k10": R,
            "order_k20": R,
            "b1_w2_ev5th": R,
            "b1_selftrim_w2_10": int(keep_st.sum()),
            "softpatch_excl_lof": int(keep_lof.sum()),
            "norma_feat": int(len(norma_centers_np)),
            "b2_rank_median": R,
            "p3a_B10_m4": R,
            "p3b_B8_m3_std25": int(keep_std.sum()),
            "p3b_B8_m3_iqr25": int(keep_iqr.sum()),
        }

        def do_build(mname: str) -> None:
            with torch.inference_mode():
                if mname in ("dirty_3nn", "order_k10", "order_k20", "b1_w2_ev5th", "b2_rank_median", "p3a_B10_m4"):
                    _ = zr_g.shape[0]
                elif mname == "b1_selftrim_w2_10":
                    rr = torch.cdist(zr_g, zr_g, compute_mode=c_mode)
                    ev = gpu_event_knn_chunk(rr, tr_t, delta_t=2 * WINDOW, max_events=3)[:, 2].cpu().numpy()
                    _ = ev <= float(np.quantile(ev, 0.90))
                elif mname == "softpatch_excl_lof":
                    rr = torch.cdist(zr_g, zr_g, compute_mode=c_mode).cpu().numpy().astype(np.float64)
                    lv = compute_lof_from_dist_matrix(rr, k=20, excl_mask=excl_w)
                    _ = lv <= float(np.quantile(lv, 0.90))
                elif mname == "norma_feat":
                    _ = fit_weighted_kmeans_bank(zr_np)
                elif mname == "p3b_B8_m3_std25":
                    rr = torch.cdist(zr_g, zr_g, compute_mode=c_mode)
                    _ = compute_macro_3b_keep_mask(rr, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="std")
                elif mname == "p3b_B8_m3_iqr25":
                    rr = torch.cdist(zr_g, zr_g, compute_mode=c_mode)
                    _ = compute_macro_3b_keep_mask(rr, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="iqr")

        def do_infer(mname: str) -> None:
            with torch.inference_mode():
                if mname == "dirty_3nn":
                    _ = run_unified_3nn_gpu(ze_g, zr_g, c_mode)
                elif mname == "b1_selftrim_w2_10":
                    _ = run_unified_3nn_gpu(ze_g, bank_st, c_mode)
                elif mname == "p3b_B8_m3_std25":
                    _ = run_unified_3nn_gpu(ze_g, bank_std, c_mode)
                elif mname == "p3b_B8_m3_iqr25":
                    _ = run_unified_3nn_gpu(ze_g, bank_iqr, c_mode)
                elif mname == "order_k10":
                    out = np.empty(N_ev, dtype=np.float32)
                    lo_r, hi_r = max(0, r10 - 1), min(R, r10 + 2)
                    for s in range(0, N_ev, 4096):
                        e = min(s + 4096, N_ev)
                        d = torch.cdist(ze_g[s:e], zr_g, compute_mode=c_mode)
                        sd = torch.sort(d, dim=1).values
                        out[s:e] = sd[:, lo_r:hi_r].mean(dim=1).cpu().numpy()
                elif mname == "order_k20":
                    out = np.empty(N_ev, dtype=np.float32)
                    lo_r, hi_r = max(0, r20 - 1), min(R, r20 + 2)
                    for s in range(0, N_ev, 4096):
                        e = min(s + 4096, N_ev)
                        d = torch.cdist(ze_g[s:e], zr_g, compute_mode=c_mode)
                        sd = torch.sort(d, dim=1).values
                        out[s:e] = sd[:, lo_r:hi_r].mean(dim=1).cpu().numpy()
                elif mname == "b1_w2_ev5th":
                    out = np.empty(N_ev, dtype=np.float32)
                    for s in range(0, N_ev, 4096):
                        e = min(s + 4096, N_ev)
                        d = torch.cdist(ze_g[s:e], zr_g, compute_mode=c_mode)
                        out[s:e] = gpu_event_knn_chunk(d, tr_t, delta_t=2 * WINDOW, max_events=5)[:, 4].cpu().numpy()
                elif mname == "softpatch_excl_lof":
                    out = np.empty(N_ev, dtype=np.float32)
                    for s in range(0, N_ev, 4096):
                        e = min(s + 4096, N_ev)
                        d = torch.cdist(ze_g[s:e], bank_lof, compute_mode=c_mode) * w_lof_g[None, :]
                        out[s:e] = torch.topk(d, 3, largest=False).values.mean(dim=1).cpu().numpy()
                elif mname == "norma_feat":
                    out = np.empty(N_ev, dtype=np.float32)
                    for s in range(0, N_ev, 4096):
                        e = min(s + 4096, N_ev)
                        d = torch.cdist(ze_g[s:e], norma_centers_g, compute_mode=c_mode)
                        out[s:e] = (d @ norma_w_g).cpu().numpy()
                elif mname == "b2_rank_median":
                    d0 = np.empty(N_ev, dtype=np.float64)
                    d5 = np.empty(N_ev, dtype=np.float64)
                    d10 = np.empty(N_ev, dtype=np.float64)
                    d20 = np.empty(N_ev, dtype=np.float64)
                    for s in range(0, N_ev, 4096):
                        e = min(s + 4096, N_ev)
                        d = torch.cdist(ze_g[s:e], zr_g, compute_mode=c_mode)
                        sd = torch.sort(d, dim=1).values
                        d0[s:e] = sd[:, :3].mean(dim=1).cpu().numpy()
                        d5[s:e] = sd[:, max(0, r5 - 1):min(R, r5 + 2)].mean(dim=1).cpu().numpy()
                        d10[s:e] = sd[:, max(0, r10 - 1):min(R, r10 + 2)].mean(dim=1).cpu().numpy()
                        d20[s:e] = sd[:, max(0, r20 - 1):min(R, r20 + 2)].mean(dim=1).cpu().numpy()
                    p0 = distribute_patch_scores_to_points(d0, WINDOW, L_ev_t7)
                    p5 = distribute_patch_scores_to_points(d5, WINDOW, L_ev_t7)
                    p10 = distribute_patch_scores_to_points(d10, WINDOW, L_ev_t7)
                    p20 = distribute_patch_scores_to_points(d20, WINDOW, L_ev_t7)
                    _ = np.median(np.vstack([rank_norm(p0), rank_norm(p5), rank_norm(p10), rank_norm(p20)]), axis=0)
                elif mname == "p3a_B10_m4":
                    out = np.empty(N_ev, dtype=np.float32)
                    for s in range(0, N_ev, 4096):
                        e = min(s + 4096, N_ev)
                        d = torch.cdist(ze_g[s:e], zr_g, compute_mode=c_mode)
                        bmins = torch.stack([d[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
                        out[s:e] = torch.sort(bmins, dim=1).values[:, 3].cpu().numpy()

        # 5 interleaved warmup rounds
        rng = np.random.default_rng(2027)
        for _ in range(5):
            for mname in rng.permutation(methods):
                do_build(str(mname))
                do_infer(str(mname))
        torch.cuda.synchronize(device)

        build_times = {m: [] for m in methods}
        infer_times = {m: [] for m in methods}
        for _ in range(n_rounds):
            for mname in rng.permutation(methods):
                m_s = str(mname)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                do_build(m_s)
                torch.cuda.synchronize(device)
                build_times[m_s].append((time.perf_counter() - t0) * 1000.0)

                torch.cuda.synchronize(device)
                t1 = time.perf_counter()
                do_infer(m_s)
                torch.cuda.synchronize(device)
                infer_times[m_s].append((time.perf_counter() - t1) * 1000.0)

        mode_res = {}
        for m in methods:
            if samples is not None:
                samples.extend(dict(mode=mode_tag, method=m, round=i+1, build_ms=b, infer_ms=t)
                               for i,(b,t) in enumerate(zip(build_times[m],infer_times[m])))
            bm, bi = med_iqr(build_times[m])
            im, ii = med_iqr(infer_times[m])
            mode_res[m] = {
                "R_eff": r_eff_map[m],
                "bank_kib": round(r_eff_map[m] * 64 * 4 / 1024.0, 2),
                "build_med_ms": round(bm, 4),
                "build_iqr_ms": round(bi, 4),
                "infer_med_ms": round(im, 4),
                "infer_iqr_ms": round(ii, 4),
            }
        results[mode_tag] = mode_res

        # Also measure exact E2E search parity (R=2048, D=64, N_ev=10000) in same steady-clock session
        e2e_s = []
        for _ in range(n_rounds):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = run_unified_3nn_gpu(ze_g, zr_g, c_mode)
            torch.cuda.synchronize(device)
            e2e_s.append((time.perf_counter() - t0) * 1000.0)
        em, ei = med_iqr(e2e_s)
        t7_dirty = mode_res["dirty_3nn"]["infer_med_ms"]
        rel_diff_pct = abs(em - t7_dirty) / max(1e-9, t7_dirty) * 100.0
        results[f"{mode_tag}_e2e_search_parity"] = {
            "e2e_search_med_ms": round(em, 4),
            "e2e_search_iqr_ms": round(ei, 4),
            "t7_dirty_med_ms": t7_dirty,
            "rel_diff_pct": round(rel_diff_pct, 2),
        }
        print(f"  [{mode_tag}] dirty_3nn={t7_dirty:.3f}ms, st={mode_res['b1_selftrim_w2_10']['infer_med_ms']:.3f}ms (R={r_eff_map['b1_selftrim_w2_10']}), 3b_std={mode_res['p3b_B8_m3_std25']['infer_med_ms']:.3f}ms (R={r_eff_map['p3b_B8_m3_std25']}), 3b_iqr={mode_res['p3b_B8_m3_iqr25']['infer_med_ms']:.3f}ms (R={r_eff_map['p3b_B8_m3_iqr25']}), E2E_diff={rel_diff_pct:.2f}%", flush=True)

    return results


def benchmark_highdim_faiss_and_samekernel_3b(data: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Real-embedding CPU FAISS (D=64, 768, 2880) + same-kernel GPU GEMM Macro-3b Exact vs Approx."""
    faiss.omp_set_num_threads(8)
    faiss_rows = []

    specs = [
        (64, data["d64_source"], data["zr_d64"], data["ze_d64"], [2048, 8192, 20000, 50000]),
        (768, data["d768_source"], data["zr_d768"], data["ze_d768"], [2048, 8192, 20000, 50000]),
        (2880, data["d2880_source"], data["zr_d2880"], data["ze_d2880"], [2048, 8192, 20000, 50000]),
    ]

    for D, src_name, zr_full, ze_full, r_list in specs:
        for R in r_list:
            idx_sub = np.linspace(0, len(zr_full) - 1, R, dtype=np.int64)
            xb = np.ascontiguousarray(zr_full[idx_sub], dtype=np.float32)
            xq = np.ascontiguousarray(ze_full, dtype=np.float32)

            # 1) Exact FlatL2 (also serves as ground-truth top-3 for Recall@3)
            t0 = time.perf_counter()
            idx_flat = faiss.IndexFlatL2(D)
            idx_flat.add(xb)
            b_flat = (time.perf_counter() - t0) * 1000.0
            # Warmup + measure
            _, gt_I = idx_flat.search(xq, 3)
            n_rep = 5 if (D <= 768 and R <= 20000) else 3
            q_flat_list = []
            for _ in range(n_rep):
                t0 = time.perf_counter()
                _, _ = idx_flat.search(xq, 3)
                q_flat_list.append((time.perf_counter() - t0) * 1000.0)
            qf_m, qf_i = med_iqr(q_flat_list)
            mem_flat = R * D * 4 / (1024.0 * 1024.0)
            faiss_rows.append({
                "D": D, "source": src_name, "R": R, "index": "FAISS-FlatL2",
                "build_ms": round(b_flat, 3), "query_med_ms": round(qf_m, 3), "query_iqr_ms": round(qf_i, 3),
                "mem_mib": round(mem_flat, 2), "recall_at_3_pct": 100.0,
            })

            # 2) IVFFlat
            nlist = min(max(32, int(round(4.0 * math.sqrt(R)))), max(32, R // 16))
            nprobe = min(32, nlist)
            t0 = time.perf_counter()
            quant = faiss.IndexFlatL2(D)
            idx_ivf = faiss.IndexIVFFlat(quant, D, nlist, faiss.METRIC_L2)
            idx_ivf.train(xb)
            idx_ivf.add(xb)
            idx_ivf.nprobe = nprobe
            b_ivf = (time.perf_counter() - t0) * 1000.0
            _, ivf_I = idx_ivf.search(xq, 3)
            q_ivf_list = []
            for _ in range(n_rep):
                t0 = time.perf_counter()
                _, _ = idx_ivf.search(xq, 3)
                q_ivf_list.append((time.perf_counter() - t0) * 1000.0)
            qi_m, qi_i = med_iqr(q_ivf_list)
            rec_ivf = float(np.mean([len(set(a) & set(b)) / 3.0 for a, b in zip(gt_I, ivf_I)]) * 100.0)
            mem_ivf = (R * D * 4 + nlist * D * 4 + R * 8) / (1024.0 * 1024.0)
            faiss_rows.append({
                "D": D, "source": src_name, "R": R, "index": f"FAISS-IVFFlat(nl={nlist},np={nprobe})",
                "build_ms": round(b_ivf, 3), "query_med_ms": round(qi_m, 3), "query_iqr_ms": round(qi_i, 3),
                "mem_mib": round(mem_ivf, 2), "recall_at_3_pct": round(rec_ivf, 2),
            })

            # 3) HNSWFlat (M=32, efSearch=64)
            t0 = time.perf_counter()
            idx_hnsw = faiss.IndexHNSWFlat(D, 32)
            idx_hnsw.hnsw.efConstruction = 64
            idx_hnsw.add(xb)
            idx_hnsw.hnsw.efSearch = 64
            b_hnsw = (time.perf_counter() - t0) * 1000.0
            _, hnsw_I = idx_hnsw.search(xq, 3)
            q_hnsw_list = []
            for _ in range(n_rep):
                t0 = time.perf_counter()
                _, _ = idx_hnsw.search(xq, 3)
                q_hnsw_list.append((time.perf_counter() - t0) * 1000.0)
            qh_m, qh_i = med_iqr(q_hnsw_list)
            rec_hnsw = float(np.mean([len(set(a) & set(b)) / 3.0 for a, b in zip(gt_I, hnsw_I)]) * 100.0)
            mem_hnsw = (R * D * 4 + R * 32 * 2 * 4) / (1024.0 * 1024.0)
            faiss_rows.append({
                "D": D, "source": src_name, "R": R, "index": "FAISS-HNSWFlat(M=32,ef=64)",
                "build_ms": round(b_hnsw, 3), "query_med_ms": round(qh_m, 3), "query_iqr_ms": round(qh_i, 3),
                "mem_mib": round(mem_hnsw, 2), "recall_at_3_pct": round(rec_hnsw, 2),
            })
            print(f"  [FAISS D={D} R={R}] Flat={qf_m:.1f}ms | IVF={qi_m:.1f}ms (rec={rec_ivf:.2f}%) | HNSW={qh_m:.1f}ms (rec={rec_hnsw:.2f}%)", flush=True)
            del idx_flat, idx_ivf, idx_hnsw
            gc.collect()

    # Same-kernel GPU GEMM Macro-3b Exact Tiled O(R^2) vs Approx (m_sub=512)
    print("[A2.2] Same-kernel GPU GEMM Macro-3b Exact vs Approx (D=64 & D=768)...", flush=True)
    sustained_gpu_warmup(device, seconds=2.0)
    macro_gemm_rows = []
    gemm_mode = "use_mm_for_euclid_dist_if_necessary"
    for D, src_name, zr_full in [(64, data["d64_source"], data["zr_d64"]), (768, data["d768_source"], data["zr_d768"])]:
        for R in [2048, 8192, 20000, 50000]:
            idx_sub = np.linspace(0, len(zr_full) - 1, R, dtype=np.int64)
            zr_g = torch.tensor(zr_full[idx_sub], dtype=torch.float32, device=device)

            # Warmup
            _ = compute_macro_3b_tiled_gemm(zr_g, compute_mode=gemm_mode)
            _ = compute_macro_3b_approx_gemm(zr_g, m_sub=512, compute_mode=gemm_mode)
            torch.cuda.synchronize(device)

            # Exact tiled GEMM
            torch.cuda.reset_peak_memory_stats(device)
            t_ex = []
            keep_ex = None
            n_rep = 7 if R <= 20000 else 5
            for _ in range(n_rep):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                keep_ex = compute_macro_3b_tiled_gemm(zr_g, compute_mode=gemm_mode)
                torch.cuda.synchronize(device)
                t_ex.append((time.perf_counter() - t0) * 1000.0)
            vram_ex = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

            # Approx m_sub=512 GEMM
            torch.cuda.reset_peak_memory_stats(device)
            t_ap = []
            keep_ap = None
            for _ in range(n_rep):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                keep_ap = compute_macro_3b_approx_gemm(zr_g, m_sub=512, compute_mode=gemm_mode)
                torch.cuda.synchronize(device)
                t_ap.append((time.perf_counter() - t0) * 1000.0)
            vram_ap = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

            ex_m, ex_i = med_iqr(t_ex)
            ap_m, ap_i = med_iqr(t_ap)
            agree = float(np.mean(keep_ex == keep_ap) * 100.0)
            p_ex = ~keep_ex
            p_ap = ~keep_ap
            p_union = int(np.sum(p_ex | p_ap))
            p_inter = int(np.sum(p_ex & p_ap))
            p_jacc = (100.0 * p_inter / p_union) if p_union > 0 else 100.0
            macro_gemm_rows.append({
                "D": D, "source": src_name, "R": R, "kernel": "GEMM_same_kernel",
                "exact_gemm_med_ms": round(ex_m, 3), "exact_gemm_iqr_ms": round(ex_i, 3),
                "exact_vram_mib": round(vram_ex, 2),
                "approx_gemm_med_ms": round(ap_m, 3), "approx_gemm_iqr_ms": round(ap_i, 3),
                "approx_vram_mib": round(vram_ap, 2),
                "same_kernel_speedup": round(ex_m / max(1e-9, ap_m), 2),
                "mask_agree_pct": round(agree, 2),
                "pruned_jaccard_pct": round(p_jacc, 2),
                "keep_exact_pct": round(float(keep_ex.mean() * 100.0), 2),
                "keep_approx_pct": round(float(keep_ap.mean() * 100.0), 2),
            })
            print(f"  [Macro3b-GEMM D={D} R={R}] Exact={ex_m:.2f}ms ({vram_ex:.1f}MiB) | Approx={ap_m:.2f}ms ({vram_ap:.1f}MiB) | Speedup={ex_m/ap_m:.1f}x | Agree={agree:.2f}%", flush=True)
            del zr_g
            torch.cuda.empty_cache()

    return {"faiss_rows": faiss_rows, "macro_gemm_rows": macro_gemm_rows}


def audit_long_series_approx_vs_exact(device: torch.device) -> dict[str, Any]:
    """Evaluate Macro-3b-std Exact vs Approx (m_sub=512) on ALL matched Protocol A series with N_tr >= 8192 (R3 + R1)."""
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    PatchEncoderCls = load_paano_encoder_cls()
    gemm_mode = "use_mm_for_euclid_dist_if_necessary"

    all_rows = []
    summaries = {}

    for paradigm in ("R3_RawRobust", "R1_PaAno"):
        for sp in ("U_Eva", "M_Eva"):
            matched = set(get_matched_cohort_files(sp))
            long_recs = []
            for rec in manifest["splits"][sp]:
                if rec["file"] not in matched:
                    continue
                fn = rec["file"]
                T = int(rec["length"])
                tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
                L_tr = (T - tr) // 2
                if L_tr - WINDOW + 1 >= 8192:
                    long_recs.append(rec)
            print(f"[A2.3] Long-series R=8192 Exact vs Approx: {paradigm} {sp} (n={len(long_recs)})...", flush=True)

            sub_rows = []
            for rec in long_recs:
                fn = rec["file"]
                raw, labels = load_series_csv(resolve_csv_path(rec))
                T, C = raw.shape
                tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
                mid = tr + (T - tr) // 2
                X_tr, y_tr = raw[tr:mid], labels[tr:mid]
                X_ev, y_ev = raw[mid:T], labels[mid:T]
                L_tr, L_ev = len(y_tr), len(y_ev)
                N_tr = L_tr - WINDOW + 1
                ref_ids = np.linspace(0, N_tr - 1, 8192, dtype=np.int64)
                ev_ids = np.arange(L_ev - WINDOW + 1, dtype=np.int64)
                period = find_length_rank_official(X_ev[:, 0])

                if paradigm == "R3_RawRobust":
                    loc, sc = fit_scaler(X_tr, "HighBreakdown")
                    s_tr = np.clip((X_tr - loc) / sc, -1e6, 1e6).astype(np.float32)
                    s_ev = np.clip((X_ev - loc) / sc, -1e6, 1e6).astype(np.float32)
                    zr = flatten_windows_at(s_tr, ref_ids)
                    ze = flatten_windows_at(s_ev, ev_ids)
                else:
                    model = train_paano_native(X_tr, PatchEncoderCls, seed=2027, device=device)
                    zr = encode_paano_windows(model, X_tr, ref_ids, device).astype(np.float32)
                    ze = encode_paano_windows(model, X_ev, ev_ids, device).astype(np.float32)
                    del model
                    torch.cuda.empty_cache()

                zr_g = torch.tensor(zr, dtype=torch.float32, device=device)
                ze_g = torch.tensor(ze, dtype=torch.float32, device=device)
                keep_ex = compute_macro_3b_tiled_gemm(zr_g, scale_mode="std", compute_mode=gemm_mode)
                keep_ap = compute_macro_3b_approx_gemm(zr_g, m_sub=512, scale_mode="std", compute_mode=gemm_mode)
                agree = float(np.mean(keep_ex == keep_ap) * 100.0)

                sc_ex = distribute_patch_scores_to_points(
                    run_unified_3nn_gpu(ze_g, zr_g[torch.tensor(keep_ex, device=device)], gemm_mode), WINDOW, L_ev
                )
                sc_ap = distribute_patch_scores_to_points(
                    run_unified_3nn_gpu(ze_g, zr_g[torch.tensor(keep_ap, device=device)], gemm_mode), WINDOW, L_ev
                )
                m_ex = evaluate_score_official_tsbad(y_ev, sc_ex, period, thre=250)
                m_ap = evaluate_score_official_tsbad(y_ev, sc_ap, period, thre=250)
                row = {
                    "paradigm": paradigm, "split": sp, "file": fn, "source_group": rec["source_group"],
                    "train_pos": int(y_tr.sum()), "mask_agree_pct": round(agree, 2),
                    "exact_AP": m_ex["AP"] * 100.0, "approx_AP": m_ap["AP"] * 100.0,
                    "dAP_pp": (m_ap["AP"] - m_ex["AP"]) * 100.0,
                    "exact_VUS": m_ex["VUS_PR"] * 100.0, "approx_VUS": m_ap["VUS_PR"] * 100.0,
                    "dVUS_pp": (m_ap["VUS_PR"] - m_ex["VUS_PR"]) * 100.0,
                }
                sub_rows.append(row)
                all_rows.append(row)
                del zr_g, ze_g
                torch.cuda.empty_cache()

            df_s = pd.DataFrame(sub_rows)
            dap = df_s["dAP_pp"].to_numpy()
            dvus = df_s["dVUS_pp"].to_numpy()
            worst = df_s.reindex(df_s["dAP_pp"].abs().sort_values(ascending=False).index).head(5)
            summaries[f"{paradigm}_{sp}"] = {
                "n_files": int(len(df_s)),
                "exact_mean_AP": round(float(df_s["exact_AP"].mean()), 2),
                "approx_mean_AP": round(float(df_s["approx_AP"].mean()), 2),
                "mean_dAP_pp": round(float(np.mean(dap)), 2),
                "median_dAP_pp": round(float(np.median(dap)), 2),
                "iqr_dAP_pp": round(float(np.percentile(dap, 75) - np.percentile(dap, 25)), 2),
                "min_dAP_pp": round(float(np.min(dap)), 2),
                "max_dAP_pp": round(float(np.max(dap)), 2),
                "exact_mean_VUS": round(float(df_s["exact_VUS"].mean()), 2),
                "approx_mean_VUS": round(float(df_s["approx_VUS"].mean()), 2),
                "mean_dVUS_pp": round(float(np.mean(dvus)), 2),
                "median_dVUS_pp": round(float(np.median(dvus)), 2),
                "mean_mask_agree_pct": round(float(df_s["mask_agree_pct"].mean()), 2),
                "top5_abs_deviations": [
                    {"file": r["file"], "dAP_pp": round(float(r["dAP_pp"]), 2), "dVUS_pp": round(float(r["dVUS_pp"]), 2), "mask_agree_pct": float(r["mask_agree_pct"])}
                    for _, r in worst.iterrows()
                ],
            }
            print(f"  -> {paradigm}_{sp} (n={len(df_s)}): mean dAP={np.mean(dap):+.2f}, med={np.median(dap):+.2f}, min={np.min(dap):+.2f}, max={np.max(dap):+.2f}", flush=True)

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "a2_long_series_r8192_exact_vs_approx.csv", index=False)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--tsfm-py", type=str, required=True)
    parser.add_argument("--only-t7-and-gemm", action="store_true", help="Re-run Table 7 steady-clock and same-kernel GEMM Jaccard/timing, preserving existing FAISS & R=8192 audit.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")
    t0 = time.monotonic()

    data = get_real_embeddings_mitdb_swat(device, args.tsfm_py)
    t7_res = benchmark_table7_steady_clock(data, device, n_rounds=20)
    if args.only_t7_and_gemm and (OUT_DIR / "exp_A2_summary.json").exists():
        prev = json.loads((OUT_DIR / "exp_A2_summary.json").read_text())
        # Re-run only the same-kernel GEMM section (with pruned_jaccard_pct) while keeping FAISS & R=8192 intact
        sustained_gpu_warmup(device, seconds=2.0)
        macro_gemm_rows = []
        gemm_mode = "use_mm_for_euclid_dist_if_necessary"
        for D, src_name, zr_full in [(64, data["d64_source"], data["zr_d64"]), (768, data["d768_source"], data["zr_d768"])]:
            for R in [2048, 8192, 20000, 50000]:
                idx_sub = np.linspace(0, len(zr_full) - 1, R, dtype=np.int64)
                zr_g = torch.tensor(zr_full[idx_sub], dtype=torch.float32, device=device)
                _ = compute_macro_3b_tiled_gemm(zr_g, compute_mode=gemm_mode)
                _ = compute_macro_3b_approx_gemm(zr_g, m_sub=512, compute_mode=gemm_mode)
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                t_ex, keep_ex = [], None
                n_rep = 7 if R <= 20000 else 5
                for _ in range(n_rep):
                    torch.cuda.synchronize(device); ts = time.perf_counter()
                    keep_ex = compute_macro_3b_tiled_gemm(zr_g, compute_mode=gemm_mode)
                    torch.cuda.synchronize(device); t_ex.append((time.perf_counter() - ts) * 1000.0)
                vram_ex = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                torch.cuda.reset_peak_memory_stats(device)
                t_ap, keep_ap = [], None
                for _ in range(n_rep):
                    torch.cuda.synchronize(device); ts = time.perf_counter()
                    keep_ap = compute_macro_3b_approx_gemm(zr_g, m_sub=512, compute_mode=gemm_mode)
                    torch.cuda.synchronize(device); t_ap.append((time.perf_counter() - ts) * 1000.0)
                vram_ap = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                ex_m, ex_i = med_iqr(t_ex); ap_m, ap_i = med_iqr(t_ap)
                agree = float(np.mean(keep_ex == keep_ap) * 100.0)
                p_ex, p_ap = ~keep_ex, ~keep_ap
                p_union = int(np.sum(p_ex | p_ap)); p_inter = int(np.sum(p_ex & p_ap))
                p_jacc = (100.0 * p_inter / p_union) if p_union > 0 else 100.0
                macro_gemm_rows.append({
                    "D": D, "source": src_name, "R": R, "kernel": "GEMM_same_kernel",
                    "exact_gemm_med_ms": round(ex_m, 3), "exact_gemm_iqr_ms": round(ex_i, 3),
                    "exact_vram_mib": round(vram_ex, 2),
                    "approx_gemm_med_ms": round(ap_m, 3), "approx_gemm_iqr_ms": round(ap_i, 3),
                    "approx_vram_mib": round(vram_ap, 2),
                    "same_kernel_speedup": round(ex_m / max(1e-9, ap_m), 2),
                    "mask_agree_pct": round(agree, 2),
                    "pruned_jaccard_pct": round(p_jacc, 2),
                    "keep_exact_pct": round(float(keep_ex.mean() * 100.0), 2),
                    "keep_approx_pct": round(float(keep_ap.mean() * 100.0), 2),
                })
                print(f"  [Macro3b-GEMM D={D} R={R}] Exact={ex_m:.2f}ms | Approx={ap_m:.2f}ms | Speedup={ex_m/ap_m:.1f}x | Agree={agree:.2f}% | PrunedJacc={p_jacc:.1f}%", flush=True)
                del zr_g; torch.cuda.empty_cache()
        faiss_res = {"faiss_rows": prev["highdim_faiss_and_samekernel_3b"]["faiss_rows"], "macro_gemm_rows": macro_gemm_rows}
        acc_res = prev["long_series_r8192_exact_vs_approx"]
    else:
        faiss_res = benchmark_highdim_faiss_and_samekernel_3b(data, device)
        acc_res = audit_long_series_approx_vs_exact(device)

    summary = {
        "gpu_name": torch.cuda.get_device_name(device),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "table7_steady_clock": t7_res,
        "highdim_faiss_and_samekernel_3b": faiss_res,
        "long_series_r8192_exact_vs_approx": acc_res,
    }
    (OUT_DIR / "exp_A2_summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(faiss_res["faiss_rows"]).to_csv(OUT_DIR / "a2_highdim_faiss.csv", index=False)
    pd.DataFrame(faiss_res["macro_gemm_rows"]).to_csv(OUT_DIR / "a2_macro3b_samekernel_gemm.csv", index=False)
    # Remove any temporary large R2 embedding cache created during extraction
    tmp_npz = OUT_DIR / "tmp_mitdb_r2_d768_50k.npz"
    if tmp_npz.exists():
        tmp_npz.unlink()
    print(f"EXP_A2_COMPLETE ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
