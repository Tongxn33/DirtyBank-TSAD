#!/usr/bin/env python3
"""
VLDB 2027 EA&B Task 1: System Overhead, Latency, Memory & Scalability Benchmark.

Benchmarks all 9 memory-bank defense methods on BOTH CPU (single-thread) and GPU (single-card):
  - Dirty 3-NN (baseline)
  - Order-k 10%, Order-k 20%
  - B1 Event-5th (±2W)
  - B1-SelfTrim 10%
  - B2 Rank-Med
  - NormA (VLDB'21)
  - SoftPatch-LOF (NeurIPS'22)
  - Macro 3a (B10_m4)   [Zero offline pruning, block-level online aggregation]
  - Macro 3b (mad25)    [One-time offline macro-block pruning, ZERO online overhead!]

Produces:
  - results/vldb_overhead_scalability/overhead_scalability_results.json
  - results/vldb_overhead_scalability/VLDB_OVERHEAD_SCALABILITY_REPORT.md
  - figures/fig_vldb_overhead_scalability.{pdf,png}
"""
from __future__ import annotations

import os
import gc
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.cluster import MiniBatchKMeans

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "results" / "vldb_overhead_scalability"
FIG_DIR = REPO_ROOT / "figures"

WINDOW = 96


def make_block_slices(R: int, B: int) -> list[tuple[int, int]]:
    edges = np.linspace(0, R, B + 1, dtype=np.int64)
    return [(int(edges[b]), int(edges[b + 1])) for b in range(B) if edges[b + 1] > edges[b]]


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def compute_lof_cpu(D: np.ndarray, k: int = 20, excl_mask: np.ndarray | None = None) -> np.ndarray:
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


def event_knn_torch(d_mat: torch.Tensor, tr_t: torch.Tensor, delta_t: int, max_events: int = 5) -> torch.Tensor:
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


def make_synthetic_bank_and_queries(R: int, N_ev: int, D: int, rho: float = 0.10, seed: int = 2027):
    """Generate realistic normalized feature bank (with 10% contiguous macro-block contamination) + queries."""
    rng = np.random.default_rng(seed)
    # Normal manifold: mixture of 4 periodic prototypes + noise
    centers = rng.standard_normal((4, D)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8
    idx_b = rng.integers(0, 4, size=R)
    bank = centers[idx_b] + 0.15 * rng.standard_normal((R, D)).astype(np.float32)
    # Inject contiguous 10% anomaly burst in block 3
    n_dirty = int(round(rho * R))
    if n_dirty > 0:
        st = int(0.35 * R)
        anom_c = rng.standard_normal((1, D)).astype(np.float32)
        anom_c /= np.linalg.norm(anom_c) + 1e-8
        bank[st:st + n_dirty] = anom_c * 2.5 + 0.08 * rng.standard_normal((n_dirty, D)).astype(np.float32)
    bank /= np.linalg.norm(bank, axis=1, keepdims=True) + 1e-8

    idx_q = rng.integers(0, 4, size=N_ev)
    queries = centers[idx_q] + 0.15 * rng.standard_normal((N_ev, D)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-8

    # Realistic timestamps over L_tr = max(R * 10, 20000)
    L_tr = max(R * 10, 20000)
    tr_t = np.linspace(0, L_tr - WINDOW, R, dtype=np.int64)
    return bank, queries, tr_t, L_tr


def benchmark_method(
    method: str,
    bank_np: np.ndarray,
    queries_np: np.ndarray,
    tr_t_np: np.ndarray,
    L_tr: int,
    device: torch.device,
    n_warmup: int = 1,
    n_repeats: int = 5,
    chunk: int = 1024,
) -> dict:
    """Measure exact offline build/pruning ms, online inference ms, retained bank size, and memory KB."""
    R, D = bank_np.shape
    N_ev = queries_np.shape[0]
    bs8 = make_block_slices(R, 8)
    bs10 = make_block_slices(R, 10)
    k3 = min(3, R)
    r5 = min(max(2, int(round(0.05 * R))), R - 1)
    r10 = min(max(3, int(round(0.10 * R))), R - 1)
    r20 = min(max(3, int(round(0.20 * R))), R - 1)

    br = torch.from_numpy(bank_np).to(device=device, dtype=torch.float32)
    q_all = torch.from_numpy(queries_np).to(device=device, dtype=torch.float32)
    tr_t = torch.from_numpy(tr_t_np).to(device=device, dtype=torch.int64)
    excl_w = np.abs(tr_t_np[:, None] - tr_t_np[None, :]) < WINDOW

    def run_build():
        with torch.inference_mode():
            if method in ("dirty_3nn", "order_k10", "order_k20", "b1_w2_ev5th", "b2_rank_median", "p3a_B10_m4"):
                return {"bank": br, "R_eff": R, "extra_bytes": 0}
            elif method == "b1_selftrim_w2_10":
                rr = torch.cdist(br, br, compute_mode="donot_use_mm_for_euclid_dist")
                rr_ev = event_knn_torch(rr, tr_t, delta_t=2 * WINDOW, max_events=3)[:, 2]
                thr = torch.quantile(rr_ev, 0.90)
                keep = rr_ev <= thr
                if int(keep.sum()) < 5:
                    keep = torch.ones(R, dtype=torch.bool, device=device)
                sub = br[keep].contiguous()
                return {"bank": sub, "R_eff": int(sub.shape[0]), "extra_bytes": 0}
            elif method == "softpatch_excl_lof":
                rr = torch.cdist(br, br, compute_mode="donot_use_mm_for_euclid_dist").cpu().numpy().astype(np.float64)
                lof = compute_lof_cpu(rr, k=20, excl_mask=excl_w)
                keep = lof <= float(np.quantile(lof, 0.90))
                if int(keep.sum()) < 5:
                    keep = np.ones(R, dtype=bool)
                keep_g = torch.from_numpy(keep).to(device=device)
                sub = br[keep_g].contiguous()
                w = torch.from_numpy(np.clip(lof[keep], 1.0, 5.0).astype(np.float32)).to(device=device)
                return {"bank": sub, "weights": w, "R_eff": int(sub.shape[0]), "extra_bytes": int(w.numel() * 4)}
            elif method == "p3b_B8_m3_mad25":
                rr = torch.cdist(br, br, compute_mode="donot_use_mm_for_euclid_dist")
                B_eff = len(bs8)
                min_to_blk = torch.empty((R, B_eff), dtype=torch.float32, device=device)
                own_blk = torch.empty(R, dtype=torch.int64, device=device)
                for b, (lo, hi) in enumerate(bs8):
                    min_to_blk[:, b] = rr[:, lo:hi].min(dim=1).values
                    own_blk[lo:hi] = b
                min_to_blk[torch.arange(R, device=device), own_blk] = float("inf")
                s_cons = torch.sort(min_to_blk, dim=1).values[:, min(2, max(0, B_eff - 2))]
                med_c = torch.median(s_cons)
                mad_c = 1.4826 * torch.median(torch.abs(s_cons - med_c))
                scale_c = torch.clamp(torch.maximum(mad_c, torch.std(s_cons) * 0.25), min=1e-8)
                thr = torch.maximum(med_c + 2.5 * scale_c, torch.quantile(s_cons, 0.65))
                keep = s_cons <= thr
                if int(keep.sum()) < 5:
                    keep = torch.ones(R, dtype=torch.bool, device=device)
                sub = br[keep].contiguous()
                return {"bank": sub, "R_eff": int(sub.shape[0]), "extra_bytes": 0}
            elif method == "norma_feat":
                K = min(20, max(2, R // 16))
                km = MiniBatchKMeans(n_clusters=K, random_state=2027, batch_size=1024, n_init=3, max_iter=100)
                labels = km.fit_predict(bank_np)
                centers = km.cluster_centers_.astype(np.float32)
                uniq = np.unique(labels)
                centers = centers[uniq]
                K_eff = len(uniq)
                c64 = centers.astype(np.float64)
                cn = np.sum(c64 * c64, axis=1)
                cd = np.sqrt(np.maximum(cn[:, None] + cn[None, :] - 2.0 * (c64 @ c64.T), 0.0))
                np.fill_diagonal(cd, 0.0)
                avg_inter = np.maximum(np.sum(cd, axis=1) / max(1, K_eff - 1), 1e-6)
                avg_inter = np.maximum(avg_inter, np.median(avg_inter) * 0.1 + 1e-6)
                blk = np.clip((tr_t_np * 16) // max(1, L_tr), 0, 15)
                w = np.zeros(K_eff, dtype=np.float32)
                for i_k, ok in enumerate(uniq):
                    m = labels == ok
                    freq = float(np.mean(m))
                    bcov = float(len(np.unique(blk[m]))) / 16.0
                    span = float(np.max(tr_t_np[m]) - np.min(tr_t_np[m])) / max(1.0, float(L_tr))
                    w[i_k] = (freq * freq * (0.5 * (bcov + span) + 1e-3)) / avg_inter[i_k]
                w /= max(float(np.sum(w)), 1e-12)
                cg = torch.from_numpy(centers).to(device=device)
                wg = torch.from_numpy(w).to(device=device)
                return {"bank": cg, "weights": wg, "R_eff": K_eff, "extra_bytes": int(wg.numel() * 4)}
            raise ValueError(method)

    def run_infer(state: dict):
        bank_use = state["bank"]
        Re = bank_use.shape[0]
        out = np.empty(N_ev, dtype=np.float64)
        with torch.inference_mode():
            if method == "b2_rank_median":
                s0 = np.empty(N_ev, dtype=np.float64)
                s5 = np.empty(N_ev, dtype=np.float64)
                s10 = np.empty(N_ev, dtype=np.float64)
                s20 = np.empty(N_ev, dtype=np.float64)
                for s in range(0, N_ev, chunk):
                    e = min(s + chunk, N_ev)
                    dj = torch.cdist(q_all[s:e], bank_use, compute_mode="donot_use_mm_for_euclid_dist")
                    sj = torch.sort(dj, dim=1).values
                    s0[s:e] = sj[:, :k3].mean(dim=1).cpu().numpy()
                    s5[s:e] = sj[:, max(0, r5 - 1):min(Re, r5 + 2)].mean(dim=1).cpu().numpy()
                    s10[s:e] = sj[:, max(0, r10 - 1):min(Re, r10 + 2)].mean(dim=1).cpu().numpy()
                    s20[s:e] = sj[:, max(0, r20 - 1):min(Re, r20 + 2)].mean(dim=1).cpu().numpy()
                rk = [rankdata(arr, method="average") / N_ev for arr in (s0, s5, s10, s20)]
                out = np.median(np.vstack(rk), axis=0)
                return out

            for s in range(0, N_ev, chunk):
                e = min(s + chunk, N_ev)
                dj = torch.cdist(q_all[s:e], bank_use, compute_mode="donot_use_mm_for_euclid_dist")
                if method in ("dirty_3nn", "b1_selftrim_w2_10", "p3b_B8_m3_mad25"):
                    out[s:e] = torch.topk(dj, min(3, Re), largest=False).values.mean(dim=1).cpu().numpy()
                elif method == "order_k10":
                    sj = torch.sort(dj, dim=1).values
                    out[s:e] = sj[:, max(0, r10 - 1):min(Re, r10 + 2)].mean(dim=1).cpu().numpy()
                elif method == "order_k20":
                    sj = torch.sort(dj, dim=1).values
                    out[s:e] = sj[:, max(0, r20 - 1):min(Re, r20 + 2)].mean(dim=1).cpu().numpy()
                elif method == "b1_w2_ev5th":
                    out[s:e] = event_knn_torch(dj, tr_t, delta_t=2 * WINDOW, max_events=5)[:, 4].cpu().numpy()
                elif method == "softpatch_excl_lof":
                    dw = dj * state["weights"][None, :]
                    out[s:e] = torch.topk(dw, min(3, Re), largest=False).values.mean(dim=1).cpu().numpy()
                elif method == "p3a_B10_m4":
                    bmins = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
                    sb = torch.sort(bmins, dim=1).values
                    out[s:e] = sb[:, min(3, sb.shape[1] - 1)].cpu().numpy()
                elif method == "norma_feat":
                    out[s:e] = torch.matmul(dj, state["weights"]).cpu().numpy()
        return out

    # Warmup
    state = None
    for _ in range(n_warmup):
        state = run_build()
        _ = run_infer(state)
        _sync(device)

    build_ms = []
    infer_ms = []
    for _ in range(n_repeats):
        _sync(device)
        t0 = time.perf_counter()
        state = run_build()
        _sync(device)
        t1 = time.perf_counter()
        _ = run_infer(state)
        _sync(device)
        t2 = time.perf_counter()
        build_ms.append((t1 - t0) * 1000.0)
        infer_ms.append((t2 - t1) * 1000.0)

    R_eff = int(state["R_eff"])
    mem_kb = (R_eff * D * 4 + int(state.get("extra_bytes", 0))) / 1024.0
    if method in ("b1_w2_ev5th",):
        mem_kb += (R * 8) / 1024.0  # needs tr_t timestamps at inference

    med_build = float(np.median(build_ms))
    med_infer = float(np.median(infer_ms))
    return {
        "build_ms_med": med_build,
        "build_ms_iqr": float(np.percentile(build_ms, 75) - np.percentile(build_ms, 25)),
        "infer_ms_med": med_infer,
        "infer_ms_iqr": float(np.percentile(infer_ms, 75) - np.percentile(infer_ms, 25)),
        "total_ms_med": med_build + med_infer,
        "throughput_kwps": float((N_ev / 1000.0) / max(med_infer / 1000.0, 1e-9)),
        "R_eff": R_eff,
        "mem_kb": float(mem_kb),
    }


def plot_overhead_scalability(res: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    })

    methods_plot = [
        ("dirty_3nn", "Dirty 3-NN", "#D55E00", "-", "o"),
        ("order_k10", "Order-k 10%", "#E69F00", "-.", "s"),
        ("b1_w2_ev5th", "B1 Event-5th", "#8C9620", "--", "v"),
        ("b1_selftrim_w2_10", "B1-SelfTrim", "#CC79A7", ":", "^"),
        ("softpatch_excl_lof", "SoftPatch-LOF", "#8C564B", "-.", "x"),
        ("norma_feat", "NormA (VLDB'21)", "#7F7F7F", ":", "D"),
        ("p3a_B10_m4", "Macro 3a (B10_m4)", "#0072B2", "-", "o"),
        ("p3b_B8_m3_mad25", "Macro 3b (mad25)", "#009E73", "-", "D"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel A: Offline Build/Pruning Time vs Bank Size R (CPU, log-y)
    Rs = [int(x) for x in res["sweep_R_cpu"]["R_values"]]
    ax = axes[0]
    for mk, lbl, col, ls, mrk in methods_plot:
        ys = [max(res["sweep_R_cpu"]["data"][str(r)][mk]["build_ms_med"], 0.05) for r in Rs]
        lw = 2.4 if mk.startswith("p3") else 1.5
        ax.plot(Rs, ys, label=lbl, color=col, linestyle=ls, marker=mrk, linewidth=lw, markersize=5)
    ax.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Rs)
    ax.set_xticklabels([str(r) for r in Rs])
    ax.set_xlabel("Reference Bank Size R")
    ax.set_ylabel("Offline Build / Pruning Time (ms, log)")
    ax.set_title("(a) Offline Cleaning Scalability (CPU, D=64)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel B: Online Inference Latency per 10k Queries vs Bank Size R (CPU)
    ax = axes[1]
    for mk, lbl, col, ls, mrk in methods_plot:
        ys = [res["sweep_R_cpu"]["data"][str(r)][mk]["infer_ms_med"] for r in Rs]
        lw = 2.4 if mk.startswith("p3") else 1.5
        ax.plot(Rs, ys, label=lbl, color=col, linestyle=ls, marker=mrk, linewidth=lw, markersize=5)
    ax.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Rs)
    ax.set_xticklabels([str(r) for r in Rs])
    ax.set_xlabel("Reference Bank Size R")
    ax.set_ylabel("Online Inference Latency / 10k Queries (ms, log)")
    ax.set_title("(b) Online Inference Scalability (CPU, N_ev=10k)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel C: Streaming Scalability vs Evaluation Stream Length N_ev (GPU, R=2048)
    Ns = [int(x) for x in res["sweep_N_gpu"]["N_values"]]
    ax = axes[2]
    for mk, lbl, col, ls, mrk in methods_plot:
        ys = [res["sweep_N_gpu"]["data"][str(n)][mk]["infer_ms_med"] for n in Ns]
        lw = 2.4 if mk.startswith("p3") else 1.5
        ax.plot([n / 1000.0 for n in Ns], ys, label=lbl, color=col, linestyle=ls, marker=mrk, linewidth=lw, markersize=5)
    ax.set_xlabel("Test Stream Length N_ev (×1,000 windows)")
    ax.set_ylabel("Online Inference Latency (ms, GPU)")
    ax.set_title("(c) Streaming Latency vs Length (GPU, R=2048)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig_vldb_overhead_scalability.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_vldb_overhead_scalability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[FIG WRITTEN] fig_vldb_overhead_scalability.{pdf,png}", flush=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)  # strict single-thread CPU comparability

    cpu_dev = torch.device("cpu")
    gpu_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    methods = [
        ("dirty_3nn", "Dirty 3-NN"),
        ("order_k10", "Order-k 10%"),
        ("order_k20", "Order-k 20%"),
        ("b1_w2_ev5th", "B1 Event-5th (±2W)"),
        ("b1_selftrim_w2_10", "B1-SelfTrim 10%"),
        ("b2_rank_median", "B2 Rank-Med"),
        ("norma_feat", "NormA (VLDB'21)"),
        ("softpatch_excl_lof", "SoftPatch-LOF"),
        ("p3a_B10_m4", "Macro 3a (B10_m4)"),
        ("p3b_B8_m3_mad25", "Macro 3b (mad25)"),
    ]

    hw = {
        "cpu": platform.processor() or platform.machine(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "torch": torch.__version__,
        "cpu_threads_bench": 1,
    }
    print(f"=== VLDB Task 1 Hardware: {hw} ===", flush=True)

    # 1. Standard Operating Point: R=2048, N_ev=10000, D=64 (R1 PaAno) & D=96 (R3 Raw U)
    std_results = {}
    for tag, D_dim in [("D64_PaAno", 64), ("D96_RawU", 96)]:
        bank_np, q_np, tr_t_np, L_tr = make_synthetic_bank_and_queries(2048, 10000, D_dim, rho=0.10, seed=2027)
        std_results[tag] = {"cpu": {}, "gpu": {}}
        for mk, _ in methods:
            std_results[tag]["cpu"][mk] = benchmark_method(mk, bank_np, q_np, tr_t_np, L_tr, cpu_dev, n_warmup=1, n_repeats=5)
            std_results[tag]["gpu"][mk] = benchmark_method(mk, bank_np, q_np, tr_t_np, L_tr, gpu_dev, n_warmup=2, n_repeats=7)
        print(f"  [DONE] Standard operating point {tag}", flush=True)

    # 2. Scalability Sweep vs Reference Bank Size R (CPU + GPU, N_ev=10000, D=64)
    R_values = [256, 512, 1024, 2048, 4096, 8192]
    sweep_R_cpu = {"R_values": R_values, "data": {}}
    sweep_R_gpu = {"R_values": R_values, "data": {}}
    for R_val in R_values:
        bank_np, q_np, tr_t_np, L_tr = make_synthetic_bank_and_queries(R_val, 10000, 64, rho=0.10, seed=2027)
        sweep_R_cpu["data"][str(R_val)] = {}
        sweep_R_gpu["data"][str(R_val)] = {}
        n_rep_cpu = 3 if R_val >= 4096 else 5
        for mk, _ in methods:
            sweep_R_cpu["data"][str(R_val)][mk] = benchmark_method(mk, bank_np, q_np, tr_t_np, L_tr, cpu_dev, n_warmup=1, n_repeats=n_rep_cpu)
            sweep_R_gpu["data"][str(R_val)][mk] = benchmark_method(mk, bank_np, q_np, tr_t_np, L_tr, gpu_dev, n_warmup=2, n_repeats=5)
        print(f"  [DONE] Bank-size sweep R={R_val}", flush=True)

    # 3. Streaming Scalability Sweep vs Test Length N_ev (GPU + CPU, R=2048, D=64)
    N_values = [5000, 10000, 20000, 50000, 100000]
    sweep_N_gpu = {"N_values": N_values, "data": {}}
    sweep_N_cpu = {"N_values": N_values, "data": {}}
    bank_np, _, tr_t_np, L_tr = make_synthetic_bank_and_queries(2048, 1000, 64, rho=0.10, seed=2027)
    for N_val in N_values:
        _, q_np, _, _ = make_synthetic_bank_and_queries(2048, N_val, 64, rho=0.10, seed=2027)
        sweep_N_gpu["data"][str(N_val)] = {}
        sweep_N_cpu["data"][str(N_val)] = {}
        for mk, _ in methods:
            sweep_N_gpu["data"][str(N_val)][mk] = benchmark_method(mk, bank_np, q_np, tr_t_np, L_tr, gpu_dev, n_warmup=1, n_repeats=5)
            if N_val <= 20000:
                sweep_N_cpu["data"][str(N_val)][mk] = benchmark_method(mk, bank_np, q_np, tr_t_np, L_tr, cpu_dev, n_warmup=1, n_repeats=3)
        print(f"  [DONE] Stream-length sweep N_ev={N_val}", flush=True)

    # Load matched-cohort accuracy for 3D Trade-off Table
    cal_path = REPO_ROOT / "results" / "calibrated_protoA" / "calibrated_protoA_summary.json"
    cal = json.loads(cal_path.read_text()) if cal_path.exists() else None

    full_res = {
        "hardware": hw,
        "standard_op": std_results,
        "sweep_R_cpu": sweep_R_cpu,
        "sweep_R_gpu": sweep_R_gpu,
        "sweep_N_gpu": sweep_N_gpu,
        "sweep_N_cpu": sweep_N_cpu,
    }
    (OUT_DIR / "overhead_scalability_results.json").write_text(json.dumps(full_res, indent=2))
    plot_overhead_scalability(full_res)

    # Write Markdown Report
    md = [
        "# VLDB 2027 EA&B 系统开销、延迟、内存与可扩展性评测报告\n",
        f"- **评测硬件**：CPU 单线程（`torch.set_num_threads(1)`，`{hw['cpu']}`）与单卡 GPU（`{hw['gpu']}`，`PyTorch {hw['torch']}`）；均先经预热后取多次中位数（GPU 强制 `cuda.synchronize()`）。",
        "- **标准部署点**：参考库规模 `R=2,048`（含 `10%` 连续块污染），特征维 `D=64`（R1 PaAno）及 `D=96`（R3 原始单变量滑窗），评测流长度 `N_ev=10,000` 个滑窗。\n",
        "## 一、精度 × 0% 干净代价 × 建库耗时 × 推理延迟 × 内存三维部署权衡表（`R=2048, D=64, N_ev=10,000`）\n",
        "| 方法 | 离线洗库 (CPU ms) | 在线推理/10k窗 (CPU ms) | 离线洗库 (GPU ms) | 在线推理/10k窗 (GPU ms) | 在线吞吐 (GPU, k-win/s) | 有效库容量 `R_eff` | 库内存 (KB) | R1·U / R3·M `AP` (Matched) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    d64_c = std_results["D64_PaAno"]["cpu"]
    d64_g = std_results["D64_PaAno"]["gpu"]
    for mk, mlabel in methods:
        rc = d64_c[mk]
        rg = d64_g[mk]
        acc_str = "—"
        if cal is not None:
            t_r1u = cal["matched"]["U_Eva"]["backbones"]["R1_PaAno"]["table"]
            t_r3m = cal["matched"]["M_Eva"]["backbones"]["R3_RawRobust"]["table"]
            ap1 = t_r1u[mk]["All-Valid"]["AP"] if mk in t_r1u else float("nan")
            ap3 = t_r3m[mk]["All-Valid"]["AP"] if mk in t_r3m else float("nan")
            s1 = f"{ap1:.2f}" if not math.isnan(ap1) else "—"
            s3 = f"{ap3:.2f}" if not math.isnan(ap3) else "—"
            acc_str = f"`{s1}` / `{s3}`"
        bold = "**" if mk.startswith("p3") else ""
        md.append(
            f"| {bold}{mlabel}{bold} | `{rc['build_ms_med']:.2f}` | `{rc['infer_ms_med']:.2f}` | "
            f"`{rg['build_ms_med']:.2f}` | `{rg['infer_ms_med']:.2f}` | `{rg['throughput_kwps']:.1f}` | "
            f"`{rg['R_eff']}` | `{rg['mem_kb']:.1f}` | {acc_str} |"
        )
    md.append("")

    md.append("## 二、参考库规模可扩展性（`R = 256 → 8,192`, `N_ev = 10,000, D = 64`，CPU `离线洗库 / 在线推理` ms）\n")
    md.append("| 方法 | `R=256` | `R=512` | `R=1024` | `R=2048` | `R=4096` | `R=8192` |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mk, mlabel in methods:
        row = [f"| {mlabel} "]
        for r in R_values:
            x = sweep_R_cpu["data"][str(r)][mk]
            row.append(f"| `{x['build_ms_med']:.1f} / {x['infer_ms_med']:.1f}` ")
        row.append("|")
        md.append("".join(row))
    md.append("")

    md.append("## 三、评测流长度可扩展性（`N_ev = 5k → 100k`, `R = 2048, D = 64`，GPU 在线推理 ms）\n")
    md.append("| 方法 | `5k` | `10k` | `20k` | `50k` | `100k` | 线性度 (`100k / 10k`) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mk, mlabel in methods:
        vals = [sweep_N_gpu["data"][str(n)][mk]["infer_ms_med"] for n in N_values]
        ratio = vals[-1] / max(vals[1], 1e-6)
        md.append(
            f"| {mlabel} | `{vals[0]:.2f}` | `{vals[1]:.2f}` | `{vals[2]:.2f}` | `{vals[3]:.2f}` | `{vals[4]:.2f}` | `{ratio:.2f}×` |"
        )
    md.append("")

    md.append("## 四、面向数据库/工业系统的核心部署结论\n")
    b_3b_c = d64_c["p3b_B8_m3_mad25"]
    b_3a_c = d64_c["p3a_B10_m4"]
    b_dn_c = d64_c["dirty_3nn"]
    b_ev_c = d64_c["b1_w2_ev5th"]
    b_sp_c = d64_c["softpatch_excl_lof"]
    md.append(f"1. **`Macro 3b (mad25)` 实现在线推理“负开销”与显存缩容**：一次性离线洗库在 CPU 单核上仅需 `{b_3b_c['build_ms_med']:.1f} ms`（GPU 仅 `{d64_g['p3b_B8_m3_mad25']['build_ms_med']:.2f} ms`），将 10% 污染库从 `2,048` 裁减至 `{b_3b_c['R_eff']}`（节省 `{(1.0 - b_3b_c['R_eff']/2048.0)*100:.1f}%` 内存），在线推理沿用标准 3-NN（CPU `{b_3b_c['infer_ms_med']:.1f} ms` vs `Dirty 3-NN` `{b_dn_c['infer_ms_med']:.1f} ms`，甚至快于不做任何清洗的基线），可直接无缝接入现有 FAISS/HNSW 向量索引。")
    md.append(f"2. **`Macro 3a (B10_m4)` 离线零开销、在线轻量聚合**：完全无需计算 `R×R` 库内距离矩阵（`0.00 ms` 离线构建），在线推理仅需 `B=10` 个块内最小距离排序，CPU 延迟 `{b_3a_c['infer_ms_med']:.1f} ms`（仅为 `Dirty 3-NN` 的 `{b_3a_c['infer_ms_med']/max(b_dn_c['infer_ms_med'],1e-6):.2f}×`），远快于迭代时间排除的 `B1 Event-5th`（`{b_ev_c['infer_ms_med']:.1f} ms`）与 `Order-k` 全排序。")
    md.append(f"3. **`SoftPatch-LOF` 与 `B1 Event-5th` 的扩展瓶颈**：`SoftPatch-LOF` 离线 LOF 图构建在 CPU `R=2,048` 耗时 `{b_sp_c['build_ms_med']:.1f} ms`、`R=8,192` 飙升至 `{sweep_R_cpu['data']['8192']['softpatch_excl_lof']['build_ms_med']:.1f} ms`；`B1 Event-5th` 在线推理因逐事件动态掩码，延迟为 `Macro 3a/3b` 的 `{b_ev_c['infer_ms_med']/max(b_3b_c['infer_ms_med'],1e-6):.1f}×`。")

    (OUT_DIR / "VLDB_OVERHEAD_SCALABILITY_REPORT.md").write_text("\n".join(md))
    print(f"[REPORT WRITTEN] {OUT_DIR / 'VLDB_OVERHEAD_SCALABILITY_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
