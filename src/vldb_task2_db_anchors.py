#!/usr/bin/env python3
"""
VLDB 2027 EA&B Task 2: Classic Database / Data-Mining Unsupervised Anchor Baselines
on Protocol A Matched Cohort (U_Eva n=265, M_Eva n=138, [tr:mid] -> [mid:T], W=96).

Evaluates 5 classic PVLDB / KDD / TimeEval anchor detectors under the EXACT same
Protocol A split and official upstream TSB-AD VUS-PR + 5,000-resample cluster Bootstrap 95% CI:
  1. Left-MP (Causal DAMP/Left-STAMPi core): exact causal z-norm 1-NN over [tr, t - W]
  2. Static-MP (z-norm 1-NN): z-norm 1-NN strictly over historical D_train [tr, mid]
  3. Sub-kMeans (z-norm, TimeEval/TSB-AD KMeansAD, K=20)
  4. Sub-PCA (TSB-AD/PyOD subsequence PCA reconstruction error, 90% variance)
  5. Sub-IForest (TSB-AD subsequence Isolation Forest, 100 trees)

Also contrasts them side-by-side against our 3 memory-bank representations (R1/R2/R3)
on the exact Matched Cohort (U_Eva 265, M_Eva 138).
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
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.ensemble import IsolationForest

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "results" / "vldb_db_anchors"
CLEAN_MANIFEST = REPO_ROOT / "data" / "CLEAN_MANIFEST.json"

sys.path.insert(0, str(REPO_ROOT / "src"))
from paths import resolve_csv_path  # noqa: E402
from tsbad_eval import (  # noqa: E402
    cluster_bootstrap_ci,
    distribute_patch_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)

WINDOW = 96


def get_matched_cohort_files(sp: str) -> list[str]:
    r1 = pd.read_csv(REPO_ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv")
    r2 = pd.read_csv(REPO_ROOT / f"results/task1_r2_chronos2/{sp}_r2_chronos2_only.csv")
    r3 = pd.read_csv(REPO_ROOT / f"results/task3_r3_protoA/{sp}_r3_protoA_per_file.csv")
    return sorted(set(r1["file"]) & set(r2["file"]) & set(r3["file"]))


def znorm_windows_flat(X: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Per-window, per-channel z-normalization flattened to (N, C*W), unit-scaled by 1/sqrt(C*W)."""
    view = np.lib.stride_tricks.sliding_window_view(X, WINDOW, axis=0)  # (N_all, C, W)
    sub = np.ascontiguousarray(view[starts], dtype=np.float32)  # (N, C, W)
    mu = np.mean(sub, axis=2, keepdims=True)
    sd = np.std(sub, axis=2, keepdims=True)
    z = np.where(sd > 1e-6, (sub - mu) / np.maximum(sd, 1e-6), 0.0)
    N, C, W = z.shape
    arr = z.reshape(N, C * W)
    arr *= (1.0 / math.sqrt(float(C * W)))
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def fit_hb_scaler(x_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x_fit, dtype=np.float64)
    loc = np.median(x, axis=0, keepdims=True)
    mad = 1.4826 * np.median(np.abs(x - loc), axis=0, keepdims=True)
    q75 = np.percentile(x, 75.0, axis=0, keepdims=True)
    q25 = np.percentile(x, 25.0, axis=0, keepdims=True)
    iqr_s = (q75 - q25) / 1.349
    floor = 1e-3 * (1.0 + np.abs(loc))
    sc = np.maximum(mad, np.maximum(iqr_s, floor))
    return loc, sc


def score_db_anchors_one(
    X_tr: np.ndarray,
    X_ev: np.ndarray,
    device,
    seed: int = 2027,
) -> dict[str, np.ndarray]:
    """Compute Left-MP (Causal), Static-MP, Sub-kMeans (z-norm), Sub-PCA, Sub-IForest on [tr:mid]->[mid:T]."""
    import torch

    L_tr, C = X_tr.shape
    L_ev = X_ev.shape[0]
    N_tr = L_tr - WINDOW + 1
    N_ev = L_ev - WINDOW + 1
    D_w = C * WINDOW

    # 1. Historical candidate set for Sub-kMeans / Sub-PCA / Sub-IForest (up to 4096 uniform windows from D_train)
    R_fit = min(4096, N_tr)
    fit_ids = np.linspace(0, N_tr - 1, R_fit, dtype=np.int64)
    X_tr_z = znorm_windows_flat(X_tr, fit_ids)

    # Also build dense causal candidate pool over [tr:T] for Exact Left-MP & Static-MP
    # Exact stride-1 when total <= 16384; otherwise dense uniform stride covering 16384 candidates across [tr:T]
    X_all = np.vstack([X_tr, X_ev])
    N_all = X_all.shape[0] - WINDOW + 1
    if N_all <= 16384:
        cand_ids = np.arange(N_all, dtype=np.int64)
    else:
        cand_ids = np.linspace(0, N_all - 1, 16384, dtype=np.int64)
    cand_z_np = znorm_windows_flat(X_all, cand_ids)
    # Static bank candidates: strictly inside D_train (cand_id <= N_tr - 1)
    static_mask = cand_ids <= (N_tr - 1)
    if not np.any(static_mask):
        static_cand_z = X_tr_z
    else:
        static_cand_z = cand_z_np[static_mask]

    # Fit Sub-kMeans (K=20, TimeEval / TSB-AD KMeansAD on z-norm windows)
    K_km = min(20, max(2, R_fit // 16))
    km = MiniBatchKMeans(n_clusters=K_km, random_state=seed, batch_size=1024, n_init=3, max_iter=100)
    km.fit(X_tr_z)
    km_centers_g = torch.from_numpy(km.cluster_centers_.astype(np.float32)).to(device=device)

    # Fit Sub-PCA (TSB-AD / PyOD subsequence reconstruction error, retain up to 90% variance, max 32 PCs)
    # Use JL projection if D_w > 1024 for multivariate high-C tractability while keeping PCA exact on low/mid C
    if D_w <= 1024:
        proj_pca = None
        X_pca_fit = X_tr_z
    else:
        rng = np.random.default_rng(seed)
        proj_pca = (rng.standard_normal((D_w, 256)).astype(np.float32)) / math.sqrt(256.0)
        X_pca_fit = X_tr_z @ proj_pca
    max_pc = max(1, min(32, X_pca_fit.shape[0] - 1, X_pca_fit.shape[1] - 1))
    pca_full = SklearnPCA(n_components=max_pc, svd_solver="randomized", random_state=seed)
    pca_full.fit(X_pca_fit)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n_keep = int(np.searchsorted(cumvar, 0.90) + 1)
    n_keep = max(1, min(n_keep, max_pc))
    pca_mean_g = torch.from_numpy(pca_full.mean_.astype(np.float32)).to(device=device)
    pca_comp_g = torch.from_numpy(pca_full.components_[:n_keep].astype(np.float32)).to(device=device)  # (k, D_p)
    proj_pca_g = torch.from_numpy(proj_pca).to(device=device) if proj_pca is not None else None

    # Fit Sub-IForest (100 trees; project to 64 dims via PCA or JL if D_w > 128 for fast faithful scoring)
    if D_w <= 128:
        proj_if = None
        X_if_fit = X_tr_z
    else:
        rng_if = np.random.default_rng(seed + 17)
        proj_if = (rng_if.standard_normal((D_w, 64)).astype(np.float32)) / math.sqrt(64.0)
        X_if_fit = X_tr_z @ proj_if
    iforest = IsolationForest(n_estimators=100, random_state=seed, n_jobs=1)
    iforest.fit(X_if_fit)

    # GPU tensors for Left-MP & Static-MP
    cand_g = torch.from_numpy(cand_z_np).to(device=device, dtype=torch.float32)
    cand_t_g = torch.from_numpy(cand_ids).to(device=device, dtype=torch.int64)
    static_g = torch.from_numpy(static_cand_z).to(device=device, dtype=torch.float32)

    out_w = {
        "left_mp": np.empty(N_ev, dtype=np.float64),
        "static_mp": np.empty(N_ev, dtype=np.float64),
        "sub_kmeans": np.empty(N_ev, dtype=np.float64),
        "sub_pca": np.empty(N_ev, dtype=np.float64),
        "sub_iforest": np.empty(N_ev, dtype=np.float64),
    }

    chunk = max(128, min(1024, 32768 // max(1, C)))
    ev_starts_all = np.arange(N_ev, dtype=np.int64)
    with torch.inference_mode():
        for s in range(0, N_ev, chunk):
            e = min(s + chunk, N_ev)
            q_np = znorm_windows_flat(X_ev, ev_starts_all[s:e])
            q_g = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)

            # 1) Static-MP (z-norm 1-NN against D_train)
            d_st = torch.cdist(q_g, static_g, compute_mode="donot_use_mm_for_euclid_dist")
            out_w["static_mp"][s:e] = d_st.min(dim=1).values.cpu().numpy()

            # 2) Left-MP (Causal DAMP/Left-STAMPi core: z-norm 1-NN over strictly causal [tr, t_global - W])
            t_glob = torch.arange(L_tr + s, L_tr + e, dtype=torch.int64, device=device)
            d_all = torch.cdist(q_g, cand_g, compute_mode="donot_use_mm_for_euclid_dist")
            # Mask out non-causal / trivial-match candidates: keep only cand_t <= t_glob - WINDOW
            invalid = cand_t_g[None, :] > (t_glob[:, None] - WINDOW)
            d_all = d_all.masked_fill(invalid, float("inf"))
            lmp_min = d_all.min(dim=1).values
            # Fallback to static_mp if any edge query had no causal candidate
            lmp_min = torch.where(torch.isinf(lmp_min), d_st.min(dim=1).values, lmp_min)
            out_w["left_mp"][s:e] = lmp_min.cpu().numpy()

            # 3) Sub-kMeans (nearest cluster center Euclidean distance)
            d_km = torch.cdist(q_g, km_centers_g, compute_mode="donot_use_mm_for_euclid_dist")
            out_w["sub_kmeans"][s:e] = d_km.min(dim=1).values.cpu().numpy()

            # 4) Sub-PCA (reconstruction error L2 norm)
            qp = torch.matmul(q_g, proj_pca_g) if proj_pca_g is not None else q_g
            xc = qp - pca_mean_g
            proj = torch.matmul(xc, pca_comp_g.T)
            recon = torch.matmul(proj, pca_comp_g)
            err = torch.linalg.norm(xc - recon, dim=1)
            out_w["sub_pca"][s:e] = err.cpu().numpy()

            # 5) Sub-IForest (negative decision_function -> higher = more anomalous)
            q_if = (q_np @ proj_if) if proj_if is not None else q_np
            out_w["sub_iforest"][s:e] = -iforest.decision_function(q_if)

    del cand_g, cand_t_g, static_g, km_centers_g, pca_mean_g, pca_comp_g, proj_pca_g
    return {k: distribute_patch_scores_to_points(v, WINDOW, L_ev) for k, v in out_w.items()}


def _eval_one(args):
    key, y_ev, sc, period = args
    return key, evaluate_score_official_tsbad(y_ev, sc, period, thre=250)


def run_worker(split_key: str, gpu_id: int, eval_procs: int):
    import torch

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    matched = set(get_matched_cohort_files(split_key))
    records = sorted(
        [r for r in manifest["splits"][split_key] if r["file"] in matched],
        key=lambda r: r["length"] * r["channels"],
        reverse=True,
    )

    run_dir = OUT_DIR / "runs" / split_key
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_dir = OUT_DIR / "locks" / split_key
    lock_dir.mkdir(parents=True, exist_ok=True)

    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    done_local = 0
    try:
        for rec in records:
            fn = rec["file"]
            stem = Path(fn).stem
            out_f = run_dir / f"{stem}.json"
            if out_f.exists():
                continue
            lock_f = lock_dir / f"{stem}.lock"
            try:
                fd = os.open(str(lock_f), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
            except FileExistsError:
                continue

            t0 = time.monotonic()
            try:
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
                edges8 = np.linspace(0, N_tr, 9, dtype=np.int64)
                n_dirty_blocks = int(sum(1 for b in range(8) if np.any(win_dirty[edges8[b]:edges8[b + 1]])))
                period = find_length_rank_official(X_ev[:, 0], rank=1)

                pts = score_db_anchors_one(X_tr, X_ev, device=device, seed=2027)
                jobs = [(k, y_ev, v, period) for k, v in pts.items()]
                res_list = list(pool.map(_eval_one, jobs)) if pool else [_eval_one(j) for j in jobs]
                payload = {
                    "file": fn,
                    "split": split_key,
                    "source_group": rec["source_group"],
                    "L_tr": L_tr,
                    "L_ev": L_ev,
                    "C": C,
                    "train_pos": int(y_tr.sum()),
                    "rho_win": float(win_dirty.mean()),
                    "n_dirty_blocks": n_dirty_blocks,
                    "elapsed_sec": round(time.monotonic() - t0, 2),
                    "metrics": {k: v for k, v in res_list},
                }
                tmp = out_f.with_suffix(".tmp.json")
                tmp.write_text(json.dumps(payload, indent=2))
                tmp.replace(out_f)
                done_local += 1
                if done_local % 20 == 0:
                    print(f"[DB-Anchor {split_key} gpu={gpu_id}] +{done_local} last={fn} ({time.monotonic()-t0:.1f}s)", flush=True)
            finally:
                try:
                    lock_f.unlink()
                except OSError:
                    pass
                torch.cuda.empty_cache()
                gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def launch_all(gpus_str: str, eval_procs: int):
    gpus = [int(x.strip()) for x in gpus_str.split(",") if x.strip()]
    py = sys.executable
    for sp in ("U_Eva", "M_Eva"):
        lock_dir = OUT_DIR / "locks" / sp
        if lock_dir.exists():
            for lf in lock_dir.glob("*.lock"):
                lf.unlink(missing_ok=True)
        t0 = time.monotonic()
        print(f"=== Launching VLDB DB Anchors [{sp}] ({len(gpus)} workers x {eval_procs} CPU eval) ===", flush=True)
        procs = []
        for g in gpus:
            cmd = [py, __file__, "--mode", "worker", "--split", sp, "--gpu", str(g), "--eval-procs", str(eval_procs)]
            procs.append(subprocess.Popen(cmd))
        for p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Worker exited with code {rc}")
        print(f"=== Completed VLDB DB Anchors [{sp}] in {time.monotonic()-t0:.1f}s ===", flush=True)
    summarize()


def summarize():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    anchors = [
        ("left_mp", "Left-MP (Causal DAMP-Exact)"),
        ("static_mp", "Static-MP (z-norm 1-NN)"),
        ("sub_kmeans", "Sub-kMeans (TimeEval/TSB-AD)"),
        ("sub_pca", "Sub-PCA (TSB-AD Recon.)"),
        ("sub_iforest", "Sub-IForest (TSB-AD)"),
    ]
    cal = json.loads((REPO_ROOT / "results/calibrated_protoA/calibrated_protoA_summary.json").read_text())

    summary = {}
    md = [
        "# VLDB 2027 EA&B 数据库/数据挖掘经典无监督锚点基线对照报告\n",
        "- **严格对齐队列**：与协议 A 主榜完全一致的共有序列集——**`U_Eva (n=265)`**（`Real-Dirty 155 / Zero-Dirty 110`）与 **`M_Eva (n=138)`**（`Real-Dirty 108 / Zero-Dirty 30`）。",
        "- **评测口径**：统一 `[tr:mid] -> [mid:T]`（`W=96`），100% 采用官方上游 `TSB-AD` VUS-PR 实现，配 5,000 次跨源聚类 Bootstrap 95% CI。\n",
    ]

    for sp in ("U_Eva", "M_Eva"):
        rows = []
        for p in sorted((OUT_DIR / "runs" / sp).glob("*.json")):
            d = json.loads(p.read_text())
            row = {k: d[k] for k in ("file", "split", "source_group", "L_tr", "L_ev", "C", "train_pos", "rho_win", "n_dirty_blocks")}
            for mk, mv in d["metrics"].items():
                row[f"{mk}_AP"] = mv["AP"]
                row[f"{mk}_VUS"] = mv["VUS_PR"]
            rows.append(row)
        df = pd.DataFrame(rows).sort_values("file").reset_index(drop=True)
        df.to_csv(OUT_DIR / f"{sp}_db_anchors_per_file.csv", index=False)

        # Merge R1/R2/R3 best Macro columns for exact matched-cohort Bootstrap CIs
        r1 = pd.read_csv(REPO_ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv")
        r2 = pd.read_csv(REPO_ROOT / f"results/task1_r2_chronos2/{sp}_r2_chronos2_only.csv")
        r3 = pd.read_csv(REPO_ROOT / f"results/task3_r3_protoA/{sp}_r3_protoA_per_file.csv")
        m_df = df.merge(r1[["file", "p3a_B10_m4_AP", "p3a_B10_m4_VUS"]].rename(columns={"p3a_B10_m4_AP": "r1_3a_AP", "p3a_B10_m4_VUS": "r1_3a_VUS"}), on="file")
        m_df = m_df.merge(r2[["file", "p3a_B10_m4_AP", "p3a_B10_m4_VUS"]].rename(columns={"p3a_B10_m4_AP": "r2_3a_AP", "p3a_B10_m4_VUS": "r2_3a_VUS"}), on="file")
        m_df = m_df.merge(r3[["file", "p3b_B8_m3_mad25_AP", "p3b_B8_m3_mad25_VUS"]].rename(columns={"p3b_B8_m3_mad25_AP": "r3_3b_AP", "p3b_B8_m3_mad25_VUS": "r3_3b_VUS"}), on="file")

        rd = df["train_pos"].to_numpy() > 0
        nb = df["n_dirty_blocks"].to_numpy()
        masks = {
            "All-Valid": np.ones(len(df), dtype=bool),
            "Real-Dirty": rd,
            "Zero-Dirty": ~rd,
            "Low(1-2)": rd & (nb <= 2),
            "Mid(3-4)": rd & (nb >= 3) & (nb <= 4),
            "High(5-8)": rd & (nb >= 5),
        }

        summary[sp] = {"n": len(df), "counts": {k: int(v.sum()) for k, v in masks.items()}, "table": {}, "cis": {}}
        md.append(f"## {sp} 严格共有队列（`n={len(df)}`，`AP / VUS-PR`, `pp`）\n")
        md.append(
            f"| 经典数据库锚点基线 | All-Valid ({int(masks['All-Valid'].sum())}) | Real-Dirty ({int(masks['Real-Dirty'].sum())}) | "
            f"Zero-Dirty ({int(masks['Zero-Dirty'].sum())}) | Low(1-2) ({int(masks['Low(1-2)'].sum())}) | "
            f"Mid(3-4) ({int(masks['Mid(3-4)'].sum())}) | High(5-8) ({int(masks['High(5-8)'].sum())}) |"
        )
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

        for mk, mlabel in anchors:
            summary[sp]["table"][mk] = {}
            cells = [f"| {mlabel} "]
            for bn, bm in masks.items():
                ap = float(df.loc[bm, f"{mk}_AP"].mean() * 100.0)
                vu = float(df.loc[bm, f"{mk}_VUS"].mean() * 100.0)
                summary[sp]["table"][mk][bn] = {"AP": ap, "VUS": vu}
                cells.append(f"| `{ap:.2f} / {vu:.2f}` ")
            cells.append("|")
            md.append("".join(cells))

        # Reference rows from our 3 memory-bank paradigms (Matched Cohort)
        for btag, blbl, mk_ref in [
            ("R1_PaAno", "参考 · R1 PaAno + Macro 3a", "p3a_B10_m4"),
            ("R2_Chronos2", "参考 · R2 Chronos-2 + Macro 3a", "p3a_B10_m4"),
            ("R3_RawRobust", "参考 · R3 Raw Robust + Macro 3b", "p3b_B8_m3_mad25"),
        ]:
            t_ref = cal["matched"][sp]["backbones"][btag]["table"][mk_ref]
            cells = [f"| **{blbl}** "]
            for bn in ("All-Valid", "Real-Dirty", "Zero-Dirty", "Low(1-2)", "Mid(3-4)", "High(5-8)"):
                cells.append(f"| `{t_ref[bn]['AP']:.2f} / {t_ref[bn]['VUS']:.2f}` ")
            cells.append("|")
            md.append("".join(cells))
        md.append("")

        # Bootstrap CIs: Static-MP vs Left-MP (causal self-masking check!) and R3 Macro 3b vs Best DB Anchor
        best_db = max([k for k, _ in anchors], key=lambda k: summary[sp]["table"][k]["All-Valid"]["AP"])
        summary[sp]["best_db_anchor"] = best_db
        ci_pairs = [
            ("static_vs_left_mp_all", "static_mp", "left_mp", "All-Valid"),
            ("r3_3b_vs_best_db", "r3_3b", best_db, "All-Valid"),
            ("r3_3b_vs_left_mp", "r3_3b", "left_mp", "All-Valid"),
        ]
        if best_db != "sub_kmeans":
            ci_pairs.append(("r3_3b_vs_sub_kmeans", "r3_3b", "sub_kmeans", "All-Valid"))
        ci_pairs.extend([
            ("r1_3a_vs_left_mp", "r1_3a", "left_mp", "All-Valid"),
            ("r2_3a_vs_left_mp", "r2_3a", "left_mp", "All-Valid"),
        ])
        md.append(f"### {sp} 关键跨源聚类 Bootstrap 95% CI（5,000 次重采样）\n")
        md.append("| 对比项（A − B） | `ΔAP` [95% CI] (正源比) | `ΔVUS-PR` [95% CI] (正源比) |")
        md.append("| :--- | :---: | :---: |")
        for tag, ka, kb, bn in ci_pairs:
            da, alo, ahi, apg, ag = cluster_bootstrap_ci(m_df, f"{ka}_AP", f"{kb}_AP")
            dv, vlo, vhi, vpg, vg = cluster_bootstrap_ci(m_df, f"{ka}_VUS", f"{kb}_VUS")
            summary[sp]["cis"][tag] = {"dAP": [da, alo, ahi, apg, ag], "dVUS": [dv, vlo, vhi, vpg, vg]}
            md.append(f"| `{ka} − {kb}` | `{da:+.2f} [{alo:+.2f}, {ahi:+.2f}] ({apg}/{ag})` | `{dv:+.2f} [{vlo:+.2f}, {vhi:+.2f}] ({vpg}/{vg})` |")
        md.append("")

    (OUT_DIR / "vldb_db_anchors_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "VLDB_DB_ANCHORS_REPORT.md").write_text("\n".join(md))
    print(f"[REPORT WRITTEN] {OUT_DIR / 'VLDB_DB_ANCHORS_REPORT.md'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["launch", "worker", "summarize"], default="launch")
    ap.add_argument("--split", default="U_Eva")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,0,1,2,3,4,5")
    ap.add_argument("--eval-procs", type=int, default=4)
    args = ap.parse_args()
    if args.mode == "launch":
        launch_all(args.gpus, args.eval_procs)
    elif args.mode == "worker":
        run_worker(args.split, args.gpu, args.eval_procs)
    else:
        summarize()


if __name__ == "__main__":
    main()
