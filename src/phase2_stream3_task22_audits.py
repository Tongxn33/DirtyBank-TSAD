#!/usr/bin/env python3
"""
Stage 2 Stream 3 (Task 2.2): Comprehensive Audits, Stress Tests, Sensitivity, and DB Anchors.
Subtasks:
  - 3a: High-amplitude outlier stress test (alpha in {1x, 10x, 100x, 1000x}) on R3 B_EventSplit:
        Macro-3b (0.25*std) vs Macro-3b (IQR/1.349) AP, VUS-PR, dirty retention rate.
  - 3b: (B, m, kappa, q) grid + global (W in {48,96,192}, R in {512,2048,8192}) sweep on R3 Protocol A,
        plus Zero-Dirty failure-regime breakdown (R1/R2/R3) and fig_sensitivity_BmK.
  - 3c: Protocol A cross-mid / +-W boundary count + guarded R3 re-evaluation + exact cohort funnel.
  - 3d: SAND-style streaming baseline + strict same-feature per-window z-norm comparison
        against classic DB anchors (Static-MP, Sub-kMeans, Sub-PCA, Sub-IForest) on U=265, M=138.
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
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.ensemble import IsolationForest

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT, resolve_csv_path  # noqa: E402
from tsbad_eval import (  # noqa: E402
    cluster_bootstrap_ci,
    distribute_patch_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)
from macro_defenses import (  # noqa: E402
    WINDOW,
    compute_macro_3b_keep_mask,
    gpu_event_knn_chunk,
    make_block_slices,
)
from task2_b2_paano_complete import MORPHS, inject_contamination, stable_file_hash  # noqa: E402
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at  # noqa: E402
from run_leakfree_protoB import get_event_spans, load_series_csv  # noqa: E402
from vldb_task2_db_anchors import get_matched_cohort_files, znorm_windows_flat  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "phase2_experiments" / "stream3_task22"
SEEDS = [2027, 2028, 2029]


def _eval_full(args):
    key, y_ev, sc, period = args
    return key, evaluate_score_official_tsbad(y_ev, sc, period, thre=250)


def _eval_ap(args):
    from sklearn.metrics import average_precision_score

    key, y_ev, sc = args
    sc64 = np.nan_to_num(np.asarray(sc, dtype=np.float64), nan=0.0, posinf=1e12, neginf=0.0)
    return key, {"AP": float(average_precision_score(y_ev, sc64))}


# ==============================================================================
# 3A: High-amplitude outlier stress test (R3 B_EventSplit, alpha in 1..1000x)
# ==============================================================================
def run_3a(gpu_id: int, eval_procs: int) -> dict:
    import torch

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    out_dir = OUT_DIR / "3a_runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    alphas = [1.0, 10.0, 100.0, 1000.0]
    rhos = [0.05, 0.10]
    morphs = ["M1_SingleLong", "M2_LocalOutbreak"]

    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    all_rows = []
    try:
        for sp in ("U_Eva", "M_Eva"):
            records = sorted(manifest["splits"][sp], key=lambda r: r["length"] * r["channels"], reverse=True)
            for rec in records:
                fn = rec["file"]
                stem = Path(fn).stem
                cache_f = out_dir / f"{sp}_{stem}.json"
                if cache_f.exists():
                    all_rows.extend(json.loads(cache_f.read_text()))
                    continue

                tr = int(rec["nominal_tr_index"])
                if tr < 500:
                    continue
                raw, labels = load_series_csv(resolve_csv_path(rec))
                T, C = raw.shape
                X_tr_clean, y_tr_clean = raw[:tr], labels[:tr]
                X_te_full, y_te_full = raw[tr:T], labels[tr:T]
                if int(y_tr_clean.sum()) != 0 or len(y_te_full) < 128 or int(y_te_full.sum()) == 0 or int(y_te_full.sum()) == len(y_te_full):
                    continue
                evs = get_event_spans(y_te_full)
                if len(evs) < 2:
                    continue
                mid_k = len(evs) // 2
                left_end = evs[mid_k - 1][1]
                right_start = evs[mid_k][0]
                split_pt = max(left_end, (left_end + right_start) // 2)
                X_ev, y_ev = X_te_full[split_pt:], y_te_full[split_pt:]
                if len(y_ev) < 128 or int(y_ev.sum()) == 0 or int(y_ev.sum()) == len(y_ev):
                    continue
                donor_segs = [X_te_full[s:e].copy() for (s, e) in evs[:mid_k]]
                if not donor_segs:
                    continue

                L_tr, L_ev = len(y_tr_clean), len(y_ev)
                N_tr, N_ev = L_tr - WINDOW + 1, L_ev - WINDOW + 1
                R = min(2048, N_tr)
                ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
                period = find_length_rank_official(X_ev[:, 0], rank=1)
                fhash = stable_file_hash(fn)
                loc_clean = np.median(X_tr_clean, axis=0, keepdims=True)
                D_w = C * WINDOW
                inv_s = 1.0 / math.sqrt(float(D_w))
                view_ev_raw = np.lib.stride_tricks.sliding_window_view(X_ev, WINDOW, axis=0)

                # Oracle clean bank once per file
                loc_c, sc_c = fit_scaler(X_tr_clean, "HighBreakdown")
                zc_tr = (X_tr_clean - loc_c) / sc_c
                zc_ev = (X_ev - loc_c) / sc_c
                bc_np = flatten_windows_at(zc_tr, ref_ids)
                view_ev_c = np.lib.stride_tricks.sliding_window_view(zc_ev, WINDOW, axis=0)
                with torch.inference_mode():
                    bc_g = torch.from_numpy(bc_np).to(device=device, dtype=torch.float32)
                    ocb_p = np.empty(N_ev, dtype=np.float64)
                    chunk = max(128, min(1024, 32768 // max(1, C)))
                    for s in range(0, N_ev, chunk):
                        e = min(s + chunk, N_ev)
                        qg = torch.from_numpy(np.ascontiguousarray(view_ev_c[s:e], dtype=np.float32).reshape(e - s, D_w) * inv_s).to(device)
                        dc = torch.cdist(qg, bc_g, compute_mode="donot_use_mm_for_euclid_dist")
                        ocb_p[s:e] = torch.topk(dc, min(3, R), largest=False).values.mean(dim=1).cpu().numpy()
                    del bc_g
                ocb_mv = evaluate_score_official_tsbad(y_ev, distribute_patch_scores_to_points(ocb_p, WINDOW, L_ev), period, thre=250)

                file_rows = []
                eval_jobs = []
                meta_list = []

                for sd in SEEDS:
                    for midx, morph in enumerate(morphs):
                        for ridx, rho in enumerate(rhos):
                            cidx = 1 + MORPHS.index(morph) * 4 + ([0.02, 0.05, 0.10, 0.20].index(rho))
                            rng = np.random.default_rng(sd * 100003 + fhash + cidx * 97)
                            X_base, y_d = inject_contamination(X_tr_clean, donor_segs, rho, morph, rng)
                            mask = y_d > 0
                            win_dirty = np.lib.stride_tricks.sliding_window_view(y_d, WINDOW).max(axis=1) > 0
                            bank_dirty = win_dirty[ref_ids]
                            n_bd = int(bank_dirty.sum())

                            for alpha in alphas:
                                X_tr_a = X_base.copy()
                                if alpha != 1.0 and mask.any():
                                    X_tr_a[mask] = loc_clean + alpha * (X_base[mask] - loc_clean)
                                loc_a, sc_a = fit_scaler(X_tr_a, "HighBreakdown")
                                Z_tr = (X_tr_a - loc_a) / sc_a
                                Z_ev = (X_ev - loc_a) / sc_a
                                br_np = flatten_windows_at(Z_tr, ref_ids)
                                view_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, WINDOW, axis=0)

                                with torch.inference_mode():
                                    br_g = torch.from_numpy(br_np).to(device=device, dtype=torch.float32)
                                    rr_d = torch.cdist(br_g, br_g, compute_mode="donot_use_mm_for_euclid_dist")
                                    km_std = compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="std")
                                    km_iqr = compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="iqr")
                                    m_std_g = torch.from_numpy(km_std).to(device)
                                    m_iqr_g = torch.from_numpy(km_iqr).to(device)
                                    del rr_d

                                    ret_std = float(km_std[bank_dirty].mean()) if n_bd > 0 else 0.0
                                    ret_iqr = float(km_iqr[bank_dirty].mean()) if n_bd > 0 else 0.0

                                    p_d = np.empty(N_ev, dtype=np.float64)
                                    p_s = np.empty(N_ev, dtype=np.float64)
                                    p_i = np.empty(N_ev, dtype=np.float64)
                                    for s in range(0, N_ev, chunk):
                                        e = min(s + chunk, N_ev)
                                        q_np = np.ascontiguousarray(view_ev[s:e], dtype=np.float32).reshape(e - s, D_w) * inv_s
                                        qg = torch.from_numpy(q_np).to(device)
                                        dj = torch.cdist(qg, br_g, compute_mode="donot_use_mm_for_euclid_dist")
                                        p_d[s:e] = torch.topk(dj, min(3, R), largest=False).values.mean(dim=1).cpu().numpy()
                                        ds = dj[:, m_std_g]
                                        di = dj[:, m_iqr_g]
                                        p_s[s:e] = torch.topk(ds, min(3, ds.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                                        p_i[s:e] = torch.topk(di, min(3, di.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                                    del br_g, m_std_g, m_iqr_g

                                tag = f"{sd}_{morph}_{int(rho*100)}_{int(alpha)}"
                                eval_jobs.append((f"{tag}|dirty", y_ev, distribute_patch_scores_to_points(p_d, WINDOW, L_ev), period))
                                eval_jobs.append((f"{tag}|std", y_ev, distribute_patch_scores_to_points(p_s, WINDOW, L_ev), period))
                                eval_jobs.append((f"{tag}|iqr", y_ev, distribute_patch_scores_to_points(p_i, WINDOW, L_ev), period))
                                meta_list.append({
                                    "tag": tag, "split": sp, "file": fn, "source_group": rec["source_group"],
                                    "seed": sd, "morph": morph, "rho": rho, "alpha": alpha,
                                    "ret_std": ret_std, "ret_iqr": ret_iqr,
                                    "oracle_AP": ocb_mv["AP"], "oracle_VUS": ocb_mv["VUS_PR"],
                                })

                res = dict(list(pool.map(_eval_full, eval_jobs)) if pool else [_eval_full(j) for j in eval_jobs])
                for mrec in meta_list:
                    t = mrec.pop("tag")
                    mrec["dirty_AP"] = res[f"{t}|dirty"]["AP"]
                    mrec["dirty_VUS"] = res[f"{t}|dirty"]["VUS_PR"]
                    mrec["std_AP"] = res[f"{t}|std"]["AP"]
                    mrec["std_VUS"] = res[f"{t}|std"]["VUS_PR"]
                    mrec["iqr_AP"] = res[f"{t}|iqr"]["AP"]
                    mrec["iqr_VUS"] = res[f"{t}|iqr"]["VUS_PR"]
                    file_rows.append(mrec)

                tmp = cache_f.with_suffix(".tmp.json")
                tmp.write_text(json.dumps(file_rows))
                tmp.replace(cache_f)
                all_rows.extend(file_rows)
                print(f"[3A {sp}] {fn[:32]} done ({len(file_rows)} cells)", flush=True)
                torch.cuda.empty_cache()
                gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "3a_outlier_stress_raw.csv", index=False)
    agg = (
        df.groupby(["split", "morph", "rho", "alpha"], as_index=False)
        .mean(numeric_only=True)
        .sort_values(["split", "morph", "rho", "alpha"])
    )
    agg.to_csv(OUT_DIR / "3a_outlier_stress_agg.csv", index=False)
    summary = {}
    for (sp, morph, rho), sub in df.groupby(["split", "morph", "rho"]):
        key = f"{sp}|{morph}|r{int(round(rho*100))}"
        summary[key] = {}
        for a, sa in sub.groupby("alpha"):
            summary[key][f"{int(a)}x"] = {
                "dirty_AP": float(sa["dirty_AP"].mean() * 100.0),
                "dirty_VUS": float(sa["dirty_VUS"].mean() * 100.0),
                "std_AP": float(sa["std_AP"].mean() * 100.0),
                "std_VUS": float(sa["std_VUS"].mean() * 100.0),
                "iqr_AP": float(sa["iqr_AP"].mean() * 100.0),
                "iqr_VUS": float(sa["iqr_VUS"].mean() * 100.0),
                "ret_std_pct": float(sa["ret_std"].mean() * 100.0),
                "ret_iqr_pct": float(sa["ret_iqr"].mean() * 100.0),
                "oracle_AP": float(sa["oracle_AP"].mean() * 100.0),
            }
    (OUT_DIR / "3a_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# ==============================================================================
# 3B: R3 Sensitivity Grid (B,m,kappa,q) + Global (W,R) + Zero-Dirty Taxonomy
# ==============================================================================
def run_3b_r3_sweeps(gpu_id: int, eval_procs: int) -> dict:
    import torch

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    cache_dir = OUT_DIR / "3b_runs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None

    try:
        for sp in ("U_Eva", "M_Eva"):
            matched = set(get_matched_cohort_files(sp))
            records = sorted(
                [r for r in manifest["splits"][sp] if r["file"] in matched],
                key=lambda r: r["length"] * r["channels"],
                reverse=True,
            )
            for rec in records:
                fn = rec["file"]
                stem = Path(fn).stem
                out_f = cache_dir / f"{sp}_{stem}.json"
                if out_f.exists():
                    continue
                raw, labels = load_series_csv(resolve_csv_path(rec))
                T, C = raw.shape
                tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
                mid = tr + (T - tr) // 2
                X_tr, y_tr = raw[tr:mid], labels[tr:mid]
                X_ev, y_ev = raw[mid:T], labels[mid:T]
                L_tr, L_ev = len(y_tr), len(y_ev)
                loc, sc = fit_scaler(X_tr, "HighBreakdown")
                Z_tr = (X_tr - loc) / sc
                Z_ev = (X_ev - loc) / sc
                period = find_length_rank_official(X_ev[:, 0], rank=1)

                # 1) (B, m, kappa, q) grid at W=96, R=min(2048, N_tr)
                N_tr, N_ev = L_tr - 96 + 1, L_ev - 96 + 1
                win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr, 96).max(axis=1) > 0
                clean_idx = np.flatnonzero(~win_dirty)
                R0 = min(2048, N_tr)
                ref_ids = np.linspace(0, N_tr - 1, R0, dtype=np.int64)
                br_np = flatten_windows_at(Z_tr, ref_ids)
                view_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, 96, axis=0)
                D_w = C * 96
                inv_s = 1.0 / math.sqrt(float(D_w))

                grid_pts: dict[str, np.ndarray] = {}
                with torch.inference_mode():
                    br_g = torch.from_numpy(br_np).to(device=device, dtype=torch.float32)
                    rr_d = torch.cdist(br_g, br_g, compute_mode="donot_use_mm_for_euclid_dist")

                    p3a_specs = [(B, make_block_slices(R0, B), [m for m in (2, 3, 4) if m < len(make_block_slices(R0, B))]) for B in (6, 8, 10, 12)]
                    p3b_masks = []
                    for B in (6, 8, 10, 12):
                        for m in (2, 3, 4):
                            if m >= B - 1:
                                continue
                            for kap in (2.0, 2.5, 3.0):
                                mk = compute_macro_3b_keep_mask(rr_d, B=B, m=m, kappa=kap, q_floor=0.65, scale_mode="iqr")
                                p3b_masks.append((f"p3b_B{B}_m{m}_k{int(round(kap*10))}_iqr", torch.from_numpy(mk).to(device)))
                    for qf in (0.55, 0.75):
                        mk = compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=qf, scale_mode="iqr")
                        p3b_masks.append((f"p3b_B8_m3_q{int(round(qf*100))}_iqr", torch.from_numpy(mk).to(device)))

                    raw_grid: dict[str, np.ndarray] = {}
                    for B, _bs, ms in p3a_specs:
                        for m in ms:
                            raw_grid[f"p3a_B{B}_m{m}"] = np.empty(N_ev, dtype=np.float64)
                    for nm, _ in p3b_masks:
                        raw_grid[nm] = np.empty(N_ev, dtype=np.float64)

                    chunk = max(128, min(2048, 32768 // max(1, C)))
                    for s in range(0, N_ev, chunk):
                        e = min(s + chunk, N_ev)
                        qg = torch.from_numpy(np.ascontiguousarray(view_ev[s:e], dtype=np.float32).reshape(e - s, D_w) * inv_s).to(device)
                        dj = torch.cdist(qg, br_g, compute_mode="donot_use_mm_for_euclid_dist")
                        for B, bs, ms in p3a_specs:
                            bmins = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs], dim=1)
                            sb = torch.sort(bmins, dim=1).values
                            for m in ms:
                                raw_grid[f"p3a_B{B}_m{m}"][s:e] = sb[:, m - 1].cpu().numpy()
                        for nm, mkg in p3b_masks:
                            ds = dj[:, mkg]
                            raw_grid[nm][s:e] = torch.topk(ds, min(3, ds.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                    del br_g, rr_d
                grid_pts = {k: distribute_patch_scores_to_points(v, 96, L_ev) for k, v in raw_grid.items()}

                # 2) Global (W in {48, 96, 192}, R in {512, 2048, 8192})
                wr_pts: dict[str, np.ndarray] = {}
                wr_aliases: dict[str, str] = {}
                wr_methods = ("dirty_3nn", "b1_selftrim", "p3a", "p3b_iqr", "oracle_cb")
                for W in (48, 96, 192):
                    if L_tr < W + 32 or L_ev < W + 32:
                        continue
                    Nt, Ne = L_tr - W + 1, L_ev - W + 1
                    wd = np.lib.stride_tricks.sliding_window_view(y_tr, W).max(axis=1) > 0
                    cidx = np.flatnonzero(~wd)
                    Dw = C * W
                    invs = 1.0 / math.sqrt(float(Dw))
                    v_tr = np.lib.stride_tricks.sliding_window_view(Z_tr, W, axis=0)
                    v_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, W, axis=0)
                    first_target_for_size: dict[int, int] = {}
                    for R_tgt in (512, 2048, 8192):
                        Reff = min(R_tgt, Nt)
                        if Reff in first_target_for_size:
                            # Both reference banks are identical once the available windows cap R.
                            first_target = first_target_for_size[Reff]
                            for method in wr_methods:
                                wr_aliases[f"W{W}_R{R_tgt}_{method}"] = f"W{W}_R{first_target}_{method}"
                            continue
                        first_target_for_size[Reff] = R_tgt
                        rids = np.linspace(0, Nt - 1, Reff, dtype=np.int64)
                        if len(cidx) > 0:
                            cids = cidx[np.linspace(0, len(cidx) - 1, min(R_tgt, len(cidx)), dtype=np.int64)]
                        else:
                            cids = rids
                        br = np.ascontiguousarray(v_tr[rids], dtype=np.float32).reshape(len(rids), Dw) * invs
                        bc = np.ascontiguousarray(v_tr[cids], dtype=np.float32).reshape(len(cids), Dw) * invs
                        with torch.inference_mode():
                            brg = torch.from_numpy(br).to(device)
                            bcg = torch.from_numpy(bc).to(device)
                            trtg = torch.tensor(rids, dtype=torch.int64, device=device)
                            rrd = torch.cdist(brg, brg, compute_mode="donot_use_mm_for_euclid_dist")
                            rrev = gpu_event_knn_chunk(rrd, trtg, delta_t=2 * W, max_events=3)[:, 2].cpu().numpy()
                            kst = rrev <= float(np.quantile(rrev, 0.90))
                            if int(kst.sum()) < 5:
                                kst = np.ones(len(rids), dtype=bool)
                            kst_g = torch.from_numpy(kst).to(device)
                            km_iqr = torch.from_numpy(compute_macro_3b_keep_mask(rrd, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="iqr")).to(device)
                            bs10 = make_block_slices(len(rids), 10)
                            del rrd

                            out_wr = {method: np.empty(Ne, dtype=np.float64) for method in wr_methods}
                            chk = max(128, min(1024, 32768 // max(1, C * (W // 48))))
                            for s in range(0, Ne, chk):
                                e = min(s + chk, Ne)
                                qg = torch.from_numpy(np.ascontiguousarray(v_ev[s:e], dtype=np.float32).reshape(e - s, Dw) * invs).to(device)
                                dj = torch.cdist(qg, brg, compute_mode="donot_use_mm_for_euclid_dist")
                                dc = torch.cdist(qg, bcg, compute_mode="donot_use_mm_for_euclid_dist")
                                out_wr["dirty_3nn"][s:e] = torch.topk(dj, min(3, len(rids)), largest=False).values.mean(dim=1).cpu().numpy()
                                ds = dj[:, kst_g]
                                out_wr["b1_selftrim"][s:e] = torch.topk(ds, min(3, ds.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                                b10 = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
                                out_wr["p3a"][s:e] = torch.sort(b10, dim=1).values[:, min(3, len(bs10) - 1)].cpu().numpy()
                                di = dj[:, km_iqr]
                                out_wr["p3b_iqr"][s:e] = torch.topk(di, min(3, di.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                                out_wr["oracle_cb"][s:e] = torch.topk(dc, min(3, len(cids)), largest=False).values.mean(dim=1).cpu().numpy()
                            del brg, bcg
                        for mn, arr in out_wr.items():
                            wr_pts[f"W{W}_R{R_tgt}_{mn}"] = distribute_patch_scores_to_points(arr, W, L_ev)

                g_jobs = [(k, y_ev, v) for k, v in grid_pts.items()]
                w_jobs = [(k, y_ev, v, period) for k, v in wr_pts.items()]
                res_g = dict(list(pool.map(_eval_ap, g_jobs)) if pool else [_eval_ap(j) for j in g_jobs])
                res_w = dict(list(pool.map(_eval_full, w_jobs)) if pool else [_eval_full(j) for j in w_jobs])
                res_w.update({key: res_w[source] for key, source in wr_aliases.items()})

                payload = {
                    "file": fn, "split": sp, "source_group": rec["source_group"], "train_pos": int(y_tr.sum()),
                    "grid_ap": res_g, "wr_metrics": res_w,
                }
                tmp = out_f.with_suffix(".tmp.json")
                tmp.write_text(json.dumps(payload))
                tmp.replace(out_f)
                print(f"[3B-R3 {sp}] {fn[:32]} done", flush=True)
                torch.cuda.empty_cache()
                gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    summary = {"r3_grid": {}, "r3_wr_sweep": {}, "r3_wr_n": {}}
    for sp in ("U_Eva", "M_Eva"):
        rows_g, rows_w = [], []
        for p in sorted((cache_dir).glob(f"{sp}_*.json")):
            d = json.loads(p.read_text())
            rg = {"file": d["file"], "train_pos": d["train_pos"]}
            for k, v in d["grid_ap"].items():
                rg[k] = v["AP"] * 100.0
            rows_g.append(rg)
            rw = {"file": d["file"], "train_pos": d["train_pos"]}
            for k, v in d["wr_metrics"].items():
                rw[f"{k}_AP"] = v["AP"] * 100.0
                rw[f"{k}_VUS"] = v["VUS_PR"] * 100.0
            rows_w.append(rw)
        df_g = pd.DataFrame(rows_g)
        df_w = pd.DataFrame(rows_w)
        df_g.to_csv(OUT_DIR / f"3b_r3_grid_{sp}.csv", index=False)
        df_w.to_csv(OUT_DIR / f"3b_r3_wr_{sp}.csv", index=False)
        summary["r3_grid"][sp] = {c: float(df_g[c].mean()) for c in sorted(df_g.columns) if c not in ("file", "train_pos")}
        summary["r3_wr_sweep"][sp] = {c: float(df_w[c].mean()) for c in sorted(df_w.columns) if c not in ("file", "train_pos")}
        summary["r3_wr_n"][sp] = {
            col.removesuffix("_dirty_3nn_AP"): int(df_w[col].count())
            for col in df_w if col.endswith("_dirty_3nn_AP")
        }
    (OUT_DIR / "3b_r3_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def classify_zero_dirty_regimes() -> dict:
    """
    Deterministically classify all train_pos == 0 matched-cohort series into:
      1) Trend / Drift
      2) Multi-Modal / Regime-Switching
      3) Stationary Periodic
    and compute Zero-Dirty drop breakdown on R1, R2, R3 (preferring Stream 1 CSVs if ready).
    """
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    rec_map = {sp: {r["file"]: r for r in manifest["splits"][sp]} for sp in ("U_Eva", "M_Eva")}
    out = {}

    for sp in ("U_Eva", "M_Eva"):
        matched = get_matched_cohort_files(sp)
        # Classify each ZD series geometrically from raw signal statistics
        regimes = {}
        zd_files = []
        for fn in matched:
            rec = rec_map[sp][fn]
            raw, labels = load_series_csv(resolve_csv_path(rec))
            T, C = raw.shape
            tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
            mid = tr + (T - tr) // 2
            X_tr, y_tr = raw[tr:mid], labels[tr:mid]
            X_ev = raw[mid:T]
            if int(y_tr.sum()) > 0:
                continue
            zd_files.append(fn)

            q75 = np.percentile(X_tr, 75, axis=0)
            q25 = np.percentile(X_tr, 25, axis=0)
            iqr = np.maximum(q75 - q25, np.std(X_tr, axis=0) + 1e-6)
            med_tr = np.median(X_tr, axis=0)
            med_ev = np.median(X_ev, axis=0)
            tr_ev_shift = float(np.max(np.abs(med_ev - med_tr) / iqr))

            bs = make_block_slices(len(X_tr), 8)
            blk_meds = np.vstack([np.median(X_tr[lo:hi], axis=0) for lo, hi in bs])
            blk_iqrs = np.vstack([np.percentile(X_tr[lo:hi], 75, axis=0) - np.percentile(X_tr[lo:hi], 25, axis=0) for lo, hi in bs])
            within_drift = float(np.max((blk_meds.max(axis=0) - blk_meds.min(axis=0)) / iqr))
            blk_iqr_ratio = float(np.max((blk_iqrs.max(axis=0) + 1e-6) / np.maximum(np.median(blk_iqrs, axis=0), 1e-6)))

            # Check discrete state switching / extreme tail jumps across blocks
            p95 = np.percentile(X_tr, 95, axis=0)
            p05 = np.percentile(X_tr, 5, axis=0)
            tail_ratio = float(np.max((p95 - p05) / iqr))

            if max(within_drift, tr_ev_shift) > 0.75:
                reg = "Trend_or_Drift"
            elif blk_iqr_ratio > 2.5 or tail_ratio > 4.0:
                reg = "MultiModal_or_RegimeSwitch"
            else:
                reg = "Stationary_Periodic"
            regimes[fn] = reg

        # Prefer the matched Stream 1 results and fill missing baseline columns by series ID.
        s1_dir = REPO_ROOT / "results" / "phase2_experiments" / "stream1_protoA_gaps"
        backbone_files = {
            "R1_PaAno": (s1_dir / f"{sp}_r1_gaps_iqr_3seed.csv", REPO_ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv"),
            "R2_Chronos2": (s1_dir / f"{sp}_r2_iqr_grid.csv", REPO_ROOT / f"results/task1_r2_chronos2/{sp}_r2_chronos2_only.csv"),
            "R3_RawRobust": (s1_dir / f"{sp}_r3_gaps_iqr.csv", REPO_ROOT / f"results/task3_r3_protoA/{sp}_r3_protoA_per_file.csv"),
        }
        out[sp] = {
            "n_zd": len(zd_files),
            "regime_counts": {k: sum(1 for v in regimes.values() if v == k) for k in ("Trend_or_Drift", "MultiModal_or_RegimeSwitch", "Stationary_Periodic")},
            "per_file_regime": regimes,
            "backbones": {},
        }
        for bname, (matched_path, baseline_path) in backbone_files.items():
            chosen = matched_path if matched_path.exists() else baseline_path
            df = pd.read_csv(chosen)
            df = df[df["file"].isin(zd_files)].copy()
            missing_cols = [col for col in ("dirty_3nn_AP", "dirty_3nn_VUS", "p3a_B10_m4_AP") if col not in df]
            if missing_cols:
                baseline = pd.read_csv(baseline_path, usecols=["file", *missing_cols])
                df = df.merge(baseline, on="file", how="left", validate="one_to_one")
            if len(df) != len(zd_files) or df[["dirty_3nn_AP", "dirty_3nn_VUS", "p3a_B10_m4_AP"]].isna().any().any():
                raise ValueError(f"Missing Zero-Dirty baseline results for {sp} {bname}")
            # Ensure AP/VUS in 0..100
            ap_col_3b = "p3b_B8_m3_iqr25_AP" if "p3b_B8_m3_iqr25_AP" in df.columns else ("p3b_B8_m3_std25_AP" if "p3b_B8_m3_std25_AP" in df.columns else "p3b_B8_m3_mad25_AP")
            vus_col_3b = ap_col_3b.replace("_AP", "_VUS")
            scale = 100.0 if df["dirty_3nn_AP"].max() <= 1.01 else 1.0
            df["regime"] = df["file"].map(regimes)
            b_stats = {}
            for reg_k, sub in df.groupby("regime"):
                b_stats[reg_k] = {
                    "n": int(len(sub)),
                    "dirty_AP": float(sub["dirty_3nn_AP"].mean() * scale),
                    "p3a_dAP": float((sub["p3a_B10_m4_AP"].mean() - sub["dirty_3nn_AP"].mean()) * scale) if "p3a_B10_m4_AP" in sub.columns else None,
                    "p3b_dAP": float((sub[ap_col_3b].mean() - sub["dirty_3nn_AP"].mean()) * scale),
                    "p3b_dVUS": float((sub[vus_col_3b].mean() - sub["dirty_3nn_VUS"].mean()) * scale) if vus_col_3b in sub.columns else None,
                }
            detail = {"source_csv": chosen.name, "col_3b": ap_col_3b, "regimes": b_stats}
            if missing_cols:
                detail["baseline_csv"] = baseline_path.name
            out[sp]["backbones"][bname] = detail
    (OUT_DIR / "3b_zero_dirty_taxonomy.json").write_text(json.dumps(out, indent=2))
    return out


# ==============================================================================
# 3C: Protocol A Cross-mid Boundary Audit & Guard-Band + Cohort Filtering Funnel
# ==============================================================================
def run_3c(gpu_id: int, eval_procs: int) -> dict:
    import torch

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())

    # 1. Exact filtering funnel from CLEAN_MANIFEST + Task1/Task3 + Proto B
    funnel = {"splits": {}}
    for sp, ds_raw in [("U_Eva", "TSB-AD-U Evaluation"), ("M_Eva", "TSB-AD-M Evaluation")]:
        all_m = manifest["splits"][sp]
        # R1/R3 protoA cohorts
        r1_f = set(pd.read_csv(REPO_ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv")["file"])
        r2_f = set(pd.read_csv(REPO_ROOT / f"results/task1_r2_chronos2/{sp}_r2_chronos2_only.csv")["file"])
        r3_f = set(pd.read_csv(REPO_ROOT / f"results/task3_r3_protoA/{sp}_r3_protoA_per_file.csv")["file"])
        matched = sorted(r1_f & r2_f & r3_f)
        ev_sp_f = sorted(set(pd.read_csv(REPO_ROOT / f"results/leakfree_protoB_event_split/r3_raw/{sp}_leakfree_event_split_r3_raw_mean.csv")["file"]))
        cs_sp_f = sorted(set(pd.read_csv(REPO_ROOT / f"results/leakfree_protoB_cross_series/r3_raw/{sp}_leakfree_cross_series_r3_raw_mean.csv")["file"]))
        # Diagnose exclusions between R1/R3 vs Matched vs Proto B
        ev_clean_prefix = [r for r in all_m if int(r["nominal_tr_index"]) >= 500]
        funnel["splits"][sp] = {
            "label": ds_raw,
            "manifest_total": len(all_m),
            "r1_valid": len(r1_f),
            "r2_valid": len(r2_f),
            "r3_valid": len(r3_f),
            "matched_protoA": len(matched),
            "r2_excluded_files": sorted((r1_f & r3_f) - r2_f),
            "protoB_event_split": len(ev_sp_f),
            "protoB_cross_series": len(cs_sp_f),
            "tr_lt_500_count": sum(1 for r in all_m if int(r["nominal_tr_index"]) < 500),
        }

    # 2. Boundary cross-mid & +-W guard-band audit on U=265, M=138
    boundary_stats = {}
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    try:
        for sp in ("U_Eva", "M_Eva"):
            matched = set(get_matched_cohort_files(sp))
            recs = [r for r in manifest["splits"][sp] if r["file"] in matched]
            n_straddle = 0
            n_within_w = 0
            n_guard_valid = 0
            guard_rows = []
            std_rows = []
            # Load standard R3 from task3 / stream1 for exact comparison on valid guarded subset
            std_df_path = REPO_ROOT / f"results/phase2_experiments/stream1_protoA_gaps/{sp}_r3_gaps_iqr.csv"
            std_r3_path = REPO_ROOT / f"results/task3_r3_protoA/{sp}_r3_protoA_per_file.csv"
            df_std_base = pd.read_csv(std_r3_path)
            df_s1 = pd.read_csv(std_df_path) if std_df_path.exists() else None

            for rec in recs:
                fn = rec["file"]
                raw, labels = load_series_csv(resolve_csv_path(rec))
                T, C = raw.shape
                tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
                mid = tr + (T - tr) // 2
                if int(labels[mid - 1]) == 1 and int(labels[mid]) == 1:
                    n_straddle += 1
                if int(labels[max(tr, mid - WINDOW) : min(T, mid + WINDOW)].sum()) > 0:
                    n_within_w += 1

                X_tr_g, y_tr_g = raw[tr : mid - WINDOW], labels[tr : mid - WINDOW]
                X_ev_g, y_ev_g = raw[mid + WINDOW : T], labels[mid + WINDOW : T]
                if len(X_tr_g) < WINDOW + 32 or len(X_ev_g) < WINDOW + 32:
                    continue
                if int(y_ev_g.sum()) == 0 or int(y_ev_g.sum()) == len(y_ev_g):
                    continue
                n_guard_valid += 1

                L_tr, L_ev = len(y_tr_g), len(y_ev_g)
                N_tr, N_ev = L_tr - WINDOW + 1, L_ev - WINDOW + 1
                loc, sc = fit_scaler(X_tr_g, "HighBreakdown")
                Z_tr = (X_tr_g - loc) / sc
                Z_ev = (X_ev_g - loc) / sc
                wd = np.lib.stride_tricks.sliding_window_view(y_tr_g, WINDOW).max(axis=1) > 0
                cidx = np.flatnonzero(~wd)
                R = min(2048, N_tr)
                ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
                clean_ids = cidx[np.linspace(0, len(cidx) - 1, min(2048, len(cidx)), dtype=np.int64)] if len(cidx) > 0 else ref_ids
                Dw = C * WINDOW
                invs = 1.0 / math.sqrt(float(Dw))
                br = flatten_windows_at(Z_tr, ref_ids)
                bc = flatten_windows_at(Z_tr, clean_ids)
                v_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, WINDOW, axis=0)
                period = find_length_rank_official(X_ev_g[:, 0], rank=1)

                with torch.inference_mode():
                    brg = torch.from_numpy(br).to(device)
                    bcg = torch.from_numpy(bc).to(device)
                    trtg = torch.tensor(ref_ids, dtype=torch.int64, device=device)
                    rrd = torch.cdist(brg, brg, compute_mode="donot_use_mm_for_euclid_dist")
                    rrev = gpu_event_knn_chunk(rrd, trtg, delta_t=2 * WINDOW, max_events=3)[:, 2].cpu().numpy()
                    kst = rrev <= float(np.quantile(rrev, 0.90))
                    if int(kst.sum()) < 5:
                        kst = np.ones(R, dtype=bool)
                    kst_g = torch.from_numpy(kst).to(device)
                    km_std = torch.from_numpy(compute_macro_3b_keep_mask(rrd, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="std")).to(device)
                    km_iqr = torch.from_numpy(compute_macro_3b_keep_mask(rrd, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="iqr")).to(device)
                    bs10 = make_block_slices(R, 10)
                    del rrd

                    p_out = {m: np.empty(N_ev, dtype=np.float64) for m in ("dirty_3nn", "b1_selftrim", "p3a", "p3b_std", "p3b_iqr", "oracle_cb")}
                    chk = max(128, min(1024, 32768 // max(1, C)))
                    for s in range(0, N_ev, chk):
                        e = min(s + chk, N_ev)
                        qg = torch.from_numpy(np.ascontiguousarray(v_ev[s:e], dtype=np.float32).reshape(e - s, Dw) * invs).to(device)
                        dj = torch.cdist(qg, brg, compute_mode="donot_use_mm_for_euclid_dist")
                        dc = torch.cdist(qg, bcg, compute_mode="donot_use_mm_for_euclid_dist")
                        p_out["dirty_3nn"][s:e] = torch.topk(dj, min(3, R), largest=False).values.mean(dim=1).cpu().numpy()
                        ds = dj[:, kst_g]
                        p_out["b1_selftrim"][s:e] = torch.topk(ds, min(3, ds.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                        b10 = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
                        p_out["p3a"][s:e] = torch.sort(b10, dim=1).values[:, min(3, len(bs10) - 1)].cpu().numpy()
                        dstd = dj[:, km_std]
                        p_out["p3b_std"][s:e] = torch.topk(dstd, min(3, dstd.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                        diqr = dj[:, km_iqr]
                        p_out["p3b_iqr"][s:e] = torch.topk(diqr, min(3, diqr.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                        p_out["oracle_cb"][s:e] = torch.topk(dc, min(3, len(clean_ids)), largest=False).values.mean(dim=1).cpu().numpy()
                    del brg, bcg

                jobs = [(k, y_ev_g, distribute_patch_scores_to_points(arr, WINDOW, L_ev), period) for k, arr in p_out.items()]
                res = dict(list(pool.map(_eval_full, jobs)) if pool else [_eval_full(j) for j in jobs])
                row = {"file": fn, "source_group": rec["source_group"]}
                for k, mv in res.items():
                    row[f"{k}_AP"] = mv["AP"]
                    row[f"{k}_VUS"] = mv["VUS_PR"]
                guard_rows.append(row)

            df_g = pd.DataFrame(guard_rows).sort_values("file").reset_index(drop=True)
            df_g.to_csv(OUT_DIR / f"3c_guarded_{sp}.csv", index=False)
            # Align with standard R3 on exact valid guarded files
            df_b = df_std_base[df_std_base["file"].isin(df_g["file"])].sort_values("file").reset_index(drop=True)
            scale_b = 1.0 if df_b["dirty_3nn_AP"].max() <= 1.01 else 0.01
            df_cmp = df_g.merge(df_b[["file", "dirty_3nn_AP", "dirty_3nn_VUS", "p3b_B8_m3_mad25_AP", "p3b_B8_m3_mad25_VUS"]], on="file", suffixes=("_g", "_std"))
            for col in ("dirty_3nn_AP_std", "dirty_3nn_VUS_std", "p3b_B8_m3_mad25_AP", "p3b_B8_m3_mad25_VUS"):
                df_cmp[col] = df_cmp[col] * scale_b
            ci_3b_vs_d = cluster_bootstrap_ci(df_g, "p3b_iqr_AP", "dirty_3nn_AP")
            ci_3b_vus = cluster_bootstrap_ci(df_g, "p3b_iqr_VUS", "dirty_3nn_VUS")
            ci_shift = cluster_bootstrap_ci(df_cmp, "p3b_std_AP", "p3b_B8_m3_mad25_AP")
            boundary_stats[sp] = {
                "cohort_n": len(recs),
                "straddle_mid_n": n_straddle,
                "within_plus_minus_W_n": n_within_w,
                "guard_valid_n": n_guard_valid,
                "guarded_means_pct": {
                    k: {"AP": float(df_g[f"{k}_AP"].mean() * 100.0), "VUS": float(df_g[f"{k}_VUS"].mean() * 100.0)}
                    for k in ("dirty_3nn", "b1_selftrim", "p3a", "p3b_std", "p3b_iqr", "oracle_cb")
                },
                "ci_guarded_3b_iqr_vs_dirty_AP": list(ci_3b_vs_d),
                "ci_guarded_3b_iqr_vs_dirty_VUS": list(ci_3b_vus),
                "ci_guarded_vs_unguarded_3b_std_AP": list(ci_shift),
            }
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    res_3c = {"funnel": funnel, "boundary_guard": boundary_stats}
    (OUT_DIR / "3c_summary.json").write_text(json.dumps(res_3c, indent=2))
    return res_3c


# ==============================================================================
# 3D: SAND-Style Streaming + Same-Feature Per-Window Z-Norm DB Anchor Audit
# ==============================================================================
def run_streaming_sand_on_znorm(Z_tr: np.ndarray, Z_ev: np.ndarray, init_len: int | None = None, batch_size: int = 512, k: int = 6, alpha: float = 0.5) -> np.ndarray:
    """
    SAND-style streaming baseline in the shared per-window z-normalized feature space.
    This adaptation uses MiniBatchKMeans and Euclidean distances in place of the
    upstream K-Shape and matrix-profile computations.
      - Init phase on D_train clusters (MiniBatchKMeans, K=k) builds initial centroids,
        frequencies, intra-cluster distances (centrality), and timestamps.
      - Streaming online phase over D_eval updates cluster assignments, exponentially decayed
        frequencies, centrality, and cluster weights w_c = (f_c^2 / c_c) / (1 + max(0, age - batch))
        adapted from the cluster weighting in TSB_AD/models/SAND.py.
    Returns window-level anomaly scores aligned to Z_ev rows.
    """
    N_tr = len(Z_tr)
    N_ev = len(Z_ev)
    K_eff = min(k, max(2, N_tr // 32))
    km = MiniBatchKMeans(n_clusters=K_eff, random_state=2027, batch_size=512, n_init=3, max_iter=100)
    lbl_tr = km.fit_predict(Z_tr)
    centers = km.cluster_centers_.astype(np.float64)
    uniq = np.unique(lbl_tr)
    centers = centers[uniq]
    Kc = len(uniq)

    freqs = np.zeros(Kc, dtype=np.float64)
    c_norms = np.sum(centers * centers, axis=1)
    d_cc = np.sqrt(np.maximum(c_norms[:, None] + c_norms[None, :] - 2.0 * (centers @ centers.T), 0.0))
    centrality = np.maximum(np.sum(d_cc, axis=1) / max(1, Kc - 1), 1e-4) if Kc > 1 else np.ones(1)
    for i, u in enumerate(uniq):
        freqs[i] = float(np.sum(lbl_tr == u))
    freqs /= max(float(np.sum(freqs)), 1.0)
    last_seen = np.zeros(Kc, dtype=np.float64)
    step_t = 0

    scores = np.empty(N_ev, dtype=np.float64)
    for s in range(0, N_ev, batch_size):
        e = min(s + batch_size, N_ev)
        xb = Z_ev[s:e].astype(np.float64, copy=False)
        x_norm = np.sum(xb * xb, axis=1)[:, None]
        d_mat = np.sqrt(np.maximum(x_norm + np.sum(centers * centers, axis=1)[None, :] - 2.0 * (xb @ centers.T), 0.0))

        # Upstream SAND weight formula before updating current batch
        t_decay = np.maximum(0.0, float(step_t) - last_seen)
        raw_w = (freqs * freqs / np.maximum(centrality, 1e-4)) / (1.0 + t_decay / max(1.0, float(batch_size)))
        w = raw_w / max(float(np.sum(raw_w)), 1e-12)
        scores[s:e] = d_mat @ w

        # Streaming cluster maintenance update
        nearest = np.argmin(d_mat, axis=1)
        counts = np.bincount(nearest, minlength=Kc).astype(np.float64)
        batch_freqs = counts / max(1.0, float(len(xb)))
        freqs = (1.0 - alpha) * freqs + alpha * batch_freqs
        for c_id in range(Kc):
            m = nearest == c_id
            if np.any(m):
                centers[c_id] = (1.0 - alpha) * centers[c_id] + alpha * np.mean(xb[m], axis=0)
                last_seen[c_id] = float(step_t + len(xb))
        if Kc > 1:
            cn = np.sum(centers * centers, axis=1)
            dcc = np.sqrt(np.maximum(cn[:, None] + cn[None, :] - 2.0 * (centers @ centers.T), 0.0))
            centrality = np.maximum(np.sum(dcc, axis=1) / max(1, Kc - 1), 1e-4)
        step_t += len(xb)
    return scores


def run_3d(gpu_id: int, eval_procs: int) -> dict:
    import torch

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    cache_dir = OUT_DIR / "3d_runs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None

    methods = [
        "static_mp_1nn", "dirty_3nn", "order_k10", "b1_selftrim",
        "sub_kmeans", "sub_pca", "sub_iforest", "sand_stream",
        "p3a_B10_m4", "p3b_B8_m3_iqr25", "oracle_cb",
    ]

    try:
        for sp in ("U_Eva", "M_Eva"):
            matched = set(get_matched_cohort_files(sp))
            recs = sorted([r for r in manifest["splits"][sp] if r["file"] in matched], key=lambda r: r["length"] * r["channels"], reverse=True)
            for rec in recs:
                fn = rec["file"]
                stem = Path(fn).stem
                out_f = cache_dir / f"{sp}_{stem}.json"
                if out_f.exists():
                    continue
                raw, labels = load_series_csv(resolve_csv_path(rec))
                T, C = raw.shape
                tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
                mid = tr + (T - tr) // 2
                X_tr, y_tr = raw[tr:mid], labels[tr:mid]
                X_ev, y_ev = raw[mid:T], labels[mid:T]
                L_tr, L_ev = len(y_tr), len(y_ev)
                N_tr, N_ev = L_tr - WINDOW + 1, L_ev - WINDOW + 1
                wd = np.lib.stride_tricks.sliding_window_view(y_tr, WINDOW).max(axis=1) > 0
                cidx = np.flatnonzero(~wd)
                R = min(2048, N_tr)
                ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
                clean_ids = cidx[np.linspace(0, len(cidx) - 1, min(2048, len(cidx)), dtype=np.int64)] if len(cidx) > 0 else ref_ids
                ev_ids = np.arange(N_ev, dtype=np.int64)
                period = find_length_rank_official(X_ev[:, 0], rank=1)

                # Strict same-feature per-window z-norm space
                zr = znorm_windows_flat(X_tr, ref_ids)
                zc = znorm_windows_flat(X_tr, clean_ids)
                ze = znorm_windows_flat(X_ev, ev_ids)

                p_out: dict[str, np.ndarray] = {}
                with torch.inference_mode():
                    brg = torch.from_numpy(zr).to(device)
                    bcg = torch.from_numpy(zc).to(device)
                    trtg = torch.tensor(ref_ids, dtype=torch.int64, device=device)
                    rrd = torch.cdist(brg, brg, compute_mode="donot_use_mm_for_euclid_dist")
                    rrev = gpu_event_knn_chunk(rrd, trtg, delta_t=2 * WINDOW, max_events=3)[:, 2].cpu().numpy()
                    kst = rrev <= float(np.quantile(rrev, 0.90))
                    if int(kst.sum()) < 5:
                        kst = np.ones(R, dtype=bool)
                    kst_g = torch.from_numpy(kst).to(device)
                    km_iqr = torch.from_numpy(compute_macro_3b_keep_mask(rrd, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="iqr")).to(device)
                    bs10 = make_block_slices(R, 10)
                    r10 = min(max(3, int(round(0.10 * R))), R - 1)
                    del rrd

                    for k in ("static_mp_1nn", "dirty_3nn", "order_k10", "b1_selftrim", "p3a_B10_m4", "p3b_B8_m3_iqr25", "oracle_cb"):
                        p_out[k] = np.empty(N_ev, dtype=np.float64)

                    chk = max(256, min(2048, 65536 // max(1, C)))
                    for s in range(0, N_ev, chk):
                        e = min(s + chk, N_ev)
                        qg = torch.from_numpy(ze[s:e]).to(device)
                        dj = torch.cdist(qg, brg, compute_mode="donot_use_mm_for_euclid_dist")
                        dc = torch.cdist(qg, bcg, compute_mode="donot_use_mm_for_euclid_dist")
                        sj = torch.sort(dj, dim=1).values
                        p_out["static_mp_1nn"][s:e] = sj[:, 0].cpu().numpy()
                        p_out["dirty_3nn"][s:e] = sj[:, :min(3, R)].mean(dim=1).cpu().numpy()
                        p_out["order_k10"][s:e] = sj[:, max(0, r10 - 1) : min(R, r10 + 2)].mean(dim=1).cpu().numpy()
                        ds = dj[:, kst_g]
                        p_out["b1_selftrim"][s:e] = torch.topk(ds, min(3, ds.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                        b10 = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
                        p_out["p3a_B10_m4"][s:e] = torch.sort(b10, dim=1).values[:, min(3, len(bs10) - 1)].cpu().numpy()
                        di = dj[:, km_iqr]
                        p_out["p3b_B8_m3_iqr25"][s:e] = torch.topk(di, min(3, di.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                        p_out["oracle_cb"][s:e] = torch.topk(dc, min(3, len(clean_ids)), largest=False).values.mean(dim=1).cpu().numpy()
                    del brg, bcg

                # Same-feature Sub-kMeans, Sub-PCA, Sub-IForest, Streaming SAND
                K_km = min(20, max(2, R // 16))
                km = MiniBatchKMeans(n_clusters=K_km, random_state=2027, batch_size=512, n_init=3, max_iter=100).fit(zr)
                p_out["sub_kmeans"] = np.min(km.transform(ze), axis=1)

                n_comp = min(zr.shape[1], max(1, min(R // 4, 32)))
                pca = SklearnPCA(n_components=min(0.90, n_comp) if zr.shape[0] > n_comp else n_comp, svd_solver="full" if zr.shape[1] <= 256 else "auto", random_state=2027)
                if isinstance(pca.n_components, float) and pca.svd_solver != "full":
                    pca = SklearnPCA(n_components=n_comp, random_state=2027)
                z_p = pca.fit_transform(zr)
                ze_rec = pca.inverse_transform(pca.transform(ze))
                p_out["sub_pca"] = np.sqrt(np.maximum(np.sum((ze - ze_rec) ** 2, axis=1), 0.0))

                ifo = IsolationForest(n_estimators=100, random_state=2027, n_jobs=1).fit(zr)
                p_out["sub_iforest"] = -ifo.score_samples(ze)

                p_out["sand_stream"] = run_streaming_sand_on_znorm(zr, ze, batch_size=512, k=6, alpha=0.5)

                jobs = [(k, y_ev, distribute_patch_scores_to_points(p_out[k], WINDOW, L_ev), period) for k in methods]
                res = dict(list(pool.map(_eval_full, jobs)) if pool else [_eval_full(j) for j in jobs])
                payload = {"file": fn, "split": sp, "source_group": rec["source_group"], "train_pos": int(y_tr.sum()), "metrics": res}
                tmp = out_f.with_suffix(".tmp.json")
                tmp.write_text(json.dumps(payload))
                tmp.replace(out_f)
                print(f"[3D-DB {sp}] {fn[:32]} done", flush=True)
                torch.cuda.empty_cache()
                gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    summary = {}
    for sp in ("U_Eva", "M_Eva"):
        rows = []
        for p in sorted(cache_dir.glob(f"{sp}_*.json")):
            d = json.loads(p.read_text())
            row = {"file": d["file"], "source_group": d["source_group"], "train_pos": d["train_pos"]}
            for k, v in d["metrics"].items():
                row[f"{k}_AP"] = v["AP"]
                row[f"{k}_VUS"] = v["VUS_PR"]
            rows.append(row)
        df = pd.DataFrame(rows).sort_values("file").reset_index(drop=True)
        df.to_csv(OUT_DIR / f"3d_same_feature_anchors_{sp}.csv", index=False)
        rd = df["train_pos"].to_numpy() > 0
        sp_s = {}
        for k in methods:
            ci_ap = cluster_bootstrap_ci(df, "p3b_B8_m3_iqr25_AP", f"{k}_AP") if k != "p3b_B8_m3_iqr25" else (0.0, 0.0, 0.0, 0, 0)
            ci_vus = cluster_bootstrap_ci(df, "p3b_B8_m3_iqr25_VUS", f"{k}_VUS") if k != "p3b_B8_m3_iqr25" else (0.0, 0.0, 0.0, 0, 0)
            sp_s[k] = {
                "All_AP": float(df[f"{k}_AP"].mean() * 100.0),
                "All_VUS": float(df[f"{k}_VUS"].mean() * 100.0),
                "ZD_AP": float(df.loc[~rd, f"{k}_AP"].mean() * 100.0),
                "Dirty_AP": float(df.loc[rd, f"{k}_AP"].mean() * 100.0),
                "ci_3b_minus_m_AP": list(ci_ap),
                "ci_3b_minus_m_VUS": list(ci_vus),
            }
        summary[sp] = sp_s
    (OUT_DIR / "3d_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# ==============================================================================
# Plot combined R1+R2+R3 sensitivity heatmap fig_sensitivity_BmK
# ==============================================================================
def plot_sensitivity_fig() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["pdf.fonttype"] = 42

    s1_sum_f = REPO_ROOT / "results/phase2_experiments/stream1_protoA_gaps/stream1_summary.json"
    r3_sum_f = OUT_DIR / "3b_r3_summary.json"
    if not r3_sum_f.exists() or not s1_sum_f.exists():
        print("[PLOT SKIP] Need both stream1_summary.json and 3b_r3_summary.json", flush=True)
        return
    s1 = json.loads(s1_sum_f.read_text())
    r3 = json.loads(r3_sum_f.read_text())

    # Assemble 3-panel heatmap across R1, R2, R3 on U_Eva (B in {6,8,10,12} x m in {2,3,4} at kappa=2.5)
    Bs = [6, 8, 10, 12]
    ms = [2, 3, 4]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), constrained_layout=True)

    panels = [
        ("R1 Native PaAno (U_Eva)", s1.get("grid_r1", {}).get("U_Eva", {}), s1.get("iqr_vs_std", {}).get("R1_PaAno_U_Eva", {}).get("iqr_AP", np.nan)),
        ("R2 Chronos-2 Only (U_Eva)", s1.get("grid_r2", {}).get("U_Eva", {}), s1.get("iqr_vs_std", {}).get("R2_Chronos2_U_Eva", {}).get("iqr_AP", np.nan)),
        ("R3 Raw Robust (U_Eva)", r3.get("r3_grid", {}).get("U_Eva", {}), np.nan),
    ]
    for ax, (title, gdict, default_val) in zip(axes, panels):
        mat = np.full((len(Bs), len(ms)), np.nan)
        for bi, B in enumerate(Bs):
            for mi, m in enumerate(ms):
                if m >= B - 1:
                    continue
                k = f"p3b_B{B}_m{m}_k25_iqr"
                if k in gdict:
                    mat[bi, mi] = gdict[k]
                elif B == 8 and m == 3 and not np.isnan(default_val):
                    mat[bi, mi] = default_val
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(len(ms)), [f"m={m}" for m in ms])
        ax.set_yticks(range(len(Bs)), [f"B={B}" for B in Bs])
        ax.set_title(title, fontsize=10, fontweight="bold")
        vmin, vmax = np.nanmin(mat), np.nanmax(mat)
        for bi in range(len(Bs)):
            for mi in range(len(ms)):
                if not np.isnan(mat[bi, mi]):
                    txt = f"{mat[bi, mi]:.2f}"
                    if Bs[bi] == 8 and ms[mi] == 3:
                        txt = f"*{txt}*"
                    col = "white" if mat[bi, mi] > (vmin + 0.55 * (vmax - vmin)) else "black"
                    ax.text(mi, bi, txt, ha="center", va="center", fontsize=8.5, color=col, fontweight="bold" if Bs[bi] == 8 and ms[mi] == 3 else "normal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Mean AP (%)")

    fig.suptitle(
        r"Macro-3b-IQR on Protocol A U_Eva ($\kappa=2.5$, $q=0.65$)"
        "\nAsterisks mark the default configuration",
        fontsize=11,
    )
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig_sensitivity_BmK.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT SAVED] {OUT_DIR / 'fig_sensitivity_BmK.pdf'}", flush=True)


def write_report() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    md = ["# Stage 2 · Stream 3 报告：Task 2.2 高崩溃点压测、敏感性、边界护栏与同特征 DB 锚点\n"]

    if (OUT_DIR / "3a_summary.json").exists():
        s3a = json.loads((OUT_DIR / "3a_summary.json").read_text())
        summary["3a_outlier_stress"] = s3a
        md.append("## 一、高幅值离群点崩溃压测（R3 · `B_EventSplit` `U=154, M=113`, 3 Seeds, `M1/M2`）\n")
        md.append("两种清洗规则仅替换支持距离的尺度项。脏窗保留率以已注入污染的参考窗为分母。\n")
        md.append("| 分区 / 形态 / `ρ` | 倍数 `α` | `Dirty 3-NN` AP / VUS | `Macro-3b (0.25·std)` AP / VUS (脏留存%) | **`Macro-3b (IQR/1.349)`** AP / VUS (脏留存%) |")
        md.append("| :--- | :---: | :---: | :---: | :---: |")
        for k, ad in sorted(s3a.items()):
            for a_k, v in ad.items():
                md.append(
                    f"| `{k}` | `{a_k}` | `{v['dirty_AP']:.2f} / {v['dirty_VUS']:.2f}` | "
                    f"`{v['std_AP']:.2f} / {v['std_VUS']:.2f}` (`{v['ret_std_pct']:.1f}%`) | "
                    f"`{v['iqr_AP']:.2f} / {v['iqr_VUS']:.2f}` (`{v['ret_iqr_pct']:.1f}%`) |"
                )
        md.append("")

    if (OUT_DIR / "3b_r3_summary.json").exists():
        s3b = json.loads((OUT_DIR / "3b_r3_summary.json").read_text())
        summary["3b_r3_sweeps"] = s3b
        s1_path = OUT_DIR.parent / "stream1_protoA_gaps" / "stream1_summary.json"
        s1 = json.loads(s1_path.read_text())
        md.append("## 二、参数敏感性\n")
        md.append("### 宏块方法参数扫描\n")
        md.append("下表展示匹配队列上的平均 AP（%）。Macro-3a 扫描 `(B,m)`。Macro-3b-IQR 的三组范围各自固定其余参数为默认值 `(B=8, m=3, κ=2.5, q=0.65)`。这些是描述性对照。\n")
        md.append("| 表征 | 分区 | Macro-3a 默认 | Macro-3a `(B,m)` 范围 | Macro-3b-IQR 默认 | `(B,m)` 范围 | `κ` 范围 | `q` 范围 |")
        md.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for rep, grids in [("R1", s1["grid_r1"]), ("R2", s1["grid_r2"]), ("R3", s3b["r3_grid"])]:
            for sp, grid in grids.items():
                default_3a = grid["p3a_B10_m4"]
                default_3b = grid["p3b_B8_m3_k25_iqr" if rep == "R3" else "p3b_B8_m3_iqr25"]
                scan_3a = [v for k, v in grid.items() if k.startswith("p3a_")]
                scan_bm = [v for k, v in grid.items() if k.endswith("_k25_iqr")] + [default_3b]
                scan_kappa = [grid[f"p3b_B8_m3_k{k}_iqr"] for k in (20, 30)] + [default_3b]
                scan_q = [grid[f"p3b_B8_m3_q{q}_iqr"] for q in (55, 75)] + [default_3b]
                ranges = [f"{min(values):.2f}–{max(values):.2f}" for values in (scan_bm, scan_kappa, scan_q)]
                md.append(
                    f"| {rep} | `{sp}` | {default_3a:.2f} | {min(scan_3a):.2f}–{max(scan_3a):.2f} | "
                    f"{default_3b:.2f} | {' | '.join(ranges)} |"
                )
        md.append("\n`fig_sensitivity_BmK.pdf` 展示单变量 `(B,m)` 网格，各分面的色标范围独立。\n")
        md.append("### R3 全局 `(W, R)` 扫描\n")
        md.append("从 `U=265, M=138` 的匹配队列出发。各格使用满足窗口长度要求的序列。实际库容量由可用窗口数限制。最后一列是同一格内 `OrCB` 与 `Dirty 3-NN` 的 AP 差（百分点）。\n")
        for sp in ("U_Eva", "M_Eva"):
            d = s3b["r3_wr_sweep"][sp]
            md.append(f"### `{sp}` `(W, R)` 均值 (`AP / VUS-PR`)\n")
            md.append("| `(W, R)` | `n` | `Dirty 3-NN` | `B1-SelfTrim` | `Macro-3a` | **`Macro-3b-IQR`** | `OrCB` | `ΔAP` |")
            md.append("| :--- | ---: | :---: | :---: | :---: | :---: | :---: | ---: |")
            for W in (48, 96, 192):
                for R_t in (512, 2048, 8192):
                    pref = f"W{W}_R{R_t}"
                    if f"{pref}_dirty_3nn_AP" in d:
                        n = s3b["r3_wr_n"][sp][pref]
                        gap = d[f"{pref}_oracle_cb_AP"] - d[f"{pref}_dirty_3nn_AP"]
                        md.append(
                            f"| `({W}, {R_t})` | {n} | `{d[f'{pref}_dirty_3nn_AP']:.2f} / {d[f'{pref}_dirty_3nn_VUS']:.2f}` | "
                            f"`{d[f'{pref}_b1_selftrim_AP']:.2f} / {d[f'{pref}_b1_selftrim_VUS']:.2f}` | "
                            f"`{d[f'{pref}_p3a_AP']:.2f} / {d[f'{pref}_p3a_VUS']:.2f}` | "
                            f"`{d[f'{pref}_p3b_iqr_AP']:.2f} / {d[f'{pref}_p3b_iqr_VUS']:.2f}` | "
                            f"`{d[f'{pref}_oracle_cb_AP']:.2f} / {d[f'{pref}_oracle_cb_VUS']:.2f}` | {gap:+.2f} |"
                        )
            md.append("")

    if (OUT_DIR / "3b_zero_dirty_taxonomy.json").exists():
        zd = json.loads((OUT_DIR / "3b_zero_dirty_taxonomy.json").read_text())
        summary["3b_zero_dirty_taxonomy"] = zd
        md.append("## 三、`Zero-Dirty` 干净参考库上的分层诊断\n")
        md.append("分层根据参考段与评估段的信号统计事后划分。组内差值以 `Dirty 3-NN` 为对照，样本量较小的组按描述性结果解读。\n")
        for sp, sd in zd.items():
            md.append(f"### `{sp}` (`n_ZD={sd['n_zd']}`, Counts: `{sd['regime_counts']}`)\n")
            md.append("| 表征 | 信号机制类别 | `n` | `Dirty AP` | `ΔAP (Macro-3a)` | `ΔAP (Macro-3b)` | `ΔVUS (Macro-3b)` |")
            md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
            for bname, bd in sd["backbones"].items():
                for rk, rv in bd["regimes"].items():
                    pa = f"{rv['p3a_dAP']:+.2f}" if rv["p3a_dAP"] is not None else "—"
                    dv = f"{rv['p3b_dVUS']:+.2f}" if rv["p3b_dVUS"] is not None else "—"
                    md.append(f"| `{bname}` | `{rk}` | `{rv['n']}` | `{rv['dirty_AP']:.2f}` | `{pa}` | `{rv['p3b_dAP']:+.2f}` | `{dv}` |")
            md.append("")

    if (OUT_DIR / "3c_summary.json").exists():
        s3c = json.loads((OUT_DIR / "3c_summary.json").read_text())
        summary["3c_boundary_and_funnel"] = s3c
        md.append("## 四、Protocol A 样本筛选漏斗与 `mid ± W` 边界护栏审计\n")
        md.append("固定宽度护栏检验结果对移除边界附近窗口的敏感性。跨度超过护栏的长事件仍可能在两段保留。\n")
        md.append("| 赛道 / Split | `CLEAN_MANIFEST` 总数 | `R1` 有效 | `R2` 有效 | `R3` 有效 | **Matched Cohort** | `B_EventSplit` | `B_CrossSeries` |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for sp, fd in s3c["funnel"]["splits"].items():
            md.append(f"| `{sp}` | `{fd['manifest_total']}` | `{fd['r1_valid']}` | `{fd['r2_valid']}` | `{fd['r3_valid']}` | **`{fd['matched_protoA']}`** | `{fd['protoB_event_split']}` | `{fd['protoB_cross_series']}` |")
        md.append("")
        for sp, bg in s3c["boundary_guard"].items():
            ca = bg["ci_guarded_3b_iqr_vs_dirty_AP"]
            cv = bg["ci_guarded_3b_iqr_vs_dirty_VUS"]
            cs = bg["ci_guarded_vs_unguarded_3b_std_AP"]
            g3 = bg["guarded_means_pct"]
            md.append(
                f"- **`{sp}`**: 总队列 `{bg['cohort_n']}`, 横跨 `mid` 事件 `{bg['straddle_mid_n']}` 条, `mid±W` 内含异常 `{bg['within_plus_minus_W_n']}` 条, "
                f"切除 `mid±W` 后有效序列 `{bg['guard_valid_n']}` 条 (`Dirty={g3['dirty_3nn']['AP']:.2f}/{g3['dirty_3nn']['VUS']:.2f}`, "
                f"`Macro-3b-IQR={g3['p3b_iqr']['AP']:.2f}/{g3['p3b_iqr']['VUS']:.2f}`, "
                f"`ΔAP={ca[0]:+.2f} [{ca[1]:+.2f}, {ca[2]:+.2f}] ({ca[3]}/{ca[4]})`, "
                f"`ΔVUS={cv[0]:+.2f} [{cv[1]:+.2f}, {cv[2]:+.2f}] ({cv[3]}/{cv[4]})`, "
                f"护栏 vs 无护栏 3b-std `ΔAP={cs[0]:+.2f} [{cs[1]:+.2f}, {cs[2]:+.2f}]`)."
            )
        md.append("")

    if (OUT_DIR / "3d_summary.json").exists():
        s3d = json.loads((OUT_DIR / "3d_summary.json").read_text())
        summary["3d_same_feature_anchors"] = s3d
        md.append("## 五、逐窗 z-norm 表示下的数据库锚点与流式基线（`U=265, M=138`）\n")
        md.append("`sand_stream` 是同特征空间中的 SAND 风格流式变体，沿用簇加权思路，并以 MiniBatchKMeans 和欧氏距离代替原方法的 K-Shape 与 matrix profile。\n")
        for sp, sd in s3d.items():
            md.append(f"### `{sp}`\n")
            md.append("| 方法 | `All-Valid AP / VUS-PR` | `Zero-Dirty AP` | `Dirty AP` | `ΔAP (3b-IQR − 方法) [95% CI]` | `ΔVUS (3b-IQR − 方法) [95% CI]` |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
            for k, mv in sd.items():
                ca = mv["ci_3b_minus_m_AP"]
                cv = mv["ci_3b_minus_m_VUS"]
                s_ca = "—" if k == "p3b_B8_m3_iqr25" else f"`{ca[0]:+.2f} [{ca[1]:+.2f}, {ca[2]:+.2f}] ({ca[3]}/{ca[4]})`"
                s_cv = "—" if k == "p3b_B8_m3_iqr25" else f"`{cv[0]:+.2f} [{cv[1]:+.2f}, {cv[2]:+.2f}] ({cv[3]}/{cv[4]})`"
                md.append(f"| `{k}` | `{mv['All_AP']:.2f} / {mv['All_VUS']:.2f}` | `{mv['ZD_AP']:.2f}` | `{mv['Dirty_AP']:.2f}` | {s_ca} | {s_cv} |")
            md.append("")

    (OUT_DIR / "stream3_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "STREAM3_REPORT.md").write_text("\n".join(md))
    print(f"[STREAM 3 REPORT WRITTEN] {OUT_DIR / 'STREAM3_REPORT.md'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subtask", choices=["3a", "3b", "zd", "3c", "3d", "plot", "summarize", "all"], required=True)
    ap.add_argument("--gpu", type=int, default=5)
    ap.add_argument("--eval-procs", type=int, default=8)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.subtask == "3a":
        run_3a(args.gpu, args.eval_procs)
        write_report()
    elif args.subtask == "3b":
        run_3b_r3_sweeps(args.gpu, args.eval_procs)
        classify_zero_dirty_regimes()
        plot_sensitivity_fig()
        write_report()
    elif args.subtask == "zd":
        classify_zero_dirty_regimes()
        write_report()
    elif args.subtask == "3c":
        run_3c(args.gpu, args.eval_procs)
        write_report()
    elif args.subtask == "3d":
        run_3d(args.gpu, args.eval_procs)
        write_report()
    elif args.subtask == "plot":
        plot_sensitivity_fig()
    elif args.subtask == "summarize":
        classify_zero_dirty_regimes()
        plot_sensitivity_fig()
        write_report()
    elif args.subtask == "all":
        run_3c(args.gpu, args.eval_procs)
        run_3d(args.gpu, args.eval_procs)
        run_3b_r3_sweeps(args.gpu, args.eval_procs)
        run_3a(args.gpu, args.eval_procs)
        classify_zero_dirty_regimes()
        plot_sensitivity_fig()
        write_report()


if __name__ == "__main__":
    main()
