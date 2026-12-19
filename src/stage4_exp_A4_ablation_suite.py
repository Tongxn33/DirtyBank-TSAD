#!/usr/bin/env python3
"""
Stage 4 Experiment A4 + B2 Lightweight Ablation Suite:
  - A4.1: Table 9 Type-Routed High-Breakdown Scaler on M_Eva All(144) / RD(114) / ZD(30)
  - A4.2: R2 Chronos-2 stride=1 vs stride=16 stratified consistency audit (20 U + 15 M)
  - A4.3: R3-M Protocol B 2x2 Scaler x Bank ablation (B_EventSplit 113 & B_CrossSeries_Dedup 131, 3 seeds, @20%)
  - A4.4: Listing 1 +/-W temporal exclusion zone ablation on Protocol A (R1 & R3, U=265, M=138)
  - B2:   Protocol A mid +/- W boundary guard-band audit on R1 & R2 (261 U / 133 M, matching R3)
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
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT, get_chronos2_dir, resolve_csv_path  # noqa: E402
from macro_defenses import WINDOW, compute_macro_3b_keep_mask, make_block_slices  # noqa: E402
from tsbad_eval import (  # noqa: E402
    cluster_bootstrap_ci,
    distribute_patch_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)
from task2_b2_paano_complete import (  # noqa: E402
    MORPHS,
    RATES,
    encode_windows as encode_paano_windows,
    inject_contamination,
    load_paano_encoder_cls,
    stable_file_hash,
    train_paano_native,
)
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at  # noqa: E402
from run_leakfree_protoB import build_cross_series_donor_pool, get_event_spans, load_series_csv  # noqa: E402
from phase2_stream1_protoA_gaps_and_iqr import get_matched_cohort_files  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "stage4_closure" / "exp_A4_ablations"
DEDUP_JSON = REPO_ROOT / "results" / "phase2_experiments" / "pre_stage3_closure" / "dedup_cross_series_cohorts.json"
SEEDS = [2027, 2028, 2029]


def _eval_one_top(args):
    k, y, s, p = args
    return k, evaluate_score_official_tsbad(y, s, p, thre=250)


def fit_type_routed_highbreakdown(X: np.ndarray, schema_binary_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Type-Routed High-Breakdown Scaler:
      - If schema_binary_mask is provided (database column-type metadata: BOOL/discrete {0,1} vs FLOAT),
        discrete binary columns keep unit scale 1.0 while continuous columns use High-Breakdown.
      - Otherwise (unsupervised prefix-inferred value routing), channels whose X_tr unique values
        are strictly in {0, 1} (or MAD==IQR==0 with <=2 values) fall back to unit scale 1.0.
    """
    loc, sc_hb = fit_scaler(X, "HighBreakdown")
    C = X.shape[1]
    sc_out = sc_hb.copy()
    if schema_binary_mask is not None:
        is_disc = np.asarray(schema_binary_mask, dtype=bool)
        for c in range(C):
            if is_disc[c]:
                if sc_out.ndim == 2:
                    sc_out[0, c] = 1.0
                else:
                    sc_out[c] = 1.0
        return loc, sc_out, is_disc

    is_disc = np.zeros(C, dtype=bool)
    for c in range(C):
        col = X[:, c]
        uniq = np.unique(col)
        med = float(np.median(col))
        mad = float(np.median(np.abs(col - med)))
        iqr = float(np.percentile(col, 75.0) - np.percentile(col, 25.0))
        is_binary_01 = (len(uniq) <= 2) and bool(np.all((np.abs(uniq) < 1e-6) | (np.abs(uniq - 1.0) < 1e-6)))
        is_const_or_2val_flat = (mad == 0.0 and iqr == 0.0 and len(uniq) <= 2)
        if is_binary_01 or is_const_or_2val_flat:
            is_disc[c] = True
            if sc_out.ndim == 2:
                sc_out[0, c] = 1.0
            else:
                sc_out[c] = 1.0
    return loc, sc_out, is_disc


def run_a4_1_type_routed_scaler(gpu_id: int) -> dict[str, Any]:
    """Evaluate Type-Routed High-Breakdown vs HighBreakdown/RobustScaler on M_Eva All(144)/RD(114)/ZD(30)."""
    device = torch.device(f"cuda:{gpu_id}")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    # Use exact same 144 M_Eva files from task3_scaler_poisoning
    ref_csv = pd.read_csv(REPO_ROOT / "results/task3_scaler_poisoning/M_Eva_scaler_poisoning_per_file.csv")
    files_144 = set(ref_csv["file"].tolist())
    recs = [r for r in manifest["splits"]["M_Eva"] if r["file"] in files_144]
    assert len(recs) == 144, f"Expected 144 M_Eva files, got {len(recs)}"

    rows = []
    for rec in recs:
        fn = rec["file"]
        raw, labels = load_series_csv(resolve_csv_path(rec))
        T, C = raw.shape
        tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
        mid = tr + (T - tr) // 2
        X_tr, y_tr = raw[tr:mid], labels[tr:mid]
        X_ev, y_ev = raw[mid:T], labels[mid:T]
        L_tr, L_ev = len(y_tr), len(y_ev)
        N_tr, N_ev = L_tr - WINDOW + 1, L_ev - WINDOW + 1
        win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr, WINDOW).max(axis=1) > 0
        clean_idx = np.flatnonzero(~win_dirty)
        R = min(2048, N_tr)
        ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
        clean_ids = clean_idx[np.linspace(0, len(clean_idx) - 1, min(2048, len(clean_idx)), dtype=np.int64)] if len(clean_idx) > 0 else ref_ids
        ev_ids = np.arange(N_ev, dtype=np.int64)
        period = find_length_rank_official(X_ev[:, 0], rank=1)

        # Schema-level binary column type: column domain strictly in {0, 1} (or {-1, 0, 1} discrete flags)
        schema_bin = np.zeros(C, dtype=bool)
        for c in range(C):
            u_all = np.unique(raw[:, c])
            if len(u_all) <= 2 and bool(np.all((np.abs(u_all) < 1e-6) | (np.abs(u_all - 1.0) < 1e-6))):
                schema_bin[c] = True

        X_tr_clean_pts = X_tr[y_tr == 0] if int((y_tr == 0).sum()) >= 10 else X_tr
        silent_clean = np.std(X_tr_clean_pts, axis=0) < 1e-6
        loc_d, sc_d, disc_d = fit_type_routed_highbreakdown(X_tr, schema_binary_mask=schema_bin)
        loc_c, sc_c, _ = fit_type_routed_highbreakdown(X_tr_clean_pts, schema_binary_mask=schema_bin)
        ratio_d = sc_d.ravel() / np.maximum(sc_c.ravel(), 1e-12)
        max_ratio = float(np.max(ratio_d[silent_clean])) if np.any(silent_clean) else 1.0

        loc_ud, sc_ud, disc_ud = fit_type_routed_highbreakdown(X_tr, schema_binary_mask=None)
        loc_uc, sc_uc, _ = fit_type_routed_highbreakdown(X_tr_clean_pts, schema_binary_mask=None)
        ratio_u = sc_ud.ravel() / np.maximum(sc_uc.ravel(), 1e-12)
        max_ratio_u = float(np.max(ratio_u[silent_clean])) if np.any(silent_clean) else 1.0

        def eval_with_scaler(loc_u, sc_u):
            s_tr = np.clip((X_tr - loc_u) / sc_u, -1e6, 1e6).astype(np.float32)
            s_ev = np.clip((X_ev - loc_u) / sc_u, -1e6, 1e6).astype(np.float32)
            zr = flatten_windows_at(s_tr, ref_ids)
            zc = flatten_windows_at(s_tr, clean_ids)
            ze = flatten_windows_at(s_ev, ev_ids)
            with torch.inference_mode():
                br = torch.from_numpy(zr).to(device)
                bc = torch.from_numpy(zc).to(device)
                k3_d, k3_c = min(3, len(zr)), min(3, len(zc))
                pd_arr = np.empty(N_ev, dtype=np.float64)
                pc_arr = np.empty(N_ev, dtype=np.float64)
                chk = max(256, min(2048, 65536 // max(1, C)))
                for s in range(0, N_ev, chk):
                    e = min(s + chk, N_ev)
                    q = torch.from_numpy(ze[s:e]).to(device)
                    dj = torch.cdist(q, br, compute_mode="donot_use_mm_for_euclid_dist")
                    dc = torch.cdist(q, bc, compute_mode="donot_use_mm_for_euclid_dist")
                    pd_arr[s:e] = torch.topk(dj, k3_d, largest=False).values.mean(dim=1).cpu().numpy()
                    pc_arr[s:e] = torch.topk(dc, k3_c, largest=False).values.mean(dim=1).cpu().numpy()
                del br, bc
            m_d = evaluate_score_official_tsbad(y_ev, distribute_patch_scores_to_points(pd_arr, WINDOW, L_ev), period, thre=250)
            m_c = evaluate_score_official_tsbad(y_ev, distribute_patch_scores_to_points(pc_arr, WINDOW, L_ev), period, thre=250)
            return m_d, m_c

        md_same, mc_same = eval_with_scaler(loc_d, sc_d)
        _, mc_clean = eval_with_scaler(loc_c, sc_c)
        md_u, mc_u = eval_with_scaler(loc_ud, sc_ud)
        _, mc_uc = eval_with_scaler(loc_uc, sc_uc)

        rows.append({
            "file": fn, "source_group": rec["source_group"], "train_pos": int(y_tr.sum()),
            "n_channels": C, "n_routed_discrete": int(disc_d.sum()),
            "dirty_AP": md_same["AP"] * 100.0, "dirty_VUS": md_same["VUS_PR"] * 100.0,
            "orcb_same_AP": mc_same["AP"] * 100.0, "orcb_same_VUS": mc_same["VUS_PR"] * 100.0,
            "orcb_clean_AP": mc_clean["AP"] * 100.0, "orcb_clean_VUS": mc_clean["VUS_PR"] * 100.0,
            "delta_sc_AP": (mc_clean["AP"] - mc_same["AP"]) * 100.0,
            "delta_sc_VUS": (mc_clean["VUS_PR"] - mc_same["VUS_PR"]) * 100.0,
            "max_scale_ratio": max_ratio,
            "blowup_gt10x": int(max_ratio > 10.0),
            "distort_gt5pp": int(abs((mc_clean["AP"] - mc_same["AP"]) * 100.0) > 5.0),
            "unsup_dirty_AP": md_u["AP"] * 100.0, "unsup_dirty_VUS": md_u["VUS_PR"] * 100.0,
            "unsup_orcb_same_AP": mc_u["AP"] * 100.0, "unsup_delta_sc_AP": (mc_uc["AP"] - mc_u["AP"]) * 100.0,
            "unsup_blowup_gt10x": int(max_ratio_u > 10.0),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "a4_1_type_routed_scaler_M144.csv", index=False)

    def summarize_sub(sub: pd.DataFrame) -> dict[str, Any]:
        return {
            "n": int(len(sub)),
            "dirty_AP": round(float(sub["dirty_AP"].mean()), 2),
            "dirty_VUS": round(float(sub["dirty_VUS"].mean()), 2),
            "orcb_same_AP": round(float(sub["orcb_same_AP"].mean()), 2),
            "orcb_same_VUS": round(float(sub["orcb_same_VUS"].mean()), 2),
            "orcb_clean_AP": round(float(sub["orcb_clean_AP"].mean()), 2),
            "delta_sc_AP": round(float(sub["delta_sc_AP"].mean()), 2),
            "delta_sc_VUS": round(float(sub["delta_sc_VUS"].mean()), 2),
            "n_blowup_gt10x": int(sub["blowup_gt10x"].sum()),
            "pct_blowup_gt10x": round(float(sub["blowup_gt10x"].mean() * 100.0), 1),
            "n_silent_blowup_gt10x": int(sub["blowup_gt10x"].sum()),
            "pct_silent_blowup_gt10x": round(float(sub["blowup_gt10x"].mean() * 100.0), 1),
            "n_distort_gt5pp": int(sub["distort_gt5pp"].sum()),
        }

    out = {
        "All_144": summarize_sub(df),
        "RD_114": summarize_sub(df[df["train_pos"] > 0]),
        "ZD_30": summarize_sub(df[df["train_pos"] == 0]),
        "n_files_with_routed_channels": int((df["n_routed_discrete"] > 0).sum()),
        "unsupervised_prefix_routed": {
            "All_144_dirty_AP": round(float(df["unsup_dirty_AP"].mean()), 2),
            "All_144_orcb_AP": round(float(df["unsup_orcb_same_AP"].mean()), 2),
            "RD_114_dirty_AP": round(float(df[df["train_pos"] > 0]["unsup_dirty_AP"].mean()), 2),
            "RD_114_orcb_AP": round(float(df[df["train_pos"] > 0]["unsup_orcb_same_AP"].mean()), 2),
            "RD_114_delta_sc_AP": round(float(df[df["train_pos"] > 0]["unsup_delta_sc_AP"].mean()), 2),
            "RD_114_n_blowup_gt10x": int(df[df["train_pos"] > 0]["unsup_blowup_gt10x"].sum()),
            "ZD_30_dirty_AP": round(float(df[df["train_pos"] == 0]["unsup_dirty_AP"].mean()), 2),
            "ZD_30_dirty_VUS": round(float(df[df["train_pos"] == 0]["unsup_dirty_VUS"].mean()), 2),
        },
    }
    print(f"[A4.1 Schema-Routed HB] All(144)={out['All_144']['dirty_AP']}/{out['All_144']['orcb_same_AP']} | RD(114)={out['RD_114']['dirty_AP']}/{out['RD_114']['orcb_same_AP']} (dSc={out['RD_114']['delta_sc_AP']:+.2f}, >10x={out['RD_114']['n_blowup_gt10x']}) | ZD(30)={out['ZD_30']['dirty_AP']}/{out['ZD_30']['dirty_VUS']}", flush=True)
    return out


def run_a4_3_r3m_2x2_scaler_bank(gpu_id: int, eval_procs: int) -> dict[str, Any]:
    """R3-M Protocol B 2x2 Scaler x Bank ablation (B_EventSplit 113 & B_CrossSeries_Dedup 131, 3 seeds, @20%)."""
    device = torch.device(f"cuda:{gpu_id}")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    dedup = json.loads(DEDUP_JSON.read_text())
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None

    full_cells = [("Clean_0", 0.0, "Clean")]
    for m in MORPHS:
        for r in RATES:
            full_cells.append((f"{m}_r{int(round(r*100)):02d}", r, m))
    r20_cells = [(cidx, cname, rho, morph) for cidx, (cname, rho, morph) in enumerate(full_cells) if rho == 0.20]

    def score_3nn(X_tr_u, X_ev_u, loc_u, sc_u, bank_ids, ev_ids, L_ev):
        s_tr = np.clip((X_tr_u - loc_u) / sc_u, -1e6, 1e6).astype(np.float32)
        s_ev = np.clip((X_ev_u - loc_u) / sc_u, -1e6, 1e6).astype(np.float32)
        zr = flatten_windows_at(s_tr, bank_ids)
        ze = flatten_windows_at(s_ev, ev_ids)
        N_ev = len(ze)
        k3 = min(3, len(zr))
        out = np.empty(N_ev, dtype=np.float64)
        with torch.inference_mode():
            br = torch.from_numpy(zr).to(device)
            for s in range(0, N_ev, 2048):
                e = min(s + 2048, N_ev)
                q = torch.from_numpy(ze[s:e]).to(device)
                d = torch.cdist(q, br, compute_mode="use_mm_for_euclid_dist_if_necessary")
                out[s:e] = torch.topk(d, k3, largest=False).values.mean(dim=1).cpu().numpy()
            del br
        return distribute_patch_scores_to_points(out, WINDOW, L_ev)

    all_rows = []
    summary = {}
    try:
        for proto in ("event_split", "cross_series"):
            if proto == "event_split":
                es_dir = REPO_ROOT / "results/leakfree_protoB_event_split/r3_raw/runs/M_Eva_seed2027"
                valid_f = {p.stem + ".csv" for p in es_dir.glob("*.json")}
                donor_pool = None
            else:
                valid_f = set(dedup["M_Eva_keep_131"])
                donor_pool = build_cross_series_donor_pool("M_Eva")

            recs = [r for r in manifest["splits"]["M_Eva"] if r["file"] in valid_f]
            print(f"[A4.3 R3-M 2x2] {proto} (n={len(recs)})...", flush=True)
            proto_rows = []

            for rec in recs:
                fn = rec["file"]
                tr = int(rec["nominal_tr_index"])
                raw, labels = load_series_csv(resolve_csv_path(rec))
                T, C = raw.shape
                X_tr_clean = raw[:tr]
                X_te_full, y_te_full = raw[tr:T], labels[tr:T]
                loc_c, sc_c = fit_scaler(X_tr_clean, "HighBreakdown")

                if proto == "event_split":
                    evs = get_event_spans(y_te_full)
                    mid_k = len(evs) // 2
                    left_end = evs[mid_k - 1][1]
                    right_start = evs[mid_k][0]
                    split_pt = max(left_end, (left_end + right_start) // 2)
                    X_ev, y_ev = X_te_full[split_pt:], y_te_full[split_pt:]
                    donor_segs = [X_te_full[s:e].copy() for (s, e) in evs[:mid_k]]
                else:
                    cands = [(df_n, zsegs) for (df_n, zsegs) in donor_pool.get((rec["source_group"], int(C)), []) if df_n != fn]
                    donor_segs = [loc_c + zs * sc_c for _, zsegs in cands for zs in zsegs]
                    X_ev, y_ev = X_te_full, y_te_full

                L_tr, L_ev = len(X_tr_clean), len(y_ev)
                N_tr = L_tr - WINDOW + 1
                R = min(2048, N_tr)
                ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
                ev_ids = np.arange(L_ev - WINDOW + 1, dtype=np.int64)
                period = find_length_rank_official(X_ev[:, 0], rank=1)
                fhash = stable_file_hash(fn)

                # (CleanSc, CleanBank_full) = 0% Clean
                sc_0 = score_3nn(X_tr_clean, X_ev, loc_c, sc_c, ref_ids, ev_ids, L_ev)
                m_0 = evaluate_score_official_tsbad(y_ev, sc_0, period, thre=250)

                for sd in SEEDS:
                    jobs = []
                    for cidx, cname, rho, morph in r20_cells:
                        rng = np.random.default_rng(sd * 100003 + fhash + cidx * 97)
                        X_tr_d, y_tr_d = inject_contamination(X_tr_clean, donor_segs, rho, morph, rng)
                        loc_d, sc_d = fit_scaler(X_tr_d, "HighBreakdown")
                        win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr_d, WINDOW).max(axis=1) > 0
                        clean_idx = np.flatnonzero(~win_dirty)
                        c_ids = clean_idx[np.linspace(0, len(clean_idx) - 1, min(2048, len(clean_idx)), dtype=np.int64)] if len(clean_idx) >= 5 else ref_ids

                        # 4 cells at rho=20%:
                        jobs.append((f"{morph}::CleanSc_CleanBankSub", y_ev, score_3nn(X_tr_d, X_ev, loc_c, sc_c, c_ids, ev_ids, L_ev), period))
                        jobs.append((f"{morph}::DirtySc_CleanBankSub", y_ev, score_3nn(X_tr_d, X_ev, loc_d, sc_d, c_ids, ev_ids, L_ev), period))
                        jobs.append((f"{morph}::CleanSc_DirtyBank", y_ev, score_3nn(X_tr_d, X_ev, loc_c, sc_c, ref_ids, ev_ids, L_ev), period))
                        jobs.append((f"{morph}::DirtySc_DirtyBank", y_ev, score_3nn(X_tr_d, X_ev, loc_d, sc_d, ref_ids, ev_ids, L_ev), period))

                    res_list = list(pool.map(_eval_one_top, jobs)) if pool else [_eval_one_top(j) for j in jobs]
                    res_map = {k: v for k, v in res_list}
                    for morph in MORPHS:
                        proto_rows.append({
                            "protocol": proto, "file": fn, "seed": sd, "morph": morph,
                            "CleanSc_CleanFull_AP": m_0["AP"] * 100.0,
                            "CleanSc_CleanFull_VUS": m_0["VUS_PR"] * 100.0,
                            "CleanSc_CleanSub_AP": res_map[f"{morph}::CleanSc_CleanBankSub"]["AP"] * 100.0,
                            "CleanSc_CleanSub_VUS": res_map[f"{morph}::CleanSc_CleanBankSub"]["VUS_PR"] * 100.0,
                            "DirtySc_CleanSub_AP": res_map[f"{morph}::DirtySc_CleanBankSub"]["AP"] * 100.0,
                            "DirtySc_CleanSub_VUS": res_map[f"{morph}::DirtySc_CleanBankSub"]["VUS_PR"] * 100.0,
                            "CleanSc_DirtyBank_AP": res_map[f"{morph}::CleanSc_DirtyBank"]["AP"] * 100.0,
                            "CleanSc_DirtyBank_VUS": res_map[f"{morph}::CleanSc_DirtyBank"]["VUS_PR"] * 100.0,
                            "DirtySc_DirtyBank_AP": res_map[f"{morph}::DirtySc_DirtyBank"]["AP"] * 100.0,
                            "DirtySc_DirtyBank_VUS": res_map[f"{morph}::DirtySc_DirtyBank"]["VUS_PR"] * 100.0,
                        })

            all_rows.extend(proto_rows)
            df_p = pd.DataFrame(proto_rows)
            summary[proto] = {"n_files": int(df_p["file"].nunique()), "morphs": {}}
            for morph in MORPHS:
                g = df_p[df_p["morph"] == morph].groupby("seed").mean(numeric_only=True)
                c0 = float(g["CleanSc_CleanFull_AP"].mean())
                cs_sub = float(g["CleanSc_CleanSub_AP"].mean())
                ds_sub = float(g["DirtySc_CleanSub_AP"].mean())
                cs_db = float(g["CleanSc_DirtyBank_AP"].mean())
                ds_db = float(g["DirtySc_DirtyBank_AP"].mean())
                summary[proto]["morphs"][morph] = {
                    "CleanSc_CleanFull_AP": round(c0, 2),
                    "CleanSc_CleanSub_AP": round(cs_sub, 2),
                    "DirtySc_CleanSub_AP": round(ds_sub, 2),
                    "CleanSc_DirtyBank_AP": round(cs_db, 2),
                    "DirtySc_DirtyBank_AP": round(ds_db, 2),
                    "total_OrCB20_minus_Clean0": round(ds_sub - c0, 2),
                    "pool_shrinkage_effect": round(cs_sub - c0, 2),
                    "dirty_scaler_effect": round(ds_sub - cs_sub, 2),
                    "pure_bank_loss_under_CleanSc": round(cs_db - cs_sub, 2),
                    "pure_bank_loss_under_DirtySc": round(ds_db - ds_sub, 2),
                }
                print(f"  [{proto} {morph}] OrCB20-Clean0={ds_sub-c0:+.2f} = pool_shrink({cs_sub-c0:+.2f}) + dirty_scaler({ds_sub-cs_sub:+.2f})", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "a4_3_r3m_2x2_scaler_bank.csv", index=False)
    return summary


def compute_macro_3b_with_optional_excl(rr_d: torch.Tensor, ref_ids: np.ndarray, apply_excl: bool, scale_mode: str = "std") -> np.ndarray:
    """Macro-3b keep mask with optional |t_i - t_j| < WINDOW exclusion across adjacent block boundaries."""
    R = int(rr_d.shape[0])
    bs = make_block_slices(R, 8)
    B_eff = len(bs)
    work = rr_d.clone()
    if apply_excl:
        excl = np.abs(ref_ids[:, None] - ref_ids[None, :]) < WINDOW
        work[torch.from_numpy(excl).to(rr_d.device)] = float("inf")
    min_to_blk = torch.empty((R, B_eff), dtype=torch.float32, device=rr_d.device)
    own_blk = torch.empty(R, dtype=torch.int64, device=rr_d.device)
    for b, (lo, hi) in enumerate(bs):
        min_to_blk[:, b] = work[:, lo:hi].min(dim=1).values
        own_blk[lo:hi] = b
    min_to_blk[torch.arange(R, device=rr_d.device), own_blk] = float("inf")
    s_cons = torch.sort(min_to_blk, dim=1).values[:, min(2, max(0, B_eff - 2))].cpu().numpy().astype(np.float64)
    # Replace any inf (extreme short series) safely
    finite_vals = s_cons[np.isfinite(s_cons)]
    if len(finite_vals) == 0:
        return np.ones(R, dtype=bool)
    s_cons = np.where(np.isfinite(s_cons), s_cons, float(np.max(finite_vals)))
    med_c = float(np.median(s_cons))
    mad_c = 1.4826 * float(np.median(np.abs(s_cons - med_c)))
    if scale_mode == "std":
        scale_c = max(mad_c, 0.25 * float(np.std(s_cons)), 1e-8)
    else:
        iqr_c = (float(np.percentile(s_cons, 75.0)) - float(np.percentile(s_cons, 25.0))) / 1.349
        scale_c = max(mad_c, iqr_c, 1e-8)
    thr = max(med_c + 2.5 * scale_c, float(np.quantile(s_cons, 0.65)))
    keep = s_cons <= thr
    return keep if int(keep.sum()) >= 5 else np.ones(R, dtype=bool)


def run_a4_4_and_b2_r1_r3(gpu_id: int) -> dict[str, Any]:
    """
    1) A4.4: Listing 1 +/-W temporal exclusion zone ablation on Protocol A (R3 & R1 seed 2027, U=265, M=138)
    2) B2 (R1): Protocol A mid +/- W guard-band audit on R1 (seed 2027, 261 U / 133 M)
    """
    device = torch.device(f"cuda:{gpu_id}")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    PatchEncoderCls = load_paano_encoder_cls()

    excl_rows = []
    guard_r1_rows = []
    excl_summary = {}
    guard_r1_summary = {}

    for paradigm in ("R3_RawRobust", "R1_PaAno"):
        for sp in ("U_Eva", "M_Eva"):
            matched = set(get_matched_cohort_files(sp))
            recs = [r for r in manifest["splits"][sp] if r["file"] in matched]
            print(f"[A4.4 +/-W Excl + B2 Guard] {paradigm} {sp} (n={len(recs)})...", flush=True)
            sub_excl = []
            sub_guard = []

            for rec in recs:
                fn = rec["file"]
                raw, labels = load_series_csv(resolve_csv_path(rec))
                T, C = raw.shape
                tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
                mid = tr + (T - tr) // 2
                X_tr, y_tr = raw[tr:mid], labels[tr:mid]
                X_ev, y_ev = raw[mid:T], labels[mid:T]
                L_tr, L_ev = len(y_tr), len(y_ev)
                N_tr, N_ev = L_tr - WINDOW + 1, L_ev - WINDOW + 1
                R = min(2048, N_tr)
                ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
                ev_ids = np.arange(N_ev, dtype=np.int64)
                period = find_length_rank_official(X_ev[:, 0], rank=1)

                if paradigm == "R3_RawRobust":
                    loc, sc = fit_scaler(X_tr, "HighBreakdown")
                    s_tr = np.clip((X_tr - loc) / sc, -1e6, 1e6).astype(np.float32)
                    s_ev = np.clip((X_ev - loc) / sc, -1e6, 1e6).astype(np.float32)
                    zr = flatten_windows_at(s_tr, ref_ids)
                    ze = flatten_windows_at(s_ev, ev_ids)
                    use_chord = False
                else:
                    model = train_paano_native(X_tr, PatchEncoderCls, seed=2027, device=device)
                    zr = encode_paano_windows(model, X_tr, ref_ids, device)
                    ze = encode_paano_windows(model, X_ev, None, device)
                    use_chord = True

                with torch.inference_mode():
                    zr_g = torch.tensor(zr, dtype=torch.float32, device=device)
                    rr_d = (
                        torch.sqrt(torch.clamp(2.0 * (1.0 - (zr_g @ zr_g.T).clamp(max=1.0)), min=0.0))
                        if use_chord else torch.cdist(zr_g, zr_g, compute_mode="use_mm_for_euclid_dist_if_necessary")
                    )
                    k_no = compute_macro_3b_with_optional_excl(rr_d, ref_ids, False, "std")
                    k_yes = compute_macro_3b_with_optional_excl(rr_d, ref_ids, True, "std")
                    ki_no = compute_macro_3b_with_optional_excl(rr_d, ref_ids, False, "iqr")
                    ki_yes = compute_macro_3b_with_optional_excl(rr_d, ref_ids, True, "iqr")
                    del rr_d

                    def score_mask(mk):
                        bk = zr_g[torch.from_numpy(mk).to(device)]
                        k3 = min(3, bk.shape[0])
                        arr = np.empty(N_ev, dtype=np.float64)
                        for s in range(0, N_ev, 2048):
                            e = min(s + 2048, N_ev)
                            q = torch.tensor(ze[s:e], dtype=torch.float32, device=device)
                            d = (
                                torch.sqrt(torch.clamp(2.0 * (1.0 - (q @ bk.T).clamp(max=1.0)), min=0.0))
                                if use_chord else torch.cdist(q, bk, compute_mode="use_mm_for_euclid_dist_if_necessary")
                            )
                            arr[s:e] = torch.topk(d, k3, largest=False).values.mean(dim=1).cpu().numpy()
                        return evaluate_score_official_tsbad(y_ev, distribute_patch_scores_to_points(arr, WINDOW, L_ev), period, thre=250)

                    m_no = score_mask(k_no)
                    m_yes = score_mask(k_yes)
                    mi_no = score_mask(ki_no)
                    mi_yes = score_mask(ki_yes)

                    # Also record R1 unguarded scores for matched guarded comparison
                    if paradigm == "R1_PaAno":
                        bs10 = make_block_slices(R, 10)
                        p_d_u = np.empty(N_ev, dtype=np.float64)
                        p_3a_u = np.empty(N_ev, dtype=np.float64)
                        for s in range(0, N_ev, 2048):
                            e = min(s + 2048, N_ev)
                            q = torch.tensor(ze[s:e], dtype=torch.float32, device=device)
                            dj = torch.sqrt(torch.clamp(2.0 * (1.0 - (q @ zr_g.T).clamp(max=1.0)), min=0.0))
                            p_d_u[s:e] = torch.topk(dj, min(3, R), largest=False).values.mean(dim=1).cpu().numpy()
                            bm = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
                            p_3a_u[s:e] = torch.sort(bm, dim=1).values[:, min(3, bm.shape[1] - 1)].cpu().numpy()
                        md_ung = evaluate_score_official_tsbad(y_ev, distribute_patch_scores_to_points(p_d_u, WINDOW, L_ev), period, thre=250)
                        m3a_ung = evaluate_score_official_tsbad(y_ev, distribute_patch_scores_to_points(p_3a_u, WINDOW, L_ev), period, thre=250)
                    del zr_g

                sub_excl.append({
                    "paradigm": paradigm, "split": sp, "file": fn, "source_group": rec["source_group"],
                    "std_no_excl_AP": m_no["AP"] * 100.0, "std_with_excl_AP": m_yes["AP"] * 100.0,
                    "std_no_excl_VUS": m_no["VUS_PR"] * 100.0, "std_with_excl_VUS": m_yes["VUS_PR"] * 100.0,
                    "iqr_no_excl_AP": mi_no["AP"] * 100.0, "iqr_with_excl_AP": mi_yes["AP"] * 100.0,
                    "mask_agree_std_pct": float(np.mean(k_no == k_yes) * 100.0),
                })

                # B2: R1 mid +/- W guard-band audit
                if paradigm == "R1_PaAno":
                    X_tr_g, y_tr_g = raw[tr : mid - WINDOW], labels[tr : mid - WINDOW]
                    X_ev_g, y_ev_g = raw[mid + WINDOW : T], labels[mid + WINDOW : T]
                    if len(X_tr_g) >= WINDOW + 32 and len(X_ev_g) >= WINDOW + 32 and int(y_ev_g.sum()) > 0 and int(y_ev_g.sum()) < len(y_ev_g):
                        L_trg, L_evg = len(y_tr_g), len(y_ev_g)
                        N_trg, N_evg = L_trg - WINDOW + 1, L_evg - WINDOW + 1
                        Rg = min(2048, N_trg)
                        rids_g = np.linspace(0, N_trg - 1, Rg, dtype=np.int64)
                        per_g = find_length_rank_official(X_ev_g[:, 0], rank=1)
                        model_g = train_paano_native(X_tr_g, PatchEncoderCls, seed=2027, device=device)
                        zrg = encode_paano_windows(model_g, X_tr_g, rids_g, device)
                        zeg = encode_paano_windows(model_g, X_ev_g, None, device)
                        with torch.inference_mode():
                            zrg_t = torch.tensor(zrg, dtype=torch.float32, device=device)
                            rrd_g = torch.sqrt(torch.clamp(2.0 * (1.0 - (zrg_t @ zrg_t.T).clamp(max=1.0)), min=0.0))
                            ks_g = torch.from_numpy(compute_macro_3b_keep_mask(rrd_g, scale_mode="std")).to(device)
                            ki_g = torch.from_numpy(compute_macro_3b_keep_mask(rrd_g, scale_mode="iqr")).to(device)
                            del rrd_g
                            bs10_g = make_block_slices(Rg, 10)
                            pd_g = np.empty(N_evg, dtype=np.float64)
                            p3a_g = np.empty(N_evg, dtype=np.float64)
                            p3s_g = np.empty(N_evg, dtype=np.float64)
                            p3i_g = np.empty(N_evg, dtype=np.float64)
                            for s in range(0, N_evg, 2048):
                                e = min(s + 2048, N_evg)
                                q = torch.tensor(zeg[s:e], dtype=torch.float32, device=device)
                                dj = torch.sqrt(torch.clamp(2.0 * (1.0 - (q @ zrg_t.T).clamp(max=1.0)), min=0.0))
                                pd_g[s:e] = torch.topk(dj, min(3, Rg), largest=False).values.mean(dim=1).cpu().numpy()
                                bm = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10_g], dim=1)
                                p3a_g[s:e] = torch.sort(bm, dim=1).values[:, min(3, bm.shape[1] - 1)].cpu().numpy()
                                ds = dj[:, ks_g]
                                p3s_g[s:e] = torch.topk(ds, min(3, ds.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                                di = dj[:, ki_g]
                                p3i_g[s:e] = torch.topk(di, min(3, di.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                            del zrg_t
                        del model_g
                        md_g = evaluate_score_official_tsbad(y_ev_g, distribute_patch_scores_to_points(pd_g, WINDOW, L_evg), per_g, thre=250)
                        m3a_g = evaluate_score_official_tsbad(y_ev_g, distribute_patch_scores_to_points(p3a_g, WINDOW, L_evg), per_g, thre=250)
                        m3s_g = evaluate_score_official_tsbad(y_ev_g, distribute_patch_scores_to_points(p3s_g, WINDOW, L_evg), per_g, thre=250)
                        m3i_g = evaluate_score_official_tsbad(y_ev_g, distribute_patch_scores_to_points(p3i_g, WINDOW, L_evg), per_g, thre=250)
                        sub_guard.append({
                            "split": sp, "file": fn, "source_group": rec["source_group"],
                            "ung_dirty_AP": md_ung["AP"] * 100.0, "ung_3a_AP": m3a_ung["AP"] * 100.0,
                            "ung_3b_std_AP": m_no["AP"] * 100.0, "ung_3b_iqr_AP": mi_no["AP"] * 100.0,
                            "grd_dirty_AP": md_g["AP"] * 100.0, "grd_dirty_VUS": md_g["VUS_PR"] * 100.0,
                            "grd_3a_AP": m3a_g["AP"] * 100.0, "grd_3a_VUS": m3a_g["VUS_PR"] * 100.0,
                            "grd_3b_std_AP": m3s_g["AP"] * 100.0, "grd_3b_std_VUS": m3s_g["VUS_PR"] * 100.0,
                            "grd_3b_iqr_AP": m3i_g["AP"] * 100.0, "grd_3b_iqr_VUS": m3i_g["VUS_PR"] * 100.0,
                        })
                    del model
                    torch.cuda.empty_cache()

            excl_rows.extend(sub_excl)
            df_e = pd.DataFrame(sub_excl)
            ci_std = cluster_bootstrap_ci(df_e, "std_with_excl_AP", "std_no_excl_AP", n_boot=5000, seed=2027, scale=1.0)
            ci_iqr = cluster_bootstrap_ci(df_e, "iqr_with_excl_AP", "iqr_no_excl_AP", n_boot=5000, seed=2027, scale=1.0)
            excl_summary[f"{paradigm}_{sp}"] = {
                "n_files": int(len(df_e)),
                "std_no_excl_AP": round(float(df_e["std_no_excl_AP"].mean()), 2),
                "std_with_excl_AP": round(float(df_e["std_with_excl_AP"].mean()), 2),
                "std_diff_ci_AP": [round(float(x), 2) if i < 3 else int(x) for i, x in enumerate(ci_std)],
                "iqr_no_excl_AP": round(float(df_e["iqr_no_excl_AP"].mean()), 2),
                "iqr_with_excl_AP": round(float(df_e["iqr_with_excl_AP"].mean()), 2),
                "iqr_diff_ci_AP": [round(float(x), 2) if i < 3 else int(x) for i, x in enumerate(ci_iqr)],
                "mean_mask_agree_pct": round(float(df_e["mask_agree_std_pct"].mean()), 2),
            }
            print(f"  [+/-W Excl {paradigm}_{sp}] std: {excl_summary[f'{paradigm}_{sp}']['std_no_excl_AP']} -> {excl_summary[f'{paradigm}_{sp}']['std_with_excl_AP']} (diff={ci_std[0]:+.2f} [{ci_std[1]:+.2f},{ci_std[2]:+.2f}])", flush=True)

            if paradigm == "R1_PaAno":
                guard_r1_rows.extend(sub_guard)
                df_g = pd.DataFrame(sub_guard)
                ci_shift = cluster_bootstrap_ci(df_g, "grd_3b_std_AP", "ung_3b_std_AP", n_boot=5000, seed=2027, scale=1.0)
                ci_gain = cluster_bootstrap_ci(df_g, "grd_3b_std_AP", "grd_dirty_AP", n_boot=5000, seed=2027, scale=1.0)
                guard_r1_summary[sp] = {
                    "n_valid": int(len(df_g)),
                    "grd_dirty_AP": round(float(df_g["grd_dirty_AP"].mean()), 2),
                    "grd_3a_AP": round(float(df_g["grd_3a_AP"].mean()), 2),
                    "grd_3b_std_AP": round(float(df_g["grd_3b_std_AP"].mean()), 2),
                    "grd_3b_iqr_AP": round(float(df_g["grd_3b_iqr_AP"].mean()), 2),
                    "shift_grd_minus_ung_3b_std_ci": [round(float(x), 2) if i < 3 else int(x) for i, x in enumerate(ci_shift)],
                    "gain_grd_3b_std_minus_dirty_ci": [round(float(x), 2) if i < 3 else int(x) for i, x in enumerate(ci_gain)],
                }
                print(f"  [B2 Guard R1 {sp} n={len(df_g)}] Dirty={guard_r1_summary[sp]['grd_dirty_AP']}, 3a={guard_r1_summary[sp]['grd_3a_AP']}, 3b-std={guard_r1_summary[sp]['grd_3b_std_AP']}, shift={ci_shift[0]:+.2f}", flush=True)

    pd.DataFrame(excl_rows).to_csv(OUT_DIR / "a4_4_pmW_exclusion_ablation.csv", index=False)
    pd.DataFrame(guard_r1_rows).to_csv(OUT_DIR / "b2_guard_band_R1_seed2027.csv", index=False)
    return {"pmW_exclusion": excl_summary, "b2_guard_R1": guard_r1_summary}


def run_a4_2_and_b2_r2_via_tsfm(gpu_id: int, tsfm_py: str) -> dict[str, Any]:
    """
    Runs via TSFM_PY subprocess on GPU:
      1) A4.2: R2 Chronos-2 stride=1 vs stride=16 stratified consistency audit (20 U + 15 M)
      2) B2 (R2): Protocol A mid +/- W guard-band audit on R2 (261 U / 133 M)
    """
    out_json = OUT_DIR / "a4_2_and_b2_r2_summary.json"
    code = f"""
import json, math, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
from chronos import Chronos2Pipeline

sys.path.insert(0, {json.dumps(str(SRC_DIR))})
from paths import CLEAN_MANIFEST, REPO_ROOT, get_chronos2_dir, resolve_csv_path
from macro_defenses import WINDOW, compute_macro_3b_keep_mask, gpu_event_knn_chunk, make_block_slices
from tsbad_eval import cluster_bootstrap_ci, distribute_patch_scores_to_points, distribute_strided_scores_to_points, evaluate_score_official_tsbad, find_length_rank_official
from phase2_stream1_protoA_gaps_and_iqr import encode_chronos2_windows, get_matched_cohort_files, load_series_csv

dev = torch.device("cuda:{gpu_id}")
pipe = Chronos2Pipeline.from_pretrained({json.dumps(str(get_chronos2_dir()))}, device_map=str(dev), dtype=torch.bfloat16)
model = pipe.model.eval()
manifest = json.loads(CLEAN_MANIFEST.read_text())
out_dir = Path({json.dumps(str(OUT_DIR))})

def score_r2_methods(zr, zc, ze, ref_ids, L_ev, strided_starts):
    R = len(zr); Rc = len(zc); N_ev = len(ze)
    br = torch.from_numpy(zr.astype(np.float32)).to(dev)
    bc = torch.from_numpy(zc.astype(np.float32)).to(dev)
    tr_t = torch.tensor(ref_ids, dtype=torch.int64, device=dev)
    with torch.inference_mode():
        rrd = torch.cdist(br, br, compute_mode="use_mm_for_euclid_dist_if_necessary")
        ks = torch.from_numpy(compute_macro_3b_keep_mask(rrd, scale_mode="std")).to(dev)
        ki = torch.from_numpy(compute_macro_3b_keep_mask(rrd, scale_mode="iqr")).to(dev)
        del rrd
        bs10 = make_block_slices(R, 10)
        r20 = min(max(3, int(round(0.20 * R))), R - 1)
        keys = ["dirty_3nn", "b1_w2_ev5th", "order_k20", "p3a_B10_m4", "p3b_std", "p3b_iqr", "oracle_cb"]
        p = {{k: np.empty(N_ev, dtype=np.float64) for k in keys}}
        for s in range(0, N_ev, 1024):
            e = min(s + 1024, N_ev)
            q = torch.from_numpy(ze[s:e].astype(np.float32)).to(dev)
            dj = torch.cdist(q, br, compute_mode="use_mm_for_euclid_dist_if_necessary")
            dc = torch.cdist(q, bc, compute_mode="use_mm_for_euclid_dist_if_necessary")
            sj = torch.sort(dj, dim=1).values
            p["dirty_3nn"][s:e] = sj[:, :min(3, R)].mean(dim=1).cpu().numpy()
            p["order_k20"][s:e] = sj[:, max(0, r20 - 1):min(R, r20 + 2)].mean(dim=1).cpu().numpy()
            p["b1_w2_ev5th"][s:e] = gpu_event_knn_chunk(dj, tr_t, delta_t=2 * WINDOW, max_events=5)[:, 4].cpu().numpy()
            bm = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
            p["p3a_B10_m4"][s:e] = torch.sort(bm, dim=1).values[:, min(3, bm.shape[1] - 1)].cpu().numpy()
            ds = dj[:, ks]; p["p3b_std"][s:e] = torch.topk(ds, min(3, ds.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
            di = dj[:, ki]; p["p3b_iqr"][s:e] = torch.topk(di, min(3, di.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
            p["oracle_cb"][s:e] = torch.topk(dc, min(3, Rc), largest=False).values.mean(dim=1).cpu().numpy()
        del br, bc
    if strided_starts is None:
        return {{k: distribute_patch_scores_to_points(v, WINDOW, L_ev) for k, v in p.items()}}
    return {{k: distribute_strided_scores_to_points(v, strided_starts, WINDOW, L_ev) for k, v in p.items()}}

# Part 1: A4.2 stride=1 vs stride=16 stratified sample (20 U + 15 M, preferring reasonable lengths L_ev <= 40,000 for stride=1 speed)
stride_rows = []
stride_summary = {{}}
for sp, n_target in [("U_Eva", 20), ("M_Eva", 15)]:
    matched = set(get_matched_cohort_files(sp))
    cands = [r for r in manifest["splits"][sp] if r["file"] in matched and r["length"] <= 60000]
    # Stratified pick across source_groups
    by_src = {{}}
    for r in sorted(cands, key=lambda x: x["file"]):
        by_src.setdefault(r["source_group"], []).append(r)
    chosen = []
    srcs = sorted(by_src.keys())
    idx_round = 0
    while len(chosen) < n_target and any(by_src.values()):
        for sg in srcs:
            if len(chosen) >= n_target: break
            if idx_round < len(by_src[sg]):
                chosen.append(by_src[sg][idx_round])
        idx_round += 1
        if idx_round > 20: break

    print(f"[A4.2 R2 stride 1 vs 16] {{sp}} (n={{len(chosen)}})...", flush=True)
    sp_rows = []
    for rec in chosen:
        fn = rec["file"]
        raw, labels = load_series_csv(resolve_csv_path(rec))
        T, C = raw.shape
        tr = int(re.search(r"_tr_(\\d+)_", fn).group(1))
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
        period = find_length_rank_official(X_ev[:, 0], rank=1)

        zr = encode_chronos2_windows(model, X_tr, ref_ids, dev)
        zc = encode_chronos2_windows(model, X_tr, clean_ids, dev)
        ev_s1 = np.arange(N_ev, dtype=np.int64)
        ze_s1 = encode_chronos2_windows(model, X_ev, ev_s1, dev)
        ev_s16 = np.arange(0, N_ev, 16, dtype=np.int64)
        if ev_s16[-1] != N_ev - 1: ev_s16 = np.append(ev_s16, N_ev - 1)
        ze_s16 = ze_s1[ev_s16]

        pts1 = score_r2_methods(zr, zc, ze_s1, ref_ids, L_ev, None)
        pts16 = score_r2_methods(zr, zc, ze_s16, ref_ids, L_ev, ev_s16)
        row = {{"split": sp, "file": fn, "source_group": rec["source_group"], "L_ev": L_ev, "C": C}}
        for mk in pts1:
            m1 = evaluate_score_official_tsbad(y_ev, pts1[mk], period, thre=250)
            m16 = evaluate_score_official_tsbad(y_ev, pts16[mk], period, thre=250)
            row[f"s1_{{mk}}_AP"] = m1["AP"] * 100.0
            row[f"s16_{{mk}}_AP"] = m16["AP"] * 100.0
            row[f"s1_{{mk}}_VUS"] = m1["VUS_PR"] * 100.0
            row[f"s16_{{mk}}_VUS"] = m16["VUS_PR"] * 100.0
        sp_rows.append(row)
        stride_rows.append(row)
    df_s = pd.DataFrame(sp_rows)
    meths = ["dirty_3nn", "b1_w2_ev5th", "order_k20", "p3a_B10_m4", "p3b_std", "p3b_iqr", "oracle_cb"]
    m_s1 = [float(df_s[f"s1_{{m}}_AP"].mean()) for m in meths]
    m_s16 = [float(df_s[f"s16_{{m}}_AP"].mean()) for m in meths]
    rho_sp, _ = spearmanr(m_s1, m_s16)
    stride_summary[sp] = {{
        "n_series": int(len(df_s)),
        "n_sources": int(df_s["source_group"].nunique()),
        "method_means": {{
            m: {{
                "s1_AP": round(float(df_s[f"s1_{{m}}_AP"].mean()), 2),
                "s16_AP": round(float(df_s[f"s16_{{m}}_AP"].mean()), 2),
                "diff_s16_minus_s1_AP": round(float((df_s[f"s16_{{m}}_AP"] - df_s[f"s1_{{m}}_AP"]).mean()), 2),
                "s1_VUS": round(float(df_s[f"s1_{{m}}_VUS"].mean()), 2),
                "s16_VUS": round(float(df_s[f"s16_{{m}}_VUS"].mean()), 2),
                "diff_s16_minus_s1_VUS": round(float((df_s[f"s16_{{m}}_VUS"] - df_s[f"s1_{{m}}_VUS"]).mean()), 2),
            }} for m in meths
        }},
        "rank_spearman_rho": round(float(rho_sp), 4),
        "order_s1": [m for _, m in sorted(zip(m_s1, meths), reverse=True)],
        "order_s16": [m for _, m in sorted(zip(m_s16, meths), reverse=True)],
    }}
    print(f"  [A4.2 {{sp}}] Spearman={{rho_sp:.4f}} | s1={{stride_summary[sp]['order_s1']}} | s16={{stride_summary[sp]['order_s16']}}", flush=True)

pd.DataFrame(stride_rows).to_csv(out_dir / "a4_2_r2_stride1_vs_16.csv", index=False)

# Part 2: B2 R2 Protocol A mid +/- W guard-band audit (261 U / 133 M)
guard_rows = []
guard_summary = {{}}
for sp in ("U_Eva", "M_Eva"):
    matched = set(get_matched_cohort_files(sp))
    base_df = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/pre_stage3_closure/table2_complete_R2_Chronos2_{{sp}}.csv").set_index("file")
    if float(base_df["dirty_3nn_AP"].max()) <= 1.5:
        for c in base_df.columns:
            if c.endswith("_AP") or c.endswith("_VUS"):
                base_df[c] = base_df[c] * 100.0
    recs = [r for r in manifest["splits"][sp] if r["file"] in matched]
    print(f"[B2 Guard R2] {{sp}} (checking {{len(recs)}})...", flush=True)
    sp_g = []
    for rec in recs:
        fn = rec["file"]
        raw, labels = load_series_csv(resolve_csv_path(rec))
        T, C = raw.shape
        tr = int(re.search(r"_tr_(\\d+)_", fn).group(1))
        mid = tr + (T - tr) // 2
        X_tr_g, y_tr_g = raw[tr : mid - WINDOW], labels[tr : mid - WINDOW]
        X_ev_g, y_ev_g = raw[mid + WINDOW : T], labels[mid + WINDOW : T]
        if len(X_tr_g) < WINDOW + 32 or len(X_ev_g) < WINDOW + 32 or int(y_ev_g.sum()) == 0 or int(y_ev_g.sum()) == len(y_ev_g):
            continue
        L_trg, L_evg = len(y_tr_g), len(y_ev_g)
        N_trg, N_evg = L_trg - WINDOW + 1, L_evg - WINDOW + 1
        wd = np.lib.stride_tricks.sliding_window_view(y_tr_g, WINDOW).max(axis=1) > 0
        cidx = np.flatnonzero(~wd)
        Rg = min(2048, N_trg)
        rids = np.linspace(0, N_trg - 1, Rg, dtype=np.int64)
        cids = cidx[np.linspace(0, len(cidx) - 1, min(2048, len(cidx)), dtype=np.int64)] if len(cidx) > 0 else rids
        ev_s = np.arange(0, N_evg, 16, dtype=np.int64)
        if ev_s[-1] != N_evg - 1: ev_s = np.append(ev_s, N_evg - 1)
        per = find_length_rank_official(X_ev_g[:, 0], rank=1)

        zr = encode_chronos2_windows(model, X_tr_g, rids, dev)
        zc = encode_chronos2_windows(model, X_tr_g, cids, dev)
        ze = encode_chronos2_windows(model, X_ev_g, ev_s, dev)
        pts = score_r2_methods(zr, zc, ze, rids, L_evg, ev_s)
        row = {{
            "split": sp, "file": fn, "source_group": rec["source_group"],
            "ung_dirty_AP": float(base_df.loc[fn, "dirty_3nn_AP"]),
            "ung_3a_AP": float(base_df.loc[fn, "p3a_B10_m4_AP"]),
            "ung_3b_std_AP": float(base_df.loc[fn, "p3b_B8_m3_std25_AP"]),
            "ung_3b_iqr_AP": float(base_df.loc[fn, "p3b_B8_m3_iqr25_AP"]),
        }}
        for mk, out_k in [("dirty_3nn", "grd_dirty"), ("p3a_B10_m4", "grd_3a"), ("p3b_std", "grd_3b_std"), ("p3b_iqr", "grd_3b_iqr")]:
            mv = evaluate_score_official_tsbad(y_ev_g, pts[mk], per, thre=250)
            row[f"{{out_k}}_AP"] = mv["AP"] * 100.0
            row[f"{{out_k}}_VUS"] = mv["VUS_PR"] * 100.0
        sp_g.append(row)
        guard_rows.append(row)
    df_g = pd.DataFrame(sp_g)
    ci_shift_3a = cluster_bootstrap_ci(df_g, "grd_3a_AP", "ung_3a_AP", n_boot=5000, seed=2027, scale=1.0)
    ci_shift_3b = cluster_bootstrap_ci(df_g, "grd_3b_std_AP", "ung_3b_std_AP", n_boot=5000, seed=2027, scale=1.0)
    ci_gain_3a = cluster_bootstrap_ci(df_g, "grd_3a_AP", "grd_dirty_AP", n_boot=5000, seed=2027, scale=1.0)
    guard_summary[sp] = {{
        "n_valid": int(len(df_g)),
        "grd_dirty_AP": round(float(df_g["grd_dirty_AP"].mean()), 2),
        "grd_3a_AP": round(float(df_g["grd_3a_AP"].mean()), 2),
        "grd_3b_std_AP": round(float(df_g["grd_3b_std_AP"].mean()), 2),
        "grd_3b_iqr_AP": round(float(df_g["grd_3b_iqr_AP"].mean()), 2),
        "shift_grd_minus_ung_3a_ci": [round(float(x), 2) if i < 3 else int(x) for i, x in enumerate(ci_shift_3a)],
        "shift_grd_minus_ung_3b_std_ci": [round(float(x), 2) if i < 3 else int(x) for i, x in enumerate(ci_shift_3b)],
        "gain_grd_3a_minus_dirty_ci": [round(float(x), 2) if i < 3 else int(x) for i, x in enumerate(ci_gain_3a)],
    }}
    print(f"  [B2 Guard R2 {{sp}} n={{len(df_g)}}] Dirty={{guard_summary[sp]['grd_dirty_AP']}}, 3a={{guard_summary[sp]['grd_3a_AP']}}, 3b-std={{guard_summary[sp]['grd_3b_std_AP']}}, shift_3a={{ci_shift_3a[0]:+.2f}}", flush=True)

pd.DataFrame(guard_rows).to_csv(out_dir / "b2_guard_band_R2.csv", index=False)
Path({json.dumps(str(out_json))}).write_text(json.dumps({{"a4_2_stride_audit": stride_summary, "b2_guard_R2": guard_summary}}, indent=2))
print("R2_A4_2_AND_B2_DONE", flush=True)
"""
    res = subprocess.run([tsfm_py, "-u", "-c", code], check=True)
    return json.loads(out_json.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["a4_1", "a4_2_b2_r2", "a4_3", "a4_4_b2_r1", "all"], required=True)
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--tsfm-py", type=str, default="")
    parser.add_argument("--eval-procs", type=int, default=4)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.task in ("a4_1", "all"):
        r1 = run_a4_1_type_routed_scaler(args.gpu)
        (OUT_DIR / "a4_1_summary.json").write_text(json.dumps(r1, indent=2))
    if args.task in ("a4_3", "all"):
        r3 = run_a4_3_r3m_2x2_scaler_bank(args.gpu, args.eval_procs)
        (OUT_DIR / "a4_3_summary.json").write_text(json.dumps(r3, indent=2))
    if args.task in ("a4_4_b2_r1", "all"):
        r4 = run_a4_4_and_b2_r1_r3(args.gpu)
        (OUT_DIR / "a4_4_b2_r1_summary.json").write_text(json.dumps(r4, indent=2))
    if args.task in ("a4_2_b2_r2", "all"):
        assert args.tsfm_py, "--tsfm-py required"
        run_a4_2_and_b2_r2_via_tsfm(args.gpu, args.tsfm_py)


if __name__ == "__main__":
    main()
