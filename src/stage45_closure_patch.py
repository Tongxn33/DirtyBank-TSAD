#!/usr/bin/env python3
"""
Stage 4.5 Lightweight Closure Patch (Part A1 + Part A2):
  - A1: Exact no-clip, exact-cdist (donot_use_mm_for_euclid_dist) R3-M 2x2 Scaler x Bank
        decomposition matching run_leakfree_protoB.py 100% (ES n=113, CS n=131, 3 seeds).
  - A2.1: M_Eva Protocol A (n=138 matched & n=144 full) with sklearn RobustScaler and
          Schema-Routed HB (Catalog Sim.) evaluating Dirty 3-NN, B1 Event-5th, Macro-3a,
          Macro-3b-std, and OrCB with 5,000-resample cluster Bootstrap 95% CIs.
  - A2.2: 18-way (3 macro variants x 6 tracks) Holm-Bonferroni corrected p-values from Table 3 CSVs.
  - A2.3: Quantitative Exathlon (25) vs Non-Exathlon (88, 15 sources) encoder degradation
          mechanism on M_Eva B_EventSplit (segment length, recurrence ratio, and dirty-vs-clean
          encoder test-anomaly-to-clean-bank chord-distance ratio).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT, resolve_csv_path  # noqa: E402
from macro_defenses import WINDOW, compute_macro_3b_keep_mask, gpu_event_knn_chunk, make_block_slices  # noqa: E402
from tsbad_eval import cluster_bootstrap_ci, distribute_patch_scores_to_points, evaluate_score_official_tsbad, find_length_rank_official  # noqa: E402
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at  # noqa: E402
from run_leakfree_protoB import (  # noqa: E402
    MORPHS, RATES, build_cross_series_donor_pool, encode_windows, get_event_spans,
    inject_contamination, load_paano_encoder_cls, load_series_csv, stable_file_hash, train_paano_native,
)
from phase2_stream1_protoA_gaps_and_iqr import get_matched_cohort_files  # noqa: E402
from stage4_exp_A4_ablation_suite import fit_type_routed_highbreakdown  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "stage4_closure" / "stage45_patch"
DEDUP_JSON = REPO_ROOT / "results" / "phase2_experiments" / "pre_stage3_closure" / "dedup_cross_series_cohorts.json"
SEEDS = [2027, 2028, 2029]


def _eval_one(args):
    k, y, s, p = args
    return k, evaluate_score_official_tsbad(y, s, p, thre=250)


# ==============================================================================
# Task A1: Exact R3-M 2x2 Scaler x Bank (NO clip, exact no-MM cdist, matching Table 5)
# ==============================================================================
def run_a1_proto(proto: str, gpu_id: int, eval_procs: int) -> dict[str, Any]:
    device = torch.device(f"cuda:{gpu_id}")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    dedup = json.loads(DEDUP_JSON.read_text())
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None

    full_cells = [("Clean_0", 0.0, "Clean")]
    for m in MORPHS:
        for r in RATES:
            full_cells.append((f"{m}_r{int(round(r*100)):02d}", r, m))
    r20_cells = [(cidx, cname, rho, morph) for cidx, (cname, rho, morph) in enumerate(full_cells) if rho == 0.20]

    def score_3nn_exact(X_tr_u, X_ev_u, loc_u, sc_u, bank_ids, L_ev):
        Z_tr = (X_tr_u - loc_u) / sc_u
        Z_ev = (X_ev_u - loc_u) / sc_u
        C = Z_tr.shape[1]
        D_w = C * WINDOW
        N_ev = L_ev - WINDOW + 1
        inv_sqrt_dw = 1.0 / math.sqrt(float(D_w))
        br_np = flatten_windows_at(Z_tr, bank_ids)
        k3 = min(3, len(bank_ids))
        view_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, WINDOW, axis=0)
        chunk = max(128, min(1024, 32768 // max(1, C)))
        out = np.empty(N_ev, dtype=np.float64)
        with torch.inference_mode():
            br_g = torch.from_numpy(br_np).to(device=device, dtype=torch.float32)
            for s in range(0, N_ev, chunk):
                e = min(s + chunk, N_ev)
                q_np = np.ascontiguousarray(view_ev[s:e], dtype=np.float32).reshape(e - s, D_w) * inv_sqrt_dw
                q_g = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
                d = torch.cdist(q_g, br_g, compute_mode="donot_use_mm_for_euclid_dist")
                out[s:e] = torch.topk(d, k3, largest=False).values.mean(dim=1).cpu().numpy()
            del br_g
        return distribute_patch_scores_to_points(out, WINDOW, L_ev)

    if proto == "event_split":
        es_dir = REPO_ROOT / "results/leakfree_protoB_event_split/r3_raw/runs/M_Eva_seed2027"
        valid_f = {p.stem + ".csv" for p in es_dir.glob("*.json")}
        donor_pool = None
    else:
        valid_f = set(dedup["M_Eva_keep_131"])
        donor_pool = build_cross_series_donor_pool("M_Eva")

    recs = [r for r in manifest["splits"]["M_Eva"] if r["file"] in valid_f]
    print(f"[S4.5 A1 exact R3-M 2x2] {proto} (n={len(recs)}) on GPU {gpu_id}...", flush=True)
    rows = []
    try:
        for idx_r, rec in enumerate(recs, 1):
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
            period = find_length_rank_official(X_ev[:, 0], rank=1)
            fhash = stable_file_hash(fn)

            # (CleanSc, CleanFull) = exact Table 5 Clean(0%)
            sc_0 = score_3nn_exact(X_tr_clean, X_ev, loc_c, sc_c, ref_ids, L_ev)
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

                    # 5 cells:
                    # 1) DirtySc_CleanFull = EXACT Table 5 OrCB@20% (same ref_ids on X_tr_clean, scaled by loc_d, sc_d)
                    # 2) CleanSc_CleanSub  = pool shrinkage only (c_ids on X_tr_d, scaled by loc_c, sc_c)
                    # 3) DirtySc_CleanSub  = dirty scaler + pool shrinkage
                    # 4) CleanSc_DirtyBank = pure bank masking under CleanSc
                    # 5) DirtySc_DirtyBank = EXACT Table 5 Dirty 3-NN@20%
                    jobs.append((f"{morph}::DirtySc_CleanFull", y_ev, score_3nn_exact(X_tr_clean, X_ev, loc_d, sc_d, ref_ids, L_ev), period))
                    jobs.append((f"{morph}::CleanSc_CleanSub", y_ev, score_3nn_exact(X_tr_d, X_ev, loc_c, sc_c, c_ids, L_ev), period))
                    jobs.append((f"{morph}::DirtySc_CleanSub", y_ev, score_3nn_exact(X_tr_d, X_ev, loc_d, sc_d, c_ids, L_ev), period))
                    jobs.append((f"{morph}::CleanSc_DirtyBank", y_ev, score_3nn_exact(X_tr_d, X_ev, loc_c, sc_c, ref_ids, L_ev), period))
                    jobs.append((f"{morph}::DirtySc_DirtyBank", y_ev, score_3nn_exact(X_tr_d, X_ev, loc_d, sc_d, ref_ids, L_ev), period))

                res_list = list(pool.map(_eval_one, jobs)) if pool else [_eval_one(j) for j in jobs]
                rm = {k: v for k, v in res_list}
                for morph in MORPHS:
                    rows.append({
                        "protocol": proto, "file": fn, "seed": sd, "morph": morph,
                        "CleanSc_CleanFull_AP": m_0["AP"] * 100.0,
                        "CleanSc_CleanFull_VUS": m_0["VUS_PR"] * 100.0,
                        "DirtySc_CleanFull_AP": rm[f"{morph}::DirtySc_CleanFull"]["AP"] * 100.0,
                        "DirtySc_CleanFull_VUS": rm[f"{morph}::DirtySc_CleanFull"]["VUS_PR"] * 100.0,
                        "CleanSc_CleanSub_AP": rm[f"{morph}::CleanSc_CleanSub"]["AP"] * 100.0,
                        "DirtySc_CleanSub_AP": rm[f"{morph}::DirtySc_CleanSub"]["AP"] * 100.0,
                        "CleanSc_DirtyBank_AP": rm[f"{morph}::CleanSc_DirtyBank"]["AP"] * 100.0,
                        "DirtySc_DirtyBank_AP": rm[f"{morph}::DirtySc_DirtyBank"]["AP"] * 100.0,
                    })
            if idx_r % 25 == 0 or idx_r == len(recs):
                print(f"  [A1 {proto}] {idx_r}/{len(recs)}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"a1_exact_r3m_2x2_{proto}.csv", index=False)
    out = {"n_files": int(df["file"].nunique()), "morphs": {}}
    for morph in MORPHS:
        g = df[df["morph"] == morph].groupby("seed").mean(numeric_only=True)
        c0 = float(g["CleanSc_CleanFull_AP"].mean())
        ds_full = float(g["DirtySc_CleanFull_AP"].mean())
        cs_sub = float(g["CleanSc_CleanSub_AP"].mean())
        ds_sub = float(g["DirtySc_CleanSub_AP"].mean())
        cs_db = float(g["CleanSc_DirtyBank_AP"].mean())
        ds_db = float(g["DirtySc_DirtyBank_AP"].mean())
        out["morphs"][morph] = {
            "CleanSc_CleanFull_AP": round(c0, 2),
            "DirtySc_CleanFull_AP_Table5_OrCB20": round(ds_full, 2),
            "Table5_OrCB20_minus_Clean0_pure_dirty_scaler": round(ds_full - c0, 2),
            "CleanSc_CleanSub_AP": round(cs_sub, 2),
            "DirtySc_CleanSub_AP": round(ds_sub, 2),
            "pool_shrinkage_only_AP": round(cs_sub - c0, 2),
            "dirty_scaler_on_sub_AP": round(ds_sub - cs_sub, 2),
            "CleanSc_DirtyBank_AP": round(cs_db, 2),
            "DirtySc_DirtyBank_AP_Table5_Dirty20": round(ds_db, 2),
            "Table5_BankLoss_DirtySc": round(ds_db - ds_full, 2),
            "CleanSc_BankLoss": round(cs_db - c0, 2),
        }
        print(
            f"  [A1 {proto} {morph}] Clean0={c0:.2f} OrCB20(DirtySc_CleanFull)={ds_full:.2f} "
            f"(diff={ds_full-c0:+.2f} pure dirty_scaler) | pool_shrink={cs_sub-c0:+.2f} | Dirty20={ds_db:.2f} (BL={ds_db-ds_full:+.2f})",
            flush=True,
        )
    (OUT_DIR / f"a1_exact_{proto}_summary.json").write_text(json.dumps(out, indent=2))
    return out


# ==============================================================================
# Task A2.1: RobustScaler & Schema-Routed HB + Macro-3a/3b-std on M_Eva Proto A
# ==============================================================================
def run_a2_1_scaler_macro_joint(gpu_id: int) -> dict[str, Any]:
    device = torch.device(f"cuda:{gpu_id}")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    ref_csv = pd.read_csv(REPO_ROOT / "results/task3_scaler_poisoning/M_Eva_scaler_poisoning_per_file.csv")
    files_144 = set(ref_csv["file"].tolist())
    matched_138 = set(get_matched_cohort_files("M_Eva"))
    recs = [r for r in manifest["splits"]["M_Eva"] if r["file"] in files_144]
    assert len(recs) == 144

    print(f"[S4.5 A2.1] Running RobustScaler & Schema-Routed HB + Macro suite on M_Eva (144/138) on GPU {gpu_id}...", flush=True)
    rows = []
    for idx_r, rec in enumerate(recs, 1):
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
        clean_ids = clean_idx[np.linspace(0, len(clean_idx) - 1, min(2048, len(clean_idx)), dtype=np.int64)] if len(clean_idx) >= 5 else ref_ids
        ev_ids = np.arange(N_ev, dtype=np.int64)
        period = find_length_rank_official(X_ev[:, 0], rank=1)

        schema_bin = np.zeros(C, dtype=bool)
        for c in range(C):
            u_all = np.unique(raw[:, c])
            if len(u_all) <= 2 and bool(np.all((np.abs(u_all) < 1e-6) | (np.abs(u_all - 1.0) < 1e-6))):
                schema_bin[c] = True

        scalers_cfg = [
            ("RobustScaler", fit_scaler(X_tr, "RobustScaler_sklearn")),
            ("SchemaRoutedHB", fit_type_routed_highbreakdown(X_tr, schema_binary_mask=schema_bin)[:2]),
        ]
        row = {
            "file": fn, "source_group": rec["source_group"],
            "in_matched_138": int(fn in matched_138),
            "train_pos": int(y_tr.sum()),
        }
        for sname, (loc_u, sc_u) in scalers_cfg:
            Z_tr = np.clip((X_tr - loc_u) / sc_u, -1e6, 1e6).astype(np.float32)
            Z_ev = np.clip((X_ev - loc_u) / sc_u, -1e6, 1e6).astype(np.float32)
            zr = flatten_windows_at(Z_tr, ref_ids)
            zc = flatten_windows_at(Z_tr, clean_ids)
            ze = flatten_windows_at(Z_ev, ev_ids)
            bs10 = make_block_slices(len(zr), 10)
            k3_d, k3_c = min(3, len(zr)), min(3, len(zc))
            with torch.inference_mode():
                br = torch.from_numpy(zr).to(device)
                bc = torch.from_numpy(zc).to(device)
                tr_t = torch.tensor(ref_ids, dtype=torch.int64, device=device)
                rrd = torch.cdist(br, br, compute_mode="donot_use_mm_for_euclid_dist")
                k_std = torch.from_numpy(compute_macro_3b_keep_mask(rrd, scale_mode="std")).to(device)
                del rrd
                keys = ["dirty_3nn", "b1_w2_ev5th", "p3a_B10_m4", "p3b_std", "oracle_cb"]
                p = {k: np.empty(N_ev, dtype=np.float64) for k in keys}
                chk = max(256, min(2048, 65536 // max(1, C)))
                for s in range(0, N_ev, chk):
                    e = min(s + chk, N_ev)
                    q = torch.from_numpy(ze[s:e]).to(device)
                    dj = torch.cdist(q, br, compute_mode="donot_use_mm_for_euclid_dist")
                    dc = torch.cdist(q, bc, compute_mode="donot_use_mm_for_euclid_dist")
                    p["dirty_3nn"][s:e] = torch.topk(dj, k3_d, largest=False).values.mean(dim=1).cpu().numpy()
                    p["b1_w2_ev5th"][s:e] = gpu_event_knn_chunk(dj, tr_t, delta_t=2 * WINDOW, max_events=5)[:, 4].cpu().numpy()
                    bm = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
                    p["p3a_B10_m4"][s:e] = torch.sort(bm, dim=1).values[:, min(3, bm.shape[1] - 1)].cpu().numpy()
                    ds = dj[:, k_std]
                    p["p3b_std"][s:e] = torch.topk(ds, min(3, ds.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                    p["oracle_cb"][s:e] = torch.topk(dc, k3_c, largest=False).values.mean(dim=1).cpu().numpy()
                del br, bc
            for mk, arr in p.items():
                mv = evaluate_score_official_tsbad(y_ev, distribute_patch_scores_to_points(arr, WINDOW, L_ev), period, thre=250)
                row[f"{sname}_{mk}_AP"] = mv["AP"] * 100.0
                row[f"{sname}_{mk}_VUS"] = mv["VUS_PR"] * 100.0
        rows.append(row)
        if idx_r % 36 == 0 or idx_r == 144:
            print(f"  [A2.1] {idx_r}/144", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "a2_1_scaler_macro_joint_M144.csv", index=False)

    summary = {}
    for cohort_name, sub in [("Matched_138", df[df["in_matched_138"] == 1]), ("Full_144", df)]:
        summary[cohort_name] = {}
        for sname in ("RobustScaler", "SchemaRoutedHB"):
            node = {"n": int(len(sub)), "methods": {}, "cis": {}}
            for mk in ("dirty_3nn", "b1_w2_ev5th", "p3a_B10_m4", "p3b_std", "oracle_cb"):
                node["methods"][mk] = {
                    "AP": round(float(sub[f"{sname}_{mk}_AP"].mean()), 2),
                    "VUS": round(float(sub[f"{sname}_{mk}_VUS"].mean()), 2),
                }
            for tag, a, b in [
                ("3b_std_minus_dirty", "p3b_std", "dirty_3nn"),
                ("3b_std_minus_b1_5th", "p3b_std", "b1_w2_ev5th"),
                ("3a_minus_dirty", "p3a_B10_m4", "dirty_3nn"),
                ("orcb_minus_dirty", "oracle_cb", "dirty_3nn"),
            ]:
                ca = cluster_bootstrap_ci(sub, f"{sname}_{a}_AP", f"{sname}_{b}_AP", n_boot=5000, seed=2027, scale=1.0)
                cv = cluster_bootstrap_ci(sub, f"{sname}_{a}_VUS", f"{sname}_{b}_VUS", n_boot=5000, seed=2027, scale=1.0)
                node["cis"][tag] = {
                    "AP": [round(float(x), 2) if i < 3 else int(x) for i, x in enumerate(ca)],
                    "VUS": [round(float(x), 2) if i < 3 else int(x) for i, x in enumerate(cv)],
                }
            summary[cohort_name][sname] = node
            print(
                f"  [A2.1 {cohort_name} {sname}] Dirty={node['methods']['dirty_3nn']['AP']:.2f}, "
                f"B1-5th={node['methods']['b1_w2_ev5th']['AP']:.2f}, 3a={node['methods']['p3a_B10_m4']['AP']:.2f}, "
                f"3b-std={node['methods']['p3b_std']['AP']:.2f} (vs Dirty CI={node['cis']['3b_std_minus_dirty']['AP']}, "
                f"vs B1-5th CI={node['cis']['3b_std_minus_b1_5th']['AP']}), OrCB={node['methods']['oracle_cb']['AP']:.2f}",
                flush=True,
            )
    return summary


# ==============================================================================
# Task A2.2: 18-Way Holm-Bonferroni (3 macro variants x 6 tracks)
# ==============================================================================
def run_a2_2_holm18() -> dict[str, Any]:
    s4 = json.loads((REPO_ROOT / "results/stage4_closure/stage4_summary.json").read_text())
    b1 = s4["PartB_aggregations"]["B1_table3_strengthened"]
    fx = b1["fixed_method_vs_best_trad"]
    tracks = [
        "R1_PaAno_U_Eva", "R1_PaAno_M_Eva",
        "R2_Chronos2_U_Eva", "R2_Chronos2_M_Eva",
        "R3_RawRobust_U_Eva", "R3_RawRobust_M_Eva",
    ]
    methods = ["p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25"]
    items = []
    for m in methods:
        for tk in tracks:
            st = fx[m][tk]["AP"]
            items.append({"method": m, "track": tk, "mean": st["mean"], "p_raw": float(st["p_two_sided"])})
    items_sorted = sorted(items, key=lambda x: x["p_raw"])
    m_tot = len(items_sorted)
    prev_p = 0.0
    for rank, it in enumerate(items_sorted):
        adj = min(1.0, max(prev_p, (m_tot - rank) * it["p_raw"]))
        prev_p = adj
        it["p_holm_18"] = round(adj, 4)
        it["sig_holm18_005"] = bool(adj < 0.05)
    sig_list = [f"{x['method']}@{x['track']} (p_raw={x['p_raw']:.4f}, p_holm18={x['p_holm_18']:.4f})" for x in items_sorted if x["sig_holm18_005"]]
    print(f"[S4.5 A2.2] 18-way Holm-Bonferroni sig (<0.05): {len(sig_list)}/18 -> {sig_list}", flush=True)
    return {"n_tests": m_tot, "n_sig_005": len(sig_list), "sig_list": sig_list, "all_18": items_sorted}


# ==============================================================================
# Task A2.3: Quantitative Exathlon (25) vs Non-Exathlon (88) Encoder Mechanism
# ==============================================================================
def run_a2_3_exathlon_mechanism(gpu_id: int) -> dict[str, Any]:
    device = torch.device(f"cuda:{gpu_id}")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    es_dir = REPO_ROOT / "results/leakfree_protoB_event_split/r1_paano/runs/M_Eva_seed2027"
    valid_f = {p.stem + ".csv" for p in es_dir.glob("*.json")}
    recs = [r for r in manifest["splits"]["M_Eva"] if r["file"] in valid_f]
    PatchEncoderCls = load_paano_encoder_cls()

    print(f"[S4.5 A2.3] Extracting Exathlon vs Non-Exathlon mechanism on M_Eva B_EventSplit (n={len(recs)}, seed=2027)...", flush=True)
    rows = []
    for rec in recs:
        fn = rec["file"]
        sg = rec["source_group"]
        tr = int(rec["nominal_tr_index"])
        raw, labels = load_series_csv(resolve_csv_path(rec))
        T, C = raw.shape
        X_tr_clean = raw[:tr]
        X_te_full, y_te_full = raw[tr:T], labels[tr:T]
        evs = get_event_spans(y_te_full)
        mid_k = len(evs) // 2
        left_end, right_start = evs[mid_k - 1][1], evs[mid_k][0]
        split_pt = max(left_end, (left_end + right_start) // 2)
        X_ev, y_ev = X_te_full[split_pt:], y_te_full[split_pt:]
        donor_segs = [X_te_full[s:e].copy() for (s, e) in evs[:mid_k]]
        eval_evs = get_event_spans(y_ev)

        mean_donor_len = float(np.mean([len(s) for s in donor_segs]))
        mean_eval_len = float(np.mean([e - s for s, e in eval_evs])) if eval_evs else 0.0
        eval_anom_frac = float(y_ev.mean())

        L_tr, L_ev = len(X_tr_clean), len(y_ev)
        N_tr = L_tr - WINDOW + 1
        R = min(2048, N_tr)
        ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
        fhash = stable_file_hash(fn)

        # M2_LocalOutbreak @ rho=20% (cidx=8 in full_cells: Clean=0, M1=1..4, M2=5..8)
        rng = np.random.default_rng(2027 * 100003 + fhash + 8 * 97)
        X_tr_d, y_tr_d = inject_contamination(X_tr_clean, donor_segs, 0.20, "M2_LocalOutbreak", rng)

        m_clean = train_paano_native(X_tr_clean, PatchEncoderCls, seed=2027, device=device)
        m_dirty = train_paano_native(X_tr_d, PatchEncoderCls, seed=2027, device=device)

        ev_win_anom = np.lib.stride_tricks.sliding_window_view(y_ev, WINDOW).max(axis=1) > 0
        ev_win_norm = ~ev_win_anom

        def sep_metrics(model):
            zc = torch.from_numpy(encode_windows(model, X_tr_clean, ref_ids, device)).to(device=device, dtype=torch.float32)
            ze = encode_windows(model, X_ev, None, device)
            d3 = np.empty(len(ze), dtype=np.float64)
            with torch.inference_mode():
                k3 = min(3, len(zc))
                for s in range(0, len(ze), 1024):
                    e = min(s + 1024, len(ze))
                    q = torch.from_numpy(ze[s:e]).to(device=device, dtype=torch.float32)
                    dm = torch.sqrt(torch.clamp(2.0 * (1.0 - (q @ zc.T).clamp(max=1.0)), min=0.0))
                    d3[s:e] = torch.topk(dm, k3, largest=False).values.mean(dim=1).cpu().numpy()
                del zc
            med_a = float(np.median(d3[ev_win_anom])) if np.any(ev_win_anom) else np.nan
            med_n = float(np.median(d3[ev_win_norm])) if np.any(ev_win_norm) else np.nan
            return med_a, med_n, (med_a / max(med_n, 1e-8))

        ca, cn, cr = sep_metrics(m_clean)
        da, dn, dr = sep_metrics(m_dirty)
        del m_clean, m_dirty
        torch.cuda.empty_cache()

        rows.append({
            "file": fn, "source_group": sg, "is_exathlon": int(sg == "Exathlon"),
            "C": C, "L_tr": L_tr, "L_ev": L_ev,
            "n_donor_events": len(donor_segs), "n_eval_events": len(eval_evs),
            "mean_donor_len": mean_donor_len, "mean_eval_len": mean_eval_len,
            "eval_anom_frac": eval_anom_frac,
            "cleanEnc_med_anom_dist": ca, "cleanEnc_med_norm_dist": cn, "cleanEnc_sep_ratio": cr,
            "dirtyEnc_med_anom_dist": da, "dirtyEnc_med_norm_dist": dn, "dirtyEnc_sep_ratio": dr,
            "anom_dist_change_pct": (da - ca) / max(ca, 1e-8) * 100.0,
            "sep_ratio_change_pct": (dr - cr) / max(cr, 1e-8) * 100.0,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "a2_3_exathlon_encoder_mechanism.csv", index=False)

    def agg(sub: pd.DataFrame) -> dict[str, Any]:
        return {
            "n": int(len(sub)),
            "n_sources": int(sub["source_group"].nunique()),
            "median_C": round(float(sub["C"].median()), 1),
            "mean_donor_seg_len": round(float(sub["mean_donor_len"].mean()), 1),
            "median_donor_seg_len": round(float(sub["mean_donor_len"].median()), 1),
            "mean_eval_anom_frac_pct": round(float(sub["eval_anom_frac"].mean() * 100.0), 2),
            "cleanEnc_med_sep_ratio": round(float(sub["cleanEnc_sep_ratio"].median()), 3),
            "dirtyEnc_med_sep_ratio": round(float(sub["dirtyEnc_sep_ratio"].median()), 3),
            "median_anom_dist_change_pct": round(float(sub["anom_dist_change_pct"].median()), 1),
            "median_sep_ratio_change_pct": round(float(sub["sep_ratio_change_pct"].median()), 1),
        }

    out = {
        "Exathlon": agg(df[df["is_exathlon"] == 1]),
        "Non_Exathlon": agg(df[df["is_exathlon"] == 0]),
    }
    print("[S4.5 A2.3] Exathlon:", out["Exathlon"], flush=True)
    print("[S4.5 A2.3] Non_Exathlon:", out["Non_Exathlon"], flush=True)
    return out


def run_a1_cs_fast_shard(gpu_id: int, shard_id: int, n_shards: int, eval_procs: int) -> None:
    """Fast sharded exact R3-M 2x2 for cross_series (n=131): reuses exact frozen Table 5 JSONs for
    Clean_0, DirtySc_CleanFull (OrCB@20%), and DirtySc_DirtyBank (Dirty@20%), and computes only the
    2 missing CleanSc cells (CleanSc_CleanSub, CleanSc_DirtyBank) with exact no-clip no-MM cdist."""
    device = torch.device(f"cuda:{gpu_id}")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    dedup = json.loads(DEDUP_JSON.read_text())
    valid_f = set(dedup["M_Eva_keep_131"])
    donor_pool = build_cross_series_donor_pool("M_Eva")
    # Sort descending by length*channels so round-robin sharding balances load evenly
    recs = sorted(
        [r for r in manifest["splits"]["M_Eva"] if r["file"] in valid_f],
        key=lambda r: r["length"] * r["channels"],
        reverse=True,
    )
    my_recs = [r for i, r in enumerate(recs) if i % n_shards == shard_id]
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None

    full_cells = [("Clean_0", 0.0, "Clean")]
    for m in MORPHS:
        for r in RATES:
            full_cells.append((f"{m}_r{int(round(r*100)):02d}", r, m))
    r20_cells = [(cidx, cname, rho, morph) for cidx, (cname, rho, morph) in enumerate(full_cells) if rho == 0.20]

    def score_3nn_exact(X_tr_u, X_ev_u, loc_u, sc_u, bank_ids, L_ev):
        Z_tr = (X_tr_u - loc_u) / sc_u
        Z_ev = (X_ev_u - loc_u) / sc_u
        C = Z_tr.shape[1]
        D_w = C * WINDOW
        N_ev = L_ev - WINDOW + 1
        inv_sqrt_dw = 1.0 / math.sqrt(float(D_w))
        br_np = flatten_windows_at(Z_tr, bank_ids)
        k3 = min(3, len(bank_ids))
        view_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, WINDOW, axis=0)
        chunk = max(128, min(1024, 32768 // max(1, C)))
        out = np.empty(N_ev, dtype=np.float64)
        with torch.inference_mode():
            br_g = torch.from_numpy(br_np).to(device=device, dtype=torch.float32)
            for s in range(0, N_ev, chunk):
                e = min(s + chunk, N_ev)
                q_np = np.ascontiguousarray(view_ev[s:e], dtype=np.float32).reshape(e - s, D_w) * inv_sqrt_dw
                q_g = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
                d = torch.cdist(q_g, br_g, compute_mode="donot_use_mm_for_euclid_dist")
                out[s:e] = torch.topk(d, k3, largest=False).values.mean(dim=1).cpu().numpy()
            del br_g
        return distribute_patch_scores_to_points(out, WINDOW, L_ev)

    print(f"[S4.5 A1_cs_fast sh={shard_id}/{n_shards}] n={len(my_recs)} on GPU {gpu_id}...", flush=True)
    rows = []
    try:
        for idx_r, rec in enumerate(my_recs, 1):
            fn = rec["file"]
            stem = Path(fn).stem
            tr = int(rec["nominal_tr_index"])
            raw, labels = load_series_csv(resolve_csv_path(rec))
            T, C = raw.shape
            X_tr_clean = raw[:tr]
            X_ev, y_ev = raw[tr:T], labels[tr:T]
            loc_c, sc_c = fit_scaler(X_tr_clean, "HighBreakdown")
            cands = [(df_n, zsegs) for (df_n, zsegs) in donor_pool.get((rec["source_group"], int(C)), []) if df_n != fn]
            donor_segs = [loc_c + zs * sc_c for _, zsegs in cands for zs in zsegs]

            L_tr, L_ev = len(X_tr_clean), len(y_ev)
            N_tr = L_tr - WINDOW + 1
            R = min(2048, N_tr)
            ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
            period = find_length_rank_official(X_ev[:, 0], rank=1)
            fhash = stable_file_hash(fn)

            for sd in SEEDS:
                # Read exact frozen Table 5 numbers from run_leakfree_protoB JSON
                jp = REPO_ROOT / f"results/leakfree_protoB_cross_series/r3_raw/runs/M_Eva_seed{sd}/{stem}.json"
                jd = json.loads(jp.read_text())["cells"]
                c0_ap = jd["Clean_0"]["metrics"]["dirty_3nn"]["AP"] * 100.0
                c0_vus = jd["Clean_0"]["metrics"]["dirty_3nn"]["VUS_PR"] * 100.0

                jobs = []
                for cidx, cname, rho, morph in r20_cells:
                    rng = np.random.default_rng(sd * 100003 + fhash + cidx * 97)
                    X_tr_d, y_tr_d = inject_contamination(X_tr_clean, donor_segs, rho, morph, rng)
                    win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr_d, WINDOW).max(axis=1) > 0
                    clean_idx = np.flatnonzero(~win_dirty)
                    c_ids = clean_idx[np.linspace(0, len(clean_idx) - 1, min(2048, len(clean_idx)), dtype=np.int64)] if len(clean_idx) >= 5 else ref_ids
                    jobs.append((f"{morph}::CleanSc_CleanSub", y_ev, score_3nn_exact(X_tr_d, X_ev, loc_c, sc_c, c_ids, L_ev), period))
                    jobs.append((f"{morph}::CleanSc_DirtyBank", y_ev, score_3nn_exact(X_tr_d, X_ev, loc_c, sc_c, ref_ids, L_ev), period))

                res_list = list(pool.map(_eval_one, jobs)) if pool else [_eval_one(j) for j in jobs]
                rm = {k: v for k, v in res_list}
                for _, cname, _, morph in r20_cells:
                    rows.append({
                        "protocol": "cross_series", "file": fn, "seed": sd, "morph": morph,
                        "CleanSc_CleanFull_AP": c0_ap,
                        "CleanSc_CleanFull_VUS": c0_vus,
                        "DirtySc_CleanFull_AP": jd[cname]["metrics"]["oracle_cb"]["AP"] * 100.0,
                        "DirtySc_CleanFull_VUS": jd[cname]["metrics"]["oracle_cb"]["VUS_PR"] * 100.0,
                        "CleanSc_CleanSub_AP": rm[f"{morph}::CleanSc_CleanSub"]["AP"] * 100.0,
                        "CleanSc_DirtyBank_AP": rm[f"{morph}::CleanSc_DirtyBank"]["AP"] * 100.0,
                        "DirtySc_DirtyBank_AP": jd[cname]["metrics"]["dirty_3nn"]["AP"] * 100.0,
                    })
            if idx_r % 5 == 0 or idx_r == len(my_recs):
                print(f"  [A1_cs_fast sh={shard_id}] {idx_r}/{len(my_recs)}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    pd.DataFrame(rows).to_csv(OUT_DIR / f"a1_exact_r3m_2x2_cross_series_sh{shard_id}.csv", index=False)
    print(f"[A1_cs_fast sh={shard_id}] DONE", flush=True)


def merge_a1_cs_shards(n_shards: int) -> dict[str, Any]:
    dfs = [pd.read_csv(OUT_DIR / f"a1_exact_r3m_2x2_cross_series_sh{s}.csv") for s in range(n_shards)]
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(OUT_DIR / "a1_exact_r3m_2x2_cross_series.csv", index=False)
    out = {"n_files": int(df["file"].nunique()), "morphs": {}}
    for morph in MORPHS:
        g = df[df["morph"] == morph].groupby("seed").mean(numeric_only=True)
        c0 = float(g["CleanSc_CleanFull_AP"].mean())
        ds_full = float(g["DirtySc_CleanFull_AP"].mean())
        cs_sub = float(g["CleanSc_CleanSub_AP"].mean())
        cs_db = float(g["CleanSc_DirtyBank_AP"].mean())
        ds_db = float(g["DirtySc_DirtyBank_AP"].mean())
        out["morphs"][morph] = {
            "CleanSc_CleanFull_AP": round(c0, 2),
            "DirtySc_CleanFull_AP_Table5_OrCB20": round(ds_full, 2),
            "Table5_OrCB20_minus_Clean0_pure_dirty_scaler": round(ds_full - c0, 2),
            "CleanSc_CleanSub_AP": round(cs_sub, 2),
            "pool_shrinkage_only_AP": round(cs_sub - c0, 2),
            "CleanSc_DirtyBank_AP": round(cs_db, 2),
            "DirtySc_DirtyBank_AP_Table5_Dirty20": round(ds_db, 2),
            "Table5_BankLoss_DirtySc": round(ds_db - ds_full, 2),
            "CleanSc_BankLoss": round(cs_db - c0, 2),
        }
        print(
            f"  [A1 cross_series {morph}] Clean0={c0:.2f} OrCB20={ds_full:.2f} "
            f"(pure_dirty_scaler={ds_full-c0:+.2f}) | pool_shrink={cs_sub-c0:+.2f} | Dirty20={ds_db:.2f} (BL={ds_db-ds_full:+.2f})",
            flush=True,
        )
    (OUT_DIR / "a1_exact_cross_series_summary.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["a1_es", "a1_cs", "a1_cs_shard", "a1_cs_merge", "a2", "merge"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=4)
    ap.add_argument("--eval-procs", type=int, default=4)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.task == "a1_es":
        run_a1_proto("event_split", args.gpu, args.eval_procs)
    elif args.task == "a1_cs":
        run_a1_proto("cross_series", args.gpu, args.eval_procs)
    elif args.task == "a1_cs_shard":
        run_a1_cs_fast_shard(args.gpu, args.shard_id, args.n_shards, args.eval_procs)
    elif args.task == "a1_cs_merge":
        merge_a1_cs_shards(args.n_shards)
    elif args.task == "a2":
        a2_1 = run_a2_1_scaler_macro_joint(args.gpu)
        a2_2 = run_a2_2_holm18()
        a2_3 = run_a2_3_exathlon_mechanism(args.gpu)
        (OUT_DIR / "a2_summary.json").write_text(json.dumps({"a2_1_scaler_macro_joint": a2_1, "a2_2_holm18": a2_2, "a2_3_exathlon_mechanism": a2_3}, indent=2))
    elif args.task == "merge":
        patch = {
            "A1_exact_r3m_2x2": {
                "event_split": json.loads((OUT_DIR / "a1_exact_event_split_summary.json").read_text()),
                "cross_series": json.loads((OUT_DIR / "a1_exact_cross_series_summary.json").read_text()),
            },
            **json.loads((OUT_DIR / "a2_summary.json").read_text()),
        }
        out_p = REPO_ROOT / "results" / "stage4_closure" / "stage45_patch.json"
        out_p.write_text(json.dumps(patch, indent=2))
        print(f"STAGE45_PATCH_MERGED: {out_p}", flush=True)


if __name__ == "__main__":
    main()
