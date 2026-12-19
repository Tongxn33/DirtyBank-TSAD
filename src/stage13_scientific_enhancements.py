#!/usr/bin/env python3
"""
Scientific Evidence Enhancement Audits (Tasks 3, 4, 5, 6, 7, 9, 12) for PVLDB Vol. 20 EA&B.

Zero model retraining; aggregates exclusively from verified per-file CSV/JSON outputs
(plus lightweight deterministic raw-CSV audits for Task 3 query-level B1 fallback and
Task 6 +-50 clipping replay, gracefully preserved from cached JSON when raw CSVs are
absent in --quick mode).

Outputs:
  results/stage4_closure/stage13_scientific_enhancements.json
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from collections import defaultdict
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT, resolve_csv_path  # noqa: E402
from macro_defenses import WINDOW, gpu_event_knn_chunk  # noqa: E402
from stage4_partB_aggregations import cluster_boot_ci_and_p, holm_bonferroni  # noqa: E402

OUT_JSON = REPO_ROOT / "results" / "stage4_closure" / "stage13_scientific_enhancements.json"
DEDUP_JSON = REPO_ROOT / "results" / "phase2_experiments" / "pre_stage3_closure" / "dedup_cross_series_cohorts.json"
MORPHS = ["M1_SingleLong", "M2_LocalOutbreak", "M3_HighFreqRecur"]
SEEDS = [2027, 2028, 2029]


def _raw_csvs_available(manifest: dict[str, Any]) -> bool:
    try:
        p = resolve_csv_path(manifest["splits"]["U_Eva"][0])
        return p.exists()
    except Exception:
        return False


def _load_protoB_file_df(protocol: str, backbone: str, sp: str, dedup_keep: set[str] | None, src_map: dict[str, str] | None = None) -> pd.DataFrame:
    """Return per-(file, seed, morph) DataFrame with AP/VUS in 0..100 for 0% and 20%."""
    if backbone == "R2_Chronos2":
        df = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/stream2_r2_protoB/{protocol}_{sp}_all_cells.csv")
        if dedup_keep is not None:
            df = df[df["file"].isin(dedup_keep)].copy()
        if "source_group" not in df.columns and src_map is not None:
            df["source_group"] = df["file"].map(src_map)
        df0 = df[np.isclose(df["rho"], 0.0)].copy()
        df20 = df[np.isclose(df["rho"], 0.20)].copy()
        # Normalize 0..100
        sc = 100.0 if float(df0["dirty_3nn_AP"].max()) <= 1.5 else 1.0
        cols = [
            "dirty_3nn_AP", "oracle_cb_AP", "p3a_B10_m4_AP",
            "p3b_B8_m3_std25_AP", "p3b_B8_m3_iqr25_AP",
            "dirty_3nn_VUS", "oracle_cb_VUS", "p3a_B10_m4_VUS",
            "p3b_B8_m3_std25_VUS", "p3b_B8_m3_iqr25_VUS",
        ]
        for c in cols:
            df0[c] = df0[c].astype(float) * sc
            df20[c] = df20[c].astype(float) * sc
        ren0 = {
            "dirty_3nn_AP": "dirty0_AP", "oracle_cb_AP": "orcb0_AP",
            "p3a_B10_m4_AP": "m3a0_AP", "p3b_B8_m3_std25_AP": "m3b_std0_AP", "p3b_B8_m3_iqr25_AP": "m3b_iqr0_AP",
            "dirty_3nn_VUS": "dirty0_VUS", "oracle_cb_VUS": "orcb0_VUS",
            "p3a_B10_m4_VUS": "m3a0_VUS", "p3b_B8_m3_std25_VUS": "m3b_std0_VUS", "p3b_B8_m3_iqr25_VUS": "m3b_iqr0_VUS",
        }
        ren20 = {
            "dirty_3nn_AP": "dirty20_AP", "oracle_cb_AP": "orcb20_AP",
            "p3a_B10_m4_AP": "m3a20_AP", "p3b_B8_m3_std25_AP": "m3b_std20_AP", "p3b_B8_m3_iqr25_AP": "m3b_iqr20_AP",
            "dirty_3nn_VUS": "dirty20_VUS", "oracle_cb_VUS": "orcb20_VUS",
            "p3a_B10_m4_VUS": "m3a20_VUS", "p3b_B8_m3_std25_VUS": "m3b_std20_VUS", "p3b_B8_m3_iqr25_VUS": "m3b_iqr20_VUS",
        }
        d0 = df0[["file", "seed", "source_group"] + list(ren0.keys())].rename(columns=ren0)
        d20 = df20[["file", "seed", "morph"] + list(ren20.keys())].rename(columns=ren20)
        return d20.merge(d0, on=["file", "seed"], how="inner")

    bdir = "r1_paano" if backbone == "R1_PaAno" else "r3_raw"
    a3 = pd.read_csv(REPO_ROOT / "results/stage4_closure/exp_A3_anchors_iqr/a3_protoB_iqr_r1_r3_all_cells.csv")
    a3_sub = a3[(a3["protocol"] == protocol) & (a3["backbone"] == bdir) & (a3["split"] == sp)].copy()
    if dedup_keep is not None:
        a3_sub = a3_sub[a3_sub["file"].isin(dedup_keep)].copy()

    rows = []
    for sd in SEEDS:
        rdir = REPO_ROOT / f"results/leakfree_protoB_{protocol}/{bdir}/runs/{sp}_seed{sd}"
        for jp in sorted(rdir.glob("*.json")):
            d = json.loads(jp.read_text())
            fn = d["file"]
            if dedup_keep is not None and fn not in dedup_keep:
                continue
            m0 = d["cells"]["Clean_0"]["metrics"]
            for mk in MORPHS:
                m20 = d["cells"][f"{mk}_r20"]["metrics"]
                rows.append({
                    "file": fn, "seed": sd, "source_group": d["source_group"], "morph": mk,
                    "dirty0_AP": m0["dirty_3nn"]["AP"] * 100.0,
                    "orcb0_AP": m0["oracle_cb"]["AP"] * 100.0,
                    "m3a0_AP": m0["p3a_B10_m4"]["AP"] * 100.0,
                    "m3b_std0_AP": m0["p3b_B8_m3_mad25"]["AP"] * 100.0,
                    "dirty20_AP": m20["dirty_3nn"]["AP"] * 100.0,
                    "orcb20_AP": m20["oracle_cb"]["AP"] * 100.0,
                    "m3a20_AP": m20["p3a_B10_m4"]["AP"] * 100.0,
                    "m3b_std20_AP": m20["p3b_B8_m3_mad25"]["AP"] * 100.0,
                    "dirty0_VUS": m0["dirty_3nn"]["VUS_PR"] * 100.0,
                    "orcb0_VUS": m0["oracle_cb"]["VUS_PR"] * 100.0,
                    "m3a0_VUS": m0["p3a_B10_m4"]["VUS_PR"] * 100.0,
                    "m3b_std0_VUS": m0["p3b_B8_m3_mad25"]["VUS_PR"] * 100.0,
                    "dirty20_VUS": m20["dirty_3nn"]["VUS_PR"] * 100.0,
                    "orcb20_VUS": m20["oracle_cb"]["VUS_PR"] * 100.0,
                    "m3a20_VUS": m20["p3a_B10_m4"]["VUS_PR"] * 100.0,
                    "m3b_std20_VUS": m20["p3b_B8_m3_mad25"]["VUS_PR"] * 100.0,
                })
    base_df = pd.DataFrame(rows)
    iqr_cols = a3_sub[["file", "seed", "morph", "iqr0_AP", "iqr20_AP", "iqr20_VUS", "dirty0_AP", "dirty20_AP", "std0_AP", "std20_AP"]].rename(
        columns={
            "iqr0_AP": "m3b_iqr0_AP", "iqr20_AP": "m3b_iqr20_AP", "iqr20_VUS": "m3b_iqr20_VUS",
            "dirty0_AP": "a3_dirty0_AP", "dirty20_AP": "a3_dirty20_AP",
            "std0_AP": "a3_std0_AP", "std20_AP": "a3_std20_AP",
        }
    )
    return base_df.merge(iqr_cols, on=["file", "seed", "morph"], how="left")


# ==============================================================================
# Task 3: Short-History & B1 Event-kNN Neighbor-Shortage Audit
# ==============================================================================
def audit_task3_b1_shortage(
    manifest: dict[str, Any], prev_t3: dict[str, Any] | None, force_skip_raw: bool = False
) -> dict[str, Any]:
    """
    Audit B1 Event-3NN / Event-5th / B1-SelfTrim neighbor shortage under +-2W (192-pt)
    temporal exclusion across Protocol A matched cohorts (265 U / 138 M).
    """
    out: dict[str, Any] = {
        "fallback_rule": (
            "gpu_event_knn_chunk (src/macro_defenses.py:79-94) selects the minimum finite distance "
            "iteratively and masks all bank windows with |t - t_sel| < 2*W (192 pts). When no finite "
            "candidate remains (work.min == +inf), torch.where(isinf, prev_val, mval) repeats the last "
            "valid finite event distance (zero inf/NaN outputs, but effective event count < target k)."
        ),
        "capacity_by_split": {},
        "subset_reaggregation": {},
    }

    rec_by_file = {
        sp: {r["file"]: r for r in manifest["splits"][sp]}
        for sp in ("U_Eva", "M_Eva")
    }
    raw_ok = (not force_skip_raw) and _raw_csvs_available(manifest)
    delta_t = 2 * WINDOW  # 192

    file_ltr_map: dict[str, dict[str, int]] = {}
    for sp in ("U_Eva", "M_Eva"):
        df_ref = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/pre_stage3_closure/table2_complete_R3_RawRobust_{sp}.csv")
        files = sorted(df_ref["file"].tolist())
        ltr_map = {}
        n_lt_ev3_feas = 0    # max possible +-2W events < 3  (N_tr - 1 < 384 => L_tr < 480)
        n_lt_ev5_feas = 0    # max possible +-2W events < 5  (N_tr - 1 < 768 => L_tr < 864)
        n_lt_ev3_guar = 0    # worst-case greedy < 3         (N_tr < 767     => L_tr < 862)
        n_lt_ev5_guar = 0    # worst-case greedy < 5         (N_tr < 1533    => L_tr < 1628)
        short_files = []
        for fn in files:
            rec = rec_by_file[sp][fn]
            tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
            T = int(rec["length"])
            L_tr = (T - tr) // 2
            N_tr = L_tr - WINDOW + 1
            ltr_map[fn] = L_tr
            max_ev = (N_tr - 1) // delta_t + 1
            if max_ev < 3:
                n_lt_ev3_feas += 1
            if max_ev < 5:
                n_lt_ev5_feas += 1
            if N_tr < 2 * (2 * delta_t - 1) + 1:
                n_lt_ev3_guar += 1
            if N_tr < 4 * (2 * delta_t - 1) + 1:
                n_lt_ev5_guar += 1
            if N_tr < 4 * (2 * delta_t - 1) + 1:
                short_files.append({"file": fn, "source_group": rec["source_group"], "L_tr": L_tr, "N_tr": N_tr, "max_ev": max_ev})
        file_ltr_map[sp] = ltr_map

        # Measure ACTUAL query-level & self-trim fallback rates on R3 raw windows if raw CSVs exist
        query_audit = None
        if raw_ok:
            import torch
            from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at
            from run_leakfree_protoB import load_series_csv

            tot_queries = 0
            fb_q_ev3 = 0
            fb_q_ev5 = 0
            fb_files_ev3 = 0
            fb_files_ev5 = 0
            tot_bank_pts = 0
            fb_b_selftrim = 0
            fb_files_selftrim = 0

            # Only files with L_tr < 1628 can EVER trigger Event-5th / Event-3NN / SelfTrim fallback!
            # Still tally exact total queries across all files from manifest lengths
            for fn in files:
                rec = rec_by_file[sp][fn]
                tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
                T = int(rec["length"])
                mid = tr + (T - tr) // 2
                L_tr = mid - tr
                L_ev = T - mid
                N_tr = L_tr - WINDOW + 1
                N_ev = L_ev - WINDOW + 1
                R = min(2048, N_tr)
                tot_queries += N_ev
                tot_bank_pts += R
                if N_tr >= 4 * (2 * delta_t - 1) + 1:
                    continue
                raw, _ = load_series_csv(resolve_csv_path(rec))
                X_tr, X_ev = raw[tr:mid], raw[mid:T]
                loc, sc = fit_scaler(X_tr, "HighBreakdown")
                Z_tr = ((X_tr - loc) / sc).astype(np.float32)
                Z_ev = ((X_ev - loc) / sc).astype(np.float32)
                ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
                dev_q = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
                zr = torch.from_numpy(flatten_windows_at(Z_tr, ref_ids)).to(dev_q)
                tr_t = torch.tensor(ref_ids, dtype=torch.int64, device=dev_q)

                # Check B1-SelfTrim (3rd event on rr_d)
                with torch.inference_mode():
                    rr = torch.cdist(zr, zr, compute_mode="donot_use_mm_for_euclid_dist")
                    work = rr.clone()
                    hit_st = torch.zeros(R, dtype=torch.bool, device=dev_q)
                    for step in range(3):
                        mval, midx = work.min(dim=1)
                        if step == 2:
                            hit_st = torch.isinf(mval)
                        sel_t = tr_t[midx]
                        work = work.masked_fill(torch.abs(tr_t[None, :] - sel_t[:, None]) < delta_t, float("inf"))
                    n_st = int(hit_st.sum().item())
                    fb_b_selftrim += n_st
                    if n_st > 0:
                        fb_files_selftrim += 1

                    # Check query-level Event-3NN (step 2) and Event-5th (step 4)
                    ze = torch.from_numpy(flatten_windows_at(Z_ev, np.arange(N_ev, dtype=np.int64)))
                    f3_cnt, f5_cnt = 0, 0
                    for s0 in range(0, N_ev, 1024):
                        e0 = min(s0 + 1024, N_ev)
                        dj = torch.cdist(ze[s0:e0].to(dev_q), zr, compute_mode="donot_use_mm_for_euclid_dist")
                        work_q = dj.clone()
                        for step in range(5):
                            mval, midx = work_q.min(dim=1)
                            if step == 2:
                                f3_cnt += int(torch.isinf(mval).sum().item())
                            if step == 4:
                                f5_cnt += int(torch.isinf(mval).sum().item())
                            sel_t = tr_t[midx]
                            work_q = work_q.masked_fill(torch.abs(tr_t[None, :] - sel_t[:, None]) < delta_t, float("inf"))
                    fb_q_ev3 += f3_cnt
                    fb_q_ev5 += f5_cnt
                    if f3_cnt > 0:
                        fb_files_ev3 += 1
                    if f5_cnt > 0:
                        fb_files_ev5 += 1

            query_audit = {
                "available": True,
                "measured_on": "R3_RawRobust_exact_noMM",
                "total_queries": int(tot_queries),
                "total_bank_windows": int(tot_bank_pts),
                "ev3_fallback_files": int(fb_files_ev3),
                "ev3_fallback_files_pct": round(100.0 * fb_files_ev3 / len(files), 2),
                "ev3_fallback_queries": int(fb_q_ev3),
                "ev3_fallback_queries_pct": round(100.0 * fb_q_ev3 / max(1, tot_queries), 4),
                "ev5_fallback_files": int(fb_files_ev5),
                "ev5_fallback_files_pct": round(100.0 * fb_files_ev5 / len(files), 2),
                "ev5_fallback_queries": int(fb_q_ev5),
                "ev5_fallback_queries_pct": round(100.0 * fb_q_ev5 / max(1, tot_queries), 4),
                "selftrim_fallback_files": int(fb_files_selftrim),
                "selftrim_fallback_files_pct": round(100.0 * fb_files_selftrim / len(files), 2),
                "selftrim_fallback_bank_windows": int(fb_b_selftrim),
                "selftrim_fallback_bank_pct": round(100.0 * fb_b_selftrim / max(1, tot_bank_pts), 4),
            }
        elif prev_t3 and prev_t3.get("capacity_by_split", {}).get(sp, {}).get("query_level_audit", {}).get("available"):
            query_audit = prev_t3["capacity_by_split"][sp]["query_level_audit"]
        else:
            query_audit = {"available": False}

        out["capacity_by_split"][sp] = {
            "n_files": len(files),
            "n_impossible_3_events_Ltr_lt_480": n_lt_ev3_feas,
            "pct_impossible_3_events": round(100.0 * n_lt_ev3_feas / len(files), 2),
            "n_impossible_5_events_Ltr_lt_864": n_lt_ev5_feas,
            "pct_impossible_5_events": round(100.0 * n_lt_ev5_feas / len(files), 2),
            "n_not_guaranteed_3_events_Ltr_lt_862": n_lt_ev3_guar,
            "n_not_guaranteed_5_events_Ltr_lt_1628": n_lt_ev5_guar,
            "pct_not_guaranteed_5_events": round(100.0 * n_lt_ev5_guar / len(files), 2),
            "min_L_tr": int(min(ltr_map.values())),
            "query_level_audit": query_audit,
        }

    # Re-aggregate all 6 Protocol A tracks on clean non-shortage subsets (L_tr >= 864 and L_tr >= 1628)
    tracks = [
        ("R1_PaAno_U_Eva", "U_Eva", "b1_w2_ev5th", "p3a_B10_m4"),
        ("R1_PaAno_M_Eva", "M_Eva", "order_k10", "p3a_B10_m4"),
        ("R2_Chronos2_U_Eva", "U_Eva", "b1_w2_ev5th", "p3a_B10_m4"),
        ("R2_Chronos2_M_Eva", "M_Eva", "order_k20", "p3a_B10_m4"),
        ("R3_RawRobust_U_Eva", "U_Eva", "b1_w2_ev3nn", "p3b_B8_m3_std25"),
        ("R3_RawRobust_M_Eva", "M_Eva", "b1_w2_ev5th", "p3b_B8_m3_std25"),
    ]
    for min_ltr_tag, min_ltr in [("feasible_5ev_Ltr_ge_864", 864), ("zero_fallback_5ev_Ltr_ge_1628", 1628)]:
        sub_res = {}
        for tk, sp, best_trad, primary_macro in tracks:
            df = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/pre_stage3_closure/table2_complete_{tk}.csv")
            sc = 100.0 if float(df["dirty_3nn_AP"].max()) <= 1.5 else 1.0
            df["L_tr"] = df["file"].map(file_ltr_map[sp])
            sub = df[df["L_tr"] >= min_ltr].copy()
            grps = sub["source_group"].tolist()
            d_m_bt = (sub[f"{primary_macro}_AP"] - sub[f"{best_trad}_AP"]).to_numpy(dtype=np.float64) * sc
            d_m_b15 = (sub[f"{primary_macro}_AP"] - sub["b1_w2_ev5th_AP"]).to_numpy(dtype=np.float64) * sc
            d_3b_b15 = (sub["p3b_B8_m3_std25_AP"] - sub["b1_w2_ev5th_AP"]).to_numpy(dtype=np.float64) * sc
            sub_res[tk] = {
                "n_files": int(len(sub)),
                "n_excluded": int(len(df) - len(sub)),
                "n_sources": int(sub["source_group"].nunique()),
                "dirty_AP": round(float(sub["dirty_3nn_AP"].mean() * sc), 2),
                "b1_w2_ev3nn_AP": round(float(sub["b1_w2_ev3nn_AP"].mean() * sc), 2),
                "b1_w2_ev5th_AP": round(float(sub["b1_w2_ev5th_AP"].mean() * sc), 2),
                "best_trad_key": best_trad,
                "best_trad_AP": round(float(sub[f"{best_trad}_AP"].mean() * sc), 2),
                "p3a_AP": round(float(sub["p3a_B10_m4_AP"].mean() * sc), 2),
                "p3b_std_AP": round(float(sub["p3b_B8_m3_std25_AP"].mean() * sc), 2),
                "orcb_AP": round(float(sub["oracle_cb_AP"].mean() * sc), 2),
                "primary_vs_best_trad_AP": cluster_boot_ci_and_p(d_m_bt, grps, n_boot=10000, seed=2027),
                "primary_vs_b1_5th_AP": cluster_boot_ci_and_p(d_m_b15, grps, n_boot=10000, seed=2027),
                "p3b_std_vs_b1_5th_AP": cluster_boot_ci_and_p(d_3b_b15, grps, n_boot=10000, seed=2027),
            }
        out["subset_reaggregation"][min_ltr_tag] = sub_res

    return out


# ==============================================================================
# Task 4: OrCB & Scaler x Bank Exact Telescoping Attribution
# ==============================================================================
def audit_task4_orcb_and_scaler_bank() -> dict[str, Any]:
    out: dict[str, Any] = {
        "protocol_A_orcb_definition": (
            "In Protocol A ([tr:mid]->[mid:T]), no clean pre-injection prefix exists; OrCB filters "
            "out contaminated windows from X_tr using unobserved labels y_tr and uniformly resamples "
            "up to min(2048, |clean_idx|) clean windows (thus combining contamination removal with "
            "clean-pool resampling). R3 evaluates OrCB under the same X_tr-fitted scaler (SameSc)."
        ),
        "protocol_B_orcb_definition": (
            "In Protocol B ([0:tr]->[tr:T]), OrCB@20% restores the exact pre-injection clean bank "
            "X_tr_clean at identical ref_ids (zero pool shrinkage). On scaler-free R1 (CleanEnc) and "
            "R2, OrCB@20% == Clean(0%) identically; on R3, OrCB@20% evaluates X_tr_clean under the "
            "dirty-prefix scaler (DirtySc_CleanFull), so OrCB@20% - Clean(0%) is 100% pure dirty-prefix "
            "scaler refitting on the full clean bank."
        ),
        "r3m_exact_2x2_and_sub_telescoping": {},
    }

    for proto in ("event_split", "cross_series"):
        df = pd.read_csv(REPO_ROOT / f"results/stage4_closure/stage45_patch/a1_exact_r3m_2x2_{proto}.csv")
        g = df.groupby(["file", "morph"], as_index=False).mean(numeric_only=True)
        p_out = {}
        for mk in MORPHS:
            sub = g[g["morph"] == mk]
            c_cf = float(sub["CleanSc_CleanFull_AP"].mean())
            d_cf = float(sub["DirtySc_CleanFull_AP"].mean())
            c_cs = float(sub["CleanSc_CleanSub_AP"].mean())
            has_dcs = "DirtySc_CleanSub_AP" in sub.columns
            d_cs = float(sub["DirtySc_CleanSub_AP"].mean()) if has_dcs else None
            c_db = float(sub["CleanSc_DirtyBank_AP"].mean())
            d_db = float(sub["DirtySc_DirtyBank_AP"].mean())

            orcb_shift_exact = d_cf - c_cf
            pool_under_clean = c_cs - c_cf
            bank_loss_clean_sc = c_db - c_cf
            bank_loss_dirty_sc = d_db - d_cf
            scaler_x_bank_inter = bank_loss_dirty_sc - bank_loss_clean_sc

            sub_decomp: dict[str, Any] = {
                "pool_shrinkage_under_CleanSc": round(pool_under_clean, 4),
            }
            if d_cs is not None:
                scaler_on_sub = d_cs - c_cs
                pool_under_dirty = d_cs - d_cf
                sub_decomp.update({
                    "DirtySc_CleanSub_minus_CleanSc_CleanFull": round(d_cs - c_cf, 4),
                    "scaler_refit_on_CleanSub": round(scaler_on_sub, 4),
                    "sum_check_residual": round((pool_under_clean + scaler_on_sub) - (d_cs - c_cf), 10),
                    "pool_shrinkage_under_DirtySc": round(pool_under_dirty, 4),
                    "scaler_x_pool_interaction": round(pool_under_dirty - pool_under_clean, 4),
                })

            p_out[mk] = {
                "n_files": int(len(sub)),
                "cells_AP": {
                    "CleanSc_CleanFull": round(c_cf, 4),
                    "DirtySc_CleanFull_Table5_OrCB20": round(d_cf, 4),
                    "CleanSc_CleanSub": round(c_cs, 4),
                    **({"DirtySc_CleanSub": round(d_cs, 4)} if d_cs is not None else {}),
                    "CleanSc_DirtyBank": round(c_db, 4),
                    "DirtySc_DirtyBank_Table5_Dirty20": round(d_db, 4),
                },
                "table5_orcb20_minus_clean0_pure_scaler_refit": round(orcb_shift_exact, 4),
                "counterfactual_sub_decomp": sub_decomp,
                "scaler_x_bank_decomp": {
                    "total_dirty20_minus_clean0": round(d_db - c_cf, 4),
                    "pure_dirty_scaler_on_CleanFull": round(orcb_shift_exact, 4),
                    "bank_loss_under_CleanSc": round(bank_loss_clean_sc, 4),
                    "bank_loss_under_DirtySc_Table5": round(bank_loss_dirty_sc, 4),
                    "scaler_x_bank_interaction": round(scaler_x_bank_inter, 4),
                    "total_sum_check_residual": round((orcb_shift_exact + bank_loss_dirty_sc) - (d_db - c_cf), 10),
                },
            }
        out["r3m_exact_2x2_and_sub_telescoping"][proto] = p_out
    return out


# ==============================================================================
# Task 5: EventSplit-M (n=113) Unique-Hash Equal-Weighted Robustness
# ==============================================================================
def audit_task5_eventsplit_m_unique_hash(manifest: dict[str, Any]) -> dict[str, Any]:
    sha_map = {r["file"]: r["sha256"] for r in manifest["splits"]["M_Eva"]}
    src_map = {r["file"]: r["source_group"] for r in manifest["splits"]["M_Eva"]}
    out: dict[str, Any] = {
        "aggregation_order": (
            "1) Average each file over seeds {2027, 2028, 2029}; "
            "2) Average files sharing an identical SHA-256 content hash so each unique hash has weight 1; "
            "3) Apply unified 10,000-resample source-cluster bootstrap (seed=2027) preserving source_group."
        ),
        "backbones": {},
        "r1_encoder_2x2_unique_hash": {},
    }

    for bk in ("R1_PaAno", "R2_Chronos2", "R3_RawRobust"):
        df = _load_protoB_file_df("event_split", bk, "M_Eva", dedup_keep=None, src_map=src_map)
        # Step 1: per-file 3-seed mean
        pf = df.groupby(["file", "source_group", "morph"], as_index=False).mean(numeric_only=True)
        pf["sha256"] = pf["file"].map(sha_map)
        # Step 2: per-unique-hash mean
        uh = pf.groupby(["sha256", "source_group", "morph"], as_index=False).mean(numeric_only=True)

        bk_res = {
            "n_files": int(pf["file"].nunique()),
            "n_unique_hashes": int(uh["sha256"].nunique()),
            "n_sources": int(uh["source_group"].nunique()),
            "morphs": {},
        }
        for mk in MORPHS:
            sub_f = pf[pf["morph"] == mk]
            sub_u = uh[uh["morph"] == mk]
            grps_u = sub_u["source_group"].tolist()
            # Same-run std vs iqr for R1/R3 uses a3_std20_AP if present
            std20_col = "a3_std20_AP" if "a3_std20_AP" in sub_u.columns else "m3b_std20_AP"
            d20_for_iqr = "a3_dirty20_AP" if "a3_dirty20_AP" in sub_u.columns else "dirty20_AP"

            bk_res["morphs"][mk] = {
                "file_weighted": {
                    "dirty0_AP": round(float(sub_f["dirty0_AP"].mean()), 2),
                    "dirty20_AP": round(float(sub_f["dirty20_AP"].mean()), 2),
                    "bank_loss_AP": round(float((sub_f["dirty20_AP"] - sub_f["orcb20_AP"]).mean()), 2),
                    "m3a_d20_AP": round(float((sub_f["m3a20_AP"] - sub_f["dirty20_AP"]).mean()), 2),
                    "m3b_std_d20_AP": round(float((sub_f["m3b_std20_AP"] - sub_f["dirty20_AP"]).mean()), 2),
                    "m3b_iqr_d20_AP": round(float((sub_f["m3b_iqr20_AP"] - sub_f[d20_for_iqr]).mean()), 2),
                },
                "unique_hash_weighted": {
                    "dirty0_AP": round(float(sub_u["dirty0_AP"].mean()), 2),
                    "dirty20_AP": round(float(sub_u["dirty20_AP"].mean()), 2),
                    "bank_loss_AP": cluster_boot_ci_and_p((sub_u["dirty20_AP"] - sub_u["orcb20_AP"]).to_numpy(), grps_u, n_boot=10000, seed=2027),
                    "m3a_d20_AP": cluster_boot_ci_and_p((sub_u["m3a20_AP"] - sub_u["dirty20_AP"]).to_numpy(), grps_u, n_boot=10000, seed=2027),
                    "m3b_std_d20_AP": cluster_boot_ci_and_p((sub_u["m3b_std20_AP"] - sub_u["dirty20_AP"]).to_numpy(), grps_u, n_boot=10000, seed=2027),
                    "m3b_iqr_d20_AP": cluster_boot_ci_and_p((sub_u["m3b_iqr20_AP"] - sub_u[d20_for_iqr]).to_numpy(), grps_u, n_boot=10000, seed=2027),
                    "std_minus_iqr_AP": cluster_boot_ci_and_p((sub_u[std20_col] - sub_u["m3b_iqr20_AP"]).to_numpy(), grps_u, n_boot=10000, seed=2027),
                },
            }
        out["backbones"][bk] = bk_res

    # R1 Encoder x Bank 2x2 unique-hash decomposition on EventSplit-M
    imm = pd.read_csv(REPO_ROOT / "results/leakfree_protoB_event_split/r1_paano/M_Eva_encoder_immunity_r20_allseeds.csv")
    sc_i = 100.0 if float(imm["cleanEnc_oracle_cb_AP"].max()) <= 1.5 else 1.0
    for c in [c for c in imm.columns if c.endswith("_AP") or c.endswith("_VUS")]:
        imm[c] = imm[c].astype(float) * sc_i
    imm_pf = imm.groupby(["file", "source_group", "morph"], as_index=False).mean(numeric_only=True)
    imm_pf["sha256"] = imm_pf["file"].map(sha_map)
    imm_uh = imm_pf.groupby(["sha256", "source_group", "morph"], as_index=False).mean(numeric_only=True)
    for mk in MORPHS:
        sub_u = imm_uh[imm_uh["morph"] == mk]
        grps_u = sub_u["source_group"].tolist()
        ex_u = sub_u[sub_u["source_group"] == "Exathlon"]
        nonex_u = sub_u[sub_u["source_group"] != "Exathlon"]
        out["r1_encoder_2x2_unique_hash"][mk] = {
            "n_unique_hashes": int(len(sub_u)),
            "n_exathlon_unique_hashes": int(len(ex_u)),
            "CC": round(float(sub_u["cleanEnc_oracle_cb_AP"].mean()), 2),
            "CD": round(float(sub_u["cleanEnc_dirty_3nn_AP"].mean()), 2),
            "DC": round(float(sub_u["dirtyEnc_oracle_cb_AP"].mean()), 2),
            "DD": round(float(sub_u["dirtyEnc_dirty_3nn_AP"].mean()), 2),
            "dEnc_DC_minus_CC": cluster_boot_ci_and_p((sub_u["dirtyEnc_oracle_cb_AP"] - sub_u["cleanEnc_oracle_cb_AP"]).to_numpy(), grps_u, n_boot=10000, seed=2027),
            "dEnc_DD_minus_CD": cluster_boot_ci_and_p((sub_u["dirtyEnc_dirty_3nn_AP"] - sub_u["cleanEnc_dirty_3nn_AP"]).to_numpy(), grps_u, n_boot=10000, seed=2027),
            "dEnc_3bstd_Dirty_minus_Clean": cluster_boot_ci_and_p((sub_u["dirtyEnc_p3b_B8_m3_mad25_AP"] - sub_u["cleanEnc_p3b_B8_m3_mad25_AP"]).to_numpy(), grps_u, n_boot=10000, seed=2027),
            "exathlon_10hash_DC_minus_CC": round(float((ex_u["dirtyEnc_oracle_cb_AP"] - ex_u["cleanEnc_oracle_cb_AP"]).mean()), 2),
            "exathlon_10hash_DD_minus_CD": round(float((ex_u["dirtyEnc_dirty_3nn_AP"] - ex_u["cleanEnc_dirty_3nn_AP"]).mean()), 2),
            "exathlon_10hash_3bstd_shift": round(float((ex_u["dirtyEnc_p3b_B8_m3_mad25_AP"] - ex_u["cleanEnc_p3b_B8_m3_mad25_AP"]).mean()), 2),
            "non_exathlon_DC_minus_CC": round(float((nonex_u["dirtyEnc_oracle_cb_AP"] - nonex_u["cleanEnc_oracle_cb_AP"]).mean()), 2),
        }
    return out


# ==============================================================================
# Task 6: Locked-Suffix +-50 Clipping Stratification & 3-Exathlon Peer-Hash Audit
# ==============================================================================
def audit_task6_clipping_and_exathlon_pool(
    manifest: dict[str, Any], prev_t6: dict[str, Any] | None, force_skip_raw: bool = False
) -> dict[str, Any]:
    raw_ok = (not force_skip_raw) and _raw_csvs_available(manifest)
    dedup = json.loads(DEDUP_JSON.read_text())

    if not raw_ok:
        if prev_t6 and prev_t6.get("available"):
            return prev_t6
        return {"available": False}

    from run_leakfree_protoB import get_event_spans, load_series_csv, stable_file_hash
    from task3_r3_protoA_and_scalers import fit_scaler
    from stage4_exp_A1_leakage_isolation import (
        get_strict_intersection_records,
        inject_with_locked_schedule,
        sample_burst_schedule,
    )

    # 1. Replay exact A1 CrossSeries donor pool WITH & WITHOUT ±50 clipping (byte-identical RNG!)
    clip_records = []
    target_clip_stats: dict[tuple[str, str], dict[str, Any]] = {}

    for sp in ("U_Eva", "M_Eva"):
        recs, _ = get_strict_intersection_records(sp)
        # Exact same hash-unique donor pool ordering as stage4_exp_A1_leakage_isolation.build_dedup_donor_pool
        pool_raw: dict[tuple[str, int], list[tuple[str, str, list[np.ndarray]]]] = defaultdict(list)
        seen_hashes: set[str] = set()
        for rec in manifest["splits"][sp]:
            tr = int(rec["nominal_tr_index"])
            if tr < 500:
                continue
            p = resolve_csv_path(rec)
            fsha = hashlib.sha256(p.read_bytes()).hexdigest()
            if fsha in seen_hashes:
                continue
            raw, labels = load_series_csv(p)
            y_tr, y_ev = labels[:tr], labels[tr:]
            if int(y_tr.sum()) != 0 or len(y_ev) < 128 or int(y_ev.sum()) == 0 or int(y_ev.sum()) == len(y_ev):
                continue
            X_tr, X_ev = raw[:tr], raw[tr:]
            loc_j, sc_j = fit_scaler(X_tr, "HighBreakdown")
            spans = get_event_spans(y_ev)
            z_unclipped = [(X_ev[s:e] - loc_j) / sc_j for s, e in spans]
            if z_unclipped:
                seen_hashes.add(fsha)
                pool_raw[(rec["source_group"], int(rec["channels"]))].append((rec["file"], fsha, z_unclipped))

        # Replay exact A1 RNG for every (target, seed, morph)
        for rec in recs:
            fn = rec["file"]
            tr = int(rec["nominal_tr_index"])
            p = resolve_csv_path(rec)
            tsha = hashlib.sha256(p.read_bytes()).hexdigest()
            raw, labels = load_series_csv(p)
            T, C = raw.shape
            X_tr_clean = raw[:tr]
            L_tr = len(X_tr_clean)
            loc_i, sc_i = fit_scaler(X_tr_clean, "HighBreakdown")
            fhash = stable_file_hash(fn)

            cands = [(df_n, df_sha, zsegs) for (df_n, df_sha, zsegs) in pool_raw.get((rec["source_group"], int(C)), []) if df_n != fn and df_sha != tsha]
            cs_donors_uncl = [loc_i + zs * sc_i for _, _, zsegs in cands for zs in zsegs]
            cs_donors_cl = [loc_i + np.clip(zs, -50.0, 50.0) * sc_i for _, _, zsegs in cands for zs in zsegs]
            pool_has_clip = any(bool(np.any(np.abs(zs) > 50.0)) for _, _, zsegs in cands for zs in zsegs)

            ever_clipped = False
            max_frac = 0.0
            for sd in SEEDS:
                for m_idx, morph in enumerate(MORPHS):
                    rng_pos = np.random.default_rng(sd * 100003 + fhash + m_idx * 97 + 11)
                    slots = sample_burst_schedule(L_tr, 0.20, morph, rng_pos)
                    # Exact wave RNG seed for CrossSeries (d_idx=2) in stage4_exp_A1_leakage_isolation.py:342
                    wav_seed = sd * 100003 + fhash + m_idx * 97 + 700 + 2
                    X_uncl, y_d = inject_with_locked_schedule(X_tr_clean, cs_donors_uncl, slots, np.random.default_rng(wav_seed))
                    X_cl, _ = inject_with_locked_schedule(X_tr_clean, cs_donors_cl, slots, np.random.default_rng(wav_seed))
                    diff_mask = np.abs(X_uncl - X_cl) > 1e-10
                    inj_mask = y_d > 0
                    inj_elems = int(inj_mask.sum()) * int(C)
                    cell_clipped_elems = int(diff_mask[inj_mask].sum()) if inj_elems > 0 else 0
                    cell_clipped_steps = int(diff_mask[inj_mask].any(axis=1).sum()) if inj_elems > 0 else 0
                    frac = float(cell_clipped_elems / max(1, inj_elems))
                    step_frac = float(cell_clipped_steps / max(1, int(inj_mask.sum())))
                    is_cl = cell_clipped_elems > 0
                    if is_cl:
                        ever_clipped = True
                    max_frac = max(max_frac, frac)
                    clip_records.append({
                        "split": sp, "file": fn, "source_group": rec["source_group"],
                        "seed": sd, "morph": morph,
                        "cell_clipped": int(is_cl),
                        "cell_clipped_elem_frac": frac,
                        "cell_clipped_step_frac": step_frac,
                    })
            target_clip_stats[(sp, fn)] = {
                "ever_clipped": int(ever_clipped),
                "pool_has_clipped": int(pool_has_clip),
                "max_clipped_elem_frac": round(max_frac, 6),
            }

    df_clip = pd.DataFrame(clip_records)
    df_a1 = pd.read_csv(REPO_ROOT / "results/stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv")

    # Pivot A1 to paired ES vs CS per (backbone, split, file, seed, morph)
    es = df_a1[df_a1["donor_mode"] == "EventSplit_SameSuffix"]
    cs = df_a1[df_a1["donor_mode"] == "CrossSeries_Dedup_SameSuffix"]
    paired = es.merge(cs, on=["backbone", "split", "file", "source_group", "seed", "morph"], suffixes=("_es", "_cs"))
    paired = paired.merge(df_clip, on=["split", "file", "source_group", "seed", "morph"], how="left")
    paired["ever_clipped"] = paired.apply(lambda r: target_clip_stats[(r["split"], r["file"])]["ever_clipped"], axis=1)
    paired["delta_prov_AP"] = paired["dirty20_AP_cs"] - paired["dirty20_AP_es"]
    paired["hit_delta_pct"] = paired["hit_rate_pct_es"] - paired["hit_rate_pct_cs"]

    # Stratify by target-level ever_clipped vs never_clipped (and cell-level)
    strat_target: dict[str, Any] = {}
    strat_summary_counts = {
        "target_level": {
            "unclipped_pos_cells": 0, "unclipped_ci95_gt0": 0,
            "clipped_pos_cells": 0, "clipped_ci95_gt0": 0,
            "unclipped_hit_pos": 0, "clipped_hit_pos": 0,
        }
    }
    for sp in ("U_Eva", "M_Eva"):
        for bb in ("r1_paano", "r2_chronos2", "r3_raw"):
            for mk in MORPHS:
                sub = paired[(paired["split"] == sp) & (paired["backbone"] == bb) & (paired["morph"] == mk)]
                pf = sub.groupby(["file", "source_group", "ever_clipped"], as_index=False).mean(numeric_only=True)
                cell_key = f"{bb}__{sp}__{mk}"
                strat_target[cell_key] = {}
                for lbl, flag in [("unclipped_targets", 0), ("clipped_targets", 1)]:
                    s_g = pf[pf["ever_clipped"] == flag]
                    grps = s_g["source_group"].tolist()
                    dp = cluster_boot_ci_and_p(s_g["delta_prov_AP"].to_numpy(), grps, n_boot=10000, seed=2027)
                    hd = cluster_boot_ci_and_p(s_g["hit_delta_pct"].to_numpy(), grps, n_boot=10000, seed=2027)
                    strat_target[cell_key][lbl] = {
                        "n_targets": int(len(s_g)),
                        "n_sources": int(s_g["source_group"].nunique()),
                        "delta_prov_AP": dp,
                        "hit_rate_delta_es_minus_cs": hd,
                    }
                    if lbl == "unclipped_targets":
                        if dp["mean_raw"] > 0:
                            strat_summary_counts["target_level"]["unclipped_pos_cells"] += 1
                        if dp["ci_sig"] and dp["mean_raw"] > 0:
                            strat_summary_counts["target_level"]["unclipped_ci95_gt0"] += 1
                        if hd["mean_raw"] > 0:
                            strat_summary_counts["target_level"]["unclipped_hit_pos"] += 1
                    else:
                        if dp["mean_raw"] > 0:
                            strat_summary_counts["target_level"]["clipped_pos_cells"] += 1
                        if dp["ci_sig"] and dp["mean_raw"] > 0:
                            strat_summary_counts["target_level"]["clipped_ci95_gt0"] += 1
                        if hd["mean_raw"] > 0:
                            strat_summary_counts["target_level"]["clipped_hit_pos"] += 1

    # Severity statistics of clipped donor elements
    sev = {}
    for sp in ("U_Eva", "M_Eva"):
        sc_sp = df_clip[df_clip["split"] == sp]
        cl_only = sc_sp[sc_sp["cell_clipped"] == 1]
        t_flags = [v["ever_clipped"] for (s, _), v in target_clip_stats.items() if s == sp]
        p_flags = [v["pool_has_clipped"] for (s, _), v in target_clip_stats.items() if s == sp]
        sev[sp] = {
            "n_targets_total": len(t_flags),
            "n_targets_ever_clipped": int(sum(t_flags)),
            "n_targets_never_clipped": int(len(t_flags) - sum(t_flags)),
            "n_targets_pool_has_clipped": int(sum(p_flags)),
            "n_cells_total": int(len(sc_sp)),
            "n_cells_clipped": int(len(cl_only)),
            "clipped_cells_med_elem_pct": round(float(cl_only["cell_clipped_elem_frac"].median() * 100.0), 3) if len(cl_only) else 0.0,
            "clipped_cells_mean_elem_pct": round(float(cl_only["cell_clipped_elem_frac"].mean() * 100.0), 3) if len(cl_only) else 0.0,
            "clipped_cells_p90_elem_pct": round(float(np.percentile(cl_only["cell_clipped_elem_frac"], 90) * 100.0), 3) if len(cl_only) else 0.0,
            "clipped_cells_med_step_pct": round(float(cl_only["cell_clipped_step_frac"].median() * 100.0), 3) if len(cl_only) else 0.0,
            "clipped_cells_mean_step_pct": round(float(cl_only["cell_clipped_step_frac"].mean() * 100.0), 3) if len(cl_only) else 0.0,
        }

    # 2. Audit the 3 remaining Exathlon targets in B_CrossSeries_Dedup (M_Eva 131)
    keep_m131 = set(dedup["M_Eva_keep_131"])
    ex_m_all = [r for r in manifest["splits"]["M_Eva"] if r["source_group"] == "Exathlon"]
    ex_m_valid_pool = []
    for r in ex_m_all:
        tr = int(r["nominal_tr_index"])
        if tr < 500:
            continue
        raw, labels = load_series_csv(resolve_csv_path(r))
        y_tr, y_ev = labels[:tr], labels[tr:]
        if int(y_tr.sum()) == 0 and len(y_ev) >= 128 and 0 < int(y_ev.sum()) < len(y_ev):
            ex_m_valid_pool.append(r)
    rem_3 = [r for r in ex_m_valid_pool if r["file"] in keep_m131]
    ex_audit = []
    for tgt in rem_3:
        peers = [r for r in ex_m_valid_pool if r["file"] != tgt["file"] and int(r["channels"]) == int(tgt["channels"])]
        peer_hashes = [r["sha256"] for r in peers]
        n_match_target = sum(1 for h in peer_hashes if h == tgt["sha256"])
        n_unique_peer_hashes = len(set(peer_hashes))
        ex_audit.append({
            "target_file": tgt["file"],
            "target_sha256_prefix": tgt["sha256"][:12],
            "channels": int(tgt["channels"]),
            "n_peer_files_in_pool": len(peers),
            "n_unique_peer_hashes": n_unique_peer_hashes,
            "n_peers_matching_target_sha256": n_match_target,
            "n_redundant_peer_vs_peer_files": len(peers) - n_unique_peer_hashes,
        })

    return {
        "available": True,
        "clipping_severity": sev,
        "summary_counts": strat_summary_counts,
        "target_level_stratification": strat_target,
        "remaining_3_exathlon_targets_pool_audit": ex_audit,
    }


# ==============================================================================
# Task 7: Clean Cost (Delta_0) vs Contamination Gain (Delta_20) -> G_20 = Delta_20 - Delta_0
# ==============================================================================
def audit_task7_clean_cost_vs_g20(manifest: dict[str, Any]) -> dict[str, Any]:
    dedup = json.loads(DEDUP_JSON.read_text())
    src_maps = {sp: {r["file"]: r["source_group"] for r in manifest["splits"][sp]} for sp in ("U_Eva", "M_Eva")}
    out: dict[str, Any] = {"protocols": {}, "summary": {}}

    for proto in ("event_split", "cross_series"):
        p_rows: dict[str, Any] = {}
        counts = {
            m: {
                "n_g20_gt0_pt": 0, "n_g20_ci_gt0": 0,
                "n_d20_lt0_pt": 0, "n_d0_lt0_and_g20_gt0_still_d20_lt0": 0,
                "n_d0_gt0_flipped_to_d20_lt0": 0,
                "n_abs_ap_20_gt_0": 0,
                "g20_min": 1e9, "g20_max": -1e9,
            }
            for m in ("m3a", "m3b_std", "m3b_iqr")
        }
        for bk in ("R1_PaAno", "R2_Chronos2", "R3_RawRobust"):
            for sp in ("U_Eva", "M_Eva"):
                keep = set(dedup["U_Eva_keep_290" if sp == "U_Eva" else "M_Eva_keep_131"]) if proto == "cross_series" else None
                df = _load_protoB_file_df(proto, bk, sp, keep, src_map=src_maps[sp])
                pf = df.groupby(["file", "source_group", "morph"], as_index=False).mean(numeric_only=True)
                for mk in MORPHS:
                    sub = pf[pf["morph"] == mk]
                    grps = sub["source_group"].tolist()
                    row_key = f"{bk}__{sp}__{mk}"
                    p_rows[row_key] = {}
                    for m_tag, c0, c20, d0_c, d20_c in [
                        ("m3a", "m3a0_AP", "m3a20_AP", "dirty0_AP", "dirty20_AP"),
                        ("m3b_std", "m3b_std0_AP", "m3b_std20_AP", "dirty0_AP", "dirty20_AP"),
                        (
                            "m3b_iqr", "m3b_iqr0_AP", "m3b_iqr20_AP",
                            "a3_dirty0_AP" if "a3_dirty0_AP" in sub.columns else "dirty0_AP",
                            "a3_dirty20_AP" if "a3_dirty20_AP" in sub.columns else "dirty20_AP",
                        ),
                    ]:
                        d0_arr = (sub[c0] - sub[d0_c]).to_numpy(dtype=np.float64)
                        d20_arr = (sub[c20] - sub[d20_c]).to_numpy(dtype=np.float64)
                        g20_arr = d20_arr - d0_arr
                        abs_chg_m = (sub[c20] - sub[c0]).to_numpy(dtype=np.float64)
                        abs_chg_d = (sub[d20_c] - sub[d0_c]).to_numpy(dtype=np.float64)

                        ci_d0 = cluster_boot_ci_and_p(d0_arr, grps, n_boot=10000, seed=2027)
                        ci_d20 = cluster_boot_ci_and_p(d20_arr, grps, n_boot=10000, seed=2027)
                        ci_g20 = cluster_boot_ci_and_p(g20_arr, grps, n_boot=10000, seed=2027)
                        p_rows[row_key][m_tag] = {
                            "delta_0_AP": ci_d0,
                            "delta_20_AP": ci_d20,
                            "G20_AP": ci_g20,
                            "abs_method_20_minus_0_AP": round(float(abs_chg_m.mean()), 2),
                            "abs_dirty_20_minus_0_AP": round(float(abs_chg_d.mean()), 2),
                        }
                        ct = counts[m_tag]
                        g_mu = ci_g20["mean_raw"]
                        d0_mu = ci_d0["mean_raw"]
                        d20_mu = ci_d20["mean_raw"]
                        ct["g20_min"] = min(ct["g20_min"], round(g_mu, 2))
                        ct["g20_max"] = max(ct["g20_max"], round(g_mu, 2))
                        if g_mu > 0:
                            ct["n_g20_gt0_pt"] += 1
                        if ci_g20["ci_sig"] and g_mu > 0:
                            ct["n_g20_ci_gt0"] += 1
                        if d20_mu < 0:
                            ct["n_d20_lt0_pt"] += 1
                            if d0_mu < 0 and g_mu > 0:
                                ct["n_d0_lt0_and_g20_gt0_still_d20_lt0"] += 1
                            if d0_mu > 0:
                                ct["n_d0_gt0_flipped_to_d20_lt0"] += 1
                        if float(abs_chg_m.mean()) > 0:
                            ct["n_abs_ap_20_gt_0"] += 1
        out["protocols"][proto] = p_rows
        out["summary"][proto] = counts
    return out


# ==============================================================================
# Task 9: Table 9 Scaler Comparisons Paired Cluster Bootstrap 95% CIs
# ==============================================================================
def audit_task9_scaler_cis() -> dict[str, Any]:
    df_t3 = pd.read_csv(REPO_ROOT / "results/task3_scaler_poisoning/M_Eva_scaler_poisoning_per_file.csv")
    df_a4 = pd.read_csv(REPO_ROOT / "results/stage4_closure/exp_A4_ablations/a4_1_type_routed_scaler_M144.csv")
    m = df_t3.merge(df_a4, on=["file", "source_group", "train_pos"], how="inner")
    assert len(m) == 144, f"Expected 144 merged scaler files, got {len(m)}"

    # Verify exact apple-to-apple pipeline parity on files where n_routed_discrete == 0
    unrouted = m[m["n_routed_discrete"] == 0]
    parity_max_diff = float(np.max(np.abs(unrouted["dirty_AP"] - unrouted["HighBreakdown_dirty_3nn_AP"])))

    rd = m["train_pos"].to_numpy() > 0
    cohorts = {
        "All_144": np.ones(len(m), dtype=bool),
        "RD_114": rd,
        "ZD_30": ~rd,
    }
    pairs = [
        ("RobustScaler_vs_PrefixRouted", "RobustScaler_sklearn_dirty_3nn_AP", "unsup_dirty_AP", "RobustScaler_sklearn_orcb_same_scaler_AP", "unsup_orcb_same_AP"),
        ("RobustScaler_vs_PlainHB", "RobustScaler_sklearn_dirty_3nn_AP", "HighBreakdown_dirty_3nn_AP", "RobustScaler_sklearn_orcb_same_scaler_AP", "HighBreakdown_orcb_same_scaler_AP"),
        ("OracleSchemaHB_vs_PlainHB", "dirty_AP", "HighBreakdown_dirty_3nn_AP", "orcb_same_AP", "HighBreakdown_orcb_same_scaler_AP"),
        ("RobustScaler_vs_OracleSchemaHB", "RobustScaler_sklearn_dirty_3nn_AP", "dirty_AP", "RobustScaler_sklearn_orcb_same_scaler_AP", "orcb_same_AP"),
    ]
    out: dict[str, Any] = {
        "pipeline_parity_check": {
            "n_unrouted_files": int(len(unrouted)),
            "max_abs_diff_dirty_AP_pp": round(parity_max_diff, 6),
            "shared_conditions": "144 M_Eva files, identical +-1e6 clip, identical ref_ids/clean_ids, 3-NN AP",
        },
        "cohorts": {},
    }
    for cname, mask in cohorts.items():
        sub = m.loc[mask]
        grps = sub["source_group"].tolist()
        src_counts = sub["source_group"].value_counts().to_dict()
        c_res: dict[str, Any] = {
            "n_files": int(len(sub)),
            "n_sources": int(sub["source_group"].nunique()),
            "source_counts": {k: int(v) for k, v in src_counts.items()},
            "dirty_AP_pairs": {},
            "orcb_same_AP_pairs": {},
        }
        p_dirty_raw: dict[str, float] = {}
        p_orcb_raw: dict[str, float] = {}
        for pname, da, db, oa, ob in pairs:
            r_d = cluster_boot_ci_and_p((sub[da] - sub[db]).to_numpy(dtype=np.float64), grps, n_boot=10000, seed=2027)
            r_o = cluster_boot_ci_and_p((sub[oa] - sub[ob]).to_numpy(dtype=np.float64), grps, n_boot=10000, seed=2027)
            c_res["dirty_AP_pairs"][pname] = r_d
            c_res["orcb_same_AP_pairs"][pname] = r_o
            p_dirty_raw[pname] = r_d["p_two_sided"]
            p_orcb_raw[pname] = r_o["p_two_sided"]
        p_dirty_h = holm_bonferroni(p_dirty_raw)
        p_orcb_h = holm_bonferroni(p_orcb_raw)
        for pname, *_ in pairs:
            c_res["dirty_AP_pairs"][pname]["p_holm4"] = round(float(p_dirty_h[pname]["p_holm"]), 4)
            c_res["orcb_same_AP_pairs"][pname]["p_holm4"] = round(float(p_orcb_h[pname]["p_holm"]), 4)
        out["cohorts"][cname] = c_res
    return out


# ==============================================================================
# Task 12: Exact Naive Self-Copy Collapse Exaggeration Ranges
# ==============================================================================
def audit_task12_naive_exaggeration() -> dict[str, Any]:
    df_a1 = pd.read_csv(REPO_ROOT / "results/stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv")
    nv = df_a1[df_a1["donor_mode"] == "Naive_SameSuffix"]
    es = df_a1[df_a1["donor_mode"] == "EventSplit_SameSuffix"]
    cs = df_a1[df_a1["donor_mode"] == "CrossSeries_Dedup_SameSuffix"]

    m_es = nv.merge(es, on=["backbone", "split", "file", "source_group", "seed", "morph"], suffixes=("_nv", "_es"))
    m_cs = nv.merge(cs, on=["backbone", "split", "file", "source_group", "seed", "morph"], suffixes=("_nv", "_cs"))
    m_es["exag_es"] = m_es["dirty20_AP_es"] - m_es["dirty20_AP_nv"]
    m_cs["exag_cs"] = m_cs["dirty20_AP_cs"] - m_cs["dirty20_AP_nv"]

    es_means = m_es.groupby(["backbone", "split", "morph"])["exag_es"].mean()
    cs_means = m_cs.groupby(["backbone", "split", "morph"])["exag_cs"].mean()

    return {
        "n_cells": int(len(es_means)),
        "naive_minus_eventsplit_collapse_exag_min_pp": round(float(es_means.min()), 2),
        "naive_minus_eventsplit_collapse_exag_max_pp": round(float(es_means.max()), 2),
        "naive_minus_crossdedup_collapse_exag_min_pp": round(float(cs_means.min()), 2),
        "naive_minus_crossdedup_collapse_exag_max_pp": round(float(cs_means.max()), 2),
        "es_per_cell": {f"{k[0]}__{k[1]}__{k[2]}": round(float(v), 2) for k, v in es_means.items()},
        "cs_per_cell": {f"{k[0]}__{k[1]}__{k[2]}": round(float(v), 2) for k, v in cs_means.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 13 Scientific Enhancement Audits (Tasks 3, 4, 5, 6, 7, 9, 12).")
    ap.add_argument("--skip-raw", action="store_true", help="Reuse frozen raw-CSV Task 3 query audit & Task 6 clipping replay (used in --quick).")
    args = ap.parse_args()
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    prev = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}

    import time as _time
    t_s = _time.monotonic()
    t3 = audit_task3_b1_shortage(manifest, prev.get("task3_b1_shortage"), force_skip_raw=args.skip_raw)
    print(f"[stage13] Task 3 done ({_time.monotonic()-t_s:.1f}s)", flush=True)
    t4 = audit_task4_orcb_and_scaler_bank()
    print(f"[stage13] Task 4 done ({_time.monotonic()-t_s:.1f}s)", flush=True)
    t5 = audit_task5_eventsplit_m_unique_hash(manifest)
    print(f"[stage13] Task 5 done ({_time.monotonic()-t_s:.1f}s)", flush=True)
    t6 = audit_task6_clipping_and_exathlon_pool(manifest, prev.get("task6_clipping_and_exathlon_pool"), force_skip_raw=args.skip_raw)
    print(f"[stage13] Task 6 done ({_time.monotonic()-t_s:.1f}s)", flush=True)
    t7 = audit_task7_clean_cost_vs_g20(manifest)
    print(f"[stage13] Task 7 done ({_time.monotonic()-t_s:.1f}s)", flush=True)
    t9 = audit_task9_scaler_cis()
    print(f"[stage13] Task 9 done ({_time.monotonic()-t_s:.1f}s)", flush=True)
    t12 = audit_task12_naive_exaggeration()
    print(f"[stage13] Task 12 done ({_time.monotonic()-t_s:.1f}s)", flush=True)

    res = {
        "task3_b1_shortage": t3,
        "task4_orcb_and_scaler_bank": t4,
        "task5_eventsplit_m_unique_hash": t5,
        "task6_clipping_and_exathlon_pool": t6,
        "task7_clean_cost_vs_g20": t7,
        "task9_scaler_cis": t9,
        "task12_naive_exaggeration": t12,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"[STAGE 13 SCIENTIFIC AUDITS SAVED] {OUT_JSON}")

    # Compact console digest
    print("\n=== TASK 3: B1 SHORT-HISTORY AUDIT ===")
    for sp, d in res["task3_b1_shortage"]["capacity_by_split"].items():
        print(f"  {sp}: n={d['n_files']}, <480(imp3)={d['n_impossible_3_events_Ltr_lt_480']}, <864(imp5)={d['n_impossible_5_events_Ltr_lt_864']}, <1628(not_guar5)={d['n_not_guaranteed_5_events_Ltr_lt_1628']}, q_audit={d['query_level_audit']}")
    for tag, sr in res["task3_b1_shortage"]["subset_reaggregation"].items():
        print(f"  Subset {tag}:")
        for tk in ("R2_Chronos2_U_Eva", "R2_Chronos2_M_Eva", "R3_RawRobust_M_Eva"):
            x = sr[tk]
            pbt = x["primary_vs_best_trad_AP"]
            print(f"    {tk}: n={x['n_files']} (-{x['n_excluded']}), primary_vs_bestTrad={pbt['mean']:+.2f} [{pbt['ci_lo']:+.2f},{pbt['ci_hi']:+.2f}] p={pbt['p_two_sided']:.4f}")

    print("\n=== TASK 5: EVENTSPLIT-M UNIQUE-HASH SUMMARY ===")
    for bk, d in res["task5_eventsplit_m_unique_hash"]["backbones"].items():
        print(f"  {bk} ({d['n_files']} files -> {d['n_unique_hashes']} unique hashes):")
        for mk in MORPHS:
            fw = d["morphs"][mk]["file_weighted"]
            uh = d["morphs"][mk]["unique_hash_weighted"]
            print(f"    {mk}: BL {fw['bank_loss_AP']:+.2f}->{uh['bank_loss_AP']['mean']:+.2f} | 3a {fw['m3a_d20_AP']:+.2f}->{uh['m3a_d20_AP']['mean']:+.2f} [{uh['m3a_d20_AP']['ci_lo']:+.2f},{uh['m3a_d20_AP']['ci_hi']:+.2f}] | 3b {fw['m3b_std_d20_AP']:+.2f}->{uh['m3b_std_d20_AP']['mean']:+.2f} [{uh['m3b_std_d20_AP']['ci_lo']:+.2f},{uh['m3b_std_d20_AP']['ci_hi']:+.2f}] | std-iqr={uh['std_minus_iqr_AP']['mean']:+.2f}")

    print("\n=== TASK 6: CLIPPING STRATIFICATION & EXATHLON POOL ===")
    print("  Severity:", json.dumps(res["task6_clipping_and_exathlon_pool"].get("clipping_severity"), indent=2))
    print("  Counts:", json.dumps(res["task6_clipping_and_exathlon_pool"].get("summary_counts"), indent=2))
    print("  Exathlon 3 targets:", json.dumps(res["task6_clipping_and_exathlon_pool"].get("remaining_3_exathlon_targets_pool_audit"), indent=2))

    print("\n=== TASK 7: CLEAN COST vs G20 SUMMARY ===")
    print(json.dumps(res["task7_clean_cost_vs_g20"]["summary"], indent=2))

    print("\n=== TASK 9: TABLE 9 SCALER CIs ===")
    print("  Parity:", res["task9_scaler_cis"]["pipeline_parity_check"])
    for cn, cd in res["task9_scaler_cis"]["cohorts"].items():
        print(f"  {cn} (G={cd['n_sources']}):")
        for pn, pv in cd["orcb_same_AP_pairs"].items():
            dv = cd["dirty_AP_pairs"][pn]
            print(f"    {pn:32s}: Dirty {dv['mean']:+.2f} [{dv['ci_lo']:+.2f},{dv['ci_hi']:+.2f}] p={dv['p_two_sided']:.4f} (h4={dv['p_holm4']:.4f}) | OrCB {pv['mean']:+.2f} [{pv['ci_lo']:+.2f},{pv['ci_hi']:+.2f}] p={pv['p_two_sided']:.4f}")

    print("\n=== TASK 12: NAIVE COLLAPSE EXAGGERATION ===")
    t12 = res["task12_naive_exaggeration"]
    print(f"  vs ES: +{t12['naive_minus_eventsplit_collapse_exag_min_pp']:.2f} to +{t12['naive_minus_eventsplit_collapse_exag_max_pp']:.2f} pp")
    print(f"  vs CS: +{t12['naive_minus_crossdedup_collapse_exag_min_pp']:.2f} to +{t12['naive_minus_crossdedup_collapse_exag_max_pp']:.2f} pp")


if __name__ == "__main__":
    main()
