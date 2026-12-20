#!/usr/bin/env python3
"""
Stage 4 Part B: Zero-Compute Secondary Aggregations from Saved Per-File CSVs.

Produces results/stage4_closure/partB_aggregations/partB_summary.json + CSV tables:
  B1: Table 3 strengthened metrics across all 6 tracks (U=265/22 srcs, M=138/17 srcs):
        - Source-macro (equal-weight per source_group) mean AP & VUS-PR for all 14 methods
        - Full stratified tables: RD-only, Low(1-2), Mid(3-4), High(5-8), ZD-only
        - Fixed-single-method significance (Macro-3a, Macro-3b-std, Macro-3b-IQR vs best trad
          and vs dirty_3nn): 10,000-resample cluster Bootstrap 95% CIs, positive-source ratios,
          two-sided p-values, and Holm-Bonferroni corrected significance across 6 tracks
        - Unified R1 Protocol A OrFC vs OrCB sign convention:
          Delta(Enc) = AP(DirtyEnc, B_clean) - AP(CleanEnc, B_clean) = OrCB - OrFC
  B3: Table 6 2x2 Encoder x Bank decomposition + Leave-Exathlon-Out + U_Eva tail & CI
        + R1-U Zero-Dirty Stationary Periodic Top-5 diagnosis for Macro-3a (-5.90 pp)
  B4: Compact sensitivity summaries for (B, m, kappa, q_floor) across R1/R2/R3 and (W, R) on R3
"""
from __future__ import annotations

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
from tsbad_eval import cluster_bootstrap_ci, find_length_rank_official  # noqa: E402
from run_leakfree_protoB import load_series_csv  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "stage4_closure" / "partB_aggregations"
DEDUP_JSON = REPO_ROOT / "results" / "phase2_experiments" / "pre_stage3_closure" / "dedup_cross_series_cohorts.json"

TRACKS = [
    ("R1_PaAno_U_Eva", "U_Eva"),
    ("R1_PaAno_M_Eva", "M_Eva"),
    ("R2_Chronos2_U_Eva", "U_Eva"),
    ("R2_Chronos2_M_Eva", "M_Eva"),
    ("R3_RawRobust_U_Eva", "U_Eva"),
    ("R3_RawRobust_M_Eva", "M_Eva"),
]

METHODS_14 = [
    "dirty_3nn", "order_k10", "order_k20", "b1_w2_ev3nn", "b1_w2_ev5th",
    "b1_selftrim_w2_10", "b2_rank_median", "norma_feat", "softpatch_excl_lof",
    "order_k_known_rho", "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb",
]

BEST_TRAD_NONDIRTY = {
    "R1_PaAno_U_Eva": "b1_w2_ev5th",
    "R1_PaAno_M_Eva": "order_k10",
    "R2_Chronos2_U_Eva": "b1_w2_ev5th",
    "R2_Chronos2_M_Eva": "order_k20",
    "R3_RawRobust_U_Eva": "b1_w2_ev3nn",
    "R3_RawRobust_M_Eva": "b1_w2_ev5th",
}


def cluster_boot_ci_and_p(diffs: np.ndarray, groups: list[str], n_boot: int = 10000, seed: int = 2027) -> dict[str, Any]:
    """Paired cluster Bootstrap 95% CI, positive-source ratio, and two-sided empirical p-value."""
    arr = np.asarray(diffs, dtype=np.float64)
    g_arr = np.asarray(groups)
    uniq = sorted(set(groups))
    g_indices = [np.flatnonzero(g_arr == u) for u in uniq]
    G = len(uniq)
    pos_g = sum(1 for idxs in g_indices if float(arr[idxs].mean()) > 0.0)
    obs_mean = float(arr.mean())

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, G, size=G)
        vals = np.concatenate([arr[g_indices[p]] for p in pick])
        boot_means[b] = float(vals.mean())
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    # Two-sided bootstrap p-value (using percentile crossing of 0)
    p_le = (int(np.sum(boot_means <= 0.0)) + 1) / (n_boot + 1)
    p_ge = (int(np.sum(boot_means >= 0.0)) + 1) / (n_boot + 1)
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean": round(obs_mean, 2),
        "ci_lo": round(lo, 2),
        "ci_hi": round(hi, 2),
        "mean_raw": round(obs_mean, 6),
        "ci_lo_raw": round(lo, 6),
        "ci_hi_raw": round(hi, 6),
        "pos_sources": int(pos_g),
        "total_sources": int(G),
        "ci_sig": bool(lo > 0.0 or hi < 0.0),
        "p_two_sided": round(float(p_two), 5),
    }


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, dict[str, Any]]:
    items = sorted(p_map.items(), key=lambda x: x[1])
    m = len(items)
    adj_map: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adj_map[k] = {"p_raw": round(p, 5), "p_holm": round(running_max, 5), "sig_holm_005": bool(running_max < 0.05)}
    return adj_map


def run_b1_table3_strengthened() -> dict[str, Any]:
    # Load n_dirty_blocks per file from task1_r1_paano
    blk_map: dict[str, dict[str, int]] = {}
    for sp in ("U_Eva", "M_Eva"):
        r1 = pd.read_csv(REPO_ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv")
        blk_map[sp] = dict(zip(r1["file"], r1["n_dirty_blocks"].astype(int)))

    source_macro: dict[str, Any] = {}
    stratified: dict[str, Any] = {}
    orcb_vs_dirty_10k: dict[str, Any] = {}
    fixed_method_stats: dict[str, dict[str, Any]] = {m: {} for m in ("p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25")}
    fixed_method_vs_dirty: dict[str, dict[str, Any]] = {m: {} for m in ("p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25")}

    strat_csv_rows = []
    macro_csv_rows = []

    for tk, sp in TRACKS:
        df = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/pre_stage3_closure/table2_complete_{tk}.csv")
        # Normalize [0, 1] metrics to percentage points [0, 100]
        if float(df["dirty_3nn_AP"].max()) <= 1.5:
            for c in df.columns:
                if c.endswith("_AP") or c.endswith("_VUS"):
                    df[c] = df[c] * 100.0
        df["n_dirty_blocks"] = df["file"].map(blk_map[sp]).fillna(0).astype(int)

        # 1) Source-macro (equal-weight per source_group)
        grp_means = df.groupby("source_group").mean(numeric_only=True)
        source_macro[tk] = {"n_sources": int(len(grp_means)), "methods": {}}
        for m in METHODS_14:
            ap_sm = float(grp_means[f"{m}_AP"].mean())
            vus_sm = float(grp_means[f"{m}_VUS"].mean())
            source_macro[tk]["methods"][m] = {"AP": round(ap_sm, 2), "VUS": round(vus_sm, 2)}
            macro_csv_rows.append({"track": tk, "method": m, "source_macro_AP": round(ap_sm, 2), "source_macro_VUS": round(vus_sm, 2), "file_mean_AP": round(float(df[f"{m}_AP"].mean()), 2), "file_mean_VUS": round(float(df[f"{m}_VUS"].mean()), 2)})

        # 2) Stratified regimes: RD-only, Low(1-2), Mid(3-4), High(5-8), ZD-only
        regimes = {
            "All": df,
            "RD": df[df["train_pos"] > 0],
            "Low_1_2": df[(df["train_pos"] > 0) & (df["n_dirty_blocks"].isin([1, 2]))],
            "Mid_3_4": df[(df["train_pos"] > 0) & (df["n_dirty_blocks"].isin([3, 4]))],
            "High_5_8": df[(df["train_pos"] > 0) & (df["n_dirty_blocks"] >= 5)],
            "ZD": df[df["train_pos"] == 0],
        }
        stratified[tk] = {}
        for rname, sub in regimes.items():
            stratified[tk][rname] = {"n": int(len(sub)), "methods": {}}
            for m in METHODS_14:
                ap_v = float(sub[f"{m}_AP"].mean())
                vus_v = float(sub[f"{m}_VUS"].mean())
                stratified[tk][rname]["methods"][m] = {"AP": round(ap_v, 2), "VUS": round(vus_v, 2)}
                strat_csv_rows.append({"track": tk, "regime": rname, "n": int(len(sub)), "method": m, "AP": round(ap_v, 2), "VUS": round(vus_v, 2)})

        # 3) Unified 10,000-resample cluster bootstrap (seed=2027) for OrCB-Dirty and Fixed Method vs Best Trad / Dirty
        bt = BEST_TRAD_NONDIRTY[tk]
        groups = df["source_group"].tolist()
        orcb_vs_dirty_10k[tk] = {
            "AP": cluster_boot_ci_and_p((df["oracle_cb_AP"] - df["dirty_3nn_AP"]).to_numpy(), groups, n_boot=10000, seed=2027),
            "VUS": cluster_boot_ci_and_p((df["oracle_cb_VUS"] - df["dirty_3nn_VUS"]).to_numpy(), groups, n_boot=10000, seed=2027),
        }
        for m in ("p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25"):
            st_ap = cluster_boot_ci_and_p((df[f"{m}_AP"] - df[f"{bt}_AP"]).to_numpy(), groups, n_boot=10000, seed=2027)
            st_vus = cluster_boot_ci_and_p((df[f"{m}_VUS"] - df[f"{bt}_VUS"]).to_numpy(), groups, n_boot=10000, seed=2027)
            fixed_method_stats[m][tk] = {"ref": bt, "AP": st_ap, "VUS": st_vus}

            vd_ap = cluster_boot_ci_and_p((df[f"{m}_AP"] - df["dirty_3nn_AP"]).to_numpy(), groups, n_boot=10000, seed=2027)
            fixed_method_vs_dirty[m][tk] = {"ref": "dirty_3nn", "AP": vd_ap}

    # Holm-Bonferroni across 6 tracks for each fixed single method (and 18-way across 3x6)
    holm_vs_trad = {}
    p_all18_ap: dict[str, float] = {}
    p_all18_vus: dict[str, float] = {}
    for m in ("p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25"):
        p_ap = {tk: fixed_method_stats[m][tk]["AP"]["p_two_sided"] for tk, _ in TRACKS}
        p_vus = {tk: fixed_method_stats[m][tk]["VUS"]["p_two_sided"] for tk, _ in TRACKS}
        holm_vs_trad[m] = {"AP": holm_bonferroni(p_ap), "VUS": holm_bonferroni(p_vus)}
        for tk, _ in TRACKS:
            p_all18_ap[f"{tk}::{m}"] = p_ap[tk]
            p_all18_vus[f"{tk}::{m}"] = p_vus[tk]
    holm_18way = {"AP": holm_bonferroni(p_all18_ap), "VUS": holm_bonferroni(p_all18_vus)}

    # 4) R1 Protocol A OrFC vs OrCB with unified sign & 10,000-resample bootstrap
    orfc_unified = {}
    for sp in ("U_Eva", "M_Eva"):
        r1 = pd.read_csv(REPO_ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv")
        matched = set(pd.read_csv(REPO_ROOT / f"results/phase2_experiments/pre_stage3_closure/table2_complete_R1_PaAno_{sp}.csv")["file"])
        sub = r1[r1["file"].isin(matched)].reset_index(drop=True)
        # Note: imm_dirty_AP, imm_orcb_AP, imm_orfc_AP are stored in [0, 1] -> scale * 100
        d_enc = (sub["imm_orcb_AP"] - sub["imm_orfc_AP"]).to_numpy() * 100.0
        d_bnk = (sub["imm_orcb_AP"] - sub["imm_dirty_AP"]).to_numpy() * 100.0
        orfc_unified[sp] = {
            "n": int(len(sub)),
            "imm_dirty_AP": round(float(sub["imm_dirty_AP"].mean() * 100.0), 2),
            "imm_orcb_AP": round(float(sub["imm_orcb_AP"].mean() * 100.0), 2),
            "imm_orfc_AP": round(float(sub["imm_orfc_AP"].mean() * 100.0), 2),
            "delta_enc_DirtyEnc_minus_CleanEnc_ci": cluster_boot_ci_and_p(d_enc, sub["source_group"].tolist(), n_boot=10000, seed=2027),
            "delta_bank_OrCB_minus_Dirty_ci": cluster_boot_ci_and_p(d_bnk, sub["source_group"].tolist(), n_boot=10000, seed=2027),
        }

    pd.DataFrame(macro_csv_rows).to_csv(OUT_DIR / "b1_table3_source_macro_vs_file_mean.csv", index=False)
    pd.DataFrame(strat_csv_rows).to_csv(OUT_DIR / "b1_table3_stratified_all6tracks.csv", index=False)
    return {
        "source_macro": source_macro,
        "stratified": stratified,
        "orcb_vs_dirty_10k": orcb_vs_dirty_10k,
        "fixed_method_vs_best_trad": fixed_method_stats,
        "fixed_method_vs_dirty": fixed_method_vs_dirty,
        "holm_bonferroni_vs_best_trad": holm_vs_trad,
        "holm_bonferroni_18way_vs_best_trad": holm_18way,
        "r1_protoA_orfc_vs_orcb_unified_sign": orfc_unified,
    }


def run_b3_encoder_2x2_and_diagnostics() -> dict[str, Any]:
    dedup = json.loads(DEDUP_JSON.read_text())
    grid_2x2: dict[str, Any] = {}
    exathlon_split: dict[str, Any] = {}
    u_tail_audit: dict[str, Any] = {}

    for proto, path_tpl in [
        ("B_EventSplit", "results/leakfree_protoB_event_split/r1_paano/{sp}_encoder_immunity_r20_allseeds.csv"),
        ("B_CrossSeries_Dedup", "results/leakfree_protoB_cross_series/r1_paano/{sp}_encoder_immunity_r20_allseeds.csv"),
    ]:
        grid_2x2[proto] = {}
        for sp in ("U_Eva", "M_Eva"):
            df = pd.read_csv(REPO_ROOT / path_tpl.format(sp=sp))
            if proto == "B_CrossSeries_Dedup":
                keep_set = set(dedup["U_Eva_keep_290" if sp == "U_Eva" else "M_Eva_keep_131"])
                df = df[df["file"].isin(keep_set)].copy()

            # Check whether values are in [0,1] or [0,100]
            scale = 100.0 if float(df["cleanEnc_oracle_cb_AP"].max()) <= 1.5 else 1.0
            for c in df.columns:
                if c.endswith("_AP") or c.endswith("_VUS"):
                    df[c] = df[c] * scale

            grid_2x2[proto][sp] = {"n_files": int(df["file"].nunique()), "morphs": {}}
            for morph in ("M1_SingleLong", "M2_LocalOutbreak", "M3_HighFreqRecur"):
                sub = df[df["morph"] == morph]
                g = sub.groupby("seed").mean(numeric_only=True)
                cc = g["cleanEnc_oracle_cb_AP"]
                cd = g["cleanEnc_dirty_3nn_AP"]
                dc = g["dirtyEnc_oracle_cb_AP"]
                dd = g["dirtyEnc_dirty_3nn_AP"]
                d_enc = dc - cc
                d_bank_clean = cd - cc
                d_bank_dirty = dd - dc
                grid_2x2[proto][sp]["morphs"][morph] = {
                    "CleanEnc_CleanBank_AP": [round(float(cc.mean()), 2), round(float(cc.std(ddof=1)), 2)],
                    "CleanEnc_DirtyBank_AP": [round(float(cd.mean()), 2), round(float(cd.std(ddof=1)), 2)],
                    "DirtyEnc_CleanBank_AP": [round(float(dc.mean()), 2), round(float(dc.std(ddof=1)), 2)],
                    "DirtyEnc_DirtyBank_AP": [round(float(dd.mean()), 2), round(float(dd.std(ddof=1)), 2)],
                    "Delta_Enc_AP": [round(float(d_enc.mean()), 2), round(float(d_enc.std(ddof=1)), 2)],
                    "Delta_Bank_under_CleanEnc_AP": round(float(d_bank_clean.mean()), 2),
                    "Delta_Bank_under_DirtyEnc_AP": round(float(d_bank_dirty.mean()), 2),
                    "CleanEnc_3a_AP": round(float(g["cleanEnc_p3a_B10_m4_AP"].mean()), 2),
                    "DirtyEnc_3a_AP": round(float(g["dirtyEnc_p3a_B10_m4_AP"].mean()), 2),
                    "Delta_Enc_3a_AP": round(float((g["dirtyEnc_p3a_B10_m4_AP"] - g["cleanEnc_p3a_B10_m4_AP"]).mean()), 2),
                    "CleanEnc_3b_std_AP": round(float(g["cleanEnc_p3b_B8_m3_mad25_AP"].mean()), 2),
                    "DirtyEnc_3b_std_AP": round(float(g["dirtyEnc_p3b_B8_m3_mad25_AP"].mean()), 2),
                    "Delta_Enc_3b_std_AP": round(float((g["dirtyEnc_p3b_B8_m3_mad25_AP"] - g["cleanEnc_p3b_B8_m3_mad25_AP"]).mean()), 2),
                }

                # Univariate tail degradation (>5pp) & source-cluster 95% CI
                if sp == "U_Eva":
                    pf = sub.groupby(["file", "source_group"], as_index=False).mean(numeric_only=True)
                    pf["d_enc_AP"] = pf["dirtyEnc_oracle_cb_AP"] - pf["cleanEnc_oracle_cb_AP"]
                    ci = cluster_boot_ci_and_p(pf["d_enc_AP"].to_numpy(), pf["source_group"].tolist(), n_boot=5000, seed=2027)
                    tail_lt_m5 = pf[pf["d_enc_AP"] < -5.0].sort_values("d_enc_AP")
                    u_tail_audit.setdefault(proto, {})[morph] = {
                        "n_files": int(len(pf)),
                        "n_drop_gt_5pp": int(len(tail_lt_m5)),
                        "pct_drop_gt_5pp": round(float(len(tail_lt_m5) / len(pf) * 100.0), 2),
                        "worst_3_files": [{"file": r["file"], "source_group": r["source_group"], "d_enc_AP": round(float(r["d_enc_AP"]), 2)} for _, r in tail_lt_m5.head(3).iterrows()],
                        "cluster_ci_d_enc_AP": ci,
                    }

                # M_Eva EventSplit leave-Exathlon-out diagnosis
                if proto == "B_EventSplit" and sp == "M_Eva":
                    ex_sub = sub[sub["source_group"] == "Exathlon"]
                    non_ex = sub[sub["source_group"] != "Exathlon"]
                    g_ex = ex_sub.groupby("seed").mean(numeric_only=True)
                    g_nx = non_ex.groupby("seed").mean(numeric_only=True)
                    exathlon_split[morph] = {
                        "n_exathlon": int(ex_sub["file"].nunique()),
                        "n_non_exathlon": int(non_ex["file"].nunique()),
                        "exathlon_dEnc_AP": round(float((g_ex["dirtyEnc_oracle_cb_AP"] - g_ex["cleanEnc_oracle_cb_AP"]).mean()), 2),
                        "non_exathlon_dEnc_AP": round(float((g_nx["dirtyEnc_oracle_cb_AP"] - g_nx["cleanEnc_oracle_cb_AP"]).mean()), 2),
                        "exathlon_dBank_DirtyEnc_AP": round(float((g_ex["dirtyEnc_dirty_3nn_AP"] - g_ex["dirtyEnc_oracle_cb_AP"]).mean()), 2),
                        "non_exathlon_dBank_DirtyEnc_AP": round(float((g_nx["dirtyEnc_dirty_3nn_AP"] - g_nx["dirtyEnc_oracle_cb_AP"]).mean()), 2),
                    }

    # R1-U Zero-Dirty Stationary Periodic Top-5 diagnosis for Macro-3a (-5.90 pp)
    zd_tax = json.loads((REPO_ROOT / "results/phase2_experiments/stream3_task22/3b_zero_dirty_taxonomy.json").read_text())
    r1_u = pd.read_csv(REPO_ROOT / "results/phase2_experiments/pre_stage3_closure/table2_complete_R1_PaAno_U_Eva.csv")
    if float(r1_u["dirty_3nn_AP"].max()) <= 1.5:
        for c in r1_u.columns:
            if c.endswith("_AP") or c.endswith("_VUS"):
                r1_u[c] = r1_u[c] * 100.0
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    m_map = {r["file"]: r for r in manifest["splits"]["U_Eva"]}

    # Re-classify ZD files identically or read per_file_regimes if saved
    sp_diag = {}
    zd_u = r1_u[r1_u["train_pos"] == 0].copy()
    zd_u["d_3a"] = zd_u["p3a_B10_m4_AP"] - zd_u["dirty_3nn_AP"]
    zd_u["d_3b_std"] = zd_u["p3b_B8_m3_std25_AP"] - zd_u["dirty_3nn_AP"]
    zd_u["d_3b_iqr"] = zd_u["p3b_B8_m3_iqr25_AP"] - zd_u["dirty_3nn_AP"]
    # Identify regime via exact same classifier as stream3 if not stored per file
    per_file_reg = zd_tax["U_Eva"].get("per_file_regime", {})
    if not per_file_reg:
        from macro_defenses import make_block_slices
        per_file_reg = {}
        for fn in zd_u["file"].tolist():
            rec = m_map[fn]
            tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
            try:
                raw, _ = load_series_csv(resolve_csv_path(rec))
                T = len(raw)
                mid = tr + (T - tr) // 2
                X_tr_r, X_ev_r = raw[tr:mid], raw[mid:T]
                q75 = np.percentile(X_tr_r, 75, axis=0)
                q25 = np.percentile(X_tr_r, 25, axis=0)
                iqr = np.maximum(q75 - q25, np.std(X_tr_r, axis=0) + 1e-6)
                tr_ev_shift = float(np.max(np.abs(np.median(X_ev_r, axis=0) - np.median(X_tr_r, axis=0)) / iqr))
                bs = make_block_slices(len(X_tr_r), 8)
                blk_meds = np.vstack([np.median(X_tr_r[lo:hi], axis=0) for lo, hi in bs])
                blk_iqrs = np.vstack([np.percentile(X_tr_r[lo:hi], 75, axis=0) - np.percentile(X_tr_r[lo:hi], 25, axis=0) for lo, hi in bs])
                within_drift = float(np.max((blk_meds.max(axis=0) - blk_meds.min(axis=0)) / iqr))
                blk_iqr_ratio = float(np.max((blk_iqrs.max(axis=0) + 1e-6) / np.maximum(np.median(blk_iqrs, axis=0), 1e-6)))
                tail_ratio = float(np.max((np.percentile(X_tr_r, 95, axis=0) - np.percentile(X_tr_r, 5, axis=0)) / iqr))
                if max(within_drift, tr_ev_shift) > 0.75:
                    reg = "Trend_or_Drift"
                elif blk_iqr_ratio > 2.5 or tail_ratio > 4.0:
                    reg = "MultiModal_or_RegimeSwitch"
                else:
                    reg = "Stationary_Periodic"
                per_file_reg[fn] = reg
            except FileNotFoundError:
                pass
    if per_file_reg:
        zd_u["regime"] = zd_u["file"].map(per_file_reg)
        stat_df = zd_u[zd_u["regime"] == "Stationary_Periodic"].sort_values("d_3a")
    else:
        stat_df = zd_u.sort_values("d_3a")

    cached_per: dict[str, int] = {}
    cached_pb = OUT_DIR / "partB_summary.json"
    if cached_pb.exists():
        try:
            prev = json.loads(cached_pb.read_text())
            for item in prev.get("B3_encoder_2x2_and_diagnostics", {}).get("r1_u_zd_stationary_top_contributors", {}).get("top_contributors", []):
                cached_per[item["file"]] = int(item["acf_period"])
        except Exception:
            pass

    top5_list = []
    for _, row in stat_df.head(8).iterrows():
        fn = row["file"]
        rec = m_map[fn]
        tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
        try:
            raw, _ = load_series_csv(resolve_csv_path(rec))
            T = len(raw)
            L_tr = (T - tr) // 2
            per = find_length_rank_official(raw[tr : tr + L_tr, 0], rank=1)
        except FileNotFoundError:
            T = int(rec["length"])
            L_tr = (T - tr) // 2
            per = cached_per.get(fn, -1)
        top5_list.append({
            "file": fn, "source_group": row["source_group"],
            "L_tr": int(L_tr), "block_len_B10": round(L_tr / 10.0, 1), "acf_period": int(per),
            "dirty_AP": round(float(row["dirty_3nn_AP"]), 2),
            "m3a_AP": round(float(row["p3a_B10_m4_AP"]), 2),
            "d_3a_pp": round(float(row["d_3a"]), 2),
            "d_3b_std_pp": round(float(row["d_3b_std"]), 2),
        })
    sp_diag = {
        "n_zd_u": int(len(zd_u)),
        "has_per_file_regime_map": bool(per_file_reg),
        "mean_d3a_all_zd_u": round(float(zd_u["d_3a"].mean()), 2),
        "top_contributors": top5_list,
    }

    return {
        "grid_2x2_encoder_x_bank": grid_2x2,
        "leave_exathlon_out_M_EventSplit": exathlon_split,
        "u_eva_tail_and_ci": u_tail_audit,
        "r1_u_zd_stationary_top_contributors": sp_diag,
    }


def run_b4_sensitivity_tables() -> dict[str, Any]:
    """Consolidate (B, m, kappa, q_floor) across R1/R2/R3 and (W, R) on R3."""
    p2 = json.loads((REPO_ROOT / "results/phase2_experiments/phase2_summary.json").read_text())
    s1_r1 = p2["stream1_protoA_gaps_and_iqr"]["grid_r1"]
    s1_r2 = p2["stream1_protoA_gaps_and_iqr"]["grid_r2"]
    s3_r3 = p2["stream3_task22_audits"]["3b_r3_sweeps"]

    # Summarize ranges for Macro-3a (B in {6,8,10,12}, m in {2,3,4}) and Macro-3b-IQR (kappa in {2.0,2.5,3.0}, q in {0.55,0.65,0.75})
    bmk_summary: dict[str, Any] = {}
    for pname, gdict in [("R1_PaAno", s1_r1), ("R2_Chronos2", s1_r2)]:
        for sp in ("U_Eva", "M_Eva"):
            d = gdict[sp]
            p3a_vals = {k: round(float(v), 2) for k, v in d.items() if k.startswith("p3a_")}
            # kappa at default B=8, m=3
            kap_vals = {k: round(float(v), 2) for k, v in d.items() if k.startswith("p3b_B8_m3_k") and k.endswith("_iqr")}
            q_vals = {k: round(float(v), 2) for k, v in d.items() if "q0" in k or "_q" in k}
            bmk_summary[f"{pname}_{sp}"] = {
                "p3a_B_m_min_max": [min(p3a_vals.values()), max(p3a_vals.values())] if p3a_vals else [],
                "p3a_default_B10_m4": p3a_vals.get("p3a_B10_m4"),
                "p3b_kappa_B8m3": kap_vals,
                "p3b_q_variants": q_vals,
            }

    # R3 grid from 3b_r3_grid CSVs
    for sp in ("U_Eva", "M_Eva"):
        df_g = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/stream3_task22/3b_r3_grid_{sp}.csv")
        p3a_cols = [c for c in df_g.columns if c.startswith("p3a_") and c.endswith("_AP")]
        p3b_k_cols = [c for c in df_g.columns if c.startswith("p3b_B8_m3_k") and c.endswith("_AP")]
        p3b_q_cols = [c for c in df_g.columns if "_q" in c and c.endswith("_AP")]
        p3a_means = {c.replace("_AP", ""): round(float(df_g[c].mean()), 2) for c in p3a_cols}
        kap_means = {c.replace("_AP", ""): round(float(df_g[c].mean()), 2) for c in p3b_k_cols}
        q_means = {c.replace("_AP", ""): round(float(df_g[c].mean()), 2) for c in p3b_q_cols}
        bmk_summary[f"R3_RawRobust_{sp}"] = {
            "p3a_B_m_min_max": [min(p3a_means.values()), max(p3a_means.values())] if p3a_means else [],
            "p3a_default_B10_m4": p3a_means.get("p3a_B10_m4"),
            "p3b_kappa_B8m3": kap_means,
            "p3b_q_variants": q_means,
        }

    # (W, R) summary from 3b_r3_wr CSVs
    wr_summary: dict[str, Any] = {}
    for sp in ("U_Eva", "M_Eva"):
        df_wr = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/stream3_task22/3b_r3_wr_{sp}.csv")
        wr_rows = []
        for W in (48, 96, 192):
            for R in (512, 2048, 8192):
                pref = f"W{W}_R{R}"
                wr_rows.append({
                    "W": W, "R": R,
                    "dirty_AP": round(float(df_wr[f"{pref}_dirty_3nn_AP"].mean()), 2),
                    "b1_selftrim_AP": round(float(df_wr[f"{pref}_b1_selftrim_AP"].mean()), 2),
                    "p3a_AP": round(float(df_wr[f"{pref}_p3a_AP"].mean()), 2),
                    "p3b_iqr_AP": round(float(df_wr[f"{pref}_p3b_iqr_AP"].mean()), 2),
                    "oracle_cb_AP": round(float(df_wr[f"{pref}_oracle_cb_AP"].mean()), 2),
                    "dirty_VUS": round(float(df_wr[f"{pref}_dirty_3nn_VUS"].mean()), 2),
                    "p3b_iqr_VUS": round(float(df_wr[f"{pref}_p3b_iqr_VUS"].mean()), 2),
                })
        wr_summary[sp] = wr_rows

    return {"bmk_q_grid": bmk_summary, "wr_grid_r3": wr_summary}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    b1 = run_b1_table3_strengthened()
    b3 = run_b3_encoder_2x2_and_diagnostics()
    b4 = run_b4_sensitivity_tables()
    out = {"B1_table3_strengthened": b1, "B3_encoder_2x2_and_diagnostics": b3, "B4_sensitivity_tables": b4}
    (OUT_DIR / "partB_summary.json").write_text(json.dumps(out, indent=2))
    print("PART_B_COMPLETE")

    # Print key executive highlights
    print("\n=== B1 Fixed-Single-Method vs Best Trad (6 tracks, Holm-Bonferroni) ===")
    for m in ("p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25"):
        print(f"  Method {m}:")
        for tk, _ in TRACKS:
            st = b1["fixed_method_vs_best_trad"][m][tk]["AP"]
            hm = b1["holm_bonferroni_vs_best_trad"][m]["AP"][tk]
            print(f"    {tk:20s}: {st['mean']:+.2f} [{st['ci_lo']:+.2f},{st['ci_hi']:+.2f}] ({st['pos_sources']}/{st['total_sources']}) p_raw={hm['p_raw']:.4f} p_holm={hm['p_holm']:.4f} sig_holm={hm['sig_holm_005']}")
    print("\n=== B1 Source-Macro AP (Dirty / BestTrad / 3a / 3b-std / 3b-IQR / OrCB) ===")
    for tk, _ in TRACKS:
        sm = b1["source_macro"][tk]["methods"]
        bt = BEST_TRAD_NONDIRTY[tk]
        print(f"  {tk:20s}: Dirty={sm['dirty_3nn']['AP']:.2f} | {bt}={sm[bt]['AP']:.2f} | 3a={sm['p3a_B10_m4']['AP']:.2f} | 3b-std={sm['p3b_B8_m3_std25']['AP']:.2f} | 3b-iqr={sm['p3b_B8_m3_iqr25']['AP']:.2f} | OrCB={sm['oracle_cb']['AP']:.2f}")
    print("\n=== B3 Leave-Exathlon-Out (M_Eva B_EventSplit) ===")
    for morph, v in b3["leave_exathlon_out_M_EventSplit"].items():
        print(f"  {morph:18s}: Exathlon(n={v['n_exathlon']}) dEnc={v['exathlon_dEnc_AP']:+.2f} | Non-Exathlon(n={v['n_non_exathlon']}) dEnc={v['non_exathlon_dEnc_AP']:+.2f}")


if __name__ == "__main__":
    main()
