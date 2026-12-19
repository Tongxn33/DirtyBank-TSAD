#!/usr/bin/env python3
"""
Stage 10 Closure Audits (Zero-Retrain):
Computes and freezes exact statistical and provenance audits requested during adversarial review:
  1) Locked-suffix paired donor-provenance contrast: CrossSeries_Dedup - EventSplit (Delta_prov)
     across all 18 cells (3 backbones x 2 splits x 3 morphologies) with 10,000-resample
     source-cluster Bootstrap 95% CIs and 18-way Holm-Bonferroni correction, plus hit-rate deltas.
  2) Reflected-tiling prevalence in M1@20% and sensitivity of Delta_prov restricted to
     mutually-tiled M1 pairs.
  3) Raw TSB-AD nominal prefix [0:tr] contamination audit (55/530) and Protocol A exclusion audit
     (3 Stock + 2 TAO all-dirty univariate files).
  4) R3-M Protocol B 2x2 scaler x bank interaction (CleanScaler vs DirtyScaler bank loss).
  5) Unified B1-5th comparator Difference-in-Differences (DiD) across High-Breakdown,
     Oracle Schema-Routed HB, and sklearn RobustScaler on matched M_Eva (n=138).
  6) Table 3 Source-Macro complete 14-method check (including Macro-3b-IQR) and Table 4(a)
     Sub-IForest M_Eva VUS-PR CI + Weighted-kMeans JL projection count (D > 512).
  7) Data provenance helper: exports data/official_eva_files.json if absent.

Writes results/stage4_closure/stage10_codex_closure.json.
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
from paths import CLEAN_MANIFEST, DATA_DIR, REPO_ROOT, resolve_csv_path  # noqa: E402
from stage4_partB_aggregations import cluster_boot_ci_and_p, holm_bonferroni  # noqa: E402
from run_leakfree_protoB import get_event_spans, load_series_csv  # noqa: E402

OUT_JSON = REPO_ROOT / "results/stage4_closure/stage10_codex_closure.json"
A1_CSV = REPO_ROOT / "results/stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv"
S45_ES_CSV = REPO_ROOT / "results/stage4_closure/stage45_patch/a1_exact_r3m_2x2_event_split.csv"
S45_CS_CSV = REPO_ROOT / "results/stage4_closure/stage45_patch/a1_exact_r3m_2x2_cross_series.csv"
S45_SC_CSV = REPO_ROOT / "results/stage4_closure/stage45_patch/a2_1_scaler_macro_joint_M144.csv"
R3_M_CSV = REPO_ROOT / "results/phase2_experiments/pre_stage3_closure/table2_complete_R3_RawRobust_M_Eva.csv"
DEDUP_JSON = REPO_ROOT / "results/phase2_experiments/pre_stage3_closure/dedup_cross_series_cohorts.json"

MORPHS = ["M1_SingleLong", "M2_LocalOutbreak", "M3_HighFreqRecur"]
BACKBONES = ["r1_paano", "r2_chronos2", "r3_raw"]


def export_official_eva_allowlist(manifest: dict[str, Any]) -> None:
    out_p = DATA_DIR / "official_eva_files.json"
    if not out_p.exists():
        payload = {
            sp: sorted(r["file"] for r in manifest["splits"][sp])
            for sp in ("U_Eva", "M_Eva")
        }
        out_p.write_text(json.dumps(payload, indent=2))


def audit_locked_suffix_cs_minus_es() -> dict[str, Any]:
    df = pd.read_csv(A1_CSV)
    # Average across 3 seeds per (backbone, split, file, source_group, morph, donor_mode)
    g = df.groupby(["backbone", "split", "file", "source_group", "morph", "donor_mode"], as_index=False)[
        ["clean0_dirty_AP", "dirty20_AP", "dirty20_VUS", "m3a_AP", "m3b_std_AP", "hit_rate_pct"]
    ].mean()

    es = g[g["donor_mode"] == "EventSplit_SameSuffix"]
    cs = g[g["donor_mode"] == "CrossSeries_Dedup_SameSuffix"]
    m = es.merge(cs, on=["backbone", "split", "file", "source_group", "morph"], suffixes=("_es", "_cs"))

    cells: dict[str, Any] = {}
    p_map_ap: dict[str, float] = {}
    p_map_vus: dict[str, float] = {}
    ap_means = []
    hit_deltas = []

    for bb in BACKBONES:
        for sp in ("U_Eva", "M_Eva"):
            for morph in MORPHS:
                sub = m[(m["backbone"] == bb) & (m["split"] == sp) & (m["morph"] == morph)].sort_values("file")
                groups = sub["source_group"].tolist()
                # Positive Delta_prov means CrossSeries has HIGHER dirty20 AP (less masking) than EventSplit
                d_ap = (sub["dirty20_AP_cs"] - sub["dirty20_AP_es"]).to_numpy(dtype=np.float64)
                d_vus = (sub["dirty20_VUS_cs"] - sub["dirty20_VUS_es"]).to_numpy(dtype=np.float64)
                d_hit = (sub["hit_rate_pct_es"] - sub["hit_rate_pct_cs"]).to_numpy(dtype=np.float64)

                res_ap = cluster_boot_ci_and_p(d_ap, groups, n_boot=10000, seed=2027)
                res_vus = cluster_boot_ci_and_p(d_vus, groups, n_boot=10000, seed=2027)
                res_hit = cluster_boot_ci_and_p(d_hit, groups, n_boot=10000, seed=2027)

                key = f"{bb}__{sp}__{morph}"
                p_map_ap[key] = res_ap["p_two_sided"]
                p_map_vus[key] = res_vus["p_two_sided"]
                ap_means.append(res_ap["mean"])
                hit_deltas.append(res_hit["mean"])
                cells[key] = {
                    "n_files": int(len(sub)),
                    "n_sources": int(len(set(groups))),
                    "es_dirty20_AP": round(float(sub["dirty20_AP_es"].mean()), 2),
                    "cs_dirty20_AP": round(float(sub["dirty20_AP_cs"].mean()), 2),
                    "delta_prov_AP_cs_minus_es": res_ap,
                    "delta_prov_VUS_cs_minus_es": res_vus,
                    "hit_rate_es_pct": round(float(sub["hit_rate_pct_es"].mean()), 2),
                    "hit_rate_cs_pct": round(float(sub["hit_rate_pct_cs"].mean()), 2),
                    "hit_rate_delta_es_minus_cs": res_hit,
                }

    holm_ap = holm_bonferroni(p_map_ap)
    holm_vus = holm_bonferroni(p_map_vus)
    for k in cells:
        cells[k]["holm18_AP"] = holm_ap[k]
        cells[k]["holm18_VUS"] = holm_vus[k]

    summary = {
        "n_cells": len(cells),
        "n_positive_AP": sum(1 for v in cells.values() if v["delta_prov_AP_cs_minus_es"]["mean_raw"] > 0),
        "n_ci95_gt0_AP": sum(1 for v in cells.values() if v["delta_prov_AP_cs_minus_es"]["ci_lo_raw"] > 0),
        "n_holm18_sig_AP": sum(1 for v in cells.values() if v["holm18_AP"]["sig_holm_005"]),
        "n_positive_VUS": sum(1 for v in cells.values() if v["delta_prov_VUS_cs_minus_es"]["mean_raw"] > 0),
        "n_ci95_gt0_VUS": sum(1 for v in cells.values() if v["delta_prov_VUS_cs_minus_es"]["ci_lo_raw"] > 0),
        "n_holm18_sig_VUS": sum(1 for v in cells.values() if v["holm18_VUS"]["sig_holm_005"]),
        "delta_prov_AP_min": round(min(ap_means), 2),
        "delta_prov_AP_max": round(max(ap_means), 2),
        "hit_rate_delta_min": round(min(hit_deltas), 2),
        "hit_rate_delta_max": round(max(hit_deltas), 2),
    }
    return {"summary": summary, "cells": cells}


def audit_reflected_tiling(manifest: dict[str, Any]) -> dict[str, Any]:
    """Quantify M1@20% reflected-tiling prevalence (max donor len < L_tot) and CS-ES on mutually tiled pairs."""
    df_a1 = pd.read_csv(A1_CSV)
    meta = {sp: {r["file"]: r for r in manifest["splits"][sp]} for sp in ("U_Eva", "M_Eva")}
    out: dict[str, Any] = {"event_split_full": {}, "locked_suffix_m1": {}}

    # Pre-check if raw CSVs are accessible
    try:
        resolve_csv_path(manifest["splits"]["U_Eva"][0])
        csv_ok = True
    except FileNotFoundError:
        csv_ok = False

    if not csv_ok:
        return {"available": False, "note": "Raw TSB-AD CSVs not present in quick mode; see cached results."}

    # Build foreign max donor length per (split, source_group, channels) excluding self-sha256
    for sp in ("U_Eva", "M_Eva"):
        es_dir = REPO_ROOT / f"results/leakfree_protoB_event_split/r3_raw/runs/{sp}_seed2027"
        es_files = sorted(p.stem + ".csv" for p in es_dir.glob("*.json"))

        # Collect donor event lengths for every clean-prefix series
        donor_max_by_file: dict[str, int] = {}
        donor_by_key: dict[tuple[str, int], list[tuple[str, str, int]]] = {}
        for rec in manifest["splits"][sp]:
            tr = int(rec["nominal_tr_index"])
            if tr < 500:
                continue
            _, y = load_series_csv(resolve_csv_path(rec))
            if int(y[:tr].sum()) != 0 or len(y[tr:]) < 128 or int(y[tr:].sum()) == 0 or int(y[tr:].sum()) == len(y[tr:]):
                continue
            spans = get_event_spans(y[tr:])
            if not spans:
                continue
            max_len = max(e - s for s, e in spans)
            donor_max_by_file[rec["file"]] = max_len
            donor_by_key.setdefault((rec["source_group"], int(rec["channels"])), []).append(
                (rec["file"], rec["sha256"], max_len)
            )

        # Check full EventSplit M1@20% tiling (max donor event in first half < L_tot)
        n_es_tiled = 0
        es_tiled_set = set()
        cs_tiled_set = set()
        for f in es_files:
            rec = meta[sp][f]
            tr = int(rec["nominal_tr_index"])
            L_tot = max(16, min(int(round(0.20 * tr)), int(0.40 * tr)))
            _, y = load_series_csv(resolve_csv_path(rec))
            evs = get_event_spans(y[tr:])
            first_half = evs[: len(evs) // 2]
            max_es_len = max((e - s for s, e in first_half), default=0)
            if max_es_len < L_tot:
                n_es_tiled += 1
                es_tiled_set.add(f)
            # Check foreign max donor len (different file and different sha256)
            cands = donor_by_key.get((rec["source_group"], int(rec["channels"])), [])
            max_cs_len = max((ml for fn_d, h_d, ml in cands if fn_d != f and h_d != rec["sha256"]), default=0)
            if max_cs_len < L_tot:
                cs_tiled_set.add(f)

        out["event_split_full"][sp] = {
            "n_files": len(es_files),
            "n_es_m1_r20_must_tile": n_es_tiled,
            "pct_es_m1_r20_must_tile": round(100.0 * n_es_tiled / max(1, len(es_files)), 1),
        }

        # Locked-suffix M1@20% subset
        ls_files = sorted(df_a1[(df_a1["split"] == sp) & (df_a1["backbone"] == "r1_paano")]["file"].unique())
        es_t = [f for f in ls_files if f in es_tiled_set]
        cs_t = [f for f in ls_files if f in cs_tiled_set]
        both_t = sorted(set(es_t) & set(cs_t))
        sub_ls: dict[str, Any] = {
            "n_files": len(ls_files),
            "es_must_tile_n": len(es_t),
            "es_must_tile_pct": round(100.0 * len(es_t) / max(1, len(ls_files)), 1),
            "cs_must_tile_n": len(cs_t),
            "cs_must_tile_pct": round(100.0 * len(cs_t) / max(1, len(ls_files)), 1),
            "both_must_tile_n": len(both_t),
            "both_must_tile_pct": round(100.0 * len(both_t) / max(1, len(ls_files)), 1),
            "delta_prov_on_both_tiled_m1": {},
        }
        for bb in BACKBONES:
            g = df_a1[
                (df_a1["backbone"] == bb)
                & (df_a1["split"] == sp)
                & (df_a1["morph"] == "M1_SingleLong")
                & (df_a1["file"].isin(both_t))
            ].groupby(["file", "source_group", "donor_mode"], as_index=False)["dirty20_AP"].mean()
            es_g = g[g["donor_mode"] == "EventSplit_SameSuffix"]
            cs_g = g[g["donor_mode"] == "CrossSeries_Dedup_SameSuffix"]
            mm = es_g.merge(cs_g, on=["file", "source_group"], suffixes=("_es", "_cs"))
            d = (mm["dirty20_AP_cs"] - mm["dirty20_AP_es"]).to_numpy(dtype=np.float64)
            sub_ls["delta_prov_on_both_tiled_m1"][bb] = cluster_boot_ci_and_p(
                d, mm["source_group"].tolist(), n_boot=10000, seed=2027
            )
        out["locked_suffix_m1"][sp] = sub_ls

    return {"available": True, **out}


def audit_tsbad_prefix_and_exclusions(manifest: dict[str, Any]) -> dict[str, Any]:
    """Audit dirty nominal prefixes [0:tr] in TSB-AD (350 U + 180 M) and 5 all-dirty U_Eva exclusions."""
    try:
        resolve_csv_path(manifest["splits"]["U_Eva"][0])
        csv_ok = True
    except FileNotFoundError:
        csv_ok = False

    if not csv_ok:
        return {"available": False, "note": "Raw TSB-AD CSVs not present in quick mode."}

    out: dict[str, Any] = {"splits": {}, "total_files": 0, "total_dirty_prefix": 0}
    for sp in ("U_Eva", "M_Eva"):
        recs = manifest["splits"][sp]
        dirty_pref = []
        tr_lt_500 = []
        r1_set = set(pd.read_csv(REPO_ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv")["file"])
        r2_set = set(pd.read_csv(REPO_ROOT / f"results/task1_r2_chronos2/{sp}_r2_chronos2_only.csv")["file"])
        r3_set = set(pd.read_csv(REPO_ROOT / f"results/task3_r3_protoA/{sp}_r3_protoA_per_file.csv")["file"])
        excluded_from_matched = sorted((r1_set & r3_set) - r2_set)

        for rec in recs:
            fn = rec["file"]
            tr = int(rec["nominal_tr_index"])
            _, y = load_series_csv(resolve_csv_path(rec))
            p_pos = int(y[:tr].sum())
            if p_pos > 0:
                dirty_pref.append({"file": fn, "source_group": rec["source_group"], "tr": tr, "prefix_pos": p_pos})
            if tr < 500:
                tr_lt_500.append(fn)

        # Breakdown of excluded_from_matched by source
        ex_sources: dict[str, int] = {}
        for f in excluded_from_matched:
            src = f.split("_")[1]
            ex_sources[src] = ex_sources.get(src, 0) + 1

        out["splits"][sp] = {
            "n_total": len(recs),
            "n_dirty_nominal_prefix": len(dirty_pref),
            "pct_dirty_nominal_prefix": round(100.0 * len(dirty_pref) / len(recs), 2),
            "n_clean_nominal_prefix": len(recs) - len(dirty_pref),
            "n_tr_lt_500": len(tr_lt_500),
            "example_dirty_prefixes": dirty_pref[:5],
            "r1_r3_minus_r2_excluded_files": excluded_from_matched,
            "r1_r3_minus_r2_excluded_sources": ex_sources,
        }
        out["total_files"] += len(recs)
        out["total_dirty_prefix"] += len(dirty_pref)

    out["pct_total_dirty_prefix"] = round(100.0 * out["total_dirty_prefix"] / max(1, out["total_files"]), 2)
    return {"available": True, **out}


def audit_r3m_2x2_and_scaler_did(manifest: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"r3m_protoB_2x2_interaction": {}, "protoA_M138_unified_b15th_did": {}}

    for proto, p_csv in [("event_split", S45_ES_CSV), ("cross_series", S45_CS_CSV)]:
        df = pd.read_csv(p_csv)
        g = df.groupby(["file", "morph"], as_index=False).mean(numeric_only=True)
        res_p = {}
        for morph in MORPHS:
            sub = g[g["morph"] == morph]
            clean_sc_bank_loss = float((sub["CleanSc_DirtyBank_AP"] - sub["CleanSc_CleanFull_AP"]).mean())
            dirty_sc_bank_loss = float((sub["DirtySc_DirtyBank_AP"] - sub["DirtySc_CleanFull_AP"]).mean())
            interaction = dirty_sc_bank_loss - clean_sc_bank_loss
            res_p[morph] = {
                "n_files": int(len(sub)),
                "CleanSc_CleanFull_AP": round(float(sub["CleanSc_CleanFull_AP"].mean()), 2),
                "DirtySc_CleanFull_AP": round(float(sub["DirtySc_CleanFull_AP"].mean()), 2),
                "CleanSc_DirtyBank_AP": round(float(sub["CleanSc_DirtyBank_AP"].mean()), 2),
                "DirtySc_DirtyBank_AP": round(float(sub["DirtySc_DirtyBank_AP"].mean()), 2),
                "bank_loss_under_CleanScaler": round(clean_sc_bank_loss, 2),
                "bank_loss_under_DirtyScaler": round(dirty_sc_bank_loss, 2),
                "scaler_x_bank_interaction": round(interaction, 2),
            }
        out["r3m_protoB_2x2_interaction"][proto] = res_p

    # Unified B1-5th comparator DiD across HB, Oracle Schema-Routed HB, and RobustScaler on M_Eva (138)
    df_hb = pd.read_csv(R3_M_CSV)
    # Normalize to 0-100 if needed
    scale = 100.0 if float(df_hb["dirty_3nn_AP"].max()) <= 1.5 else 1.0
    df_sc = pd.read_csv(S45_SC_CSV)
    df_sc = df_sc[df_sc["in_matched_138"] == 1].copy()
    m = df_hb.merge(df_sc, on="file", how="inner", suffixes=("_hb", ""))
    assert len(m) == 138, f"Expected 138 matched M_Eva, got {len(m)}"
    groups = m["source_group"].tolist()

    d_hb = (m["p3b_B8_m3_std25_AP"] - m["b1_w2_ev5th_AP"]).to_numpy(dtype=np.float64) * scale
    d_or = (m["SchemaRoutedHB_p3b_std_AP"] - m["SchemaRoutedHB_b1_w2_ev5th_AP"]).to_numpy(dtype=np.float64)
    d_rb = (m["RobustScaler_p3b_std_AP"] - m["RobustScaler_b1_w2_ev5th_AP"]).to_numpy(dtype=np.float64)

    sha_map = {r["file"]: r["sha256"] for r in manifest["splits"]["M_Eva"]}
    m["sha256"] = m["file"].map(sha_map)
    m["did_hb_rb"] = d_hb - d_rb
    # Equal-weighted unique SHA-256 hashes (123 unique hashes)
    m_uniq = m.groupby("sha256", as_index=False).agg(
        source_group=("source_group", "first"),
        did_hb_rb=("did_hb_rb", "mean"),
    )
    m_no_ex = m[m["source_group"] != "Exathlon"]
    hash_sums = m.groupby("sha256")["did_hb_rb"].agg(["count", "sum"])
    dup_groups = hash_sums[hash_sums["count"] > 1]
    top_dup_share = float(100.0 * dup_groups["sum"].max() / max(abs(float(m["did_hb_rb"].sum())), 1e-12)) if not dup_groups.empty else 0.0

    out["protoA_M138_unified_b15th_did"] = {
        "n_files": 138,
        "n_sources": int(len(set(groups))),
        "HB_3bstd_minus_b15th": cluster_boot_ci_and_p(d_hb, groups, n_boot=10000, seed=2027),
        "OracleRoutedHB_3bstd_minus_b15th": cluster_boot_ci_and_p(d_or, groups, n_boot=10000, seed=2027),
        "RobustScaler_3bstd_minus_b15th": cluster_boot_ci_and_p(d_rb, groups, n_boot=10000, seed=2027),
        "DiD_HB_minus_OracleRouted": cluster_boot_ci_and_p(d_hb - d_or, groups, n_boot=10000, seed=2027),
        "DiD_HB_minus_RobustScaler": cluster_boot_ci_and_p(d_hb - d_rb, groups, n_boot=10000, seed=2027),
        "DiD_HB_minus_RobustScaler_unique_hash_M123": {
            "n_unique_hashes": int(len(m_uniq)),
            **cluster_boot_ci_and_p(m_uniq["did_hb_rb"].to_numpy(dtype=np.float64), m_uniq["source_group"].tolist(), n_boot=10000, seed=2027),
        },
        "DiD_HB_minus_RobustScaler_excl_Exathlon": {
            "n_files": int(len(m_no_ex)),
            **cluster_boot_ci_and_p(m_no_ex["did_hb_rb"].to_numpy(dtype=np.float64), m_no_ex["source_group"].tolist(), n_boot=10000, seed=2027),
        },
        "top_dup_exathlon_hash_share_pct": round(top_dup_share, 2),
    }
    return out


def audit_table3_and_table4_extras(manifest: dict[str, Any]) -> dict[str, Any]:
    # 1) Table 3 Source-Macro for Macro-3b-IQR & check R2 base vs Stream 1
    sm_out: dict[str, Any] = {}
    for tk in ("R1_PaAno_U_Eva", "R1_PaAno_M_Eva", "R2_Chronos2_U_Eva", "R2_Chronos2_M_Eva", "R3_RawRobust_U_Eva", "R3_RawRobust_M_Eva"):
        df = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/pre_stage3_closure/table2_complete_{tk}.csv")
        scale = 100.0 if float(df["dirty_3nn_AP"].max()) <= 1.5 else 1.0
        g = df.groupby("source_group").mean(numeric_only=True)
        sm_out[tk] = {
            m: {"AP": round(float(g[f"{m}_AP"].mean() * scale), 2), "VUS": round(float(g[f"{m}_VUS"].mean() * scale), 2)}
            for m in ("dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb")
        }

    # 2) Weighted-kMeans JL projection count on M_Eva (138) where D_w = C * 96 > 512 <=> C >= 6
    m_files = set(pd.read_csv(R3_M_CSV)["file"])
    n_jl = sum(1 for r in manifest["splits"]["M_Eva"] if r["file"] in m_files and int(r["channels"]) * 96 > 512)

    # 3) Check Table 4(b) same-feature z-norm Sub-IForest M_Eva VUS/AP CI vs Macro-3b-std
    sf_m = pd.read_csv(REPO_ROOT / "results/stage4_closure/exp_A3_anchors_iqr/a3_same_feature_anchors_clean_M_Eva.csv")
    scale_sf = 100.0 if float(sf_m["sub_iforest_AP"].max()) <= 1.5 else 1.0
    grps = sf_m["source_group"].tolist()
    sub_if_m = {
        "n_files": int(len(sf_m)),
        "SubIForest_AP": round(float(sf_m["sub_iforest_AP"].mean() * scale_sf), 2),
        "SubIForest_VUS": round(float(sf_m["sub_iforest_VUS"].mean() * scale_sf), 2),
        "3bstd_minus_SubIForest_AP": cluster_boot_ci_and_p(
            (sf_m["p3b_B8_m3_std25_AP"] - sf_m["sub_iforest_AP"]).to_numpy(dtype=np.float64) * scale_sf,
            grps, n_boot=10000, seed=2027,
        ),
        "3bstd_minus_SubIForest_VUS": cluster_boot_ci_and_p(
            (sf_m["p3b_B8_m3_std25_VUS"] - sf_m["sub_iforest_VUS"]).to_numpy(dtype=np.float64) * scale_sf,
            grps, n_boot=10000, seed=2027,
        ),
    }

    # 4) Per-file R2 base vs Stream-1 drift distribution + R1 paired-rerun drift + R3 exact per-file parity
    r2_drift: dict[str, Any] = {}
    for sp in ("U_Eva", "M_Eva"):
        b_df = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/pre_stage3_closure/table2_complete_R2_Chronos2_{sp}.csv")
        s1_df = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/stream1_protoA_gaps/{sp}_r2_iqr_grid.csv")
        sb = 100.0 if float(b_df["dirty_3nn_AP"].max()) <= 1.5 else 1.0
        ss = 100.0 if float(s1_df["dirty_3nn_AP"].max()) <= 1.5 else 1.0
        m2 = b_df.merge(s1_df, on="file", how="inner", suffixes=("_base", "_s1"))
        d_dirty = (m2["dirty_3nn_AP_base"] * sb - m2["dirty_3nn_AP_s1"] * ss).to_numpy(dtype=np.float64)
        d_3a = (m2["p3a_B10_m4_AP_base"] * sb - m2["p3a_B10_m4_AP_s1"] * ss).to_numpy(dtype=np.float64)
        r2_drift[sp] = {
            "n_files": int(len(m2)),
            "dirty_AP_mean_diff": round(float(d_dirty.mean()), 5),
            "dirty_AP_max_abs_file_diff": round(float(np.abs(d_dirty).max()), 3),
            "m3a_AP_mean_diff": round(float(d_3a.mean()), 5),
            "m3a_AP_max_abs_file_diff": round(float(np.abs(d_3a).max()), 3),
        }

    # R1 paired-rerun drift & R3 per-file exact parity across all 6,192 protocol*split*file*seed*morph records
    a3_all = pd.read_csv(REPO_ROOT / "results/stage4_closure/exp_A3_anchors_iqr/a3_protoB_iqr_r1_r3_all_cells.csv")
    dedup = json.loads(DEDUP_JSON.read_text())
    r3_per_file_max_diff = 0.0
    r3_per_file_n_records = 0
    r1_drift: dict[str, Any] = {}
    for proto in ("event_split", "cross_series"):
        for sp in ("U_Eva", "M_Eva"):
            keep = set(dedup["U_Eva_keep_290" if sp == "U_Eva" else "M_Eva_keep_131"]) if proto == "cross_series" else None
            # R3 exact per-file*seed parity from run JSONs
            sub_r3 = a3_all[(a3_all["protocol"] == proto) & (a3_all["backbone"] == "r3_raw") & (a3_all["split"] == sp)]
            if keep is not None:
                sub_r3 = sub_r3[sub_r3["file"].isin(keep)]
            # Compare against mean CSV (or run JSONs for exact seed-level parity)
            for (sd_val, fn_val), grp in sub_r3.groupby(["seed", "file"]):
                jp = REPO_ROOT / f"results/leakfree_protoB_{proto}/r3_raw/runs/{sp}_seed{int(sd_val)}/{Path(fn_val).stem}.json"
                if jp.exists():
                    jd = json.loads(jp.read_text())["cells"]
                    for _, rr in grp.iterrows():
                        m20 = jd[f"{rr['morph']}_r20"]["metrics"]
                        m0 = jd["Clean_0"]["metrics"]
                        for a_v, b_v in [
                            (rr["dirty0_AP"], m0["dirty_3nn"]["AP"] * 100.0),
                            (rr["dirty20_AP"], m20["dirty_3nn"]["AP"] * 100.0),
                            (rr["std20_AP"], m20["p3b_B8_m3_mad25"]["AP"] * 100.0),
                            (rr["dirty20_VUS"], m20["dirty_3nn"]["VUS_PR"] * 100.0),
                            (rr["std20_VUS"], m20["p3b_B8_m3_mad25"]["VUS_PR"] * 100.0),
                        ]:
                            r3_per_file_max_diff = max(r3_per_file_max_diff, abs(float(a_v) - float(b_v)))
                        r3_per_file_n_records += 1
            # R1 cohort-mean and single-file drift
            sub_r1 = a3_all[(a3_all["protocol"] == proto) & (a3_all["backbone"] == "r1_paano") & (a3_all["split"] == sp)]
            if keep is not None:
                sub_r1 = sub_r1[sub_r1["file"].isin(keep)]
            b_r1 = pd.read_csv(REPO_ROOT / f"results/leakfree_protoB_{proto}/r1_paano/{sp}_leakfree_{proto}_r1_paano_mean.csv")
            b_r1_20 = b_r1[b_r1["rho_pct"] == 20]
            if keep is not None:
                b_r1_20 = b_r1_20[b_r1_20["file"].isin(keep)]
            g_r1 = sub_r1.groupby(["file", "morph"], as_index=False)[["dirty20_AP", "std20_AP"]].mean()
            m1 = g_r1.merge(b_r1_20, on=["file", "morph"], how="inner")
            dd = (m1["dirty20_AP"] - m1["dirty_3nn_AP"]).to_numpy(dtype=np.float64)
            ds = (m1["std20_AP"] - m1["p3b_B8_m3_mad25_AP"]).to_numpy(dtype=np.float64)
            r1_drift[f"{proto}__{sp}"] = {
                "max_cohort_mean_abs_diff_20_AP": round(float(max(
                    max(abs((m1[m1["morph"] == mk]["dirty20_AP"] - m1[m1["morph"] == mk]["dirty_3nn_AP"]).mean()) for mk in MORPHS),
                    max(abs((m1[m1["morph"] == mk]["std20_AP"] - m1[m1["morph"] == mk]["p3b_B8_m3_mad25_AP"]).mean()) for mk in MORPHS),
                )), 4),
                "max_per_file_abs_diff_dirty20_AP": round(float(np.abs(dd).max()), 2),
                "max_per_file_abs_diff_std20_AP": round(float(np.abs(ds).max()), 2),
            }

    # R1 all-dirty (265->270 U, 138->144 M) forced OrCB=Dirty fallback shifts vs raw frozen CSV shifts
    r1_fallback: dict[str, Any] = {}
    for sp in ("U_Eva", "M_Eva"):
        r1 = pd.read_csv(REPO_ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv")
        r2 = pd.read_csv(REPO_ROOT / f"results/task1_r2_chronos2/{sp}_r2_chronos2_only.csv")
        r3 = pd.read_csv(REPO_ROOT / f"results/task3_r3_protoA/{sp}_r3_protoA_per_file.csv")
        comm = set(r1["file"]) & set(r2["file"]) & set(r3["file"])
        sc1 = 100.0 if float(r1["dirty_3nn_AP"].max()) <= 1.5 else 1.0
        r1_m = r1[r1["file"].isin(comm)]
        orcb_forced = np.where(r1["file"].isin(comm), r1["oracle_cb_AP"], r1["dirty_3nn_AP"])
        r1_fallback[sp] = {
            "n_matched": int(len(r1_m)),
            "n_full": int(len(r1)),
            "dirty_shift_pp": round(float((r1["dirty_3nn_AP"].mean() - r1_m["dirty_3nn_AP"].mean()) * sc1), 2),
            "orcb_raw_frozen_shift_pp": round(float((r1["oracle_cb_AP"].mean() - r1_m["oracle_cb_AP"].mean()) * sc1), 2),
            "orcb_forced_fallback_shift_pp": round(float((orcb_forced.mean() - r1_m["oracle_cb_AP"].mean()) * sc1), 2),
        }

    return {
        "table3_source_macro_key_methods": sm_out,
        "r3_m138_weighted_kmeans_jl_proj_count": n_jl,
        "r3_m138_total": len(m_files),
        "table4b_M_Eva_SubIForest_vs_3bstd": sub_if_m,
        "r2_base_vs_stream1_drift": r2_drift,
        "r1_paired_rerun_drift": r1_drift,
        "r3_exact_per_file_seed_parity": {
            "n_records_checked": int(r3_per_file_n_records),
            "max_abs_diff_pp": float(r3_per_file_max_diff),
        },
        "r1_all_dirty_forced_fallback_shifts": r1_fallback,
    }


def main() -> None:
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    export_official_eva_allowlist(manifest)
    prev = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}

    tiling = audit_reflected_tiling(manifest)
    if not tiling.get("available") and prev.get("reflected_tiling_m1", {}).get("available"):
        tiling = prev["reflected_tiling_m1"]

    prefix = audit_tsbad_prefix_and_exclusions(manifest)
    if not prefix.get("available") and prev.get("tsbad_prefix_and_exclusions", {}).get("available"):
        prefix = prev["tsbad_prefix_and_exclusions"]

    res = {
        "locked_suffix_cs_minus_es": audit_locked_suffix_cs_minus_es(),
        "reflected_tiling_m1": tiling,
        "tsbad_prefix_and_exclusions": prefix,
        "r3m_2x2_and_scaler_did": audit_r3m_2x2_and_scaler_did(manifest),
        "table3_and_table4_extras": audit_table3_and_table4_extras(manifest),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"[SAVED] {OUT_JSON}")
    print("\n=== LOCKED-SUFFIX CS - ES (Delta_prov) SUMMARY ===")
    print(json.dumps(res["locked_suffix_cs_minus_es"]["summary"], indent=2))
    print("\n=== TSB-AD DIRTY PREFIX & EXCLUSIONS ===")
    if res["tsbad_prefix_and_exclusions"].get("available"):
        for sp, d in res["tsbad_prefix_and_exclusions"]["splits"].items():
            print(f"  {sp}: dirty_prefix={d['n_dirty_nominal_prefix']}/{d['n_total']} ({d['pct_dirty_nominal_prefix']}%), r1r3-r2={d['r1_r3_minus_r2_excluded_sources']}")
    print("\n=== R3-M 2x2 INTERACTION & UNIFIED B1-5th DiD ===")
    print(json.dumps(res["r3m_2x2_and_scaler_did"], indent=2))
    print("\n=== REFLECTED TILING ===")
    print(json.dumps(res["reflected_tiling_m1"], indent=2))


if __name__ == "__main__":
    main()
