#!/usr/bin/env python3
"""
Pre-Stage 3 Closure Script: Resolves all 4 critical audit items before editing main.tex.
  1. Mine 1: Deduplicate CrossSeries (U=290, M=131; excluding 39 SHA-256 duplicate-donor targets)
             uniformly across R1 PaAno, R2 Chronos-2, and R3 Raw Robust, PLUS Table 5 Encoder Immunity.
  2. Mine 2: Reconcile and re-benchmark Table 6 (4A) vs E2E Search Latency (4C) on a quiet GPU
             under unified PyTorch cdist compute_mode (GEMM default vs exact no-MM, both with .cpu() copy),
             including both Macro-3b-std and Macro-3b-IQR rows.
  3. Mine 3: Build complete zero-missing Table 2 (6 tracks x all methods on Matched Cohort U=265, M=138),
             update strongest traditional baselines (R1-U -> b1_w2_ev5th, R3-U -> b1_w2_ev3nn), and
             recompute all 5,000-resample cluster Bootstrap 95% CIs.
  4. Mine 4: Diagnose exact s_cons scale statistics on R2-M Exathlon failure cases (std vs IQR/1.349)
             and produce unified Macro-3b-std / Macro-3b-IQR / SAND-style (Euclidean) notation mapping.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from collections import Counter
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT, get_chronos2_dir, resolve_csv_path  # noqa: E402
from tsbad_eval import cluster_bootstrap_ci  # noqa: E402
from macro_defenses import (  # noqa: E402
    WINDOW,
    compute_lof_from_dist_matrix,
    compute_macro_3b_keep_mask,
    gpu_event_knn_chunk,
    make_block_slices,
)
from task2_b2_paano_complete import MORPHS, RATES  # noqa: E402
from vldb_task2_db_anchors import get_matched_cohort_files  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "phase2_experiments" / "pre_stage3_closure"
SEEDS = [2027, 2028, 2029]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def med_iqr(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 75) - np.percentile(arr, 25))


def compute_breakeven(rhos: list[float], dirty_vals: list[float], method_vals: list[float]) -> str:
    diffs = [m - d for m, d in zip(method_vals, dirty_vals)]
    if diffs[0] >= 0.0:
        return "0.0%"
    for i in range(1, len(rhos)):
        if diffs[i] >= 0.0:
            d0, d1 = diffs[i - 1], diffs[i]
            r0, r1 = rhos[i - 1], rhos[i]
            r_star = r0 + (0.0 - d0) / max(1e-9, d1 - d0) * (r1 - r0)
            return f"{r_star * 100.0:.1f}%"
    return ">20%"


# ==============================================================================
# MINE 1: Deduplicated CrossSeries (U=290, M=131) across R1, R2, R3 + Table 5
# ==============================================================================
def run_mine1_dedup_cross_series() -> dict:
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    keep_files: dict[str, set[str]] = {}
    excluded_files: dict[str, list[str]] = {}

    for sp in ("U_Eva", "M_Eva"):
        recs = manifest["splits"][sp]
        sha_map = {r["file"]: r["sha256"] for r in recs}
        sha_counts = Counter(r["sha256"] for r in recs)
        r3_cs = set(pd.read_csv(REPO_ROOT / f"results/leakfree_protoB_cross_series/r3_raw/{sp}_leakfree_cross_series_r3_raw_mean.csv")["file"])
        excl = sorted([f for f in r3_cs if sha_counts[sha_map[f]] > 1])
        keep = sorted(r3_cs - set(excl))
        keep_files[sp] = set(keep)
        excluded_files[sp] = excl

    assert len(keep_files["U_Eva"]) == 290 and len(excluded_files["U_Eva"]) == 20
    assert len(keep_files["M_Eva"]) == 131 and len(excluded_files["M_Eva"]) == 19
    (OUT_DIR / "dedup_cross_series_cohorts.json").write_text(
        json.dumps(
            {
                "U_Eva_keep_290": sorted(keep_files["U_Eva"]),
                "U_Eva_excluded_20": excluded_files["U_Eva"],
                "M_Eva_keep_131": sorted(keep_files["M_Eva"]),
                "M_Eva_excluded_19": excluded_files["M_Eva"],
            },
            indent=2,
        )
    )

    def summarize_seed_df(df: pd.DataFrame, methods: list[str]) -> dict:
        seed_agg = df.groupby(["seed", "morph", "rho"], as_index=False).mean(numeric_only=True)
        clean_sub = seed_agg[seed_agg["rho"] == 0.0]
        rhos = [0.0, 0.02, 0.05, 0.10, 0.20]
        res = {"n_files": int(df["file"].nunique()), "morphs": {}}
        for morph in MORPHS:
            m_sub = seed_agg[seed_agg["morph"] == morph]
            d_ap = [float(clean_sub["dirty_3nn_AP"].mean())] + [float(m_sub[m_sub["rho"] == r]["dirty_3nn_AP"].mean()) for r in RATES]
            d_vus = [float(clean_sub["dirty_3nn_VUS"].mean())] + [float(m_sub[m_sub["rho"] == r]["dirty_3nn_VUS"].mean()) for r in RATES]
            res["morphs"][morph] = {}
            for mk in methods:
                if f"{mk}_AP" not in df.columns:
                    continue
                ap_vals = [float(clean_sub[f"{mk}_AP"].mean())]
                vus_vals = [float(clean_sub[f"{mk}_VUS"].mean())]
                for r in RATES:
                    sr = m_sub[m_sub["rho"] == r]
                    ap_vals.append(float(sr[f"{mk}_AP"].mean()))
                    vus_vals.append(float(sr[f"{mk}_VUS"].mean()))
                sd_ap20 = float(m_sub[m_sub["rho"] == 0.20][f"{mk}_AP"].std(ddof=1))
                sd_vus20 = float(m_sub[m_sub["rho"] == 0.20][f"{mk}_VUS"].std(ddof=1))
                res["morphs"][morph][mk] = {
                    "AP": ap_vals,
                    "VUS": vus_vals,
                    "sd_AP20": sd_ap20,
                    "sd_VUS20": sd_vus20,
                    "clean_cost_AP": ap_vals[0] - d_ap[0],
                    "rho_star": "—" if mk in ("dirty_3nn", "oracle_cb") else compute_breakeven(rhos, d_ap, ap_vals),
                    "gain20_AP": ap_vals[-1] - d_ap[-1],
                    "gain20_VUS": vus_vals[-1] - d_vus[-1],
                }
        return res

    methods_r1r3 = [
        "dirty_3nn", "order_k10", "order_k20", "b1_w2_ev5th", "b1_selftrim_w2_10",
        "softpatch_excl_lof", "norma_feat", "b2_rank_median", "order_k_known_rho",
        "p3a_B10_m4", "p3b_B8_m3_mad25", "oracle_cb",
    ]
    methods_r2 = [
        "dirty_3nn", "order_k10", "order_k20", "b1_w2_ev5th", "b1_selftrim_w2_10",
        "softpatch_excl_lof", "norma_feat", "b2_rank_median",
        "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb",
    ]

    cs_summary = {"R1_PaAno": {}, "R2_Chronos2": {}, "R3_RawRobust": {}}

    # R1 & R3 from per-seed JSON runs for exact 3-seed Mean ± SD
    for bkey, bdir in [("R1_PaAno", "r1_paano"), ("R3_RawRobust", "r3_raw")]:
        for sp in ("U_Eva", "M_Eva"):
            rows_all = []
            for sd in SEEDS:
                rdir = REPO_ROOT / f"results/leakfree_protoB_cross_series/{bdir}/runs/{sp}_seed{sd}"
                for jp in sorted(rdir.glob("*.json")):
                    d = json.loads(jp.read_text())
                    fn = d["file"]
                    for cname, cval in d["cells"].items():
                        row = {"file": fn, "seed": sd, "cell": cname, "morph": cval["morph"], "rho": float(cval["rho_target"])}
                        for mk, mv in cval["metrics"].items():
                            row[f"{mk}_AP"] = mv["AP"] * 100.0
                            row[f"{mk}_VUS"] = mv["VUS_PR"] * 100.0
                        rows_all.append(row)
            df_all = pd.DataFrame(rows_all)
            df_dedup = df_all[df_all["file"].isin(keep_files[sp])].copy()
            df_dedup.to_csv(OUT_DIR / f"cross_series_dedup_{bdir}_{sp}_allseeds.csv", index=False)
            cs_summary[bkey][sp] = {
                "full": summarize_seed_df(df_all, methods_r1r3),
                "dedup": summarize_seed_df(df_dedup, methods_r1r3),
            }

    # R2 from stream2 CSV
    for sp in ("U_Eva", "M_Eva"):
        df_r2 = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/stream2_r2_protoB/cross_series_{sp}_all_cells.csv")
        df_r2_dedup = df_r2[df_r2["file"].isin(keep_files[sp])].copy()
        df_r2_dedup.to_csv(OUT_DIR / f"cross_series_dedup_r2_chronos2_{sp}_allseeds.csv", index=False)
        cs_summary["R2_Chronos2"][sp] = {
            "full": summarize_seed_df(df_r2, methods_r2),
            "dedup": summarize_seed_df(df_r2_dedup, methods_r2),
        }

    # Table 5: Encoder Immunity @ rho=20% (both EventSplit 154/113 and Dedup CrossSeries 290/131)
    imm_summary = {}
    for proto, tag, filter_map in [
        ("event_split", "B_EventSplit", None),
        ("cross_series", "B_CrossSeries_Full", None),
        ("cross_series", "B_CrossSeries_Dedup", keep_files),
    ]:
        imm_summary[tag] = {}
        for sp in ("U_Eva", "M_Eva"):
            df_i = pd.read_csv(REPO_ROOT / f"results/leakfree_protoB_{proto}/r1_paano/{sp}_encoder_immunity_r20_allseeds.csv")
            if filter_map is not None:
                df_i = df_i[df_i["file"].isin(filter_map[sp])].copy()
            scale = 100.0 if df_i["cleanEnc_dirty_3nn_AP"].max() <= 1.01 else 1.0
            sp_out = {"n_files": int(df_i["file"].nunique()), "morphs": {}}
            for morph in MORPHS:
                sub = df_i[df_i["morph"] == morph]
                s_agg = sub.groupby("seed", as_index=False).mean(numeric_only=True)
                m_out = {}
                for mk in ("dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_mad25", "oracle_cb"):
                    c_ap = s_agg[f"cleanEnc_{mk}_AP"] * scale
                    d_ap = s_agg[f"dirtyEnc_{mk}_AP"] * scale
                    c_vu = s_agg[f"cleanEnc_{mk}_VUS"] * scale
                    d_vu = s_agg[f"dirtyEnc_{mk}_VUS"] * scale
                    da = d_ap - c_ap
                    dv = d_vu - c_vu
                    m_out[mk] = {
                        "clean_AP": float(c_ap.mean()), "dirty_AP": float(d_ap.mean()),
                        "dAP_mean": float(da.mean()), "dAP_sd": float(da.std(ddof=1)),
                        "clean_VUS": float(c_vu.mean()), "dirty_VUS": float(d_vu.mean()),
                        "dVUS_mean": float(dv.mean()), "dVUS_sd": float(dv.std(ddof=1)),
                    }
                sp_out["morphs"][morph] = m_out
            imm_summary[tag][sp] = sp_out

    return {"cross_series": cs_summary, "table5_encoder_immunity": imm_summary}


# ==============================================================================
# MINE 2: Reconciled Table 6 (4A) & E2E Search Latency (4C) under Unified Mode
# ==============================================================================
def run_mine2_unified_timing(gpu_id: int) -> dict:
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(2027)
    R, D, N_ev, L_tr = 2048, 64, 10000, 10000
    bank_np = rng.normal(size=(R, D)).astype(np.float32)
    bank_np /= np.linalg.norm(bank_np, axis=1, keepdims=True)
    q_np = rng.normal(size=(N_ev, D)).astype(np.float32)
    q_np /= np.linalg.norm(q_np, axis=1, keepdims=True)
    ref_ids = np.linspace(0, L_tr - WINDOW, R, dtype=np.int64)
    excl_w = np.abs(ref_ids[:, None] - ref_ids[None, :]) < WINDOW
    bs10 = make_block_slices(R, 10)
    r5 = min(max(2, int(round(0.05 * R))), R - 1)
    r10 = min(max(3, int(round(0.10 * R))), R - 1)
    r20 = min(max(3, int(round(0.20 * R))), R - 1)
    chunk = 2048

    br = torch.from_numpy(bank_np).to(device=device, dtype=torch.float32)
    q_all = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
    tr_t = torch.from_numpy(ref_ids).to(device=device, dtype=torch.int64)

    methods = [
        "dirty_3nn", "order_k10", "order_k20", "b1_w2_ev5th",
        "b1_selftrim_w2_10", "softpatch_excl_lof", "norma_feat",
        "b2_rank_median", "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25",
    ]

    def bench_table6(compute_mode: str, n_warmup: int = 15, n_repeats: int = 15) -> dict:
        out = {}

        def build_fn(m: str):
            with torch.inference_mode():
                if m in ("dirty_3nn", "order_k10", "order_k20", "b1_w2_ev5th", "b2_rank_median", "p3a_B10_m4"):
                    return {"bank": br, "R_eff": R}
                if m == "b1_selftrim_w2_10":
                    rr = torch.cdist(br, br, compute_mode=compute_mode)
                    rr_ev = gpu_event_knn_chunk(rr, tr_t, delta_t=2 * WINDOW, max_events=3)[:, 2]
                    keep = rr_ev <= torch.quantile(rr_ev, 0.90)
                    if int(keep.sum()) < 5:
                        keep = torch.ones(R, dtype=torch.bool, device=device)
                    return {"bank": br[keep].contiguous(), "R_eff": int(keep.sum())}
                if m == "softpatch_excl_lof":
                    rr = torch.cdist(br, br, compute_mode=compute_mode).cpu().numpy().astype(np.float64)
                    lof = compute_lof_from_dist_matrix(rr, k=20, excl_mask=excl_w)
                    keep = lof <= float(np.quantile(lof, 0.90))
                    if int(keep.sum()) < 5:
                        keep = np.ones(R, dtype=bool)
                    kg = torch.from_numpy(keep).to(device)
                    w = torch.from_numpy(np.clip(lof[keep], 1.0, 5.0).astype(np.float32)).to(device)
                    return {"bank": br[kg].contiguous(), "weights": w, "R_eff": int(kg.sum())}
                if m in ("p3b_B8_m3_std25", "p3b_B8_m3_iqr25"):
                    smode = "std" if m.endswith("std25") else "iqr"
                    rr = torch.cdist(br, br, compute_mode=compute_mode)
                    km = compute_macro_3b_keep_mask(rr, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode=smode)
                    kg = torch.from_numpy(km).to(device)
                    return {"bank": br[kg].contiguous(), "R_eff": int(kg.sum())}
                if m == "norma_feat":
                    from sklearn.cluster import MiniBatchKMeans
                    km = MiniBatchKMeans(n_clusters=20, random_state=2027, batch_size=1024, n_init=3, max_iter=100)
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
                    dj = torch.cdist(q_all[s:e], bu, compute_mode=compute_mode)
                    if m in ("dirty_3nn", "b1_selftrim_w2_10", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25"):
                        outs.append(torch.topk(dj, min(3, Re), largest=False).values.mean(dim=1))
                    elif m == "order_k10":
                        sj = torch.sort(dj, dim=1).values
                        outs.append(sj[:, max(0, r10 - 1) : min(Re, r10 + 2)].mean(dim=1))
                    elif m == "order_k20":
                        sj = torch.sort(dj, dim=1).values
                        outs.append(sj[:, max(0, r20 - 1) : min(Re, r20 + 2)].mean(dim=1))
                    elif m == "b2_rank_median":
                        sj = torch.sort(dj, dim=1).values
                        outs.append((
                            sj[:, :3].mean(dim=1),
                            sj[:, max(0, r5 - 1) : min(Re, r5 + 2)].mean(dim=1),
                            sj[:, max(0, r10 - 1) : min(Re, r10 + 2)].mean(dim=1),
                            sj[:, max(0, r20 - 1) : min(Re, r20 + 2)].mean(dim=1),
                        ))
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
                    from scipy.stats import rankdata
                    arrs = [torch.cat([o[i] for o in outs]).cpu().numpy() for i in range(4)]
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
            out[m] = {"R_eff": R_eff, "build_med_ms": bm, "build_iqr_ms": bi, "infer_med_ms": im, "infer_iqr_ms": ii}
        return out

    t6_gemm = bench_table6("use_mm_for_euclid_dist_if_necessary")
    t6_nomm = bench_table6("donot_use_mm_for_euclid_dist")

    # Unified E2E search timing (matching Table 6 exact protocol: with .cpu().numpy() transfer)
    e2e_prev = json.loads((REPO_ROOT / "results/phase2_experiments/stream4_systems_faiss/stream4_summary.json").read_text())["4c_e2e_latency"]
    e2e_reconciled = {}
    for cfg, D_feat, N_q, is_gpu in [
        ("R3_Raw_C1_D96_RTX4090", 96, 10000, True),
        ("R3_Raw_C30_D2880_RTX4090", 2880, 10000, True),
        ("R1_PaAno_C1_RTX4090", 64, 10000, True),
        ("R1_PaAno_C19_RTX4090", 64, 10000, True),
        ("R2_C1_stride16_RTX4090", 768, 625, True),
        ("R2_C1_stride1_RTX4090", 768, 10000, True),
        ("R2_C19_stride16_RTX4090", 19 * 768, 625, True),
        ("R2_C19_stride1_RTX4090", 19 * 768, 10000, True),
    ]:
        br_t = torch.randn((R, D_feat), device=device, dtype=torch.float32)
        q_t = torch.randn((N_q, D_feat), device=device, dtype=torch.float32)
        res_modes = {}
        for mtag, cmode in [("gemm_default", "use_mm_for_euclid_dist_if_necessary"), ("exact_nomm", "donot_use_mm_for_euclid_dist")]:
            for _ in range(15):
                outs = []
                for s in range(0, N_q, 2048):
                    dj = torch.cdist(q_t[s : min(s + 2048, N_q)], br_t, compute_mode=cmode)
                    outs.append(torch.topk(dj, 3, largest=False).values.mean(dim=1))
                _ = torch.cat(outs).cpu().numpy()
                _sync(device)
            ts = []
            for _ in range(15):
                _sync(device)
                t0 = time.perf_counter()
                outs = []
                for s in range(0, N_q, 2048):
                    dj = torch.cdist(q_t[s : min(s + 2048, N_q)], br_t, compute_mode=cmode)
                    outs.append(torch.topk(dj, 3, largest=False).values.mean(dim=1))
                _ = torch.cat(outs).cpu().numpy()
                _sync(device)
                ts.append((time.perf_counter() - t0) * 1000.0)
            sm, si = med_iqr(ts)
            res_modes[mtag] = {"search_med_ms": sm, "search_iqr_ms": si}
        enc_ms = float(e2e_prev[cfg].get("encode_med_ms", e2e_prev[cfg].get("encode_est_ms", 0.0)))
        e2e_reconciled[cfg] = {
            "D_feat": D_feat, "n_windows": N_q, "encode_med_ms": enc_ms,
            "search_gemm_ms": res_modes["gemm_default"]["search_med_ms"],
            "search_gemm_iqr_ms": res_modes["gemm_default"]["search_iqr_ms"],
            "e2e_gemm_ms": enc_ms + res_modes["gemm_default"]["search_med_ms"],
            "search_nomm_ms": res_modes["exact_nomm"]["search_med_ms"],
            "search_nomm_iqr_ms": res_modes["exact_nomm"]["search_iqr_ms"],
            "e2e_nomm_ms": enc_ms + res_modes["exact_nomm"]["search_med_ms"],
        }
        del br_t, q_t

    return {
        "root_cause": (
            "Original 4A used torch.cdist(..., compute_mode='donot_use_mm_for_euclid_dist') + .cpu().numpy() (20.61 ms), "
            "whereas original 4C used default torch.cdist(..., compute_mode='use_mm_for_euclid_dist_if_necessary') without .cpu().numpy() (1.23 ms). "
            "Re-measured both under identical unified settings (with .cpu().numpy() score retrieval) on quiet GPU."
        ),
        "table6_gemm_default": t6_gemm,
        "table6_exact_nomm": t6_nomm,
        "e2e_reconciled_gpu": e2e_reconciled,
    }


# ==============================================================================
# MINE 3: Complete Zero-Missing Table 2 (6 Tracks) + Updated Best Baseline CIs
# ==============================================================================
def run_mine3_table2_and_cis() -> dict:
    s1_dir = REPO_ROOT / "results/phase2_experiments/stream1_protoA_gaps"
    trad_baselines = [
        "dirty_3nn", "order_k10", "order_k20", "b1_w2_ev3nn", "b1_w2_ev5th",
        "b1_selftrim_w2_10", "b2_rank_median", "norma_feat", "softpatch_excl_lof",
    ]
    all_methods = trad_baselines + ["order_k_known_rho", "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb"]
    out = {}

    for sp in ("U_Eva", "M_Eva"):
        matched = set(get_matched_cohort_files(sp))

        # --- R1 PaAno (3 seeds) ---
        r1_base = pd.read_csv(REPO_ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv")
        r1_base = r1_base[r1_base["file"].isin(matched)].sort_values("file").reset_index(drop=True)
        r1_s1 = pd.read_csv(s1_dir / f"{sp}_r1_gaps_iqr_3seed.csv").sort_values("file").reset_index(drop=True)
        assert list(r1_base["file"]) == list(r1_s1["file"])
        df_r1 = r1_s1[["file", "source_group", "train_pos"]].copy()
        sc1 = 1.0 if r1_base["dirty_3nn_AP"].max() <= 1.01 else 0.01
        for m in ("dirty_3nn", "order_k10", "b1_w2_ev3nn", "b1_selftrim_w2_10", "b2_rank_median", "softpatch_excl_lof", "p3a_B10_m4", "oracle_cb"):
            df_r1[f"{m}_AP"] = r1_base[f"{m}_AP"] * sc1
            df_r1[f"{m}_VUS"] = r1_base[f"{m}_VUS"] * sc1
        df_r1["order_k_known_rho_AP"] = r1_base["oracle_exact_rhok_m3_AP"] * sc1
        df_r1["order_k_known_rho_VUS"] = r1_base["oracle_exact_rhok_m3_VUS"] * sc1
        df_r1["p3b_B8_m3_std25_AP"] = r1_base["p3b_B8_m3_mad25_AP"] * sc1
        df_r1["p3b_B8_m3_std25_VUS"] = r1_base["p3b_B8_m3_mad25_VUS"] * sc1
        # Fill 3 gaps + iqr from Stream 1 (and verify dirty_3nn matches closely!)
        for m in ("order_k20", "b1_w2_ev5th", "norma_feat", "p3b_B8_m3_iqr25"):
            df_r1[f"{m}_AP"] = r1_s1[f"{m}_AP"]
            df_r1[f"{m}_VUS"] = r1_s1[f"{m}_VUS"]
        # Use Stream 1 exact std25 & dirty_3nn/p3a check (note Stream 1 re-ran exact 3 seeds; record max diff)
        r1_drift = float(abs(df_r1["dirty_3nn_AP"].mean() - r1_s1["dirty_3nn_AP"].mean()) * 100.0)
        # Keep Stream 1 paired std25 vs iqr25 consistent on same run: use Stream 1 for std25, iqr25, order_k20, b1_w2_ev5th, norma_feat, dirty_3nn, p3a_B10_m4, oracle_cb
        # Wait: let's check both! Actually r1_s1 was run on exact same seeds 2027..2029 with updated chunking; let's inspect diff!
        # Preserve Stream 1 exact values for all methods present in r1_s1 so paired CI against b1_w2_ev5th uses the exact same 3-seed runs!
        for m in ("dirty_3nn", "order_k20", "b1_w2_ev3nn", "b1_w2_ev5th", "norma_feat", "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb"):
            if f"{m}_AP" in r1_s1.columns:
                df_r1[f"{m}_AP"] = r1_s1[f"{m}_AP"]
                df_r1[f"{m}_VUS"] = r1_s1[f"{m}_VUS"]

        # --- R2 Chronos-2 Only ---
        r2_base = pd.read_csv(REPO_ROOT / f"results/task1_r2_chronos2/{sp}_r2_chronos2_only.csv")
        r2_base = r2_base[r2_base["file"].isin(matched)].sort_values("file").reset_index(drop=True)
        r2_s1 = pd.read_csv(s1_dir / f"{sp}_r2_iqr_grid.csv").sort_values("file").reset_index(drop=True)
        assert list(r2_base["file"]) == list(r2_s1["file"])
        df_r2 = r2_s1[["file", "source_group", "train_pos"]].copy()
        sc2 = 1.0 if r2_base["dirty_3nn_AP"].max() <= 1.01 else 0.01
        for m in trad_baselines + ["p3a_B10_m4", "oracle_cb"]:
            df_r2[f"{m}_AP"] = r2_base[f"{m}_AP"] * sc2
            df_r2[f"{m}_VUS"] = r2_base[f"{m}_VUS"] * sc2
        df_r2["order_k_known_rho_AP"] = r2_base["oracle_exact_rhok_m3_AP"] * sc2
        df_r2["order_k_known_rho_VUS"] = r2_base["oracle_exact_rhok_m3_VUS"] * sc2
        df_r2["p3b_B8_m3_std25_AP"] = r2_s1["p3b_B8_m3_std25_AP"]
        df_r2["p3b_B8_m3_std25_VUS"] = r2_s1["p3b_B8_m3_std25_VUS"]
        df_r2["p3b_B8_m3_iqr25_AP"] = r2_s1["p3b_B8_m3_iqr25_AP"]
        df_r2["p3b_B8_m3_iqr25_VUS"] = r2_s1["p3b_B8_m3_iqr25_VUS"]

        # --- R3 Raw Robust ---
        r3_base = pd.read_csv(REPO_ROOT / f"results/task3_r3_protoA/{sp}_r3_protoA_per_file.csv")
        r3_base = r3_base[r3_base["file"].isin(matched)].sort_values("file").reset_index(drop=True)
        r3_s1 = pd.read_csv(s1_dir / f"{sp}_r3_gaps_iqr.csv").sort_values("file").reset_index(drop=True)
        assert list(r3_base["file"]) == list(r3_s1["file"])
        df_r3 = r3_s1[["file", "source_group", "train_pos"]].copy()
        sc3 = 1.0 if r3_base["dirty_3nn_AP"].max() <= 1.01 else 0.01
        for m in ("dirty_3nn", "order_k10", "order_k20", "b1_w2_ev5th", "b1_selftrim_w2_10", "b2_rank_median", "norma_feat", "softpatch_excl_lof", "p3a_B10_m4", "oracle_cb"):
            df_r3[f"{m}_AP"] = r3_base[f"{m}_AP"] * sc3
            df_r3[f"{m}_VUS"] = r3_base[f"{m}_VUS"] * sc3
        df_r3["order_k_known_rho_AP"] = r3_base["oracle_exact_rhok_m3_AP"] * sc3
        df_r3["order_k_known_rho_VUS"] = r3_base["oracle_exact_rhok_m3_VUS"] * sc3
        df_r3["b1_w2_ev3nn_AP"] = r3_s1["b1_w2_ev3nn_AP"]
        df_r3["b1_w2_ev3nn_VUS"] = r3_s1["b1_w2_ev3nn_VUS"]
        df_r3["p3b_B8_m3_std25_AP"] = r3_s1["p3b_B8_m3_std25_AP"]
        df_r3["p3b_B8_m3_std25_VUS"] = r3_s1["p3b_B8_m3_std25_VUS"]
        df_r3["p3b_B8_m3_iqr25_AP"] = r3_s1["p3b_B8_m3_iqr25_AP"]
        df_r3["p3b_B8_m3_iqr25_VUS"] = r3_s1["p3b_B8_m3_iqr25_VUS"]

        for bname, df in [(f"R1_PaAno_{sp}", df_r1), (f"R2_Chronos2_{sp}", df_r2), (f"R3_RawRobust_{sp}", df_r3)]:
            df.to_csv(OUT_DIR / f"table2_complete_{bname}.csv", index=False)
            rd = df["train_pos"].to_numpy() > 0
            means = {}
            for m in all_methods:
                means[m] = {
                    "All_AP": float(df[f"{m}_AP"].mean() * 100.0),
                    "All_VUS": float(df[f"{m}_VUS"].mean() * 100.0),
                    "Dirty_AP": float(df.loc[rd, f"{m}_AP"].mean() * 100.0),
                    "Dirty_VUS": float(df.loc[rd, f"{m}_VUS"].mean() * 100.0),
                    "ZD_AP": float(df.loc[~rd, f"{m}_AP"].mean() * 100.0),
                    "ZD_VUS": float(df.loc[~rd, f"{m}_VUS"].mean() * 100.0),
                }
            # Identify strongest traditional baseline (excluding dirty_3nn? check both including and excluding dirty_3nn!)
            non_dirty_trad = [m for m in trad_baselines if m != "dirty_3nn"]
            best_trad_all = max(trad_baselines, key=lambda m: means[m]["All_AP"])
            best_trad_nondirty = max(non_dirty_trad, key=lambda m: means[m]["All_AP"])
            best_macro_std = max(["p3a_B10_m4", "p3b_B8_m3_std25"], key=lambda m: means[m]["All_AP"])
            best_macro_any = max(["p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25"], key=lambda m: means[m]["All_AP"])

            cis = {}
            for m_macro in ("p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25"):
                for ref_lbl, ref_m in [("dirty_3nn", "dirty_3nn"), ("best_trad_nondirty", best_trad_nondirty), ("best_trad_all", best_trad_all)]:
                    cis[f"{m_macro}_vs_{ref_lbl}"] = {
                        "ref_method": ref_m,
                        "AP": list(cluster_bootstrap_ci(df, f"{m_macro}_AP", f"{ref_m}_AP")),
                        "VUS": list(cluster_bootstrap_ci(df, f"{m_macro}_VUS", f"{ref_m}_VUS")),
                    }
            out[bname] = {
                "n": int(len(df)),
                "n_dirty": int(rd.sum()),
                "n_zd": int((~rd).sum()),
                "r1_dirty_drift_pp": r1_drift if bname.startswith("R1") else 0.0,
                "best_trad_all": best_trad_all,
                "best_trad_nondirty": best_trad_nondirty,
                "best_macro_std": best_macro_std,
                "best_macro_any": best_macro_any,
                "methods": means,
                "bootstrap_cis": cis,
            }
    return out


# ==============================================================================
# MINE 4: Exact s_cons Diagnostic on R2-M Exathlon (0.25*std vs IQR/1.349)
# ==============================================================================
def run_mine4_r2_exathlon_diagnostic(gpu_id: int, tsfm_py: str) -> dict:
    code = f"""
import json, math, re, sys
from pathlib import Path
import numpy as np
import torch
from chronos import Chronos2Pipeline

sys.path.insert(0, {json.dumps(str(REPO_ROOT / 'src'))})
from paths import CLEAN_MANIFEST, get_chronos2_dir, resolve_csv_path
from macro_defenses import WINDOW, make_block_slices
from run_leakfree_protoB import get_event_spans, load_series_csv
from task2_b2_paano_complete import inject_contamination, stable_file_hash
from phase2_stream1_protoA_gaps_and_iqr import encode_chronos2_windows

dev = torch.device("cuda:{gpu_id}")
pipe = Chronos2Pipeline.from_pretrained(str(get_chronos2_dir()), device_map=str(dev), dtype=torch.bfloat16)
model = pipe.model.eval()
manifest = json.loads(CLEAN_MANIFEST.read_text())
rec_map = {{r["file"]: r for r in manifest["splits"]["M_Eva"]}}

def inspect_bank(zr_np, bank_dirty_mask, label):
    zr_g = torch.from_numpy(zr_np).to(device=dev, dtype=torch.float32)
    rr_d = torch.sqrt(torch.clamp(2.0 * (1.0 - (zr_g @ zr_g.T).clamp(max=1.0)), min=0.0))
    R = len(zr_np)
    bs = make_block_slices(R, 8)
    B_eff = len(bs)
    min_to_blk = torch.empty((R, B_eff), dtype=torch.float32, device=dev)
    own_blk = torch.empty(R, dtype=torch.int64, device=dev)
    for b, (lo, hi) in enumerate(bs):
        min_to_blk[:, b] = rr_d[:, lo:hi].min(dim=1).values
        own_blk[lo:hi] = b
    min_to_blk[torch.arange(R, device=dev), own_blk] = float("inf")
    s_cons = torch.sort(min_to_blk, dim=1).values[:, 2].cpu().numpy()

    med = float(np.median(s_cons))
    mad = 1.4826 * float(np.median(np.abs(s_cons - med)))
    q25, q65, q75 = [float(x) for x in np.percentile(s_cons, [25.0, 65.0, 75.0])]
    std25 = 0.25 * float(np.std(s_cons))
    iqr_sig = (q75 - q25) / 1.349
    sc_std = max(mad, std25, 1e-8)
    sc_iqr = max(mad, iqr_sig, 1e-8)
    thr_std = max(med + 2.5 * sc_std, q65)
    thr_iqr = max(med + 2.5 * sc_iqr, q65)
    k_std = s_cons <= thr_std
    k_iqr = s_cons <= thr_iqr
    d_m = bank_dirty_mask.astype(bool)
    return {{
        "case": label, "R": R, "rho_bank_pct": float(d_m.mean() * 100.0),
        "med": med, "mad": mad, "q25": q25, "q65": q65, "q75": q75,
        "std25": std25, "iqr_over_1349": iqr_sig,
        "thr_std": thr_std, "thr_iqr": thr_iqr,
        "s_cons_clean_med": float(np.median(s_cons[~d_m])) if (~d_m).any() else None,
        "s_cons_dirty_med": float(np.median(s_cons[d_m])) if d_m.any() else None,
        "dirty_kept_std_pct": float(k_std[d_m].mean() * 100.0) if d_m.any() else 0.0,
        "dirty_kept_iqr_pct": float(k_iqr[d_m].mean() * 100.0) if d_m.any() else 0.0,
        "clean_kept_std_pct": float(k_std[~d_m].mean() * 100.0) if (~d_m).any() else 0.0,
        "clean_kept_iqr_pct": float(k_iqr[~d_m].mean() * 100.0) if (~d_m).any() else 0.0,
    }}

out = []
# Case 1: Proto A 188_Exathlon
fn1 = "188_Exathlon_id_15_Facility_tr_12538_1st_12638.csv"
raw, labels = load_series_csv(resolve_csv_path(rec_map[fn1]))
T = len(labels)
tr = 12538
mid = tr + (T - tr) // 2
X_tr, y_tr = raw[tr:mid], labels[tr:mid]
N_tr = len(y_tr) - WINDOW + 1
wd = np.lib.stride_tricks.sliding_window_view(y_tr, WINDOW).max(axis=1) > 0
ref_ids = np.linspace(0, N_tr - 1, min(2048, N_tr), dtype=np.int64)
zr = encode_chronos2_windows(model, X_tr, ref_ids, dev, ch_batch=512)
out.append(inspect_bank(zr, wd[ref_ids], f"ProtoA | {{fn1}}"))

# Case 2: EventSplit M2@20% 180_Exathlon
fn2 = "180_Exathlon_id_7_Facility_tr_10766_1st_12590.csv"
raw, labels = load_series_csv(resolve_csv_path(rec_map[fn2]))
T = len(labels)
tr = 10766
X_tr_c, X_te, y_te = raw[:tr], raw[tr:T], labels[tr:T]
evs = get_event_spans(y_te)
mid_k = len(evs) // 2
donor_segs = [X_te[s:e].copy() for (s, e) in evs[:mid_k]]
rng = np.random.default_rng(2027 * 100003 + stable_file_hash(fn2) + 8 * 97)
X_d, y_d = inject_contamination(X_tr_c, donor_segs, 0.20, "M2_LocalOutbreak", rng)
N_tr2 = len(y_d) - WINDOW + 1
wd2 = np.lib.stride_tricks.sliding_window_view(y_d, WINDOW).max(axis=1) > 0
ref_ids2 = np.linspace(0, N_tr2 - 1, min(2048, N_tr2), dtype=np.int64)
zr2 = encode_chronos2_windows(model, X_d, ref_ids2, dev, ch_batch=512)
out.append(inspect_bank(zr2, wd2[ref_ids2], f"EventSplit M2@20% | {{fn2}}"))

print("DIAG_JSON:" + json.dumps(out))
"""
    proc = subprocess.run([tsfm_py, "-u", "-c", code], capture_output=True, text=True, check=True)
    for line in proc.stdout.splitlines():
        if line.startswith("DIAG_JSON:"):
            return {"exathlon_cases": json.loads(line[len("DIAG_JSON:") :])}
    raise RuntimeError("No DIAG_JSON returned")


def write_report(m1: dict, m2: dict, m3: dict, m4: dict) -> None:
    md = ["# Pre-Stage 3 四大隐藏雷区收口报告（全部实测核验）\n"]

    # --- Mine 1 ---
    md.append("## 雷区 1：CrossSeries 39 条 SHA-256 重复供体三范式统一去重（`U=290, M=131`）与 Table 5 同步重算\n")
    md.append("- 精确剔除同 split/供体池内存在整文件 SHA-256 重复的 39 条目标序列（`U_Eva: 310 → 290` 剔 20 条；`M_Eva: 150 → 131` 剔 19 条），R1 / R2 / R3 三大范式 100% 统一在完全一致的 `U=290, M=131` 无重复供体队列上重算 3 种子 Mean ± SD。\n")

    md.append("### 1.1 去重前后关键对照（`ρ = 20%`, `AP / VUS-PR`, `%`）\n")
    md.append("| 范式 | 分区 | 形态 | 队列 | `Dirty 3-NN` | `Macro-3a` (`ΔAP`) | `Macro-3b-std` (`ΔAP`) | `Macro-3b-IQR` (`ΔAP`) | `OrCB` |")
    md.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for bkey in ("R1_PaAno", "R2_Chronos2", "R3_RawRobust"):
        for sp in ("U_Eva", "M_Eva"):
            for tag, lbl in [("full", "原全队列"), ("dedup", "**去重(290/131)**")]:
                sd = m1["cross_series"][bkey][sp][tag]
                nf = sd["n_files"]
                for morph in MORPHS:
                    mdict = sd["morphs"][morph]
                    d_ap, d_v = mdict["dirty_3nn"]["AP"][-1], mdict["dirty_3nn"]["VUS"][-1]
                    a_ap, a_v, a_g = mdict["p3a_B10_m4"]["AP"][-1], mdict["p3a_B10_m4"]["VUS"][-1], mdict["p3a_B10_m4"]["gain20_AP"]
                    b_std_k = "p3b_B8_m3_std25" if "p3b_B8_m3_std25" in mdict else "p3b_B8_m3_mad25"
                    bs_ap, bs_v, bs_g = mdict[b_std_k]["AP"][-1], mdict[b_std_k]["VUS"][-1], mdict[b_std_k]["gain20_AP"]
                    if "p3b_B8_m3_iqr25" in mdict:
                        bi_ap, bi_v, bi_g = mdict["p3b_B8_m3_iqr25"]["AP"][-1], mdict["p3b_B8_m3_iqr25"]["VUS"][-1], mdict["p3b_B8_m3_iqr25"]["gain20_AP"]
                        bi_str = f"`{bi_ap:.2f}/{bi_v:.2f}` (`{bi_g:+.2f}`)"
                    else:
                        bi_str = "—"
                    o_ap, o_v = mdict["oracle_cb"]["AP"][-1], mdict["oracle_cb"]["VUS"][-1]
                    md.append(
                        f"| `{bkey}` | `{sp}` | `{morph}` | {lbl} (`n={nf}`) | `{d_ap:.2f}/{d_v:.2f}` | "
                        f"`{a_ap:.2f}/{a_v:.2f}` (`{a_g:+.2f}`) | `{bs_ap:.2f}/{bs_v:.2f}` (`{bs_g:+.2f}`) | {bi_str} | `{o_ap:.2f}/{o_v:.2f}` |"
                    )
    md.append("")

    md.append("### 1.2 Table 5 编码器污染免疫（R1 Native PaAno @ `ρ = 20%`, 3 Seeds Mean ± SD）\n")
    md.append("| 协议（队列） | 分区 | 形态 | `Dirty 3-NN` `ΔAP / ΔVUS` | `Macro-3a` `ΔAP / ΔVUS` | `Macro-3b-std` `ΔAP / ΔVUS` | `OrCB` `ΔAP / ΔVUS` |")
    md.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for ptag in ("B_EventSplit", "B_CrossSeries_Full", "B_CrossSeries_Dedup"):
        for sp in ("U_Eva", "M_Eva"):
            nf = m1["table5_encoder_immunity"][ptag][sp]["n_files"]
            for morph in MORPHS:
                mv = m1["table5_encoder_immunity"][ptag][sp]["morphs"][morph]
                cells = []
                for mk in ("dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_mad25", "oracle_cb"):
                    v = mv[mk]
                    cells.append(f"`{v['dAP_mean']:+.2f}±{v['dAP_sd']:.2f} / {v['dVUS_mean']:+.2f}±{v['dVUS_sd']:.2f}`")
                md.append(f"| `{ptag}` (`n={nf}`) | `{sp}` | `{morph}` | " + " | ".join(cells) + " |")
    md.append("")

    # --- Mine 2 ---
    md.append("## 雷区 2：Table 6 与端到端延迟 16.7× 差异破案与统一口径重测（独占安静 GPU）\n")
    md.append(f"- **根因查实**：{m2['root_cause']}\n")
    md.append("### 2.1 Table 6 统一重测（`R=2048, D=64, N_ev=10,000`, `≥15` Warmups + `cuda.synchronize()` + `.cpu()` 回传）\n")
    md.append("| 方法 | `R_eff` | **主口径 GEMM Build (ms)** | **主口径 GEMM Infer (ms)** | 对照 Exact no-MM Build (ms) | 对照 Exact no-MM Infer (ms) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for mk, vg in m2["table6_gemm_default"].items():
        vn = m2["table6_exact_nomm"][mk]
        md.append(
            f"| `{mk}` | `{vg['R_eff']}` | `{vg['build_med_ms']:.2f} ± {vg['build_iqr_ms']:.2f}` | "
            f"**`{vg['infer_med_ms']:.2f} ± {vg['infer_iqr_ms']:.2f}`** | "
            f"`{vn['build_med_ms']:.2f} ± {vn['build_iqr_ms']:.2f}` | `{vn['infer_med_ms']:.2f} ± {vn['infer_iqr_ms']:.2f}` |"
        )
    md.append("")

    md.append("### 2.2 End-to-End GPU 延迟与 Table 6 严格对齐（均含 `.cpu()` 回传）\n")
    md.append("| 配置 | `D_feat` | 窗数 | Encode (ms) | **GEMM Search (ms)** | **GEMM E2E (ms)** | no-MM Search (ms) | no-MM E2E (ms) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cfg, v in m2["e2e_reconciled_gpu"].items():
        md.append(
            f"| `{cfg}` | `{v['D_feat']}` | `{v['n_windows']}` | `{v['encode_med_ms']:.2f}` | "
            f"**`{v['search_gemm_ms']:.2f}`** | **`{v['e2e_gemm_ms']:.2f}`** | "
            f"`{v['search_nomm_ms']:.2f}` | `{v['e2e_nomm_ms']:.2f}` |"
        )
    md.append("")

    # --- Mine 3 ---
    md.append("## 雷区 3：Table 2 全 6 赛道零缺失总表与更新后最强传统基线 Bootstrap 95% CI\n")
    md.append("### 3.1 六赛道更新后的最强传统基线与 5,000 次跨源聚类 Bootstrap 95% CI\n")
    md.append("| 赛道 | 最强非 Dirty 传统基线 (AP/VUS) | 最强 Macro (`std` / `IQR`) | `Macro-3a vs 最强基线` ΔAP [CI] | `Macro-3b-std vs 最强基线` ΔAP [CI] | `Macro-3b-IQR vs 最强基线` ΔAP [CI] |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for trk, d in m3.items():
        bt = d["best_trad_nondirty"]
        bt_m = d["methods"][bt]
        ms = d["methods"]["p3b_B8_m3_std25"]
        mi = d["methods"]["p3b_B8_m3_iqr25"]
        ma = d["methods"]["p3a_B10_m4"]
        c_3a = d["bootstrap_cis"]["p3a_B10_m4_vs_best_trad_nondirty"]["AP"]
        c_3bs = d["bootstrap_cis"]["p3b_B8_m3_std25_vs_best_trad_nondirty"]["AP"]
        c_3bi = d["bootstrap_cis"]["p3b_B8_m3_iqr25_vs_best_trad_nondirty"]["AP"]
        md.append(
            f"| `{trk}` (`n={d['n']}`) | `{bt}` (`{bt_m['All_AP']:.2f}/{bt_m['All_VUS']:.2f}`) | "
            f"`3a={ma['All_AP']:.2f}`, `3b-std={ms['All_AP']:.2f}`, `3b-iqr={mi['All_AP']:.2f}` | "
            f"`{c_3a[0]:+.2f} [{c_3a[1]:+.2f}, {c_3a[2]:+.2f}] ({c_3a[3]}/{c_3a[4]})` | "
            f"`{c_3bs[0]:+.2f} [{c_3bs[1]:+.2f}, {c_3bs[2]:+.2f}] ({c_3bs[3]}/{c_3bs[4]})` | "
            f"`{c_3bi[0]:+.2f} [{c_3bi[1]:+.2f}, {c_3bi[2]:+.2f}] ({c_3bi[3]}/{c_3bi[4]})` |"
        )
    md.append("")

    md.append("### 3.2 六赛道全方法 `All-Valid AP / VUS-PR`（零缺失）\n")
    all_m_order = [
        "dirty_3nn", "order_k10", "order_k20", "b1_w2_ev3nn", "b1_w2_ev5th",
        "b1_selftrim_w2_10", "b2_rank_median", "norma_feat", "softpatch_excl_lof",
        "order_k_known_rho", "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb",
    ]
    tracks_order = ["R1_PaAno_U_Eva", "R1_PaAno_M_Eva", "R2_Chronos2_U_Eva", "R2_Chronos2_M_Eva", "R3_RawRobust_U_Eva", "R3_RawRobust_M_Eva"]
    md.append("| 方法 | " + " | ".join(f"`{t}`" for t in tracks_order) + " |")
    md.append("| :--- | " + " | ".join(":---:" for _ in tracks_order) + " |")
    for mk in all_m_order:
        vals = [f"`{m3[t]['methods'][mk]['All_AP']:.2f}/{m3[t]['methods'][mk]['All_VUS']:.2f}`" for t in tracks_order]
        md.append(f"| `{mk}` | " + " | ".join(vals) + " |")
    md.append("")

    # --- Mine 4 ---
    md.append("## 雷区 4：`R2-M` 上 `IQR/1.349` vs `0.25·std` 精确分布诊断与全篇统一口径\n")
    md.append("| 案例 | `ρ_bank%` | `med` | `MAD` | `0.25·std` | `IQR/1.349` | `thr_std` | `thr_iqr` | 脏窗留存 `std` → `IQR` | 正常窗留存 `std` → `IQR` |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c in m4["exathlon_cases"]:
        md.append(
            f"| `{c['case']}` | `{c['rho_bank_pct']:.1f}%` | `{c['med']:.4f}` | `{c['mad']:.4f}` | "
            f"`{c['std25']:.4f}` | `{c['iqr_over_1349']:.4f}` | `{c['thr_std']:.4f}` | `{c['thr_iqr']:.4f}` | "
            f"`{c['dirty_kept_std_pct']:.1f}%` → `{c['dirty_kept_iqr_pct']:.1f}%` | "
            f"`{c['clean_kept_std_pct']:.1f}%` → `{c['clean_kept_iqr_pct']:.1f}%` |"
        )
    md.append("")
    md.append("- **全篇统一命名与口径规范**：\n"
              "  1. Listing 1 主方法保留并明确命名为 **`Macro-3b-std`**（`scale = max(MAD, 0.25·std, 1e-8)`），与 §6.3 的“原始零方差静默通道输入缩放”划清边界。\n"
              "  2. 替换尺度算子变体明确命名为 **`Macro-3b-IQR`**（`scale = max(MAD, IQR/1.349, 1e-8)`），在所有表格（Part A/B/C/D）中严格显式区分 `Macro-3b-std` 与 `Macro-3b-IQR`，绝不混标为笼统的 `Macro-3b`。\n"
              "  3. Stream 3d 中的流式聚类对照统一如实标注为 **`SAND-style (Euclidean)`**。\n")

    (OUT_DIR / "PRE_STAGE3_CLOSURE_REPORT.md").write_text("\n".join(md))
    (OUT_DIR / "pre_stage3_closure.json").write_text(json.dumps({"mine1": m1, "mine2": m2, "mine3": m3, "mine4": m4}, indent=2))
    print(f"[PRE-STAGE3 CLOSURE WRITTEN] {OUT_DIR / 'PRE_STAGE3_CLOSURE_REPORT.md'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tsfm-py", required=True)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Running Mine 1: Dedup CrossSeries (290/131) + Table 5 ===", flush=True)
    m1 = run_mine1_dedup_cross_series()
    print("=== Running Mine 2: Unified Table 6 + E2E Timing ===", flush=True)
    m2 = run_mine2_unified_timing(args.gpu)
    print("=== Running Mine 3: Complete Table 2 + Updated Bootstrap CIs ===", flush=True)
    m3 = run_mine3_table2_and_cis()
    print("=== Running Mine 4: R2-M Exathlon s_cons Diagnostic ===", flush=True)
    m4 = run_mine4_r2_exathlon_diagnostic(args.gpu, args.tsfm_py)

    write_report(m1, m2, m3, m4)


if __name__ == "__main__":
    main()
