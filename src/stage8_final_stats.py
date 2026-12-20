#!/usr/bin/env python3
"""
Stage 8 Final Polish Stats & Lightweight Check:
  1) Zero-compute: Protocol A SHA-256 unique-hash equal-weight sensitivity across all 6 Table 3 tracks.
  2) Zero-compute: Table 1 prefix length (Med./Min. L_tr), block-starvation (L_tr/10 < W=96), and funnel audit.
  3) Lightweight (~1-2 min GPU): B_EventSplit R3-M (n=113, seed 2027) under sklearn RobustScaler
     at Clean(0%) and rho=20% (M1/M2/M3) comparing Dirty 3-NN, Macro-3a, Macro-3b-std, and OrCB.

Writes results/stage4_closure/stage8_final_stats.json (plus per-file CSV for Task 3).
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
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT, resolve_csv_path  # noqa: E402
from macro_defenses import WINDOW, compute_macro_3b_keep_mask, make_block_slices  # noqa: E402
from tsbad_eval import distribute_patch_scores_to_points, evaluate_score_official_tsbad, find_length_rank_official  # noqa: E402
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at  # noqa: E402
from run_leakfree_protoB import (  # noqa: E402
    MORPHS,
    RATES,
    get_event_spans,
    inject_contamination,
    load_series_csv,
    stable_file_hash,
)
from stage4_partB_aggregations import cluster_boot_ci_and_p, holm_bonferroni  # noqa: E402

OUT_DIR = REPO_ROOT / "results/stage4_closure"
DEDUP_JSON = REPO_ROOT / "results/phase2_experiments/pre_stage3_closure/dedup_cross_series_cohorts.json"
TRACKS = [
    ("R1_PaAno_U_Eva", "U_Eva"),
    ("R1_PaAno_M_Eva", "M_Eva"),
    ("R2_Chronos2_U_Eva", "U_Eva"),
    ("R2_Chronos2_M_Eva", "M_Eva"),
    ("R3_RawRobust_U_Eva", "U_Eva"),
    ("R3_RawRobust_M_Eva", "M_Eva"),
]
BEST_TRAD = {
    "R1_PaAno_U_Eva": "b1_w2_ev5th",
    "R1_PaAno_M_Eva": "order_k10",
    "R2_Chronos2_U_Eva": "b1_w2_ev5th",
    "R2_Chronos2_M_Eva": "order_k20",
    "R3_RawRobust_U_Eva": "b1_w2_ev3nn",
    "R3_RawRobust_M_Eva": "b1_w2_ev5th",
}


def compute_sha256_protoA_sensitivity(manifest: dict[str, Any]) -> dict[str, Any]:
    meta_by_split: dict[str, dict[str, dict[str, Any]]] = {}
    for sp in ("U_Eva", "M_Eva"):
        meta_by_split[sp] = {r["file"]: r for r in manifest["splits"][sp]}

    out: dict[str, Any] = {
        "tracks": {},
        "holm_18way_AP": {},
        "holm_18way_VUS": {},
        "reselected_holm_18way_AP": {},
        "reselected_holm_18way_VUS": {},
    }
    p_map_ap: dict[str, float] = {}
    p_map_vus: dict[str, float] = {}
    p_map_resel_ap: dict[str, float] = {}
    p_map_resel_vus: dict[str, float] = {}
    dup_info: dict[str, Any] = {}
    TRAD_CANDS = [
        "order_k10", "order_k20", "b1_w2_ev3nn", "b1_w2_ev5th",
        "b1_selftrim_w2_10", "b2_rank_median", "norma_feat", "softpatch_excl_lof",
    ]

    for tk, sp in TRACKS:
        df = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/pre_stage3_closure/table2_complete_{tk}.csv")
        df["sha256"] = df["file"].map(lambda f: meta_by_split[sp][f]["sha256"])
        df["source_group"] = df["file"].map(lambda f: meta_by_split[sp][f]["source_group"])

        if sp not in dup_info:
            vc = df["sha256"].value_counts()
            dup_hashes = vc[vc > 1]
            dup_src = df[df["sha256"].isin(dup_hashes.index)].groupby("source_group")["file"].count().to_dict()
            dup_info[sp] = {
                "n_files": int(len(df)),
                "n_unique_sha256": int(df["sha256"].nunique()),
                "n_duplicate_extra_files": int(len(df) - df["sha256"].nunique()),
                "n_hashes_with_dups": int(len(dup_hashes)),
                "dup_file_counts_by_source": {k: int(v) for k, v in sorted(dup_src.items())},
            }

        # Equal-weight per unique SHA-256 hash
        num_cols = [c for c in df.columns if c.endswith("_AP") or c.endswith("_VUS")]
        df_u = df.groupby("sha256", as_index=False).agg(
            {"source_group": "first", "file": "first", **{c: "mean" for c in num_cols}}
        )
        groups = df_u["source_group"].tolist()
        bt = BEST_TRAD[tk]

        means_orig = {}
        means_uniq = {}
        for m in ("dirty_3nn", bt, "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb"):
            key = "best_trad" if m == bt else m
            means_orig[key] = {
                "AP": round(float(df[f"{m}_AP"].mean()) * 100.0, 2),
                "VUS": round(float(df[f"{m}_VUS"].mean()) * 100.0, 2),
            }
            means_uniq[key] = {
                "AP": round(float(df_u[f"{m}_AP"].mean()) * 100.0, 2),
                "VUS": round(float(df_u[f"{m}_VUS"].mean()) * 100.0, 2),
            }

        # Self-masking loss (OrCB - Dirty)
        sm_ap = cluster_boot_ci_and_p((df_u["oracle_cb_AP"] - df_u["dirty_3nn_AP"]).to_numpy() * 100.0, groups, n_boot=10000, seed=2027)
        sm_vus = cluster_boot_ci_and_p((df_u["oracle_cb_VUS"] - df_u["dirty_3nn_VUS"]).to_numpy() * 100.0, groups, n_boot=10000, seed=2027)

        # Macro vs Best Trad (fixed opponent from main cohort) AND vs re-selected unique-hash opponent
        bt_resel = max(TRAD_CANDS, key=lambda m: float(df_u[f"{m}_AP"].mean()))
        macro_tests = {}
        macro_tests_resel = {}
        for m in ("p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25"):
            res_ap = cluster_boot_ci_and_p((df_u[f"{m}_AP"] - df_u[f"{bt}_AP"]).to_numpy() * 100.0, groups, n_boot=10000, seed=2027)
            res_vus = cluster_boot_ci_and_p((df_u[f"{m}_VUS"] - df_u[f"{bt}_VUS"]).to_numpy() * 100.0, groups, n_boot=10000, seed=2027)
            macro_tests[m] = {"AP": res_ap, "VUS": res_vus}
            p_map_ap[f"{tk}::{m}"] = res_ap["p_two_sided"]
            p_map_vus[f"{tk}::{m}"] = res_vus["p_two_sided"]

            r2_ap = cluster_boot_ci_and_p((df_u[f"{m}_AP"] - df_u[f"{bt_resel}_AP"]).to_numpy() * 100.0, groups, n_boot=10000, seed=2027)
            r2_vus = cluster_boot_ci_and_p((df_u[f"{m}_VUS"] - df_u[f"{bt_resel}_VUS"]).to_numpy() * 100.0, groups, n_boot=10000, seed=2027)
            macro_tests_resel[m] = {"AP": r2_ap, "VUS": r2_vus}
            p_map_resel_ap[f"{tk}::{m}"] = r2_ap["p_two_sided"]
            p_map_resel_vus[f"{tk}::{m}"] = r2_vus["p_two_sided"]

        out["tracks"][tk] = {
            "n_files": int(len(df)),
            "n_unique_sha256": int(len(df_u)),
            "best_trad_key": bt,
            "best_trad_reselected_key": bt_resel,
            "best_trad_reselected_AP": round(float(df_u[f"{bt_resel}_AP"].mean()) * 100.0, 2),
            "best_trad_reselected_VUS": round(float(df_u[f"{bt_resel}_VUS"].mean()) * 100.0, 2),
            "file_mean": means_orig,
            "unique_sha256_mean": means_uniq,
            "self_masking_unique_sha256": {"AP": sm_ap, "VUS": sm_vus},
            "macro_vs_best_trad_unique_sha256": macro_tests,
            "macro_vs_reselected_trad_unique_sha256": macro_tests_resel,
        }

    out["duplicate_summary"] = dup_info
    out["holm_18way_AP"] = holm_bonferroni(p_map_ap)
    out["holm_18way_VUS"] = holm_bonferroni(p_map_vus)
    out["sig_18way_AP_list"] = [k for k, v in out["holm_18way_AP"].items() if v["sig_holm_005"]]
    out["sig_18way_VUS_list"] = [k for k, v in out["holm_18way_VUS"].items() if v["sig_holm_005"]]
    out["reselected_holm_18way_AP"] = holm_bonferroni(p_map_resel_ap)
    out["reselected_holm_18way_VUS"] = holm_bonferroni(p_map_resel_vus)
    out["reselected_sig_18way_AP_list"] = [k for k, v in out["reselected_holm_18way_AP"].items() if v["sig_holm_005"]]
    out["reselected_sig_18way_VUS_list"] = [k for k, v in out["reselected_holm_18way_VUS"].items() if v["sig_holm_005"]]
    return out


def compute_table1_prefix_and_funnel(manifest: dict[str, Any], cached_funnel: dict[str, Any] | None = None) -> dict[str, Any]:
    dedup = json.loads(DEDUP_JSON.read_text())
    meta_by_split = {sp: {r["file"]: r for r in manifest["splits"][sp]} for sp in ("U_Eva", "M_Eva")}

    # Exact cohorts matching Table 1
    cohorts: dict[str, tuple[str, list[str], str]] = {}
    for sp in ("U_Eva", "M_Eva"):
        pa_df = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/pre_stage3_closure/table2_complete_R1_PaAno_{sp}.csv")
        cohorts[f"ProtoA_{sp}"] = (sp, pa_df["file"].tolist(), "protoA")

        es_dir = REPO_ROOT / f"results/leakfree_protoB_event_split/r3_raw/runs/{sp}_seed2027"
        es_files = sorted(p.stem + ".csv" for p in es_dir.glob("*.json"))
        cohorts[f"EventSplit_{sp}"] = (sp, es_files, "event_split")

        cs_key = "U_Eva_keep_290" if sp == "U_Eva" else "M_Eva_keep_131"
        cohorts[f"CrossDedup_{sp}"] = (sp, sorted(dedup[cs_key]), "cross_series")

    cohort_stats: dict[str, Any] = {}
    for cname, (sp, files, mode) in cohorts.items():
        l_tr_list = []
        l_ev_list = []
        hashes = []
        srcs = set()
        es_run_dir = REPO_ROOT / f"results/leakfree_protoB_event_split/r3_raw/runs/{sp}_seed2027"
        for f in files:
            rec = meta_by_split[sp][f]
            T = int(rec["length"])
            tr = int(rec["nominal_tr_index"])
            hashes.append(rec["sha256"])
            srcs.add(rec["source_group"])
            if mode == "protoA":
                mid = tr + (T - tr) // 2
                l_tr_list.append(mid - tr)
                l_ev_list.append(T - mid)
            elif mode == "event_split":
                l_tr_list.append(tr)
                jp = es_run_dir / f"{Path(f).stem}.json"
                if jp.exists():
                    l_ev_list.append(int(json.loads(jp.read_text())["L_ev"]))
                else:
                    _, y_all = load_series_csv(resolve_csv_path(rec))
                    y_te = y_all[tr:]
                    evs = get_event_spans(y_te)
                    mk = len(evs) // 2
                    sp_pt = max(evs[mk - 1][1], (evs[mk - 1][1] + evs[mk][0]) // 2)
                    l_ev_list.append(int(len(y_te) - sp_pt))
            else:
                l_tr_list.append(tr)
                l_ev_list.append(T - tr)
        arr = np.asarray(l_tr_list, dtype=np.int64)
        arr_ev = np.asarray(l_ev_list, dtype=np.int64)
        n = len(arr)
        starve_b10 = int((arr < 10 * WINDOW).sum())  # L_tr / 10 < 96 <=> L_tr < 960
        starve_b8 = int((arr < 8 * WINDOW).sum())    # L_tr / 8 < 96 <=> L_tr < 768
        cohort_stats[cname] = {
            "n_files": n,
            "n_sources": len(srcs),
            "n_unique_sha256": len(set(hashes)),
            "n_dup_extra": n - len(set(hashes)),
            "med_L_tr": int(np.median(arr)),
            "min_L_tr": int(arr.min()),
            "max_L_tr": int(arr.max()),
            "p10_L_tr": int(np.percentile(arr, 10)),
            "med_L_ev": int(np.median(arr_ev)),
            "min_L_ev": int(arr_ev.min()),
            "n_Ltr_div10_lt_W96": starve_b10,
            "pct_Ltr_div10_lt_W96": round(100.0 * starve_b10 / n, 1),
            "n_Ltr_div8_lt_W96": starve_b8,
            "pct_Ltr_div8_lt_W96": round(100.0 * starve_b8 / n, 1),
        }

    # Exact funnel check on raw TSB-AD U_Eva (350) / M_Eva (180); reuse cached funnel when raw CSVs are absent (--quick)
    try:
        resolve_csv_path(manifest["splits"]["U_Eva"][0])
        raw_csv_available = True
    except FileNotFoundError:
        raw_csv_available = False

    if not raw_csv_available and cached_funnel is not None:
        return {"cohorts": cohort_stats, "funnel": cached_funnel}

    funnel: dict[str, Any] = {}
    for sp in ("U_Eva", "M_Eva"):
        recs = manifest["splits"][sp]
        pa_270_144 = set(pd.read_csv(REPO_ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv")["file"])
        pa_matched = set(pd.read_csv(REPO_ROOT / f"results/phase2_experiments/pre_stage3_closure/table2_complete_R1_PaAno_{sp}.csv")["file"])
        min_ltr_valid = 10**9
        min_lev_valid = 10**9
        reasons: dict[str, int] = {"y_ev_single_class": 0, "short_tr_or_ev": 0, "other": 0}
        for rec in recs:
            f = rec["file"]
            T = int(rec["length"])
            tr = int(rec["nominal_tr_index"])
            mid = tr + (T - tr) // 2
            L_tr, L_ev = mid - tr, T - mid
            if f in pa_270_144:
                min_ltr_valid = min(min_ltr_valid, L_tr)
                min_lev_valid = min(min_lev_valid, L_ev)
            else:
                _, y = load_series_csv(resolve_csv_path(rec))
                y_ev = y[mid:]
                if int(y_ev.sum()) == 0 or int(y_ev.sum()) == len(y_ev):
                    reasons["y_ev_single_class"] += 1
                elif L_tr < 256 or L_ev < 128:
                    reasons["short_tr_or_ev"] += 1
                else:
                    reasons["other"] += 1
        funnel[sp] = {
            "raw_total": len(recs),
            "protoA_valid_eval": len(pa_270_144),
            "protoA_matched_orcb": len(pa_matched),
            "excluded_from_raw_reasons": reasons,
            "excluded_rho_win_100": len(pa_270_144) - len(pa_matched),
            "valid_min_L_tr": int(min_ltr_valid),
            "valid_min_L_ev": int(min_lev_valid),
        }

    return {"cohorts": cohort_stats, "funnel": funnel}


def _eval_one(args):
    k, y_ev, sc, period = args
    return k, evaluate_score_official_tsbad(y_ev, sc, period, thre=250)


def run_eventsplit_r3m_robustscaler(manifest: dict[str, Any], gpu_id: int, eval_procs: int = 8) -> dict[str, Any]:
    t0 = time.monotonic()
    device = torch.device(f"cuda:{gpu_id}")
    es_dir = REPO_ROOT / "results/leakfree_protoB_event_split/r3_raw/runs/M_Eva_seed2027"
    valid_f = {p.stem + ".csv" for p in es_dir.glob("*.json")}
    recs = [r for r in manifest["splits"]["M_Eva"] if r["file"] in valid_f]
    assert len(recs) == 113

    full_cells = [("Clean_0", 0.0, "Clean")]
    for m in MORPHS:
        for r in RATES:
            full_cells.append((f"{m}_r{int(round(r*100)):02d}", r, m))
    r20_cells = [(cidx, cname, rho, morph) for cidx, (cname, rho, morph) in enumerate(full_cells) if rho == 0.20]

    def score_suite_r3(X_tr_u, X_ev_u, loc_u, sc_u, ref_ids, L_tr, L_ev, X_tr_clean_u=None):
        Z_tr = (X_tr_u - loc_u) / sc_u
        Z_ev = (X_ev_u - loc_u) / sc_u
        C = Z_tr.shape[1]
        D_w = C * WINDOW
        N_ev = L_ev - WINDOW + 1
        inv_sqrt_dw = 1.0 / math.sqrt(float(D_w))
        br_np = flatten_windows_at(Z_tr, ref_ids)
        R = len(ref_ids)
        k3 = min(3, R)

        # Macro-3b-std mask (B=8, m=3, kappa=2.5, exact no-MM pairwise cdist)
        with torch.inference_mode():
            br_g = torch.from_numpy(br_np).to(device=device, dtype=torch.float32)
            rr_d = torch.cdist(br_g, br_g, compute_mode="donot_use_mm_for_euclid_dist")
            excl_w = torch.from_numpy(np.abs(ref_ids[:, None] - ref_ids[None, :]) < WINDOW).to(device=device)
            rr_d.masked_fill_(excl_w, float("inf"))
            keep_3b = compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="std")
            del rr_d, excl_w

            # Macro-3a block slices (B=10, m=4)
            blk10 = make_block_slices(R, 10)
            m3a = min(4, len(blk10))

            view_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, WINDOW, axis=0)
            chunk = max(128, min(1024, 32768 // max(1, C)))
            sc_dirty = np.empty(N_ev, dtype=np.float64)
            sc_3a = np.empty(N_ev, dtype=np.float64)
            sc_3b = np.empty(N_ev, dtype=np.float64)
            k3_3b = min(3, int(keep_3b.sum()))
            keep_idx_t = torch.from_numpy(np.flatnonzero(keep_3b)).to(device=device, dtype=torch.long)

            for s in range(0, N_ev, chunk):
                e = min(s + chunk, N_ev)
                q_np = np.ascontiguousarray(view_ev[s:e], dtype=np.float32).reshape(e - s, D_w) * inv_sqrt_dw
                q_g = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
                d = torch.cdist(q_g, br_g, compute_mode="donot_use_mm_for_euclid_dist")
                sc_dirty[s:e] = torch.topk(d, k3, largest=False).values.mean(dim=1).cpu().numpy()
                d_3b = d.index_select(1, keep_idx_t)
                sc_3b[s:e] = torch.topk(d_3b, k3_3b, largest=False).values.mean(dim=1).cpu().numpy()
                blk_mins = torch.stack([d[:, lo:hi].min(dim=1).values for (lo, hi) in blk10], dim=1)
                sc_3a[s:e] = torch.kthvalue(blk_mins, m3a, dim=1).values.cpu().numpy()
            del br_g, keep_idx_t

            out = {
                "dirty_3nn": distribute_patch_scores_to_points(sc_dirty, WINDOW, L_ev),
                "p3a_B10_m4": distribute_patch_scores_to_points(sc_3a, WINDOW, L_ev),
                "p3b_B8_m3_std25": distribute_patch_scores_to_points(sc_3b, WINDOW, L_ev),
            }

            if X_tr_clean_u is not None:
                Z_tr_c = (X_tr_clean_u - loc_u) / sc_u
                bc_np = flatten_windows_at(Z_tr_c, ref_ids)
                bc_g = torch.from_numpy(bc_np).to(device=device, dtype=torch.float32)
                sc_orcb = np.empty(N_ev, dtype=np.float64)
                for s in range(0, N_ev, chunk):
                    e = min(s + chunk, N_ev)
                    q_np = np.ascontiguousarray(view_ev[s:e], dtype=np.float32).reshape(e - s, D_w) * inv_sqrt_dw
                    q_g = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
                    dc = torch.cdist(q_g, bc_g, compute_mode="donot_use_mm_for_euclid_dist")
                    sc_orcb[s:e] = torch.topk(dc, k3, largest=False).values.mean(dim=1).cpu().numpy()
                del bc_g
                out["oracle_cb"] = distribute_patch_scores_to_points(sc_orcb, WINDOW, L_ev)
        return out

    seed = 2027
    rows = []
    print(f"[Stage 8] Running B_EventSplit R3-M (n=113, seed={seed}) under sklearn RobustScaler on GPU {gpu_id}...", flush=True)
    with ProcessPoolExecutor(max_workers=eval_procs) as pool:
        for idx_r, rec in enumerate(recs, 1):
            fn = rec["file"]
            tr = int(rec["nominal_tr_index"])
            raw, labels = load_series_csv(resolve_csv_path(rec))
            T, C = raw.shape
            X_tr_clean = raw[:tr]
            X_te_full, y_te_full = raw[tr:T], labels[tr:T]
            evs = get_event_spans(y_te_full)
            mid_k = len(evs) // 2
            left_end = evs[mid_k - 1][1]
            right_start = evs[mid_k][0]
            split_pt = max(left_end, (left_end + right_start) // 2)
            X_ev, y_ev = X_te_full[split_pt:], y_te_full[split_pt:]
            donor_segs = [X_te_full[s:e].copy() for (s, e) in evs[:mid_k]]

            L_tr, L_ev = len(X_tr_clean), len(y_ev)
            N_tr = L_tr - WINDOW + 1
            R = min(2048, N_tr)
            ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
            period = find_length_rank_official(X_ev[:, 0], rank=1)
            fhash = stable_file_hash(fn)

            jobs = []
            # Clean(0%)
            loc_c, sc_c = fit_scaler(X_tr_clean, "RobustScaler_sklearn")
            sc0 = score_suite_r3(X_tr_clean, X_ev, loc_c, sc_c, ref_ids, L_tr, L_ev, X_tr_clean_u=None)
            for mk, arr in sc0.items():
                jobs.append((("Clean_0", mk), y_ev, arr, period))

            # rho=20% M1/M2/M3
            for cidx, cname, rho, morph in r20_cells:
                rng = np.random.default_rng(seed * 100003 + fhash + cidx * 97)
                X_tr_d, _ = inject_contamination(X_tr_clean, donor_segs, rho, morph, rng)
                loc_d, sc_d = fit_scaler(X_tr_d, "RobustScaler_sklearn")
                scd = score_suite_r3(X_tr_d, X_ev, loc_d, sc_d, ref_ids, L_tr, L_ev, X_tr_clean_u=X_tr_clean)
                for mk, arr in scd.items():
                    jobs.append(((morph, mk), y_ev, arr, period))

            res_map = dict(pool.map(_eval_one, jobs))
            row = {"file": fn, "source_group": rec["source_group"], "seed": seed}
            for (tag, mk), met in res_map.items():
                row[f"{tag}__{mk}_AP"] = met["AP"] * 100.0
                row[f"{tag}__{mk}_VUS"] = met["VUS_PR"] * 100.0
            rows.append(row)
            if idx_r % 25 == 0 or idx_r == len(recs):
                print(f"  [RobustScaler ES R3-M] {idx_r}/{len(recs)} ({time.monotonic()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "stage8_eventsplit_r3m_robustscaler_s2027.csv"
    df.to_csv(csv_path, index=False)

    # Also load Table 5 High-Breakdown seed 2027 for apples-to-apples reference
    hb_rows = []
    for p in sorted(es_dir.glob("*.json")):
        d = json.loads(p.read_text())
        r = {"file": d["file"]}
        for tag, ckey in [("Clean_0", "Clean_0"), ("M1_SingleLong", "M1_SingleLong_r20"), ("M2_LocalOutbreak", "M2_LocalOutbreak_r20"), ("M3_HighFreqRecur", "M3_HighFreqRecur_r20")]:
            mets = d["cells"][ckey].get("metrics", d["cells"][ckey])
            for mk in ("dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_std25", "oracle_cb"):
                key = "p3b_B8_m3_mad25" if mk == "p3b_B8_m3_std25" and mk not in mets else mk
                r[f"{tag}__{mk}_AP"] = mets[key]["AP"] * 100.0
                r[f"{tag}__{mk}_VUS"] = mets[key]["VUS_PR"] * 100.0
        hb_rows.append(r)
    df_hb = pd.DataFrame(hb_rows)

    summary = {"n_files": int(len(df)), "seed": seed, "elapsed_sec": round(time.monotonic() - t0, 1), "cells": {}}
    groups = df["source_group"].tolist()
    for tag in ("Clean_0", "M1_SingleLong", "M2_LocalOutbreak", "M3_HighFreqRecur"):
        cdict: dict[str, Any] = {}
        for mk in ("dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_std25", "oracle_cb"):
            col_ap = f"{tag}__{mk}_AP"
            if col_ap in df.columns:
                cdict[mk] = {
                    "RobustScaler_AP": round(float(df[col_ap].mean()), 2),
                    "RobustScaler_VUS": round(float(df[f"{tag}__{mk}_VUS"].mean()), 2),
                    "HB_s2027_AP": round(float(df_hb[col_ap].mean()), 2) if col_ap in df_hb.columns else None,
                    "HB_s2027_VUS": round(float(df_hb[f"{tag}__{mk}_VUS"].mean()), 2) if col_ap in df_hb.columns else None,
                }
        # Deltas vs Dirty 3-NN under RobustScaler
        if tag != "Clean_0":
            cdict["Robust_3bstd_minus_Dirty_AP"] = cluster_boot_ci_and_p(
                (df[f"{tag}__p3b_B8_m3_std25_AP"] - df[f"{tag}__dirty_3nn_AP"]).to_numpy(), groups, n_boot=5000, seed=2027
            )
            cdict["Robust_3a_minus_Dirty_AP"] = cluster_boot_ci_and_p(
                (df[f"{tag}__p3a_B10_m4_AP"] - df[f"{tag}__dirty_3nn_AP"]).to_numpy(), groups, n_boot=5000, seed=2027
            )
            cdict["Robust_BankLoss_Dirty_minus_OrCB_AP"] = round(
                float((df[f"{tag}__dirty_3nn_AP"] - df[f"{tag}__oracle_cb_AP"]).mean()), 2
            )
            cdict["Robust_OrCB20_minus_Clean0_AP"] = round(
                float((df[f"{tag}__oracle_cb_AP"] - df["Clean_0__dirty_3nn_AP"]).mean()), 2
            )
        else:
            cdict["Robust_3bstd_minus_Dirty_AP"] = round(
                float((df["Clean_0__p3b_B8_m3_std25_AP"] - df["Clean_0__dirty_3nn_AP"]).mean()), 2
            )
            cdict["Robust_3a_minus_Dirty_AP"] = round(
                float((df["Clean_0__p3a_B10_m4_AP"] - df["Clean_0__dirty_3nn_AP"]).mean()), 2
            )
        summary["cells"][tag] = cdict
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=3)
    ap.add_argument("--eval-procs", type=int, default=8)
    ap.add_argument("--skip-gpu", action="store_true", help="Reuse cached RobustScaler ES R3-M summary in quick mode.")
    args = ap.parse_args()

    manifest = json.loads(CLEAN_MANIFEST.read_text())
    print("=== [1/3] Computing Protocol A SHA-256 unique-hash sensitivity ===", flush=True)
    sha_res = compute_sha256_protoA_sensitivity(manifest)
    print("Duplicate summary:", json.dumps(sha_res["duplicate_summary"], indent=2))
    print("18-way Holm sig (AP, fixed opp):", sha_res["sig_18way_AP_list"])
    print("18-way Holm sig (AP, reselected opp):", sha_res["reselected_sig_18way_AP_list"])
    print("18-way Holm sig (VUS, fixed opp):", sha_res["sig_18way_VUS_list"])

    out_path = OUT_DIR / "stage8_final_stats.json"
    prev_json = json.loads(out_path.read_text()) if out_path.exists() else {}
    cached_funnel = prev_json.get("table1_prefix_and_funnel", {}).get("funnel")

    print("\n=== [2/3] Computing Table 1 prefix length & starvation stats ===", flush=True)
    t1_res = compute_table1_prefix_and_funnel(manifest, cached_funnel=cached_funnel)
    print(json.dumps(t1_res, indent=2))

    if args.skip_gpu and out_path.exists():
        print("\n=== [3/3] Reusing cached B_EventSplit R3-M RobustScaler summary (--skip-gpu) ===", flush=True)
        rs_res = prev_json["eventsplit_r3m_robustscaler_s2027"]
        # Earlier caches called the MAD plus 0.25*std fallback "mad25".
        # Recover the seed-specific comparator from the original 113 files.
        folder = REPO_ROOT / "results/leakfree_protoB_event_split/r3_raw/runs/M_Eva_seed2027"
        cells = [json.loads(p.read_bytes())["cells"] for p in sorted(folder.glob("*.json"))]
        assert len(cells) == 113
        for tag, summary in rs_res["cells"].items():
            rows = [c[tag if tag == "Clean_0" else tag + "_r20"]["metrics"] for c in cells]
            paired = [r["p3b_B8_m3_std25"] if "p3b_B8_m3_std25" in r else r["p3b_B8_m3_mad25"] for r in rows]
            for key, col in (("AP", "AP"), ("VUS_PR", "VUS")):
                summary["p3b_B8_m3_std25"][f"HB_s2027_{col}"] = round(float(np.mean([r[key] for r in paired])) * 100, 2)
    else:
        print("\n=== [3/3] Running B_EventSplit R3-M (n=113, seed 2027) RobustScaler check ===", flush=True)
        rs_res = run_eventsplit_r3m_robustscaler(manifest, gpu_id=args.gpu, eval_procs=args.eval_procs)

    final = {
        "sha256_protoA_sensitivity": sha_res,
        "table1_prefix_and_funnel": t1_res,
        "eventsplit_r3m_robustscaler_s2027": rs_res,
    }
    out_path.write_text(json.dumps(final, indent=2))
    print(f"\n[SAVED] {out_path}", flush=True)
    print("\n=== RobustScaler ES R3-M (s2027) Summary ===")
    for tag, cd in rs_res["cells"].items():
        d_ap = cd["dirty_3nn"]["RobustScaler_AP"]
        a_ap = cd["p3a_B10_m4"]["RobustScaler_AP"]
        b_ap = cd["p3b_B8_m3_std25"]["RobustScaler_AP"]
        o_ap = cd["oracle_cb"]["RobustScaler_AP"] if "oracle_cb" in cd else d_ap
        hb_d = cd["dirty_3nn"].get("HB_s2027_AP")
        hb_b = cd["p3b_B8_m3_std25"].get("HB_s2027_AP")
        print(f"  {tag:18s}: Robust D={d_ap:5.2f} 3a={a_ap:5.2f} 3b={b_ap:5.2f} OrCB={o_ap:5.2f} | HB_s2027 D={hb_d} 3b={hb_b}")


if __name__ == "__main__":
    main()
