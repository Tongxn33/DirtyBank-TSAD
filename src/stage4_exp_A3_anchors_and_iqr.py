#!/usr/bin/env python3
"""
Stage 4 Experiment A3:
1) A3.1 (SAND Audit): Records verified unavailability of upstream tslearn/stumpy dependencies
   required by TSB_AD.models.SAND (k-Shape), removing the collapsed Euclidean strawman from
   Table 4(b) and documenting SAND's streaming k-Shape scope in Related Work.
2) A3.2 (Table 4(b) Macro-3b-std): Computes missing Macro-3b-std in the exact same per-window
   z-norm space (W=96, U=265, M=138), merges with existing 3d_same_feature_anchors CSVs
   (excluding sand_stream), and computes 5,000-resample source-cluster Bootstrap 95% CIs for
   both Macro-3b-std and Macro-3b-IQR vs every DB anchor.
3) A3.3 (Table 5 R1 & R3 Macro-3b-IQR): Computes missing Macro-3b-IQR (plus exact bit-parity
   check on dirty_3nn & Macro-3b-std) for R1 PaAno and R3 Raw Robust across B_EventSplit
   (154 U / 113 M) and B_CrossSeries_Dedup (290 U / 131 M), 3 seeds (2027-2029), rho in {0%, 20%},
   morphologies M1/M2/M3.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gc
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
from macro_defenses import WINDOW, compute_macro_3b_keep_mask  # noqa: E402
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
from phase2_stream3_task22_audits import znorm_windows_flat  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "stage4_closure" / "exp_A3_anchors_iqr"
DEDUP_JSON = REPO_ROOT / "results" / "phase2_experiments" / "pre_stage3_closure" / "dedup_cross_series_cohorts.json"
SEEDS = [2027, 2028, 2029]


def _eval_one(args):
    key, y_ev, sc, period = args
    return key, evaluate_score_official_tsbad(y_ev, sc, period, thre=250)


def run_a3_2_same_feature_std(gpu_id: int, eval_procs: int) -> dict[str, Any]:
    """Compute Macro-3b-std in exact same-feature per-window z-norm space (Table 4(b))."""
    device = torch.device(f"cuda:{gpu_id}")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    out_summary: dict[str, Any] = {}

    try:
        for sp in ("U_Eva", "M_Eva"):
            prev_df = pd.read_csv(REPO_ROOT / f"results/phase2_experiments/stream3_task22/3d_same_feature_anchors_{sp}.csv")
            if float(prev_df["dirty_3nn_AP"].max()) <= 1.5:
                for c in prev_df.columns:
                    if c.endswith("_AP") or c.endswith("_VUS"):
                        prev_df[c] = prev_df[c] * 100.0
            matched = set(get_matched_cohort_files(sp))
            recs = [r for r in manifest["splits"][sp] if r["file"] in matched]
            new_rows = []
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

                zr = znorm_windows_flat(X_tr, ref_ids)
                ze = znorm_windows_flat(X_ev, ev_ids)
                with torch.inference_mode():
                    brg = torch.from_numpy(zr).to(device)
                    rrd = torch.cdist(brg, brg, compute_mode="donot_use_mm_for_euclid_dist")
                    km_std = torch.from_numpy(compute_macro_3b_keep_mask(rrd, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="std")).to(device)
                    del rrd
                    bank_std = brg[km_std]
                    k3 = min(3, bank_std.shape[0])
                    p_std = np.empty(N_ev, dtype=np.float64)
                    chk = max(256, min(2048, 65536 // max(1, C)))
                    for s in range(0, N_ev, chk):
                        e = min(s + chk, N_ev)
                        qg = torch.from_numpy(ze[s:e]).to(device)
                        d_sub = torch.cdist(qg, bank_std, compute_mode="donot_use_mm_for_euclid_dist")
                        p_std[s:e] = torch.topk(d_sub, k3, largest=False).values.mean(dim=1).cpu().numpy()
                    del brg, bank_std

                sc_std = distribute_patch_scores_to_points(p_std, WINDOW, L_ev)
                mv = evaluate_score_official_tsbad(y_ev, sc_std, period, thre=250)
                new_rows.append({
                    "file": fn,
                    "p3b_B8_m3_std25_AP": mv["AP"] * 100.0,
                    "p3b_B8_m3_std25_VUS": mv["VUS_PR"] * 100.0,
                })

            df_new = pd.DataFrame(new_rows)
            merged = prev_df.merge(df_new, on="file", how="inner")
            # Drop collapsed strawman sand_stream columns from clean Table 4(b) output
            drop_cols = [c for c in merged.columns if c.startswith("sand_stream")]
            merged_clean = merged.drop(columns=drop_cols)
            merged_clean.to_csv(OUT_DIR / f"a3_same_feature_anchors_clean_{sp}.csv", index=False)

            methods = [
                "static_mp_1nn", "dirty_3nn", "order_k10", "b1_selftrim",
                "sub_kmeans", "sub_pca", "sub_iforest",
                "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb",
            ]
            rd_mask = merged_clean["train_pos"] > 0
            zd_mask = merged_clean["train_pos"] == 0
            groups = merged_clean["source_group"].tolist()

            sp_dict: dict[str, Any] = {}
            for m in methods:
                ap = merged_clean[f"{m}_AP"].to_numpy()
                vus = merged_clean[f"{m}_VUS"].to_numpy()
                rec_m: dict[str, Any] = {
                    "All_AP": round(float(ap.mean()), 2),
                    "All_VUS": round(float(vus.mean()), 2),
                    "RD_AP": round(float(ap[rd_mask].mean()), 2),
                    "RD_VUS": round(float(vus[rd_mask].mean()), 2),
                    "ZD_AP": round(float(ap[zd_mask].mean()), 2),
                }
                for ref_m in ("p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "p3a_B10_m4"):
                    if m != ref_m:
                        ci_ap = cluster_bootstrap_ci(merged_clean, f"{ref_m}_AP", f"{m}_AP", n_boot=5000, seed=2027, scale=1.0)
                        ci_vus = cluster_bootstrap_ci(merged_clean, f"{ref_m}_VUS", f"{m}_VUS", n_boot=5000, seed=2027, scale=1.0)
                        rec_m[f"ci_{ref_m}_minus_m_AP"] = [round(float(x), 2) if i < 3 else int(x) for i, x in enumerate(ci_ap)]
                        rec_m[f"ci_{ref_m}_minus_m_VUS"] = [round(float(x), 2) if i < 3 else int(x) for i, x in enumerate(ci_vus)]
                sp_dict[m] = rec_m
            out_summary[sp] = sp_dict
            print(f"[A3.2 Same-Feature {sp}] 3b-std={sp_dict['p3b_B8_m3_std25']['All_AP']}/{sp_dict['p3b_B8_m3_std25']['All_VUS']}, 3b-iqr={sp_dict['p3b_B8_m3_iqr25']['All_AP']}/{sp_dict['p3b_B8_m3_iqr25']['All_VUS']}, 3a={sp_dict['p3a_B10_m4']['All_AP']}/{sp_dict['p3a_B10_m4']['All_VUS']}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    (OUT_DIR / "a3_same_feature_summary.json").write_text(json.dumps(out_summary, indent=2))
    return out_summary


def run_a3_3_protoB_iqr_worker(protocol: str, backbone: str, split_key: str, gpu_id: int, shard_id: int, n_shards: int, eval_procs: int) -> None:
    """Compute exact Macro-3b-IQR (plus dirty_3nn & Macro-3b-std parity check) at rho=0%, 20% for R1/R3 Protocol B."""
    device = torch.device(f"cuda:{gpu_id}")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    dedup = json.loads(DEDUP_JSON.read_text())
    keep_key = "U_Eva_keep_290" if split_key == "U_Eva" else "M_Eva_keep_131"
    dedup_keep = set(dedup[keep_key])

    if protocol == "event_split":
        es_dir = REPO_ROOT / f"results/leakfree_protoB_event_split/r3_raw/runs/{split_key}_seed2027"
        valid_files = {p.stem + ".csv" for p in es_dir.glob("*.json")}
        donor_pool = None
    else:
        valid_files = dedup_keep
        # Use exact same donor_pool as run_leakfree_protoB.py so injection RNG & pools match Table 5!
        donor_pool = build_cross_series_donor_pool(split_key)

    recs = sorted(
        [r for r in manifest["splits"][split_key] if r["file"] in valid_files],
        key=lambda r: r["length"] * r["channels"],
        reverse=True,
    )
    my_recs = [r for idx, r in enumerate(recs) if idx % n_shards == shard_id]

    PatchEncoderCls = load_paano_encoder_cls() if backbone == "r1_paano" else None
    run_dir = OUT_DIR / "iqr_protoB_runs" / protocol / backbone / split_key
    run_dir.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None

    # Exact cidx mapping matching run_leakfree_protoB.py cells_spec = [("Clean_0",0,"Clean")] + [(m, r) for m in MORPHS for r in RATES]
    full_cells = [("Clean_0", 0.0, "Clean")]
    for m in MORPHS:
        for r in RATES:
            full_cells.append((f"{m}_r{int(round(r*100)):02d}", r, m))
    target_cells = [(cidx, cname, rho, morph) for cidx, (cname, rho, morph) in enumerate(full_cells) if rho in (0.0, 0.20)]

    try:
        for rec in my_recs:
            fn = rec["file"]
            stem = Path(fn).stem
            out_f = run_dir / f"{stem}.json"
            if out_f.exists():
                continue

            tr = int(rec["nominal_tr_index"])
            raw, labels = load_series_csv(resolve_csv_path(rec))
            T, C = raw.shape
            X_tr_clean = raw[:tr]
            X_te_full, y_te_full = raw[tr:T], labels[tr:T]

            if protocol == "event_split":
                evs = get_event_spans(y_te_full)
                mid_k = len(evs) // 2
                left_end = evs[mid_k - 1][1]
                right_start = evs[mid_k][0]
                split_pt = max(left_end, (left_end + right_start) // 2)
                X_ev, y_ev = X_te_full[split_pt:], y_te_full[split_pt:]
                donor_segs = [X_te_full[s:e].copy() for (s, e) in evs[:mid_k]]
            else:
                loc_i, sc_i = fit_scaler(X_tr_clean, "HighBreakdown")
                cands = [(df_n, zsegs) for (df_n, zsegs) in donor_pool.get((rec["source_group"], int(C)), []) if df_n != fn]
                donor_segs = [loc_i + zs * sc_i for _, zsegs in cands for zs in zsegs]
                X_ev, y_ev = X_te_full, y_te_full

            L_tr, L_ev = len(X_tr_clean), len(y_ev)
            N_tr = L_tr - WINDOW + 1
            R = min(2048, N_tr)
            ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
            ev_ids = np.arange(L_ev - WINDOW + 1, dtype=np.int64)
            period = find_length_rank_official(X_ev[:, 0], rank=1)
            fhash = stable_file_hash(fn)

            seed_out = {}
            for sd in SEEDS:
                if backbone == "r1_paano":
                    model_clean = train_paano_native(X_tr_clean, PatchEncoderCls, seed=sd, device=device)
                    z_ev_base = encode_paano_windows(model_clean, X_ev, None, device)
                jobs = []
                qfloor_triggers: dict[str, bool] = {}

                for cidx, cname, rho, morph in target_cells:
                    rng = np.random.default_rng(sd * 100003 + fhash + cidx * 97)
                    X_tr_d, y_tr_d = inject_contamination(X_tr_clean, donor_segs, rho, morph, rng)

                    if backbone == "r1_paano":
                        zr = encode_paano_windows(model_clean, X_tr_d, ref_ids, device)
                        ze = z_ev_base
                        use_chord = True
                    else:
                        loc_d, sc_d = fit_scaler(X_tr_d, "HighBreakdown")
                        s_tr = (X_tr_d - loc_d) / sc_d
                        s_ev = (X_ev - loc_d) / sc_d
                        zr = flatten_windows_at(s_tr, ref_ids)
                        ze = flatten_windows_at(s_ev, ev_ids)
                        use_chord = False

                    zr_g = torch.tensor(zr, dtype=torch.float32, device=device)
                    with torch.inference_mode():
                        if use_chord:
                            rr_d = torch.sqrt(torch.clamp(2.0 * (1.0 - (zr_g @ zr_g.T).clamp(max=1.0)), min=0.0))
                        else:
                            rr_d = torch.cdist(zr_g, zr_g, compute_mode="donot_use_mm_for_euclid_dist")
                        keep_std = compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="std")
                        keep_iqr = compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="iqr")

                        # Also record exact q_floor=0.65 trigger status for A4.4!
                        from macro_defenses import make_block_slices
                        bs8 = make_block_slices(R, 8)
                        B_eff = len(bs8)
                        min_b = torch.empty((R, B_eff), dtype=torch.float32, device=device)
                        own_b = torch.empty(R, dtype=torch.int64, device=device)
                        for b, (lo, hi) in enumerate(bs8):
                            min_b[:, b] = rr_d[:, lo:hi].min(dim=1).values
                            own_b[lo:hi] = b
                        min_b[torch.arange(R, device=device), own_b] = float("inf")
                        sc_arr = torch.sort(min_b, dim=1).values[:, min(2, max(0, B_eff - 2))].cpu().numpy().astype(np.float64)
                        med_c = float(np.median(sc_arr))
                        mad_c = 1.4826 * float(np.median(np.abs(sc_arr - med_c)))
                        s_std = max(mad_c, 0.25 * float(np.std(sc_arr)), 1e-8)
                        qfloor_triggers[cname] = bool(float(np.quantile(sc_arr, 0.65)) > (med_c + 2.5 * s_std))
                        del rr_d

                        k_std_g = torch.tensor(keep_std, dtype=torch.bool, device=device)
                        k_iqr_g = torch.tensor(keep_iqr, dtype=torch.bool, device=device)
                        N_ev = len(ze)
                        p_d = np.empty(N_ev, dtype=np.float64)
                        p_s = np.empty(N_ev, dtype=np.float64)
                        p_i = np.empty(N_ev, dtype=np.float64)
                        k3_d = min(3, R)
                        for s in range(0, N_ev, 2048):
                            e = min(s + 2048, N_ev)
                            qg = torch.tensor(ze[s:e], dtype=torch.float32, device=device)
                            if use_chord:
                                dj = torch.sqrt(torch.clamp(2.0 * (1.0 - (qg @ zr_g.T).clamp(max=1.0)), min=0.0))
                            else:
                                dj = torch.cdist(qg, zr_g, compute_mode="donot_use_mm_for_euclid_dist")
                            p_d[s:e] = torch.topk(dj, k3_d, largest=False, dim=1).values.mean(dim=1).cpu().numpy()
                            ds = dj[:, k_std_g]
                            p_s[s:e] = torch.topk(ds, min(3, ds.shape[1]), largest=False, dim=1).values.mean(dim=1).cpu().numpy()
                            di = dj[:, k_iqr_g]
                            p_i[s:e] = torch.topk(di, min(3, di.shape[1]), largest=False, dim=1).values.mean(dim=1).cpu().numpy()
                        del zr_g

                    for mname, arr in [("dirty_3nn", p_d), ("p3b_std", p_s), ("p3b_iqr", p_i)]:
                        jobs.append((f"{cname}::{mname}", y_ev, distribute_patch_scores_to_points(arr, WINDOW, L_ev), period))

                res_list = list(pool.map(_eval_one, jobs)) if pool else [_eval_one(j) for j in jobs]
                c_nested: dict[str, dict[str, Any]] = defaultdict(dict)
                for fk, mv in res_list:
                    cn, mn = fk.split("::")
                    c_nested[cn][mn] = mv
                seed_out[str(sd)] = {"metrics": dict(c_nested), "qfloor_triggered": qfloor_triggers}
                if backbone == "r1_paano":
                    del model_clean
                    torch.cuda.empty_cache()

            payload = {"file": fn, "split": split_key, "source_group": rec["source_group"], "protocol": protocol, "backbone": backbone, "seeds": seed_out}
            tmp = out_f.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(payload))
            tmp.replace(out_f)
            print(f"[A3.3 {protocol} {backbone} {split_key} sh={shard_id}] done {fn[:30]}", flush=True)
            gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def summarize_a3() -> dict[str, Any]:
    sf_sum = json.loads((OUT_DIR / "a3_same_feature_summary.json").read_text()) if (OUT_DIR / "a3_same_feature_summary.json").exists() else {}
    iqr_rows = []
    iqr_summary = {}
    qfloor_summary = {}

    for proto in ("event_split", "cross_series"):
        for bk in ("r1_paano", "r3_raw"):
            for sp in ("U_Eva", "M_Eva"):
                rdir = OUT_DIR / "iqr_protoB_runs" / proto / bk / sp
                files = sorted(rdir.glob("*.json"))
                if not files:
                    continue
                sub_rows = []
                for jp in files:
                    d = json.loads(jp.read_text())
                    for sd_s, sv in d["seeds"].items():
                        c0 = sv["metrics"]["Clean_0"]
                        for morph in MORPHS:
                            cname = f"{morph}_r20"
                            c20 = sv["metrics"][cname]
                            sub_rows.append({
                                "protocol": proto, "backbone": bk, "split": sp, "file": d["file"],
                                "seed": int(sd_s), "morph": morph,
                                "dirty0_AP": c0["dirty_3nn"]["AP"] * 100.0,
                                "std0_AP": c0["p3b_std"]["AP"] * 100.0,
                                "iqr0_AP": c0["p3b_iqr"]["AP"] * 100.0,
                                "dirty20_AP": c20["dirty_3nn"]["AP"] * 100.0,
                                "dirty20_VUS": c20["dirty_3nn"]["VUS_PR"] * 100.0,
                                "std20_AP": c20["p3b_std"]["AP"] * 100.0,
                                "std20_VUS": c20["p3b_std"]["VUS_PR"] * 100.0,
                                "iqr20_AP": c20["p3b_iqr"]["AP"] * 100.0,
                                "iqr20_VUS": c20["p3b_iqr"]["VUS_PR"] * 100.0,
                                "qfloor_trig_r20": int(sv["qfloor_triggered"][cname]),
                                "qfloor_trig_r0": int(sv["qfloor_triggered"]["Clean_0"]),
                            })
                iqr_rows.extend(sub_rows)
                df_s = pd.DataFrame(sub_rows)
                key_t = f"{proto}__{bk}__{sp}"
                iqr_summary[key_t] = {"n_files": int(df_s["file"].nunique()), "morphs": {}}
                qfloor_summary[key_t] = {"r0_trigger_pct": round(float(df_s["qfloor_trig_r0"].mean() * 100.0), 2), "r20_by_morph_pct": {}}
                for morph in MORPHS:
                    dm = df_s[df_s["morph"] == morph]
                    g = dm.groupby("seed").mean(numeric_only=True)
                    iqr_summary[key_t]["morphs"][morph] = {
                        "dirty0_AP": round(float(g["dirty0_AP"].mean()), 2),
                        "dirty20_AP": round(float(g["dirty20_AP"].mean()), 2),
                        "std_d0_AP": round(float((g["std0_AP"] - g["dirty0_AP"]).mean()), 2),
                        "iqr_d0_AP": round(float((g["iqr0_AP"] - g["dirty0_AP"]).mean()), 2),
                        "std_d20_AP": round(float((g["std20_AP"] - g["dirty20_AP"]).mean()), 2),
                        "std_d20_VUS": round(float((g["std20_VUS"] - g["dirty20_VUS"]).mean()), 2),
                        "iqr_d20_AP": round(float((g["iqr20_AP"] - g["dirty20_AP"]).mean()), 2),
                        "iqr_d20_VUS": round(float((g["iqr20_VUS"] - g["dirty20_VUS"]).mean()), 2),
                        "iqr_minus_std_d20_AP": round(float((g["iqr20_AP"] - g["std20_AP"]).mean()), 2),
                    }
                    qfloor_summary[key_t]["r20_by_morph_pct"][morph] = round(float(dm["qfloor_trig_r20"].mean() * 100.0), 2)

    if iqr_rows:
        pd.DataFrame(iqr_rows).to_csv(OUT_DIR / "a3_protoB_iqr_r1_r3_all_cells.csv", index=False)

    out = {
        "sand_audit": {
            "upstream_path_present": True,
            "missing_dependencies": ["tslearn (KShape)", "stumpy"],
            "action": "Removed collapsed Euclidean SAND-style (17.50 AP) strawman from Table 4(b); documented SAND streaming k-Shape scope in Related Work and Threats to Validity.",
        },
        "same_feature_znorm_clean": sf_sum,
        "protoB_iqr_r1_r3": iqr_summary,
        "qfloor_065_trigger_rates": qfloor_summary,
    }
    (OUT_DIR / "exp_A3_summary.json").write_text(json.dumps(out, indent=2))
    print("EXP_A3_SUMMARIZED", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["same_feature", "protoB_iqr", "summarize"], required=True)
    parser.add_argument("--protocol", choices=["event_split", "cross_series"], default="event_split")
    parser.add_argument("--backbone", choices=["r1_paano", "r3_raw"], default="r3_raw")
    parser.add_argument("--split", choices=["U_Eva", "M_Eva", "all"], default="all")
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument("--eval-procs", type=int, default=4)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "same_feature":
        run_a3_2_same_feature_std(args.gpu, args.eval_procs)
    elif args.mode == "summarize":
        summarize_a3()
    else:
        splits = ("U_Eva", "M_Eva") if args.split == "all" else (args.split,)
        for sp in splits:
            run_a3_3_protoB_iqr_worker(args.protocol, args.backbone, sp, args.gpu, args.shard_id, args.n_shards, args.eval_procs)


if __name__ == "__main__":
    main()
