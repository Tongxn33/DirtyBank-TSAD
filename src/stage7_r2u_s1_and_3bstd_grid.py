#!/usr/bin/env python3
"""
Stage 7 Lightweight Closure Experiments (zero training on R2/R3; 1-seed R1):
  - Task A1: Full R2-U (n=265) Protocol A stride=1 evaluation (7 methods, AP & VUS-PR,
             5,000-resample cluster Bootstrap 95% CIs + 10,000-resample p-values).
  - Task A2: Default Macro-3b-std (kappa in {2.0,2.5,3.0}, q_floor in {0.55,0.65,0.75})
             sensitivity across all 6 Protocol A tracks (R1, R2, R3 x U_Eva, M_Eva).
  - Consolidates A1, A2, and A3 (zero-compute stats) into:
             results/stage4_closure/stage7_final_patch.json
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
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT, get_chronos2_dir, resolve_csv_path  # noqa: E402
from macro_defenses import WINDOW, compute_macro_3b_keep_mask, gpu_event_knn_chunk, make_block_slices  # noqa: E402
from tsbad_eval import (  # noqa: E402
    cluster_bootstrap_ci,
    distribute_patch_scores_to_points,
    distribute_strided_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)
from phase2_stream1_protoA_gaps_and_iqr import (  # noqa: E402
    encode_chronos2_windows,
    get_matched_cohort_files,
    load_series_csv,
)
from task2_b2_paano_complete import encode_windows as encode_paano_windows, load_paano_encoder_cls, train_paano_native  # noqa: E402
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "stage4_closure" / "stage7_closure"


def _eval_full_worker(args):
    k, y, s, per = args
    return k, evaluate_score_official_tsbad(y, s, per, thre=250)


def cluster_bootstrap_p_two_sided(df: pd.DataFrame, col_a: str, col_b: str, n_boot: int = 10000, seed: int = 2027) -> float:
    groups = [g[col_a].to_numpy(dtype=np.float64) - g[col_b].to_numpy(dtype=np.float64) for _, g in df.groupby("source_group")]
    n_g = len(groups)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        arr = np.concatenate([groups[i] for i in idx[b]])
        boots[b] = float(arr.mean())
    p_pos = float(np.mean(boots >= 0.0))
    p_neg = float(np.mean(boots <= 0.0))
    return float(min(1.0, 2.0 * min(p_pos, p_neg)))


def run_a1_r2u_s1_shard(gpu_id: int, shard_id: int, n_shards: int, eval_procs: int) -> None:
    from chronos import Chronos2Pipeline

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device(f"cuda:{gpu_id}")
    pipe = Chronos2Pipeline.from_pretrained(str(get_chronos2_dir()), device_map=str(dev), dtype=torch.bfloat16)
    model = pipe.model.eval()

    manifest = json.loads(CLEAN_MANIFEST.read_text())
    files_265 = get_matched_cohort_files("U_Eva")
    rec_map = {r["file"]: r for r in manifest["splits"]["U_Eva"]}
    recs = [rec_map[f] for f in files_265]
    # Balance shards by length descending
    recs = sorted(recs, key=lambda r: r["length"], reverse=True)
    my_recs = [r for i, r in enumerate(recs) if i % n_shards == shard_id]

    shard_csv = OUT_DIR / f"a1_r2u_s1_shard{shard_id}.csv"
    done_files = set()
    rows = []
    if shard_csv.exists():
        prev = pd.read_csv(shard_csv)
        rows = prev.to_dict("records")
        done_files = set(prev["file"].tolist())

    print(f"[A1 shard {shard_id}/{n_shards} GPU {gpu_id}] total={len(my_recs)}, resume_done={len(done_files)}", flush=True)
    t0 = time.time()
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    try:
        for idx, rec in enumerate(my_recs):
            fn = rec["file"]
            if fn in done_files:
                continue
            raw, labels = load_series_csv(resolve_csv_path(rec))
            T = len(raw)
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
            clean_ids = clean_idx[np.linspace(0, len(clean_idx) - 1, min(2048, len(clean_idx)), dtype=np.int64)]
            ev_ids = np.arange(N_ev, dtype=np.int64)
            period = find_length_rank_official(X_ev[:, 0], rank=1)

            # Encode bank (ref_ids union clean_ids) and full-resolution stride=1 eval
            uniq_tr = np.unique(np.concatenate([ref_ids, clean_ids]))
            z_tr_u = encode_chronos2_windows(model, X_tr, uniq_tr, dev)
            pos_map = {int(u): i for i, u in enumerate(uniq_tr)}
            zr = z_tr_u[[pos_map[int(u)] for u in ref_ids]]
            zc = z_tr_u[[pos_map[int(u)] for u in clean_ids]]
            ze = encode_chronos2_windows(model, X_ev, ev_ids, dev)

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
                lo20 = max(0, r20 - 1)
                hi20 = min(R, lo20 + 3)
                k3_d, k3_c = min(3, R), min(3, len(zc))
                out_w = {k: np.empty(N_ev, dtype=np.float64) for k in ("dirty_3nn", "b1_w2_ev5th", "order_k20", "p3a_B10_m4", "p3b_std", "p3b_iqr", "oracle_cb")}
                for s in range(0, N_ev, 2048):
                    e = min(s + 2048, N_ev)
                    q = torch.from_numpy(ze[s:e].astype(np.float32)).to(dev)
                    dj = torch.cdist(q, br, compute_mode="use_mm_for_euclid_dist_if_necessary")
                    dc = torch.cdist(q, bc, compute_mode="use_mm_for_euclid_dist_if_necessary")
                    out_w["dirty_3nn"][s:e] = torch.topk(dj, k3_d, largest=False).values.mean(dim=1).cpu().numpy()
                    out_w["oracle_cb"][s:e] = torch.topk(dc, k3_c, largest=False).values.mean(dim=1).cpu().numpy()
                    sdj = torch.sort(dj, dim=1).values
                    out_w["order_k20"][s:e] = sdj[:, lo20:hi20].mean(dim=1).cpu().numpy()
                    del sdj
                    out_w["b1_w2_ev5th"][s:e] = gpu_event_knn_chunk(dj, tr_t, delta_t=2 * WINDOW, max_events=5)[:, 4].cpu().numpy()
                    bm = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
                    out_w["p3a_B10_m4"][s:e] = torch.sort(bm, dim=1).values[:, min(3, bm.shape[1] - 1)].cpu().numpy()
                    ds = dj[:, ks]
                    out_w["p3b_std"][s:e] = torch.topk(ds, min(3, ds.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                    di = dj[:, ki]
                    out_w["p3b_iqr"][s:e] = torch.topk(di, min(3, di.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                del br, bc
            jobs = [(k, y_ev, distribute_patch_scores_to_points(v, WINDOW, L_ev), period) for k, v in out_w.items()]
            res_list = list(pool.map(_eval_full_worker, jobs)) if pool else [_eval_full_worker(j) for j in jobs]
            row = {"file": fn, "source_group": rec["source_group"], "train_pos": int(y_tr.sum()), "L_ev": L_ev}
            for k, mv in res_list:
                row[f"{k}_AP"] = mv["AP"] * 100.0
                row[f"{k}_VUS"] = mv["VUS_PR"] * 100.0
            rows.append(row)
            if (len(rows) % 10 == 0) or (idx == len(my_recs) - 1):
                pd.DataFrame(rows).to_csv(shard_csv, index=False)
                print(f"[A1 shard {shard_id}] {len(rows)}/{len(my_recs)} done ({time.time()-t0:.1f}s)", flush=True)
            del z_tr_u, zr, zc, ze
            torch.cuda.empty_cache()
    finally:
        if pool:
            pool.shutdown(wait=True)
    pd.DataFrame(rows).to_csv(shard_csv, index=False)
    print(f"[A1 shard {shard_id}] COMPLETE ({len(rows)} files, {time.time()-t0:.1f}s)", flush=True)


def run_a2_3bstd_sensitivity(paradigm: str, gpu_id: int) -> None:
    """Sweep default Macro-3b-std over kappa in {2.0, 2.5, 3.0} and q_floor in {0.55, 0.65, 0.75} on Protocol A."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device(f"cuda:{gpu_id}")
    manifest = json.loads(CLEAN_MANIFEST.read_text())

    model_c2 = None
    PatchEncoderCls = None
    if paradigm == "R2_Chronos2":
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained(str(get_chronos2_dir()), device_map=str(dev), dtype=torch.bfloat16)
        model_c2 = pipe.model.eval()
    elif paradigm == "R1_PaAno":
        PatchEncoderCls = load_paano_encoder_cls()

    configs = [
        ("k20_q65", 2.0, 0.65),
        ("k25_q65", 2.5, 0.65),
        ("k30_q65", 3.0, 0.65),
        ("k25_q55", 2.5, 0.55),
        ("k25_q75", 2.5, 0.75),
    ]

    for sp in ("U_Eva", "M_Eva"):
        files = get_matched_cohort_files(sp)
        rec_map = {r["file"]: r for r in manifest["splits"][sp]}
        rows = []
        t0 = time.time()
        for idx, fn in enumerate(files):
            rec = rec_map[fn]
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
            strided_starts = None
            use_chord = False

            if paradigm == "R3_RawRobust":
                loc, sc = fit_scaler(X_tr, "HighBreakdown")
                s_tr = ((X_tr - loc) / sc).astype(np.float32)
                s_ev = ((X_ev - loc) / sc).astype(np.float32)
                zr = flatten_windows_at(s_tr, ref_ids)
                ze = flatten_windows_at(s_ev, np.arange(N_ev, dtype=np.int64))
            elif paradigm == "R2_Chronos2":
                strided_starts = np.arange(0, N_ev, 16, dtype=np.int64)
                zr = encode_chronos2_windows(model_c2, X_tr, ref_ids, dev)
                ze = encode_chronos2_windows(model_c2, X_ev, strided_starts, dev)
            else:  # R1_PaAno (seed 2027)
                use_chord = True
                m_pa = train_paano_native(X_tr, PatchEncoderCls, seed=2027, device=dev)
                zr = encode_paano_windows(m_pa, X_tr, ref_ids, dev)
                ze = encode_paano_windows(m_pa, X_ev, None, dev)
                del m_pa

            br = torch.from_numpy(zr.astype(np.float32)).to(dev)
            with torch.inference_mode():
                if use_chord:
                    rrd = torch.sqrt(torch.clamp(2.0 * (1.0 - (br @ br.T).clamp(max=1.0)), min=0.0))
                else:
                    rrd = torch.cdist(br, br, compute_mode="use_mm_for_euclid_dist_if_necessary")
                masks = {cname: torch.from_numpy(compute_macro_3b_keep_mask(rrd, B=8, m=3, kappa=kap, q_floor=qf, scale_mode="std")).to(dev) for cname, kap, qf in configs}
                del rrd
                Nq = len(ze)
                out_w = {cname: np.empty(Nq, dtype=np.float64) for cname, _, _ in configs}
                chk = max(256, min(2048, 65536 // max(1, C)))
                for s in range(0, Nq, chk):
                    e = min(s + chk, Nq)
                    q = torch.from_numpy(ze[s:e].astype(np.float32)).to(dev)
                    if use_chord:
                        dj = torch.sqrt(torch.clamp(2.0 * (1.0 - (q @ br.T).clamp(max=1.0)), min=0.0))
                    else:
                        dj = torch.cdist(q, br, compute_mode="use_mm_for_euclid_dist_if_necessary")
                    for cname, _, _ in configs:
                        ds = dj[:, masks[cname]]
                        out_w[cname][s:e] = torch.topk(ds, min(3, ds.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                del br
            row = {"file": fn, "source_group": rec["source_group"]}
            for cname, _, _ in configs:
                pts = distribute_patch_scores_to_points(out_w[cname], WINDOW, L_ev) if strided_starts is None else distribute_strided_scores_to_points(out_w[cname], strided_starts, WINDOW, L_ev)
                row[f"{cname}_AP"] = float(average_precision_score(y_ev, np.nan_to_num(pts, nan=0.0))) * 100.0
            rows.append(row)
            del zr, ze
            if (idx + 1) % 50 == 0 or (idx + 1) == len(files):
                print(f"[A2 {paradigm} {sp}] {idx+1}/{len(files)} ({time.time()-t0:.1f}s)", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / f"a2_3bstd_sens_{paradigm}_{sp}.csv", index=False)
        print(f"[A2 {paradigm} {sp}] DONE: " + ", ".join(f"{c}={df[f'{c}_AP'].mean():.2f}" for c, _, _ in configs), flush=True)
        torch.cuda.empty_cache()


def summarize_stage7() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Consolidate A1 (R2-U n=265 stride=1)
    shards = sorted(OUT_DIR.glob("a1_r2u_s1_shard*.csv"))
    df_s1 = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True).drop_duplicates("file")
    df_s1.to_csv(OUT_DIR / "a1_r2u_n265_stride1_full.csv", index=False)

    methods = ["dirty_3nn", "b1_w2_ev5th", "order_k20", "p3a_B10_m4", "p3b_std", "p3b_iqr", "oracle_cb"]
    a1_out: dict[str, Any] = {"n_files": int(len(df_s1)), "n_sources": int(df_s1["source_group"].nunique()), "means": {}, "paired_tests_s1": {}}
    for m in methods:
        a1_out["means"][m] = {
            "AP": round(float(df_s1[f"{m}_AP"].mean()), 2),
            "VUS": round(float(df_s1[f"{m}_VUS"].mean()), 2),
        }
    # Compare macro baselines vs strongest traditional at s=1 (b1_w2_ev5th and order_k20 and dirty_3nn)
    # Unified 10,000-resample plus-one paired source-cluster bootstrap (seed=2027)
    from stage4_partB_aggregations import cluster_boot_ci_and_p
    groups_s1 = df_s1["source_group"].tolist()
    for m in ("p3a_B10_m4", "p3b_std", "p3b_iqr"):
        a1_out["paired_tests_s1"][m] = {}
        for ref in ("b1_w2_ev5th", "order_k20", "dirty_3nn"):
            for met in ("AP", "VUS"):
                diffs = (df_s1[f"{m}_{met}"] - df_s1[f"{ref}_{met}"]).to_numpy(dtype=np.float64)
                res = cluster_boot_ci_and_p(diffs, groups_s1, n_boot=10000, seed=2027)
                a1_out["paired_tests_s1"][m][f"vs_{ref}_{met}"] = {
                    "mean": res["mean"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"],
                    "ci_lo_raw": res["ci_lo_raw"], "ci_hi_raw": res["ci_hi_raw"],
                    "pos_sources": res["pos_sources"], "total_sources": res["total_sources"],
                    "p_two_sided_10k": round(res["p_two_sided"], 4),
                    "p_two_sided_exact": res["p_two_sided"],
                }

    # Also compare s=1 vs frozen s=16 on matched 265 files
    s16_csv = REPO_ROOT / "results/phase2_experiments/pre_stage3_closure/matched_protoA_R2_Chronos2_U_Eva.csv"
    if s16_csv.exists():
        df_s16 = pd.read_csv(s16_csv)
        a1_out["s16_reference_265"] = {
            m_out: {
                "AP": round(float(df_s16[f"{m_in}_AP"].mean()), 2),
                "VUS": round(float(df_s16[f"{m_in}_VUS"].mean()), 2),
            }
            for m_out, m_in in [
                ("dirty_3nn", "dirty_3nn"), ("b1_w2_ev5th", "b1_w2_ev5th"), ("order_k20", "order_k20"),
                ("p3a_B10_m4", "p3a_B10_m4"), ("p3b_std", "p3b_B8_m3_std25"), ("p3b_iqr", "p3b_B8_m3_iqr25"), ("oracle_cb", "oracle_cb"),
            ]
        }

    # 2. Consolidate A2 (Macro-3b-std kappa & q_floor sensitivity across 6 tracks)
    a2_out = {}
    for p in sorted(OUT_DIR.glob("a2_3bstd_sens_*.csv")):
        tag = p.stem.replace("a2_3bstd_sens_", "")
        df = pd.read_csv(p)
        k_vals = {c: round(float(df[f"{c}_AP"].mean()), 2) for c in ("k20_q65", "k25_q65", "k30_q65")}
        q_vals = {c: round(float(df[f"{c}_AP"].mean()), 2) for c in ("k25_q55", "k25_q65", "k25_q75")}
        a2_out[tag] = {
            "n_files": int(len(df)),
            "kappa_vals": k_vals,
            "kappa_span_pp": round(max(k_vals.values()) - min(k_vals.values()), 2),
            "q_vals": q_vals,
            "q_span_pp": round(max(q_vals.values()) - min(q_vals.values()), 2),
        }

    # 3. Merge A3 zero-compute stats
    a3_path = REPO_ROOT / "results/stage4_closure/stage7_a3_zero_compute.json"
    a3_out = json.loads(a3_path.read_text()) if a3_path.exists() else {}

    final = {"A1_r2u_n265_stride1": a1_out, "A2_3bstd_kappa_q_sensitivity": a2_out, "A3_zero_compute": a3_out}
    out_json = REPO_ROOT / "results/stage4_closure/stage7_final_patch.json"
    out_json.write_text(json.dumps(final, indent=2))
    print("=== STAGE 7 CONSOLIDATED SUMMARY ===")
    print(json.dumps(a1_out, indent=2))
    print(json.dumps(a2_out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["a1_shard", "a2_sens", "summarize"], required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=3)
    ap.add_argument("--eval-procs", type=int, default=4)
    ap.add_argument("--paradigm", choices=["R1_PaAno", "R2_Chronos2", "R3_RawRobust"], default="R3_RawRobust")
    args = ap.parse_args()

    if args.task == "a1_shard":
        run_a1_r2u_s1_shard(args.gpu, args.shard_id, args.n_shards, args.eval_procs)
    elif args.task == "a2_sens":
        run_a2_3bstd_sensitivity(args.paradigm, args.gpu)
    else:
        summarize_stage7()


if __name__ == "__main__":
    main()
