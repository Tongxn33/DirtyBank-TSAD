#!/usr/bin/env python3
"""
Stage 2 Stream 2 (Task 2.1): Frozen Chronos-2 Only (R2) on Leak-Free Protocol B
  - B_EventSplit (U_Eva=154, M_Eva=113)
  - B_CrossSeries (U_Eva=310, M_Eva=150)
  - 3 seeds (2027, 2028, 2029), rho in {0%, 2%, 5%, 10%, 20%}, Morphologies M1/M2/M3
  - 12 aligned methods: dirty_3nn, order_k10, order_k20, b1_w2_ev5th, b1_selftrim_w2_10,
    softpatch_excl_lof, norma_feat, b2_rank_median, p3a_B10_m4, p3b_B8_m3_std25,
    p3b_B8_m3_iqr25, oracle_cb.
  - Pure Chronos-2 Only (EV_STRIDE=16, WINDOW=96, bfloat16, per-channel L2 norm).
  - Incremental dirty-window splice optimization + startup unit test vs full re-encoding.
  - Long-lived per-GPU workers + chunked GPU distance scoring (chunk_q=4096).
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
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT, get_chronos2_dir, resolve_csv_path  # noqa: E402
from tsbad_eval import (  # noqa: E402
    distribute_strided_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)
from macro_defenses import (  # noqa: E402
    WINDOW,
    compute_lof_from_dist_matrix,
    compute_macro_3b_keep_mask,
    compute_norma_features,
    gpu_event_knn_chunk,
    make_block_slices,
    rank_norm,
)
from task2_b2_paano_complete import MORPHS, RATES, inject_contamination, stable_file_hash  # noqa: E402
from task3_r3_protoA_and_scalers import fit_scaler  # noqa: E402
from run_leakfree_protoB import build_cross_series_donor_pool, get_event_spans, load_series_csv  # noqa: E402
from phase2_stream1_protoA_gaps_and_iqr import encode_chronos2_windows  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "phase2_experiments" / "stream2_r2_protoB"
SEEDS = [2027, 2028, 2029]
EV_STRIDE = 16

ALL_METHODS = [
    "dirty_3nn",
    "order_k10",
    "order_k20",
    "b1_w2_ev5th",
    "b1_selftrim_w2_10",
    "softpatch_excl_lof",
    "norma_feat",
    "b2_rank_median",
    "p3a_B10_m4",
    "p3b_B8_m3_std25",
    "p3b_B8_m3_iqr25",
    "oracle_cb",
]


def _eval_one(args):
    key, y_ev, sc, period = args
    return key, evaluate_score_official_tsbad(y_ev, sc, period, thre=250)


def score_chronos2_protoB_suite(
    zr_np: np.ndarray,
    ze_np: np.ndarray,
    ref_ids: np.ndarray,
    ev_starts: np.ndarray,
    L_tr: int,
    L_ev: int,
    seed: int,
    device,
    oracle_cb_pts: np.ndarray | None = None,
    chunk_q: int = 4096,
) -> dict[str, np.ndarray]:
    """Chunked GPU scoring for all aligned methods on Chronos-2 embeddings (without oracle re-compute when cached)."""
    import torch

    R = len(ref_ids)
    N_ev = len(ze_np)
    zr_g = torch.from_numpy(zr_np).to(device=device, dtype=torch.float32)
    tr_t_g = torch.tensor(ref_ids, dtype=torch.int64, device=device)
    bs8 = make_block_slices(R, 8)
    bs10 = make_block_slices(R, 10)
    excl_w = np.abs(ref_ids[:, None] - ref_ids[None, :]) < WINDOW

    k3 = min(3, R)
    r5 = min(max(2, int(round(0.05 * R))), R - 1)
    r10 = min(max(3, int(round(0.10 * R))), R - 1)
    r20 = min(max(3, int(round(0.20 * R))), R - 1)

    keys = [
        "dirty_3nn", "order_k5", "order_k10", "order_k20",
        "b1_w2_ev5th", "b1_selftrim_w2_10", "softpatch_excl_lof",
        "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25",
    ]
    p_raw = {k: np.empty(N_ev, dtype=np.float64) for k in keys}

    with torch.inference_mode():
        rr_d = torch.sqrt(torch.clamp(2.0 * (1.0 - (zr_g @ zr_g.T).clamp(max=1.0)), min=0.0))
        rr_np = rr_d.cpu().numpy().astype(np.float64)

        rr_ev = gpu_event_knn_chunk(rr_d, tr_t_g, delta_t=2 * WINDOW, max_events=3)[:, 2].cpu().numpy()
        keep_st = rr_ev <= float(np.quantile(rr_ev, 0.90))
        if int(keep_st.sum()) < 5:
            keep_st = np.ones(R, dtype=bool)
        keep_st_g = torch.tensor(keep_st, dtype=torch.bool, device=device)

        lof_vals = compute_lof_from_dist_matrix(rr_np, k=20, excl_mask=excl_w)
        keep_lof = lof_vals <= float(np.quantile(lof_vals, 0.90))
        if int(keep_lof.sum()) < 5:
            keep_lof = np.ones(R, dtype=bool)
        w_lof_g = torch.tensor(np.clip(lof_vals[keep_lof], 1.0, 5.0), dtype=torch.float32, device=device)
        keep_lof_g = torch.tensor(keep_lof, dtype=torch.bool, device=device)

        keep_std_g = torch.from_numpy(compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="std")).to(device)
        keep_iqr_g = torch.from_numpy(compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="iqr")).to(device)
        del rr_d

        zr_T = zr_g.T.contiguous()
        for s in range(0, N_ev, chunk_q):
            e = min(s + chunk_q, N_ev)
            qg = torch.from_numpy(ze_np[s:e]).to(device=device, dtype=torch.float32)
            dj = torch.sqrt(torch.clamp(2.0 * (1.0 - (qg @ zr_T).clamp(max=1.0)), min=0.0))
            sj = torch.sort(dj, dim=1).values
            p_raw["dirty_3nn"][s:e] = sj[:, :k3].mean(dim=1).cpu().numpy()
            p_raw["order_k5"][s:e] = sj[:, max(0, r5 - 1) : min(R, r5 + 2)].mean(dim=1).cpu().numpy()
            p_raw["order_k10"][s:e] = sj[:, max(0, r10 - 1) : min(R, r10 + 2)].mean(dim=1).cpu().numpy()
            p_raw["order_k20"][s:e] = sj[:, max(0, r20 - 1) : min(R, r20 + 2)].mean(dim=1).cpu().numpy()
            del sj

            ev5 = gpu_event_knn_chunk(dj, tr_t_g, delta_t=2 * WINDOW, max_events=5)
            p_raw["b1_w2_ev5th"][s:e] = ev5[:, min(4, ev5.shape[1] - 1)].cpu().numpy()
            del ev5

            d_st = dj[:, keep_st_g]
            p_raw["b1_selftrim_w2_10"][s:e] = torch.topk(d_st, min(3, d_st.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
            d_lof = dj[:, keep_lof_g] * w_lof_g[None, :]
            p_raw["softpatch_excl_lof"][s:e] = torch.topk(d_lof, min(3, d_lof.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
            b10 = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
            p_raw["p3a_B10_m4"][s:e] = torch.sort(b10, dim=1).values[:, min(3, len(bs10) - 1)].cpu().numpy()
            d_std = dj[:, keep_std_g]
            p_raw["p3b_B8_m3_std25"][s:e] = torch.topk(d_std, min(3, d_std.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
            d_iqr = dj[:, keep_iqr_g]
            p_raw["p3b_B8_m3_iqr25"][s:e] = torch.topk(d_iqr, min(3, d_iqr.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
            del qg, dj, d_st, d_lof, b10, d_std, d_iqr

        del zr_g, zr_T

    pts: dict[str, np.ndarray] = {}
    for k in ("dirty_3nn", "order_k10", "order_k20", "b1_w2_ev5th", "b1_selftrim_w2_10", "softpatch_excl_lof", "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25"):
        pts[k] = distribute_strided_scores_to_points(p_raw[k], ev_starts, WINDOW, L_ev)
    pts5 = distribute_strided_scores_to_points(p_raw["order_k5"], ev_starts, WINDOW, L_ev)
    pts["b2_rank_median"] = np.median(
        np.vstack([rank_norm(pts["dirty_3nn"]), rank_norm(pts5), rank_norm(pts["order_k10"]), rank_norm(pts["order_k20"])]),
        axis=0,
    )
    p_norma = compute_norma_features(zr_np, ref_ids, L_tr, ze_np, seed=seed, n_clusters=20)
    pts["norma_feat"] = distribute_strided_scores_to_points(p_norma, ev_starts, WINDOW, L_ev)
    pts["oracle_cb"] = oracle_cb_pts.copy() if oracle_cb_pts is not None else pts["dirty_3nn"].copy()
    return pts


def prepare_protoB_series(protocol: str, sp: str, rec: dict, donor_pool: dict | None):
    fn = rec["file"]
    tr = int(rec["nominal_tr_index"])
    if tr < 500:
        return None
    raw, labels = load_series_csv(resolve_csv_path(rec))
    T, C = raw.shape
    X_tr_clean, y_tr_clean = raw[:tr], labels[:tr]
    X_te_full, y_te_full = raw[tr:T], labels[tr:T]
    if int(y_tr_clean.sum()) != 0 or len(y_te_full) < 128 or int(y_te_full.sum()) == 0 or int(y_te_full.sum()) == len(y_te_full):
        return None

    if protocol == "event_split":
        evs = get_event_spans(y_te_full)
        if len(evs) < 2:
            return None
        mid_k = len(evs) // 2
        left_end = evs[mid_k - 1][1]
        right_start = evs[mid_k][0]
        split_pt = max(left_end, (left_end + right_start) // 2)
        X_ev, y_ev = X_te_full[split_pt:], y_te_full[split_pt:]
        if len(y_ev) < 128 or int(y_ev.sum()) == 0 or int(y_ev.sum()) == len(y_ev):
            return None
        donor_segs = [X_te_full[s:e].copy() for (s, e) in evs[:mid_k]]
        if not donor_segs:
            return None
    elif protocol == "cross_series":
        key_g = (rec["source_group"], int(C))
        cands = [(df_name, zsegs) for (df_name, zsegs) in donor_pool.get(key_g, []) if df_name != fn]
        if not cands:
            return None
        loc_i, sc_i = fit_scaler(X_tr_clean, "HighBreakdown")
        donor_segs = [loc_i + zs * sc_i for _df, zsegs in cands for zs in zsegs]
        X_ev, y_ev = X_te_full, y_te_full
    else:
        raise ValueError(protocol)

    L_tr, L_ev = len(y_tr_clean), len(y_ev)
    if L_tr < WINDOW + 32 or L_ev < WINDOW + 32:
        return None
    return X_tr_clean, y_tr_clean, X_ev, y_ev, donor_segs


def incremental_encode_dirty_bank(
    model,
    device,
    X_tr_clean: np.ndarray,
    zr_clean: np.ndarray,
    X_tr_d: np.ndarray,
    y_tr_d: np.ndarray,
    ref_ids: np.ndarray,
) -> np.ndarray:
    """Re-encode ONLY reference windows touching injected anomaly / changed points and splice into zr_clean."""
    changed_pts = np.any(X_tr_d != X_tr_clean, axis=1) | (y_tr_d > 0)
    changed_win = np.lib.stride_tricks.sliding_window_view(changed_pts, WINDOW).max(axis=1)
    dirty_pos = np.flatnonzero(changed_win[ref_ids])
    zr = zr_clean.copy()
    if len(dirty_pos) > 0:
        zr[dirty_pos] = encode_chronos2_windows(model, X_tr_d, ref_ids[dirty_pos], device, ch_batch=512)
    return zr


def run_splice_unit_test(model, device) -> dict:
    """Verify incremental dirty-window splice matches full re-encoding on 1 U_Eva and 1 M_Eva sample series."""
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    report = {}
    for sp in ("U_Eva", "M_Eva"):
        recs = sorted(manifest["splits"][sp], key=lambda r: r["length"] * r["channels"])
        sample = None
        for rec in recs:
            if rec["length"] > 3000:
                continue
            prep = prepare_protoB_series("event_split", sp, rec, None)
            if prep is not None:
                sample = (rec, prep)
                break
        assert sample is not None, f"No unit test sample for {sp}"
        rec, (X_tr_clean, _y_c, X_ev, y_ev, donor_segs) = sample
        fn = rec["file"]
        L_tr, L_ev = len(X_tr_clean), len(y_ev)
        N_tr, N_ev = L_tr - WINDOW + 1, L_ev - WINDOW + 1
        R = min(2048, N_tr)
        ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
        ev_starts = np.arange(0, N_ev, EV_STRIDE, dtype=np.int64)
        if ev_starts[-1] != N_ev - 1:
            ev_starts = np.append(ev_starts, N_ev - 1)
        period = find_length_rank_official(X_ev[:, 0], rank=1)

        zr_clean = encode_chronos2_windows(model, X_tr_clean, ref_ids, device, ch_batch=512)
        ze = encode_chronos2_windows(model, X_ev, ev_starts, device, ch_batch=512)

        rng = np.random.default_rng(2027 * 100003 + stable_file_hash(fn) + 12 * 97)
        X_tr_d, y_tr_d = inject_contamination(X_tr_clean, donor_segs, 0.20, "M3_HighFreqRecur", rng)

        zr_inc = incremental_encode_dirty_bank(model, device, X_tr_clean, zr_clean, X_tr_d, y_tr_d, ref_ids)
        zr_full = encode_chronos2_windows(model, X_tr_d, ref_ids, device, ch_batch=512)
        max_emb_diff = float(np.max(np.abs(zr_inc.astype(np.float64) - zr_full.astype(np.float64))))

        pts_inc = score_chronos2_protoB_suite(zr_inc, ze, ref_ids, ev_starts, L_tr, L_ev, 2027, device)
        pts_full = score_chronos2_protoB_suite(zr_full, ze, ref_ids, ev_starts, L_tr, L_ev, 2027, device)

        max_ap_diff, max_vus_diff = 0.0, 0.0
        for mk in ("dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_iqr25"):
            m_inc = evaluate_score_official_tsbad(y_ev, pts_inc[mk], period, thre=250)
            m_ful = evaluate_score_official_tsbad(y_ev, pts_full[mk], period, thre=250)
            max_ap_diff = max(max_ap_diff, abs(m_inc["AP"] - m_ful["AP"]))
            max_vus_diff = max(max_vus_diff, abs(m_inc["VUS_PR"] - m_ful["VUS_PR"]))

        print(
            f"[UNIT TEST {sp}] {fn[:32]}: max_emb_diff={max_emb_diff:.3e}, max_ap_diff={max_ap_diff:.3e}, max_vus_diff={max_vus_diff:.3e}",
            flush=True,
        )
        assert max_emb_diff < 1e-3, f"Embedding diff too high: {max_emb_diff}"
        assert max(max_ap_diff, max_vus_diff) < 1e-6, f"Metric diff too high: {max_ap_diff}, {max_vus_diff}"
        report[sp] = {"file": fn, "max_emb_diff": max_emb_diff, "max_ap_diff": max_ap_diff, "max_vus_diff": max_vus_diff}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "splice_unit_test.json").write_text(json.dumps(report, indent=2))
    return report


def run_worker(gpu_id: int, shard_id: int, eval_procs: int, limit: int = 0) -> None:
    import torch
    from chronos import Chronos2Pipeline

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    pipe = Chronos2Pipeline.from_pretrained(str(get_chronos2_dir()), device_map=str(device), dtype=torch.bfloat16)
    model = pipe.model.eval()

    if shard_id == 0 and not (OUT_DIR / "splice_unit_test.json").exists():
        run_splice_unit_test(model, device)

    donor_pools = {
        sp: build_cross_series_donor_pool(sp)
        for sp in ("U_Eva", "M_Eva")
    }

    cells_spec = [("Clean_0", 0.0, "Clean")]
    for morph in MORPHS:
        for rho in RATES:
            cells_spec.append((f"{morph}_r{int(round(rho*100)):02d}", rho, morph))

    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    try:
        for protocol in ("event_split", "cross_series"):
            for sp in ("U_Eva", "M_Eva"):
                run_dir = OUT_DIR / "runs" / protocol / sp
                lock_dir = OUT_DIR / "locks" / protocol / sp
                run_dir.mkdir(parents=True, exist_ok=True)
                lock_dir.mkdir(parents=True, exist_ok=True)

                recs = sorted(manifest["splits"][sp], key=lambda r: r["length"] * r["channels"], reverse=True)
                if limit > 0:
                    recs = recs[:limit]

                for rec in recs:
                    fn = rec["file"]
                    stem = Path(fn).stem
                    out_f = run_dir / f"{stem}.json"
                    if out_f.exists():
                        continue
                    lock_f = lock_dir / f"{stem}.lock"
                    try:
                        fd = os.open(str(lock_f), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                        os.close(fd)
                    except FileExistsError:
                        continue

                    t0 = time.monotonic()
                    try:
                        prep = prepare_protoB_series(protocol, sp, rec, donor_pools[sp] if protocol == "cross_series" else None)
                        if prep is None:
                            continue
                        X_tr_clean, _yc, X_ev, y_ev, donor_segs = prep
                        L_tr, L_ev = len(X_tr_clean), len(y_ev)
                        N_tr, N_ev = L_tr - WINDOW + 1, L_ev - WINDOW + 1
                        R = min(2048, N_tr)
                        ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
                        ev_starts = np.arange(0, N_ev, EV_STRIDE, dtype=np.int64)
                        if ev_starts[-1] != N_ev - 1:
                            ev_starts = np.append(ev_starts, N_ev - 1)
                        period = find_length_rank_official(X_ev[:, 0], rank=1)
                        fhash = stable_file_hash(fn)

                        zr_clean = encode_chronos2_windows(model, X_tr_clean, ref_ids, device, ch_batch=512)
                        ze = encode_chronos2_windows(model, X_ev, ev_starts, device, ch_batch=512)

                        # Compute Clean_0 once for seed=2027 (oracle_cb invariant across seeds & cells)
                        pts_clean = score_chronos2_protoB_suite(zr_clean, ze, ref_ids, ev_starts, L_tr, L_ev, SEEDS[0], device)
                        oracle_cb_pts = pts_clean["dirty_3nn"].copy()

                        eval_jobs = []
                        cell_meta = []

                        # Evaluate Clean_0 once (shared metrics replicated per seed, except norma_feat seed)
                        for mk in ALL_METHODS:
                            eval_jobs.append((f"Clean|{mk}", y_ev, pts_clean[mk], period))

                        for sd in SEEDS:
                            for cidx, (cname, rho, morph) in enumerate(cells_spec):
                                if cname == "Clean_0":
                                    cell_meta.append({"seed": sd, "cell": cname, "morph": morph, "rho": rho, "rho_win": 0.0, "clean_ref": True})
                                    continue
                                rng = np.random.default_rng(sd * 100003 + fhash + cidx * 97)
                                X_tr_d, y_tr_d = inject_contamination(X_tr_clean, donor_segs, rho, morph, rng)
                                wd = np.lib.stride_tricks.sliding_window_view(y_tr_d, WINDOW).max(axis=1) > 0
                                zr_d = incremental_encode_dirty_bank(model, device, X_tr_clean, zr_clean, X_tr_d, y_tr_d, ref_ids)
                                pts = score_chronos2_protoB_suite(zr_d, ze, ref_ids, ev_starts, L_tr, L_ev, sd, device, oracle_cb_pts=oracle_cb_pts)
                                for mk in ALL_METHODS:
                                    if mk == "oracle_cb":
                                        continue
                                    eval_jobs.append((f"{sd}|{cname}|{mk}", y_ev, pts[mk], period))
                                cell_meta.append({"seed": sd, "cell": cname, "morph": morph, "rho": rho, "rho_win": float(wd.mean()), "clean_ref": False})

                        res = dict(list(pool.map(_eval_one, eval_jobs)) if pool else [_eval_one(j) for j in eval_jobs])
                        clean_metrics = {mk: res[f"Clean|{mk}"] for mk in ALL_METHODS}

                        records_out = []
                        for cm in cell_meta:
                            sd, cname = cm["seed"], cm["cell"]
                            if cm["clean_ref"]:
                                mets = clean_metrics
                            else:
                                mets = {mk: (clean_metrics["oracle_cb"] if mk == "oracle_cb" else res[f"{sd}|{cname}|{mk}"]) for mk in ALL_METHODS}
                            records_out.append({
                                "seed": sd, "cell": cname, "morph": cm["morph"],
                                "rho": cm["rho"], "rho_win": cm["rho_win"],
                                "metrics": mets,
                            })

                        payload = {
                            "file": fn, "protocol": protocol, "split": sp,
                            "source_group": rec["source_group"],
                            "elapsed_sec": round(time.monotonic() - t0, 2),
                            "cells": records_out,
                        }
                        tmp = out_f.with_suffix(".tmp.json")
                        tmp.write_text(json.dumps(payload))
                        tmp.replace(out_f)
                        print(f"[S2-R2 {protocol} {sp} sh={shard_id}] {fn[:30]} ({payload['elapsed_sec']:.1f}s)", flush=True)
                    finally:
                        lock_f.unlink(missing_ok=True)
                        torch.cuda.empty_cache()
                        gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def launch(gpus: list[int], eval_procs: int) -> None:
    log_dir = REPO_ROOT / "logs" / "phase2_stream2_r2"
    log_dir.mkdir(parents=True, exist_ok=True)
    for protocol in ("event_split", "cross_series"):
        for sp in ("U_Eva", "M_Eva"):
            lk = OUT_DIR / "locks" / protocol / sp
            if lk.exists():
                for f in lk.glob("*.lock"):
                    f.unlink(missing_ok=True)

    py = sys.executable
    procs = []
    t0 = time.monotonic()
    print(f"=== Stream 2 R2 Chronos-2 ProtoB ({len(gpus)} GPUs {gpus} x {eval_procs} eval) ===", flush=True)
    for s_idx, g in enumerate(gpus):
        lf = open(log_dir / f"persistent_sh{s_idx}_gpu{g}.log", "w")
        cmd = [py, "-u", __file__, "--mode", "worker", "--shard-id", str(s_idx), "--gpu", str(g), "--eval-procs", str(eval_procs)]
        procs.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT), lf, s_idx))
    for p, lf, s_idx in procs:
        rc = p.wait()
        lf.close()
        if rc != 0:
            raise RuntimeError(f"S2-R2 worker failed sh={s_idx} rc={rc}")
    print(f"=== Done Stream 2 R2 in {time.monotonic()-t0:.1f}s ===", flush=True)


def compute_breakeven(rhos: list[float], dirty_vals: list[float], method_vals: list[float]) -> str:
    """Linearly interpolate first rho > 0 where method crosses above dirty_3nn."""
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


def summarize_and_plot() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    md = ["# Stage 2 · Stream 2 报告：冻结 Chronos-2 的 Protocol B 三种子结果（AP / VUS-PR）\n"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for protocol, p_title in [("event_split", "B_EventSplit"), ("cross_series", "B_CrossSeries")]:
        summary[protocol] = {}
        md.append(f"## 协议 `{p_title}`\n")
        if protocol == "cross_series":
            md.append("这里报告按文件名区分供体的原始全队列。存在文件名不同、内容相同的供体，按内容筛除后的对照见 Stage 2 总报告。\n")
        for sp in ("U_Eva", "M_Eva"):
            run_dir = OUT_DIR / "runs" / protocol / sp
            rows = []
            files_seen = set()
            for p in sorted(run_dir.glob("*.json")):
                d = json.loads(p.read_text())
                files_seen.add(d["file"])
                for c in d["cells"]:
                    row = {
                        "file": d["file"], "seed": c["seed"],
                        "cell": c["cell"], "morph": c["morph"], "rho": float(c["rho"]),
                    }
                    for mk in ALL_METHODS:
                        row[f"{mk}_AP"] = c["metrics"][mk]["AP"] * 100.0
                        row[f"{mk}_VUS"] = c["metrics"][mk]["VUS_PR"] * 100.0
                    rows.append(row)
            if not rows:
                continue
            df = pd.DataFrame(rows)
            df.to_csv(OUT_DIR / f"{protocol}_{sp}_all_cells.csv", index=False)

            # Seed-mean per (morph, rho)
            seed_agg = df.groupby(["seed", "morph", "rho"], as_index=False).mean(numeric_only=True)
            sp_sum = {"n_files": len(files_seen), "morphs": {}}
            md.append(f"### `{sp}` (`n={len(files_seen)}`, 3 Seeds Mean ± SD)\n")

            clean_sub = seed_agg[seed_agg["rho"] == 0.0]
            rhos = [0.0, 0.02, 0.05, 0.10, 0.20]

            for morph in MORPHS:
                sp_sum["morphs"][morph] = {}
                md.append(f"#### `{p_title}` · `{sp}` · `{morph}` (`AP / VUS-PR` Mean)\n")
                md.append("| 方法 | `0%` | `2%` | `5%` | `10%` | `20%` (AP±SD) | `0% 干净代价` | `盈亏平衡 ρ*` | `20% vs Dirty` |")
                md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

                m_sub = seed_agg[seed_agg["morph"] == morph]
                d_ap_seq = [float(clean_sub["dirty_3nn_AP"].mean())] + [float(m_sub[m_sub["rho"] == r]["dirty_3nn_AP"].mean()) for r in RATES]
                for mk in ALL_METHODS:
                    vals_ap = [float(clean_sub[f"{mk}_AP"].mean())]
                    vals_vus = [float(clean_sub[f"{mk}_VUS"].mean())]
                    sd_ap20 = float(m_sub[m_sub["rho"] == 0.20][f"{mk}_AP"].std(ddof=1))
                    sd_vus20 = float(m_sub[m_sub["rho"] == 0.20][f"{mk}_VUS"].std(ddof=1))
                    for r in RATES:
                        sub_r = m_sub[m_sub["rho"] == r]
                        vals_ap.append(float(sub_r[f"{mk}_AP"].mean()))
                        vals_vus.append(float(sub_r[f"{mk}_VUS"].mean()))
                    clean_cost = vals_ap[0] - d_ap_seq[0]
                    rho_star = "—" if mk in ("dirty_3nn", "oracle_cb") else compute_breakeven(rhos, d_ap_seq, vals_ap)
                    gain20 = vals_ap[-1] - d_ap_seq[-1]
                    sp_sum["morphs"][morph][mk] = {
                        "AP": vals_ap, "VUS": vals_vus,
                        "sd_AP20": sd_ap20, "sd_VUS20": sd_vus20,
                        "clean_cost_AP": clean_cost, "rho_star": rho_star, "gain20_AP": gain20,
                    }
                    md.append(
                        f"| `{mk}` | `{vals_ap[0]:.2f}/{vals_vus[0]:.2f}` | `{vals_ap[1]:.2f}/{vals_vus[1]:.2f}` | "
                        f"`{vals_ap[2]:.2f}/{vals_vus[2]:.2f}` | `{vals_ap[3]:.2f}/{vals_vus[3]:.2f}` | "
                        f"`{vals_ap[4]:.2f}±{sd_ap20:.2f}/{vals_vus[4]:.2f}` | `{clean_cost:+.2f}` | `{rho_star}` | `{gain20:+.2f}` |"
                    )
                md.append("")
            summary[protocol][sp] = sp_sum

        # Plot U_Eva & M_Eva 2x3 grids for AP and VUS
        for metric_k, metric_lbl in [("AP", "AP (%)"), ("VUS", "VUS-PR (%)")]:
            fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.8), sharex=True, constrained_layout=True)
            plot_methods = [
                ("oracle_cb", "Oracle Clean Bank", "#444444", "--"),
                ("p3b_B8_m3_iqr25", "Macro-3b (IQR)", "#1f77b4", "-"),
                ("p3b_B8_m3_std25", "Macro-3b (std)", "#17becf", ":"),
                ("p3a_B10_m4", "Macro-3a (B10,m4)", "#2ca02c", "-"),
                ("b1_selftrim_w2_10", "B1-SelfTrim", "#9467bd", "-."),
                ("dirty_3nn", "Dirty 3-NN", "#d62728", "-"),
            ]
            x_pct = [0, 2, 5, 10, 20]
            for r_i, sp in enumerate(("U_Eva", "M_Eva")):
                if sp not in summary[protocol]:
                    continue
                for c_i, morph in enumerate(MORPHS):
                    ax = axes[r_i, c_i]
                    mdict = summary[protocol][sp]["morphs"][morph]
                    for mk, lbl, col, ls in plot_methods:
                        if mk in mdict:
                            ax.plot(x_pct, mdict[mk][metric_k], label=lbl, color=col, linestyle=ls, marker="o", ms=4, lw=1.8)
                    ax.set_title(f"{sp} · {morph}", fontsize=9.5, fontweight="bold")
                    ax.grid(alpha=0.25)
                    if r_i == 1:
                        ax.set_xlabel("Contamination Rate ρ (%)", fontsize=9)
                    if c_i == 0:
                        ax.set_ylabel(metric_lbl, fontsize=9)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, fontsize=8.5, bbox_to_anchor=(0.5, 1.05))
            cohort_title = f"Leak-Free {p_title}" if protocol == "event_split" else f"{p_title} (full cohort)"
            fig.suptitle(f"R2 Chronos-2 Only — {cohort_title} ({metric_lbl})", fontsize=11.5, fontweight="bold", y=1.09)
            for ext in ("pdf", "png"):
                fig.savefig(OUT_DIR / f"fig_leakfree_{protocol}_r2_chronos2_{metric_k}.{ext}", dpi=300, bbox_inches="tight")
            plt.close(fig)

    (OUT_DIR / "stream2_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "STREAM2_REPORT.md").write_text("\n".join(md))
    print(f"[STREAM 2 REPORT WRITTEN] {OUT_DIR / 'STREAM2_REPORT.md'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["unittest", "worker", "launch", "summarize"], required=True)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--eval-procs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "unittest":
        import torch
        from chronos import Chronos2Pipeline
        dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
        pipe = Chronos2Pipeline.from_pretrained(str(get_chronos2_dir()), device_map=str(dev), dtype=torch.bfloat16)
        run_splice_unit_test(pipe.model.eval(), dev)
    elif args.mode == "worker":
        run_worker(args.gpu, args.shard_id, args.eval_procs, limit=args.limit)
    elif args.mode == "launch":
        gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
        launch(gpus, args.eval_procs)
    else:
        summarize_and_plot()


if __name__ == "__main__":
    main()
