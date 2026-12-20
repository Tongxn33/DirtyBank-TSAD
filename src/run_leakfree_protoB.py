#!/usr/bin/env python3
"""
Leak-Free Protocol B Controlled Contamination Sweep on Official Clean Prefix [0:tr].

Eliminates ALL test-anomaly injection leakage via TWO independent strictly disjoint donor protocols:
  1) `event_split`: Splits [tr:T] strictly between the first half and second half of anomaly events
       (left_end <= split_pt <= right_start). Injected anomaly snippets come ONLY from [tr : tr+left_end];
       evaluation runs ONLY on the unseen future segment [tr+split_pt : T] (zero temporal/event overlap).
       Cohorts: U_Eva (154 series, 20 sources), M_Eva (113 series, 16 sources).
  2) `cross_series`: Injects anomaly snippets strictly from OTHER series j != i within the same
       (source_group, channels) family, mapped from donor j's clean-prefix robust scale into target i's
       clean-prefix robust scale; evaluation runs on target i's FULL untouched official [tr:T].
       Cohorts: U_Eva (310 series), M_Eva (150 series).

Supports both public backbones cleanly (zero legacy joint constructs, official upstream TSB-AD VUS-PR):
  - `r1_paano`: Native pure-shape PaAno (RevIN, zero scaler), including full 3-seed rho=20%
                dirty-retrained encoder contamination immunity verification.
  - `r3_raw`:   Zero-learning raw high-breakdown robust standardized sliding windows (W=96).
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
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
CLEAN_MANIFEST = ROOT / "data" / "CLEAN_MANIFEST.json"
PYTHON_BIN = sys.executable

sys.path.insert(0, str(ROOT / "src"))
from paths import resolve_csv_path  # noqa: E402
from tsbad_eval import (  # noqa: E402
    distribute_patch_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)
from task2_b2_paano_complete import (  # noqa: E402
    MORPHS,
    RATES,
    WINDOW,
    compute_norma_shape,
    encode_windows,
    inject_contamination,
    load_paano_encoder_cls,
    make_block_slices,
    rank_norm,
    stable_file_hash,
    train_paano_native,
)
from task3_r3_protoA_and_scalers import (  # noqa: E402
    compute_lof_from_dist_matrix,
    fit_scaler,
    gpu_event_knn_chunk,
    score_r3_full_suite,
)
from task3_r3_protoB import score_r3_full_suite_clean_only  # noqa: E402


def get_event_spans(y: np.ndarray) -> list[tuple[int, int]]:
    y_i = np.asarray(y, dtype=np.int64)
    p = np.concatenate([[0], y_i, [0]])
    d = np.diff(p)
    return [(int(s), int(e)) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if e > s]


def load_series_csv(path: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    raw = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    if raw.ndim == 1:
        raw = raw[:, None]
    if not np.isfinite(raw).all():
        raw = pd.DataFrame(raw).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
    labels = df.iloc[:, -1].to_numpy(dtype=np.int64)
    return raw, labels


def build_cross_series_donor_pool(split_key: str) -> dict[tuple[str, int], list[tuple[str, list[np.ndarray]]]]:
    """
    Pre-extract normalized anomaly segments from every verified clean-prefix series in split_key,
    keyed by (source_group, channels). Each segment is normalized using its OWN donor clean prefix [0:tr_j].
    """
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    pool: dict[tuple[str, int], list[tuple[str, list[np.ndarray]]]] = defaultdict(list)
    for rec in manifest["splits"][split_key]:
        tr = int(rec["nominal_tr_index"])
        if tr < 500:
            continue
        raw, labels = load_series_csv(resolve_csv_path(rec))
        y_tr, y_ev = labels[:tr], labels[tr:]
        if int(y_tr.sum()) != 0 or len(y_ev) < 128 or int(y_ev.sum()) == 0 or int(y_ev.sum()) == len(y_ev):
            continue
        X_tr, X_ev = raw[:tr], raw[tr:]
        loc_j, sc_j = fit_scaler(X_tr, "HighBreakdown")
        spans = get_event_spans(y_ev)
        z_segs = []
        for s, e in spans:
            z_s = np.clip((X_ev[s:e] - loc_j) / sc_j, -50.0, 50.0)
            z_segs.append(z_s)
        if z_segs:
            pool[(rec["source_group"], int(rec["channels"]))].append((rec["file"], z_segs))
    return pool


def score_paano_full_suite(
    zr_dirty: np.ndarray,
    zr_clean: np.ndarray,
    z_ev: np.ndarray,
    ref_ids: np.ndarray,
    n_dirty_in_bank: int,
    L_tr: int,
    L_ev: int,
    seed: int,
    device,
) -> dict[str, np.ndarray]:
    """Full 12-method memory-bank suite on native pure-shape 64-dim PaAno embeddings."""
    import torch

    R = len(ref_ids)
    Rc = len(zr_clean)
    N_ev = len(z_ev)
    zr_g = torch.tensor(zr_dirty, dtype=torch.float32, device=device)
    zc_g = torch.tensor(zr_clean, dtype=torch.float32, device=device)
    tr_t = torch.tensor(ref_ids, dtype=torch.int64, device=device)

    bs8 = make_block_slices(R, 8)
    bs10 = make_block_slices(R, 10)
    excl_w = np.abs(ref_ids[:, None] - ref_ids[None, :]) < WINDOW

    with torch.inference_mode():
        rr_d = torch.sqrt(torch.clamp(2.0 * (1.0 - (zr_g @ zr_g.T).clamp(max=1.0)), min=0.0))
        rr_np = rr_d.cpu().numpy().astype(np.float64)

        rr_ev = gpu_event_knn_chunk(rr_d, tr_t, delta_t=2 * WINDOW, max_events=3)[:, 2].cpu().numpy()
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

        B_eff = len(bs8)
        min_to_blk = torch.empty((R, B_eff), dtype=torch.float32, device=device)
        own_blk = torch.empty(R, dtype=torch.int64, device=device)
        for b, (lo, hi) in enumerate(bs8):
            min_to_blk[:, b] = rr_d[:, lo:hi].min(dim=1).values
            own_blk[lo:hi] = b
        min_to_blk[torch.arange(R, device=device), own_blk] = float("inf")
        s_cons = torch.sort(min_to_blk, dim=1).values[:, min(2, max(0, B_eff - 2))].cpu().numpy()
        med_c = float(np.median(s_cons))
        mad_c = 1.4826 * float(np.median(np.abs(s_cons - med_c)))
        scale_c = max(mad_c, float(np.std(s_cons)) * 0.25, 1e-8)
        keep_mad25 = s_cons <= max(med_c + 2.5 * scale_c, float(np.quantile(s_cons, 0.65)))
        if int(keep_mad25.sum()) < 5:
            keep_mad25 = np.ones(R, dtype=bool)
        keep_mad25_g = torch.tensor(keep_mad25, dtype=torch.bool, device=device)
        del rr_d

    keys = [
        "dirty_3nn", "order_k5", "order_k10", "order_k20",
        "b1_w2_ev5th", "b1_selftrim_w2_10", "softpatch_excl_lof",
        "p3a_B10_m4", "p3b_B8_m3_mad25",
        "order_k_known_rho", "oracle_cb",
    ]
    p_out = {k: np.empty(N_ev, dtype=np.float64) for k in keys}

    exact_k = 3 if n_dirty_in_bank == 0 else min(R, max(3, int(n_dirty_in_bank) + 3))
    k3_d, k3_c = min(3, R), min(3, Rc)
    r5 = min(max(2, int(round(0.05 * R))), R - 1)
    r10 = min(max(3, int(round(0.10 * R))), R - 1)
    r20 = min(max(3, int(round(0.20 * R))), R - 1)

    with torch.inference_mode():
        for s in range(0, N_ev, 1024):
            e = min(s + 1024, N_ev)
            qz = torch.tensor(z_ev[s:e], dtype=torch.float32, device=device)
            dj = torch.sqrt(torch.clamp(2.0 * (1.0 - (qz @ zr_g.T).clamp(max=1.0)), min=0.0))
            dc = torch.sqrt(torch.clamp(2.0 * (1.0 - (qz @ zc_g.T).clamp(max=1.0)), min=0.0))

            p_out["oracle_cb"][s:e] = torch.topk(dc, k3_c, largest=False).values.mean(dim=1).cpu().numpy()
            sj = torch.sort(dj, dim=1).values
            p_out["dirty_3nn"][s:e] = sj[:, :k3_d].mean(dim=1).cpu().numpy()
            p_out["order_k5"][s:e] = sj[:, max(0, r5 - 1):min(R, r5 + 2)].mean(dim=1).cpu().numpy()
            p_out["order_k10"][s:e] = sj[:, max(0, r10 - 1):min(R, r10 + 2)].mean(dim=1).cpu().numpy()
            p_out["order_k20"][s:e] = sj[:, max(0, r20 - 1):min(R, r20 + 2)].mean(dim=1).cpu().numpy()
            p_out["order_k_known_rho"][s:e] = sj[:, max(0, exact_k - 3):exact_k].mean(dim=1).cpu().numpy()

            p_out["b1_w2_ev5th"][s:e] = gpu_event_knn_chunk(dj, tr_t, delta_t=2 * WINDOW, max_events=5)[:, 4].cpu().numpy()
            d_st = dj[:, keep_st_g]
            p_out["b1_selftrim_w2_10"][s:e] = torch.topk(d_st, min(3, d_st.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
            d_lof = dj[:, keep_lof_g] * w_lof_g[None, :]
            p_out["softpatch_excl_lof"][s:e] = torch.topk(d_lof, min(3, d_lof.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()

            b10_mins = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
            sb10 = torch.sort(b10_mins, dim=1).values
            p_out["p3a_B10_m4"][s:e] = sb10[:, min(3, sb10.shape[1] - 1)].cpu().numpy()
            d_m25 = dj[:, keep_mad25_g]
            p_out["p3b_B8_m3_mad25"][s:e] = torch.topk(d_m25, min(3, d_m25.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()

    p_out["norma_feat"] = compute_norma_shape(zr_dirty, ref_ids, L_tr, z_ev, seed=seed)
    pts = {k: distribute_patch_scores_to_points(arr, WINDOW, L_ev) for k, arr in p_out.items()}
    pts["b2_rank_median"] = np.median(
        np.vstack([rank_norm(pts[k]) for k in ("dirty_3nn", "order_k5", "order_k10", "order_k20")]),
        axis=0,
    )
    pts.pop("order_k5", None)
    del zr_g, zc_g
    return pts


def _eval_one(args):
    key, y_ev, sc, period = args
    return key, evaluate_score_official_tsbad(y_ev, sc, period, thre=250)


def run_worker(
    protocol: str,
    backbone: str,
    split_key: str,
    seed: int,
    shard_id: int,
    gpu_id: int,
    eval_procs: int,
) -> None:
    import torch

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    records = sorted(manifest["splits"][split_key], key=lambda r: r["length"] * r["channels"], reverse=True)

    out_root = ROOT / "results" / f"leakfree_protoB_{protocol}" / backbone
    case_root = out_root / "runs" / f"{split_key}_seed{seed}"
    lock_root = out_root / "locks" / f"{split_key}_seed{seed}"
    case_root.mkdir(parents=True, exist_ok=True)
    lock_root.mkdir(parents=True, exist_ok=True)

    PatchEncoderCls = load_paano_encoder_cls() if backbone == "r1_paano" else None
    donor_pool = build_cross_series_donor_pool(split_key) if protocol == "cross_series" else None

    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    try:
        for i, rec in enumerate(records, 1):
            fn = rec["file"]
            stem = Path(fn).stem
            done_file = case_root / f"{stem}.json"
            if done_file.exists():
                continue
            lock_file = lock_root / f"{stem}.lock"
            try:
                fd = os.open(str(lock_file), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{shard_id}\n".encode())
                os.close(fd)
            except FileExistsError:
                continue

            t0 = time.monotonic()
            tr = int(rec["nominal_tr_index"])
            if tr < 500:
                continue
            raw, labels = load_series_csv(resolve_csv_path(rec))
            T, C = raw.shape
            X_tr_clean, y_tr_clean = raw[:tr], labels[:tr]
            X_te_full, y_te_full = raw[tr:T], labels[tr:T]
            if int(y_tr_clean.sum()) != 0 or len(y_te_full) < 128 or int(y_te_full.sum()) == 0 or int(y_te_full.sum()) == len(y_te_full):
                continue

            # Strictly leak-free donor & evaluation split construction
            if protocol == "event_split":
                evs = get_event_spans(y_te_full)
                if len(evs) < 2:
                    continue
                mid_k = len(evs) // 2
                left_end = evs[mid_k - 1][1]
                right_start = evs[mid_k][0]
                split_pt = max(left_end, (left_end + right_start) // 2)
                assert left_end <= split_pt <= right_start
                X_ev, y_ev = X_te_full[split_pt:], y_te_full[split_pt:]
                if len(y_ev) < 128 or int(y_ev.sum()) == 0 or int(y_ev.sum()) == len(y_ev):
                    continue
                # Donor segments strictly from FIRST HALF of events (strictly before split_pt)
                donor_segs = [X_te_full[s:e].copy() for (s, e) in evs[:mid_k]]
                if not donor_segs:
                    continue
                n_donor_events = len(donor_segs)
                n_eval_events = len(evs) - mid_k
            elif protocol == "cross_series":
                key_g = (rec["source_group"], int(C))
                cands = [(df_name, zsegs) for (df_name, zsegs) in donor_pool.get(key_g, []) if df_name != fn]
                if not cands:
                    continue
                # Map donor normalized segments strictly into target's OWN clean-prefix robust scale
                loc_i, sc_i = fit_scaler(X_tr_clean, "HighBreakdown")
                donor_segs = []
                for df_name, zsegs in cands:
                    assert df_name != fn
                    for zs in zsegs:
                        donor_segs.append(loc_i + zs * sc_i)
                X_ev, y_ev = X_te_full, y_te_full
                n_donor_events = len(donor_segs)
                n_eval_events = len(get_event_spans(y_ev))
            else:
                raise ValueError(protocol)

            L_tr, L_ev = len(y_tr_clean), len(y_ev)
            N_tr = L_tr - WINDOW + 1
            R = min(2048, N_tr)
            ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
            period = find_length_rank_official(X_ev[:, 0], rank=1)
            fhash = stable_file_hash(fn)

            cells_spec = [("Clean_0", 0.0, "Clean")]
            for morph in MORPHS:
                for rho in RATES:
                    cells_spec.append((f"{morph}_r{int(round(rho*100)):02d}", rho, morph))

            eval_jobs = []
            cell_meta = {}

            if backbone == "r1_paano":
                model_clean = train_paano_native(X_tr_clean, PatchEncoderCls, seed=seed, device=device)
                z_ev = encode_windows(model_clean, X_ev, None, device)
                zr_clean = encode_windows(model_clean, X_tr_clean, ref_ids, device)

                for cidx, (cname, rho, morph) in enumerate(cells_spec):
                    rng = np.random.default_rng(seed * 100003 + fhash + cidx * 97)
                    X_tr_d, y_tr_d = inject_contamination(X_tr_clean, donor_segs, rho, morph, rng)
                    win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr_d, WINDOW).max(axis=1) > 0
                    n_dirty_in_bank = int(win_dirty[ref_ids].sum())
                    edges8 = np.linspace(0, N_tr, 9, dtype=np.int64)
                    n_dirty_blocks = int(sum(1 for b in range(8) if np.any(win_dirty[edges8[b]:edges8[b + 1]])))
                    cell_meta[cname] = {
                        "rho_target": rho, "morph": morph,
                        "rho_pt": float(y_tr_d.mean()), "rho_win": float(win_dirty.mean()),
                        "n_dirty_in_bank": n_dirty_in_bank, "n_dirty_blocks": n_dirty_blocks,
                    }
                    zr_dirty = zr_clean if rho == 0.0 else encode_windows(model_clean, X_tr_d, ref_ids, device)
                    pts = score_paano_full_suite(zr_dirty, zr_clean, z_ev, ref_ids, n_dirty_in_bank, L_tr, L_ev, seed, device)
                    for mk, sc_arr in pts.items():
                        eval_jobs.append((("cell", cname, mk), y_ev, sc_arr, period))

                    # Full 3-seed Encoder Contamination Immunity at rho=20% (retrain PaAno on dirty X_tr_d!)
                    if abs(rho - 0.20) < 1e-6:
                        model_dirty = train_paano_native(X_tr_d, PatchEncoderCls, seed=seed, device=device)
                        z_ev_d = encode_windows(model_dirty, X_ev, None, device)
                        zr_d_d = encode_windows(model_dirty, X_tr_d, ref_ids, device)
                        zr_c_d = encode_windows(model_dirty, X_tr_clean, ref_ids, device)
                        pts_de = score_paano_full_suite(zr_d_d, zr_c_d, z_ev_d, ref_ids, n_dirty_in_bank, L_tr, L_ev, seed, device)
                        for mk in ("dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_mad25", "oracle_cb"):
                            eval_jobs.append((("imm_dirtyEnc", morph, mk), y_ev, pts_de[mk], period))
                        del model_dirty, z_ev_d, zr_d_d, zr_c_d
                del model_clean, z_ev, zr_clean

            elif backbone == "r3_raw":
                for cidx, (cname, rho, morph) in enumerate(cells_spec):
                    rng = np.random.default_rng(seed * 100003 + fhash + cidx * 97)
                    X_tr_d, y_tr_d = inject_contamination(X_tr_clean, donor_segs, rho, morph, rng)
                    win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr_d, WINDOW).max(axis=1) > 0
                    n_dirty_in_bank = int(win_dirty[ref_ids].sum())
                    edges8 = np.linspace(0, N_tr, 9, dtype=np.int64)
                    n_dirty_blocks = int(sum(1 for b in range(8) if np.any(win_dirty[edges8[b]:edges8[b + 1]])))
                    cell_meta[cname] = {
                        "rho_target": rho, "morph": morph,
                        "rho_pt": float(y_tr_d.mean()), "rho_win": float(win_dirty.mean()),
                        "n_dirty_in_bank": n_dirty_in_bank, "n_dirty_blocks": n_dirty_blocks,
                    }
                    loc, sc = fit_scaler(X_tr_d, "HighBreakdown")
                    Z_tr_d = (X_tr_d - loc) / sc
                    Z_tr_c = (X_tr_clean - loc) / sc
                    Z_ev = (X_ev - loc) / sc
                    pts = score_r3_full_suite(Z_tr_d, Z_ev, ref_ids, ref_ids, n_dirty_in_bank, L_tr, L_ev, device, seed=seed)
                    # Rename oracle_exact_rhok_m3 -> order_k_known_rho and keep clean 12-method set
                    pts["order_k_known_rho"] = pts.pop("oracle_exact_rhok_m3")
                    pts.pop("p3a_B10_m34", None)
                    pts.pop("p3b_B8_m3_trim20", None)
                    if rho > 0.0:
                        pts["oracle_cb"] = score_r3_full_suite_clean_only(Z_tr_c, Z_ev, ref_ids, L_ev, device)
                    for mk, sc_arr in pts.items():
                        eval_jobs.append((("cell", cname, mk), y_ev, sc_arr, period))
            else:
                raise ValueError(backbone)

            torch.cuda.empty_cache()
            results = list(pool.map(_eval_one, eval_jobs)) if pool else [_eval_one(j) for j in eval_jobs]

            cells_out = {cn: {**cm, "metrics": {}} for cn, cm in cell_meta.items()}
            imm_out = {}
            for (kind, tag, mk), mv in results:
                if kind == "cell":
                    cells_out[tag]["metrics"][mk] = mv
                else:
                    imm_out.setdefault(tag, {})[mk] = mv

            payload = {
                "file": fn, "protocol": protocol, "backbone": backbone,
                "split": split_key, "seed": seed, "source_group": rec["source_group"],
                "L_tr": L_tr, "L_ev": L_ev, "C": C, "R": R,
                "n_donor_events": n_donor_events, "n_eval_events": n_eval_events,
                "elapsed_sec": round(time.monotonic() - t0, 2),
                "cells": cells_out,
                "encoder_immunity_r20_dirtyEnc": imm_out,
            }
            tmp = done_file.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.replace(done_file)
            print(f"[LF-{protocol} {backbone} {split_key} s={seed} sh={shard_id}] {fn[:34]} ({payload['elapsed_sec']:.1f}s)", flush=True)
            gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def launch(protocol: str, backbone: str, splits: list[str], seeds: list[int], gpus: list[int], eval_procs: int) -> None:
    log_dir = ROOT / "logs" / f"leakfree_{protocol}_{backbone}"
    log_dir.mkdir(parents=True, exist_ok=True)
    out_root = ROOT / "results" / f"leakfree_protoB_{protocol}" / backbone
    for seed in seeds:
        for sp in splits:
            lk_dir = out_root / "locks" / f"{sp}_seed{seed}"
            if lk_dir.exists():
                for lf_p in lk_dir.glob("*.lock"):
                    lf_p.unlink(missing_ok=True)
            t0 = time.monotonic()
            print(f"=== LeakFree [{protocol}] {backbone} {sp} seed={seed} ({len(gpus)} workers x {eval_procs} CPU eval) ===", flush=True)
            procs = []
            for s_idx, gpu_id in enumerate(gpus):
                lf = open(log_dir / f"{sp}_s{seed}_sh{s_idx}_gpu{gpu_id}.log", "w")
                cmd = [
                    PYTHON_BIN, __file__,
                    "--mode", "worker",
                    "--protocol", protocol,
                    "--backbone", backbone,
                    "--split", sp,
                    "--seed", str(seed),
                    "--shard-id", str(s_idx),
                    "--gpu", str(gpu_id),
                    "--eval-procs", str(eval_procs),
                ]
                procs.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT), lf, s_idx))
            for p, lf, s_idx in procs:
                rc = p.wait()
                lf.close()
                if rc != 0:
                    raise RuntimeError(f"Worker failed: {protocol} {backbone} {sp} seed={seed} sh={s_idx} rc={rc}")
            print(f"=== Completed [{protocol}] {backbone} {sp} seed={seed} in {time.monotonic() - t0:.1f}s ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["launch", "worker"], required=True)
    ap.add_argument("--protocol", choices=["event_split", "cross_series"], required=True)
    ap.add_argument("--backbone", choices=["r1_paano", "r3_raw"], required=True)
    ap.add_argument("--splits", default="U_Eva,M_Eva")
    ap.add_argument("--seeds", default="2027,2028,2029")
    ap.add_argument("--gpus", default="6,6,6,6,7,7,7,7")
    ap.add_argument("--eval-procs", type=int, default=14)
    ap.add_argument("--split", default="U_Eva")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=6)
    args = ap.parse_args()

    if args.mode == "launch":
        launch(
            args.protocol,
            args.backbone,
            [s.strip() for s in args.splits.split(",") if s.strip()],
            [int(s) for s in args.seeds.split(",") if s.strip()],
            [int(g) for g in args.gpus.split(",") if g.strip()],
            args.eval_procs,
        )
    else:
        run_worker(args.protocol, args.backbone, args.split, args.seed, args.shard_id, args.gpu, args.eval_procs)


if __name__ == "__main__":
    main()
