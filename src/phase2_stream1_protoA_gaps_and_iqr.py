#!/usr/bin/env python3
"""
Stage 2 Stream 1:
  1) Fill all 8 missing Protocol A Matched-Cohort cells (U_Eva=265, M_Eva=138):
       - R1 Native PaAno (3 seeds): order_k20, b1_w2_ev5th, norma_feat
       - R3 Raw Robust: b1_w2_ev3nn
  2) Listing 1 IQR/1.349 vs 0.25*std comparison across ALL 6 Protocol A tracks:
       - R1 PaAno (U/M, 3 seeds), R2 Chronos-2 Only (U/M), R3 Raw Robust (U/M)
  3) Hyperparameter (B, m, kappa, q) sensitivity on R1 & R2.

Zero legacy project dependencies. Uses official upstream TSB-AD VUS-PR + 5,000-resample cluster Bootstrap CI.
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
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import (  # noqa: E402
    CLEAN_MANIFEST,
    REPO_ROOT,
    get_chronos2_dir,
    resolve_csv_path,
)
from tsbad_eval import (  # noqa: E402
    cluster_bootstrap_ci,
    distribute_patch_scores_to_points,
    distribute_strided_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)
from macro_defenses import (  # noqa: E402
    WINDOW,
    compute_macro_3b_keep_mask,
    compute_norma_features,
    gpu_event_knn_chunk,
    make_block_slices,
)
from task2_b2_paano_complete import (  # noqa: E402
    encode_windows as encode_paano_windows,
    load_paano_encoder_cls,
    train_paano_native,
)
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "phase2_experiments" / "stream1_protoA_gaps"
SEEDS = [2027, 2028, 2029]
EV_STRIDE_R2 = 16


def get_matched_cohort_files(sp: str) -> list[str]:
    r1 = pd.read_csv(REPO_ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv")
    r2 = pd.read_csv(REPO_ROOT / f"results/task1_r2_chronos2/{sp}_r2_chronos2_only.csv")
    r3 = pd.read_csv(REPO_ROOT / f"results/task3_r3_protoA/{sp}_r3_protoA_per_file.csv")
    return sorted(set(r1["file"]) & set(r2["file"]) & set(r3["file"]))


def load_series_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    raw = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    if raw.ndim == 1:
        raw = raw[:, None]
    if not np.isfinite(raw).all():
        raw = pd.DataFrame(raw).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
    labels = df.iloc[:, -1].to_numpy(dtype=np.int64)
    return raw, labels


def _eval_full(args):
    key, y_ev, sc, period = args
    return key, evaluate_score_official_tsbad(y_ev, sc, period, thre=250)


def _eval_ap_only(args):
    key, y_ev, sc = args
    sc64 = np.nan_to_num(np.asarray(sc, dtype=np.float64), nan=0.0, posinf=1e12, neginf=0.0)
    return key, {"AP": float(average_precision_score(y_ev, sc64))}


def score_macro_grid_and_extras(
    zr_g,
    zc_g,
    rr_d,
    zr_np: np.ndarray,
    ze_np: np.ndarray,
    ref_ids: np.ndarray,
    tr_t_g,
    L_tr: int,
    L_ev: int,
    seed: int,
    include_full_gaps: bool,
    strided_starts: np.ndarray | None = None,
    chunk_q: int = 4096,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Memory-bounded chunked GPU distance scoring (peak [chunk_q, R] instead of [N_ev, R]):
      - full_scores: evaluated with AP + official VUS-PR
      - ap_grid_scores: dense (B, m, kappa, q) sensitivity grid evaluated with AP
    """
    import torch

    R = int(rr_d.shape[0])
    Rc = int(zc_g.shape[0])
    N_ev = int(ze_np.shape[0])
    k3_d = min(3, R)
    k3_c = min(3, Rc)
    r20 = min(max(3, int(round(0.20 * R))), R - 1)
    dev = zr_g.device

    p_full: dict[str, np.ndarray] = {
        k: np.empty(N_ev, dtype=np.float64)
        for k in ("dirty_3nn", "oracle_cb", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "p3a_B10_m4")
    }
    if include_full_gaps:
        for k in ("order_k20", "b1_w2_ev3nn", "b1_w2_ev5th"):
            p_full[k] = np.empty(N_ev, dtype=np.float64)

    with torch.inference_mode():
        # Precompute keep-masks once from rr_d
        m_std = torch.from_numpy(compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="std")).to(dev)
        m_iqr = torch.from_numpy(compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="iqr")).to(dev)

        p3a_specs = []
        for B in (6, 8, 10, 12):
            bs = make_block_slices(R, B)
            ms = [m for m in (2, 3, 4) if m < len(bs)]
            if ms:
                p3a_specs.append((B, bs, ms))

        p3b_masks: list[tuple[str, torch.Tensor]] = []
        for B in (6, 8, 10, 12):
            for m in (2, 3, 4):
                if m >= B - 1:
                    continue
                for kap in (2.0, 2.5, 3.0):
                    if B == 8 and m == 3 and abs(kap - 2.5) < 1e-6:
                        continue
                    mk = compute_macro_3b_keep_mask(rr_d, B=B, m=m, kappa=kap, q_floor=0.65, scale_mode="iqr")
                    ktag = f"{int(round(kap*10))}"
                    p3b_masks.append((f"p3b_B{B}_m{m}_k{ktag}_iqr", torch.from_numpy(mk).to(dev)))
        for qf in (0.55, 0.75):
            mk = compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=qf, scale_mode="iqr")
            p3b_masks.append((f"p3b_B8_m3_q{int(round(qf*100))}_iqr", torch.from_numpy(mk).to(dev)))

        p_grid: dict[str, np.ndarray] = {}
        for B, _bs, ms in p3a_specs:
            for m in ms:
                if not (B == 10 and m == 4):
                    p_grid[f"p3a_B{B}_m{m}"] = np.empty(N_ev, dtype=np.float64)
        for name, _ in p3b_masks:
            p_grid[name] = np.empty(N_ev, dtype=np.float64)

        zr_T = zr_g.T.contiguous()
        zc_T = zc_g.T.contiguous()
        for s in range(0, N_ev, chunk_q):
            e = min(s + chunk_q, N_ev)
            qg = torch.tensor(ze_np[s:e], dtype=torch.float32, device=dev)
            dj = torch.sqrt(torch.clamp(2.0 * (1.0 - (qg @ zr_T).clamp(max=1.0)), min=0.0))
            dc = torch.sqrt(torch.clamp(2.0 * (1.0 - (qg @ zc_T).clamp(max=1.0)), min=0.0))

            if include_full_gaps:
                sj = torch.sort(dj, dim=1).values
                p_full["dirty_3nn"][s:e] = sj[:, :k3_d].mean(dim=1).cpu().numpy()
                p_full["order_k20"][s:e] = sj[:, max(0, r20 - 1) : min(R, r20 + 2)].mean(dim=1).cpu().numpy()
                ev5 = gpu_event_knn_chunk(dj, tr_t_g, delta_t=2 * WINDOW, max_events=5)
                p_full["b1_w2_ev3nn"][s:e] = ev5[:, :3].mean(dim=1).cpu().numpy()
                p_full["b1_w2_ev5th"][s:e] = ev5[:, 4].cpu().numpy()
                del sj, ev5
            else:
                p_full["dirty_3nn"][s:e] = torch.topk(dj, k3_d, largest=False).values.mean(dim=1).cpu().numpy()

            p_full["oracle_cb"][s:e] = torch.topk(dc, k3_c, largest=False).values.mean(dim=1).cpu().numpy()
            d_std = dj[:, m_std]
            p_full["p3b_B8_m3_std25"][s:e] = torch.topk(d_std, min(3, d_std.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
            d_iqr = dj[:, m_iqr]
            p_full["p3b_B8_m3_iqr25"][s:e] = torch.topk(d_iqr, min(3, d_iqr.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
            del d_std, d_iqr

            for B, bs, ms in p3a_specs:
                bmins = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs], dim=1)
                sb = torch.sort(bmins, dim=1).values
                for m in ms:
                    arr = sb[:, m - 1].cpu().numpy()
                    if B == 10 and m == 4:
                        p_full["p3a_B10_m4"][s:e] = arr
                    else:
                        p_grid[f"p3a_B{B}_m{m}"][s:e] = arr
                del bmins, sb

            for name, mk_g in p3b_masks:
                d_sub = dj[:, mk_g]
                p_grid[name][s:e] = torch.topk(d_sub, min(3, d_sub.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                del d_sub

            del qg, dj, dc

    if include_full_gaps:
        p_full["norma_feat"] = compute_norma_features(zr_np, ref_ids, L_tr, ze_np, seed=seed, n_clusters=20)

    def to_pts(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if strided_starts is None:
            return {k: distribute_patch_scores_to_points(v, WINDOW, L_ev) for k, v in d.items()}
        return {k: distribute_strided_scores_to_points(v, strided_starts, WINDOW, L_ev) for k, v in d.items()}

    return to_pts(p_full), to_pts(p_grid)


def run_worker_r1(split_key: str, seed: int, shard_id: int, gpu_id: int, eval_procs: int, limit: int = 0) -> None:
    import torch

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    PatchEncoderCls = load_paano_encoder_cls()
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None

    splits = ("U_Eva", "M_Eva") if split_key == "all" else (split_key,)
    seeds = tuple(SEEDS) if seed <= 0 else (seed,)
    try:
        for sd in seeds:
            for sp in splits:
                matched = set(get_matched_cohort_files(sp))
                records = sorted(
                    [r for r in manifest["splits"][sp] if r["file"] in matched],
                    key=lambda r: r["length"] * r["channels"],
                    reverse=True,
                )
                if limit > 0:
                    records = records[:limit]

                run_dir = OUT_DIR / "r1_runs" / f"{sp}_seed{sd}"
                lock_dir = OUT_DIR / "locks" / f"r1_{sp}_seed{sd}"
                run_dir.mkdir(parents=True, exist_ok=True)
                lock_dir.mkdir(parents=True, exist_ok=True)

                for rec in records:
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
                        raw, labels = load_series_csv(resolve_csv_path(rec))
                        T, C = raw.shape
                        tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
                        mid = tr + (T - tr) // 2
                        X_tr, y_tr = raw[tr:mid], labels[tr:mid]
                        X_ev, y_ev = raw[mid:T], labels[mid:T]
                        L_tr, L_ev = len(y_tr), len(y_ev)
                        N_tr = L_tr - WINDOW + 1
                        win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr, WINDOW).max(axis=1) > 0
                        clean_idx = np.flatnonzero(~win_dirty)
                        R = min(2048, N_tr)
                        ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
                        clean_ids = clean_idx[np.linspace(0, len(clean_idx) - 1, min(2048, len(clean_idx)), dtype=np.int64)]
                        period = find_length_rank_official(X_ev[:, 0], rank=1)

                        model = train_paano_native(X_tr, PatchEncoderCls, seed=sd, device=device)
                        zr = encode_paano_windows(model, X_tr, ref_ids, device)
                        zc = encode_paano_windows(model, X_tr, clean_ids, device)
                        ze = encode_paano_windows(model, X_ev, None, device)
                        del model

                        with torch.inference_mode():
                            zr_g = torch.tensor(zr, dtype=torch.float32, device=device)
                            zc_g = torch.tensor(zc, dtype=torch.float32, device=device)
                            tr_t_g = torch.tensor(ref_ids, dtype=torch.int64, device=device)
                            rr_d = torch.sqrt(torch.clamp(2.0 * (1.0 - (zr_g @ zr_g.T).clamp(max=1.0)), min=0.0))

                            pts_full, pts_grid = score_macro_grid_and_extras(
                                zr_g, zc_g, rr_d, zr, ze, ref_ids, tr_t_g, L_tr, L_ev, sd, include_full_gaps=True, chunk_q=4096
                            )
                            del zr_g, zc_g, rr_d

                        full_jobs = [(k, y_ev, v, period) for k, v in pts_full.items()]
                        grid_jobs = [(k, y_ev, v) for k, v in pts_grid.items()]
                        res_full = list(pool.map(_eval_full, full_jobs)) if pool else [_eval_full(j) for j in full_jobs]
                        res_grid = list(pool.map(_eval_ap_only, grid_jobs)) if pool else [_eval_ap_only(j) for j in grid_jobs]

                        payload = {
                            "file": fn, "split": sp, "seed": sd, "source_group": rec["source_group"],
                            "train_pos": int(y_tr.sum()), "rho_win": float(win_dirty.mean()),
                            "elapsed_sec": round(time.monotonic() - t0, 2),
                            "metrics": {k: v for k, v in res_full},
                            "grid_ap": {k: v for k, v in res_grid},
                        }
                        tmp = out_f.with_suffix(".tmp.json")
                        tmp.write_text(json.dumps(payload))
                        tmp.replace(out_f)
                        print(f"[S1-R1 {sp} s={sd} sh={shard_id}] {fn[:32]} ({payload['elapsed_sec']:.1f}s)", flush=True)
                    finally:
                        lock_f.unlink(missing_ok=True)
                        torch.cuda.empty_cache()
                        gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def encode_chronos2_windows(model, raw: np.ndarray, starts: np.ndarray, device, ch_batch: int = 512) -> np.ndarray:
    """Pure frozen Chronos-2 Only embeddings (patch=16, 6 tokens mean-pooled, per-channel L2 norm)."""
    import torch
    import torch.nn.functional as F

    N = len(starts)
    C = raw.shape[1]
    view = np.lib.stride_tricks.sliding_window_view(raw, WINDOW, axis=0)
    win_batch = max(1, ch_batch // max(1, C))
    out = np.empty((N, C * 768), dtype=np.float16)
    inv_sqrt_c = 1.0 / math.sqrt(float(C))

    with torch.inference_mode():
        for s in range(0, N, win_batch):
            e = min(s + win_batch, N)
            arr = np.ascontiguousarray(view[starts[s:e]], dtype=np.float32)
            B = arr.shape[0]
            flat = torch.from_numpy(arr.reshape(B * C, WINDOW)).to(device, non_blocking=True)
            if B * C <= ch_batch:
                g = torch.arange(B * C, device=device, dtype=torch.long)
                eo, *_ = model.encode(context=flat, group_ids=g)
                tok = eo[0][:, :6, :].float().mean(dim=1)
            else:
                parts = []
                for cs in range(0, B * C, ch_batch):
                    ce = min(cs + ch_batch, B * C)
                    sub = flat[cs:ce]
                    g = torch.arange(ce - cs, device=device, dtype=torch.long)
                    eo, *_ = model.encode(context=sub, group_ids=g)
                    parts.append(eo[0][:, :6, :].float().mean(dim=1))
                tok = torch.cat(parts, dim=0)
            tok = torch.nan_to_num(tok, nan=0.0, posinf=0.0, neginf=0.0)
            tok = F.normalize(tok, p=2, dim=1) * inv_sqrt_c
            out[s:e] = tok.view(B, C * 768).to(torch.float16).cpu().numpy()
    return out


def run_worker_r2(split_key: str, shard_id: int, gpu_id: int, eval_procs: int, limit: int = 0) -> None:
    import torch
    from chronos import Chronos2Pipeline

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    pipe = Chronos2Pipeline.from_pretrained(str(get_chronos2_dir()), device_map=str(device), dtype=torch.bfloat16)
    model = pipe.model.eval()
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    splits = ("U_Eva", "M_Eva") if split_key == "all" else (split_key,)
    try:
        for sp in splits:
            matched = set(get_matched_cohort_files(sp))
            records = sorted(
                [r for r in manifest["splits"][sp] if r["file"] in matched],
                key=lambda r: r["length"] * r["channels"],
                reverse=True,
            )
            if limit > 0:
                records = records[:limit]

            run_dir = OUT_DIR / "r2_runs" / sp
            lock_dir = OUT_DIR / "locks" / f"r2_{sp}"
            run_dir.mkdir(parents=True, exist_ok=True)
            lock_dir.mkdir(parents=True, exist_ok=True)

            for rec in records:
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
                    clean_ids = clean_idx[np.linspace(0, len(clean_idx) - 1, min(2048, len(clean_idx)), dtype=np.int64)]
                    ev_starts = np.arange(0, N_ev, EV_STRIDE_R2, dtype=np.int64)
                    if ev_starts[-1] != N_ev - 1:
                        ev_starts = np.append(ev_starts, N_ev - 1)
                    period = find_length_rank_official(X_ev[:, 0], rank=1)

                    zr = encode_chronos2_windows(model, X_tr, ref_ids, device, ch_batch=512)
                    zc = encode_chronos2_windows(model, X_tr, clean_ids, device, ch_batch=512)
                    ze = encode_chronos2_windows(model, X_ev, ev_starts, device, ch_batch=512)

                    with torch.inference_mode():
                        zr_g = torch.from_numpy(zr).to(device=device, dtype=torch.float32)
                        zc_g = torch.from_numpy(zc).to(device=device, dtype=torch.float32)
                        tr_t_g = torch.tensor(ref_ids, dtype=torch.int64, device=device)
                        rr_d = torch.sqrt(torch.clamp(2.0 * (1.0 - (zr_g @ zr_g.T).clamp(max=1.0)), min=0.0))

                        pts_full, pts_grid = score_macro_grid_and_extras(
                            zr_g, zc_g, rr_d, zr, ze, ref_ids, tr_t_g, L_tr, L_ev, 2027,
                            include_full_gaps=False, strided_starts=ev_starts, chunk_q=4096,
                        )
                        del zr_g, zc_g, rr_d

                    full_jobs = [(k, y_ev, v, period) for k, v in pts_full.items()]
                    grid_jobs = [(k, y_ev, v) for k, v in pts_grid.items()]
                    res_full = list(pool.map(_eval_full, full_jobs)) if pool else [_eval_full(j) for j in full_jobs]
                    res_grid = list(pool.map(_eval_ap_only, grid_jobs)) if pool else [_eval_ap_only(j) for j in grid_jobs]

                    payload = {
                        "file": fn, "split": sp, "source_group": rec["source_group"],
                        "train_pos": int(y_tr.sum()), "rho_win": float(win_dirty.mean()),
                        "elapsed_sec": round(time.monotonic() - t0, 2),
                        "metrics": {k: v for k, v in res_full},
                        "grid_ap": {k: v for k, v in res_grid},
                    }
                    tmp = out_f.with_suffix(".tmp.json")
                    tmp.write_text(json.dumps(payload))
                    tmp.replace(out_f)
                    print(f"[S1-R2 {sp} sh={shard_id}] {fn[:32]} ({payload['elapsed_sec']:.1f}s)", flush=True)
                finally:
                    lock_f.unlink(missing_ok=True)
                    torch.cuda.empty_cache()
                    gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def run_worker_r3(split_key: str, shard_id: int, gpu_id: int, eval_procs: int) -> None:
    import torch

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    matched = set(get_matched_cohort_files(split_key))
    records = sorted([r for r in manifest["splits"][split_key] if r["file"] in matched], key=lambda r: r["length"] * r["channels"], reverse=True)

    run_dir = OUT_DIR / "r3_runs" / split_key
    lock_dir = OUT_DIR / "locks" / f"r3_{split_key}"
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_dir.mkdir(parents=True, exist_ok=True)

    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    try:
        for rec in records:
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
                clean_ids = clean_idx[np.linspace(0, len(clean_idx) - 1, min(2048, len(clean_idx)), dtype=np.int64)]
                period = find_length_rank_official(X_ev[:, 0], rank=1)

                loc, sc = fit_scaler(X_tr, "HighBreakdown")
                Z_tr = (X_tr - loc) / sc
                Z_ev = (X_ev - loc) / sc
                D_w = C * WINDOW
                inv_s = 1.0 / math.sqrt(float(D_w))
                br_np = flatten_windows_at(Z_tr, ref_ids)
                bc_np = flatten_windows_at(Z_tr, clean_ids)
                view_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, WINDOW, axis=0)

                with torch.inference_mode():
                    br_g = torch.from_numpy(br_np).to(device=device, dtype=torch.float32)
                    bc_g = torch.from_numpy(bc_np).to(device=device, dtype=torch.float32)
                    tr_t_g = torch.tensor(ref_ids, dtype=torch.int64, device=device)
                    rr_d = torch.cdist(br_g, br_g, compute_mode="donot_use_mm_for_euclid_dist")

                    keep_std = torch.from_numpy(compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="std")).to(device)
                    keep_iqr = torch.from_numpy(compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="iqr")).to(device)
                    del rr_d

                    p_out = {
                        "b1_w2_ev3nn": np.empty(N_ev, dtype=np.float64),
                        "p3b_B8_m3_std25": np.empty(N_ev, dtype=np.float64),
                        "p3b_B8_m3_iqr25": np.empty(N_ev, dtype=np.float64),
                    }
                    chunk = max(128, min(1024, 32768 // max(1, C)))
                    for s in range(0, N_ev, chunk):
                        e = min(s + chunk, N_ev)
                        q_np = np.ascontiguousarray(view_ev[s:e], dtype=np.float32).reshape(e - s, D_w) * inv_s
                        qg = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
                        dj = torch.cdist(qg, br_g, compute_mode="donot_use_mm_for_euclid_dist")
                        p_out["b1_w2_ev3nn"][s:e] = gpu_event_knn_chunk(dj, tr_t_g, delta_t=2 * WINDOW, max_events=3)[:, :3].mean(dim=1).cpu().numpy()
                        d_std = dj[:, keep_std]
                        p_out["p3b_B8_m3_std25"][s:e] = torch.topk(d_std, min(3, d_std.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                        d_iqr = dj[:, keep_iqr]
                        p_out["p3b_B8_m3_iqr25"][s:e] = torch.topk(d_iqr, min(3, d_iqr.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
                    del br_g, bc_g

                pts = {k: distribute_patch_scores_to_points(arr, WINDOW, L_ev) for k, arr in p_out.items()}
                jobs = [(k, y_ev, v, period) for k, v in pts.items()]
                res_full = list(pool.map(_eval_full, jobs)) if pool else [_eval_full(j) for j in jobs]
                payload = {
                    "file": fn, "split": split_key, "source_group": rec["source_group"],
                    "train_pos": int(y_tr.sum()), "rho_win": float(win_dirty.mean()),
                    "elapsed_sec": round(time.monotonic() - t0, 2),
                    "metrics": {k: v for k, v in res_full},
                }
                tmp = out_f.with_suffix(".tmp.json")
                tmp.write_text(json.dumps(payload))
                tmp.replace(out_f)
                print(f"[S1-R3 {split_key} sh={shard_id}] {fn[:32]} ({payload['elapsed_sec']:.1f}s)", flush=True)
            finally:
                lock_f.unlink(missing_ok=True)
                torch.cuda.empty_cache()
                gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def launch(task: str, gpus: list[int], eval_procs: int) -> None:
    log_dir = REPO_ROOT / "logs" / f"phase2_stream1_{task}"
    log_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    if task in ("r1", "r2"):
        if task == "r1":
            for sd in SEEDS:
                for sp in ("U_Eva", "M_Eva"):
                    lk = OUT_DIR / "locks" / f"r1_{sp}_seed{sd}"
                    if lk.exists():
                        for f in lk.glob("*.lock"):
                            f.unlink(missing_ok=True)
        else:
            for sp in ("U_Eva", "M_Eva"):
                lk = OUT_DIR / "locks" / f"r2_{sp}"
                if lk.exists():
                    for f in lk.glob("*.lock"):
                        f.unlink(missing_ok=True)

        t0 = time.monotonic()
        print(f"=== S1-{task.upper()} persistent ({len(gpus)} workers x {eval_procs} CPU eval) ===", flush=True)
        procs = []
        for s_idx, g in enumerate(gpus):
            lf = open(log_dir / f"persistent_sh{s_idx}_gpu{g}.log", "w")
            cmd = [py, "-u", __file__, "--mode", "worker", "--task", task, "--split", "all", "--seed", "0", "--shard-id", str(s_idx), "--gpu", str(g), "--eval-procs", str(eval_procs)]
            procs.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT), lf, s_idx))
        for p, lf, s_idx in procs:
            rc = p.wait()
            lf.close()
            if rc != 0:
                raise RuntimeError(f"S1-{task} persistent worker failed sh={s_idx} rc={rc}")
        print(f"=== Done S1-{task.upper()} persistent in {time.monotonic()-t0:.1f}s ===", flush=True)
    else:
        for sp in ("U_Eva", "M_Eva"):
            lk = OUT_DIR / "locks" / f"{task}_{sp}"
            if lk.exists():
                for f in lk.glob("*.lock"):
                    f.unlink(missing_ok=True)
            t0 = time.monotonic()
            print(f"=== S1-{task.upper()} {sp} ({len(gpus)} workers x {eval_procs} CPU eval) ===", flush=True)
            procs = []
            for s_idx, g in enumerate(gpus):
                lf = open(log_dir / f"{sp}_sh{s_idx}_gpu{g}.log", "w")
                cmd = [py, "-u", __file__, "--mode", "worker", "--task", task, "--split", sp, "--shard-id", str(s_idx), "--gpu", str(g), "--eval-procs", str(eval_procs)]
                procs.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT), lf, s_idx))
            for p, lf, s_idx in procs:
                rc = p.wait()
                lf.close()
                if rc != 0:
                    raise RuntimeError(f"S1-{task} worker failed sp={sp} sh={s_idx} rc={rc}")
            print(f"=== Done S1-{task.upper()} {sp} in {time.monotonic()-t0:.1f}s ===", flush=True)


def summarize() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict = {"gaps": {}, "iqr_vs_std": {}, "grid_r1": {}, "grid_r2": {}}

    # 1. R1 3-seed aggregation
    for sp in ("U_Eva", "M_Eva"):
        matched = get_matched_cohort_files(sp)
        seed_dfs = []
        for sd in SEEDS:
            rows = []
            for p in sorted((OUT_DIR / "r1_runs" / f"{sp}_seed{sd}").glob("*.json")):
                d = json.loads(p.read_text())
                row = {"file": d["file"], "source_group": d["source_group"], "train_pos": d["train_pos"]}
                for mk, mv in d["metrics"].items():
                    row[f"{mk}_AP"] = mv["AP"]
                    row[f"{mk}_VUS"] = mv["VUS_PR"]
                for gk, gv in d.get("grid_ap", {}).items():
                    row[f"{gk}_AP"] = gv["AP"]
                rows.append(row)
            if rows:
                seed_dfs.append(pd.DataFrame(rows))
        if len(seed_dfs) == len(SEEDS):
            all_df = pd.concat(seed_dfs, ignore_index=True)
            mean_df = all_df.groupby("file", as_index=False).mean(numeric_only=True)
            meta_df = seed_dfs[0][["file", "source_group", "train_pos"]].drop_duplicates("file")
            df_r1 = meta_df.merge(mean_df.drop(columns=["train_pos"], errors="ignore"), on="file")
            df_r1 = df_r1[df_r1["file"].isin(matched)].sort_values("file").reset_index(drop=True)
            df_r1.to_csv(OUT_DIR / f"{sp}_r1_gaps_iqr_3seed.csv", index=False)

            rd = df_r1["train_pos"].to_numpy() > 0
            # Gaps
            for mk in ("order_k20", "b1_w2_ev5th", "norma_feat", "dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb"):
                summary["gaps"].setdefault(f"R1_{sp}", {})[mk] = {
                    "All_AP": float(df_r1[f"{mk}_AP"].mean() * 100.0),
                    "All_VUS": float(df_r1[f"{mk}_VUS"].mean() * 100.0),
                    "ZD_AP": float(df_r1.loc[~rd, f"{mk}_AP"].mean() * 100.0),
                    "ZD_VUS": float(df_r1.loc[~rd, f"{mk}_VUS"].mean() * 100.0),
                }
            # IQR vs STD Bootstrap CI
            da, alo, ahi, apg, ag = cluster_bootstrap_ci(df_r1, "p3b_B8_m3_iqr25_AP", "p3b_B8_m3_std25_AP")
            dv, vlo, vhi, vpg, vg = cluster_bootstrap_ci(df_r1, "p3b_B8_m3_iqr25_VUS", "p3b_B8_m3_std25_VUS")
            summary["iqr_vs_std"][f"R1_PaAno_{sp}"] = {
                "std_AP": float(df_r1["p3b_B8_m3_std25_AP"].mean() * 100.0),
                "std_VUS": float(df_r1["p3b_B8_m3_std25_VUS"].mean() * 100.0),
                "iqr_AP": float(df_r1["p3b_B8_m3_iqr25_AP"].mean() * 100.0),
                "iqr_VUS": float(df_r1["p3b_B8_m3_iqr25_VUS"].mean() * 100.0),
                "std_ZD_AP": float(df_r1.loc[~rd, "p3b_B8_m3_std25_AP"].mean() * 100.0),
                "iqr_ZD_AP": float(df_r1.loc[~rd, "p3b_B8_m3_iqr25_AP"].mean() * 100.0),
                "dAP_ci": [da, alo, ahi, apg, ag],
                "dVUS_ci": [dv, vlo, vhi, vpg, vg],
            }
            # Grid
            gcols = [c[:-3] for c in df_r1.columns if c.endswith("_AP") and (c.startswith("p3a_") or c.startswith("p3b_"))]
            summary["grid_r1"][sp] = {gc: float(df_r1[f"{gc}_AP"].mean() * 100.0) for gc in sorted(gcols)}

    # 2. R2 aggregation
    for sp in ("U_Eva", "M_Eva"):
        matched = get_matched_cohort_files(sp)
        rows = []
        for p in sorted((OUT_DIR / "r2_runs" / sp).glob("*.json")):
            d = json.loads(p.read_text())
            row = {"file": d["file"], "source_group": d["source_group"], "train_pos": d["train_pos"]}
            for mk, mv in d["metrics"].items():
                row[f"{mk}_AP"] = mv["AP"]
                row[f"{mk}_VUS"] = mv["VUS_PR"]
            for gk, gv in d.get("grid_ap", {}).items():
                row[f"{gk}_AP"] = gv["AP"]
            rows.append(row)
        if rows:
            df_r2 = pd.DataFrame(rows)
            df_r2 = df_r2[df_r2["file"].isin(matched)].sort_values("file").reset_index(drop=True)
            df_r2.to_csv(OUT_DIR / f"{sp}_r2_iqr_grid.csv", index=False)
            rd = df_r2["train_pos"].to_numpy() > 0
            da, alo, ahi, apg, ag = cluster_bootstrap_ci(df_r2, "p3b_B8_m3_iqr25_AP", "p3b_B8_m3_std25_AP")
            dv, vlo, vhi, vpg, vg = cluster_bootstrap_ci(df_r2, "p3b_B8_m3_iqr25_VUS", "p3b_B8_m3_std25_VUS")
            summary["iqr_vs_std"][f"R2_Chronos2_{sp}"] = {
                "std_AP": float(df_r2["p3b_B8_m3_std25_AP"].mean() * 100.0),
                "std_VUS": float(df_r2["p3b_B8_m3_std25_VUS"].mean() * 100.0),
                "iqr_AP": float(df_r2["p3b_B8_m3_iqr25_AP"].mean() * 100.0),
                "iqr_VUS": float(df_r2["p3b_B8_m3_iqr25_VUS"].mean() * 100.0),
                "std_ZD_AP": float(df_r2.loc[~rd, "p3b_B8_m3_std25_AP"].mean() * 100.0),
                "iqr_ZD_AP": float(df_r2.loc[~rd, "p3b_B8_m3_iqr25_AP"].mean() * 100.0),
                "dAP_ci": [da, alo, ahi, apg, ag],
                "dVUS_ci": [dv, vlo, vhi, vpg, vg],
            }
            gcols = [c[:-3] for c in df_r2.columns if c.endswith("_AP") and (c.startswith("p3a_") or c.startswith("p3b_"))]
            summary["grid_r2"][sp] = {gc: float(df_r2[f"{gc}_AP"].mean() * 100.0) for gc in sorted(gcols)}

    # 3. R3 aggregation
    for sp in ("U_Eva", "M_Eva"):
        matched = get_matched_cohort_files(sp)
        rows = []
        for p in sorted((OUT_DIR / "r3_runs" / sp).glob("*.json")):
            d = json.loads(p.read_text())
            row = {"file": d["file"], "source_group": d["source_group"], "train_pos": d["train_pos"]}
            for mk, mv in d["metrics"].items():
                row[f"{mk}_AP"] = mv["AP"]
                row[f"{mk}_VUS"] = mv["VUS_PR"]
            rows.append(row)
        if rows:
            df_r3 = pd.DataFrame(rows)
            df_r3 = df_r3[df_r3["file"].isin(matched)].sort_values("file").reset_index(drop=True)
            df_r3.to_csv(OUT_DIR / f"{sp}_r3_gaps_iqr.csv", index=False)
            rd = df_r3["train_pos"].to_numpy() > 0
            summary["gaps"].setdefault(f"R3_{sp}", {})["b1_w2_ev3nn"] = {
                "All_AP": float(df_r3["b1_w2_ev3nn_AP"].mean() * 100.0),
                "All_VUS": float(df_r3["b1_w2_ev3nn_VUS"].mean() * 100.0),
                "ZD_AP": float(df_r3.loc[~rd, "b1_w2_ev3nn_AP"].mean() * 100.0),
                "ZD_VUS": float(df_r3.loc[~rd, "b1_w2_ev3nn_VUS"].mean() * 100.0),
            }
            da, alo, ahi, apg, ag = cluster_bootstrap_ci(df_r3, "p3b_B8_m3_iqr25_AP", "p3b_B8_m3_std25_AP")
            dv, vlo, vhi, vpg, vg = cluster_bootstrap_ci(df_r3, "p3b_B8_m3_iqr25_VUS", "p3b_B8_m3_std25_VUS")
            summary["iqr_vs_std"][f"R3_RawRobust_{sp}"] = {
                "std_AP": float(df_r3["p3b_B8_m3_std25_AP"].mean() * 100.0),
                "std_VUS": float(df_r3["p3b_B8_m3_std25_VUS"].mean() * 100.0),
                "iqr_AP": float(df_r3["p3b_B8_m3_iqr25_AP"].mean() * 100.0),
                "iqr_VUS": float(df_r3["p3b_B8_m3_iqr25_VUS"].mean() * 100.0),
                "std_ZD_AP": float(df_r3.loc[~rd, "p3b_B8_m3_std25_AP"].mean() * 100.0),
                "iqr_ZD_AP": float(df_r3.loc[~rd, "p3b_B8_m3_iqr25_AP"].mean() * 100.0),
                "dAP_ci": [da, alo, ahi, apg, ag],
                "dVUS_ci": [dv, vlo, vhi, vpg, vg],
            }

    (OUT_DIR / "stream1_summary.json").write_text(json.dumps(summary, indent=2))

    # Build clean Markdown report
    md = [
        "# Stage 2 · Stream 1 报告：Protocol A 8 缺失格补齐 & Listing 1 `IQR/1.349` vs `0.25·std` 全 6 赛道对比\n",
        "## 一、Protocol A 缺失单元格精确补全（Matched Cohort: `U_Eva=265`, `M_Eva=138`）\n",
        "| 赛道 | 方法 | `All-Valid AP / VUS-PR` | `Zero-Dirty AP / VUS-PR` |",
        "| :--- | :--- | :---: | :---: |",
    ]
    for trk, d in summary["gaps"].items():
        for mk, mv in d.items():
            if mk in ("order_k20", "b1_w2_ev5th", "norma_feat", "b1_w2_ev3nn", "dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_iqr25", "oracle_cb"):
                md.append(f"| `{trk}` | `{mk}` | `{mv['All_AP']:.2f} / {mv['All_VUS']:.2f}` | `{mv['ZD_AP']:.2f} / {mv['ZD_VUS']:.2f}` |")
    md.append("")
    md.append("## 二、Listing 1 尺幅算子替换全 6 赛道对照：`IQR/1.349` vs `0.25·std`（5,000 次跨源聚类 Bootstrap 95% CI）\n")
    md.append("| 赛道 | `Macro-3b (0.25·std)` AP / VUS | **`Macro-3b (IQR/1.349)`** AP / VUS | `ZD AP` (`std` → `iqr`) | **`ΔAP (IQR − std)` [95% CI]** | **`ΔVUS (IQR − std)` [95% CI]** |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for trk, v in summary["iqr_vs_std"].items():
        da, alo, ahi, apg, ag = v["dAP_ci"]
        dv, vlo, vhi, vpg, vg = v["dVUS_ci"]
        md.append(
            f"| `{trk}` | `{v['std_AP']:.2f} / {v['std_VUS']:.2f}` | `{v['iqr_AP']:.2f} / {v['iqr_VUS']:.2f}` | "
            f"`{v['std_ZD_AP']:.2f}` → `{v['iqr_ZD_AP']:.2f}` | "
            f"`{da:+.2f} [{alo:+.2f}, {ahi:+.2f}] ({apg}/{ag})` | "
            f"`{dv:+.2f} [{vlo:+.2f}, {vhi:+.2f}] ({vpg}/{vg})` |"
        )
    md.append("")
    (OUT_DIR / "STREAM1_REPORT.md").write_text("\n".join(md))
    print(f"[STREAM 1 REPORT WRITTEN] {OUT_DIR / 'STREAM1_REPORT.md'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["launch", "worker", "summarize"], required=True)
    ap.add_argument("--task", choices=["r1", "r2", "r3", "all"], default="r1")
    ap.add_argument("--split", default="U_Eva")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--gpus", default="4,5")
    ap.add_argument("--eval-procs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "summarize":
        summarize()
    elif args.mode == "launch":
        gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
        launch(args.task, gpus, args.eval_procs)
    else:
        if args.task == "r1":
            run_worker_r1(args.split, args.seed, args.shard_id, args.gpu, args.eval_procs, limit=args.limit)
        elif args.task == "r2":
            run_worker_r2(args.split, args.shard_id, args.gpu, args.eval_procs, limit=args.limit)
        elif args.task == "r3":
            run_worker_r3(args.split, args.shard_id, args.gpu, args.eval_procs)


if __name__ == "__main__":
    main()
