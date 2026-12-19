#!/usr/bin/env python3
"""
Stage 4 Experiment A1: Controlled Leakage Isolation (Locked Suffix, Locked Positions, 3 Seeds)
+ Cross-File Partial Subsequence Near-Duplicate Audit.

1) Strict 3-way intersection cohort: B_EventSplit ∩ B_CrossSeries_Dedup (exact 129 U / 84 M).
2) Locks the EXACT same evaluation suffix [tr+t_split : T], EXACT same burst injection positions
   (decoupled position RNG vs waveform RNG), and 3 seeds (2027, 2028, 2029) across ALL 3 paradigms
   (R1 PaAno, R2 Chronos-2, R3 Raw Robust) x {U_Eva, M_Eva} x {M1, M2, M3} (all 18/18 rows!),
   switching ONLY the donor source:
     - Naive_SameSuffix: donors sliced from evaluated suffix [tr+t_split : T] (0.9x-1.1x jitter)
     - EventSplit_SameSuffix: donors sliced ONLY from first-half events [tr : tr+left_end]
     - CrossSeries_Dedup_SameSuffix: donors sliced ONLY from SHA-256 deduplicated j != i
   Records: Dirty 3-NN (0->20%) collapse, Macro-3a / Macro-3b-std / Macro-3b-IQR Delta_20,
   winner flip counts (out of 18 & out of 12), and top-3 dirty-neighbor hit rate on anomalous
   test windows (direct self-masking mechanism proof).
3) Partial subsequence near-duplicate audit on full B_CrossSeries_Dedup (290 U / 131 M).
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
from typing import Any

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT, get_chronos2_dir, resolve_csv_path  # noqa: E402
from macro_defenses import WINDOW, compute_macro_3b_keep_mask, make_block_slices  # noqa: E402
from tsbad_eval import (  # noqa: E402
    distribute_patch_scores_to_points,
    distribute_strided_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)
from task2_b2_paano_complete import (  # noqa: E402
    MORPHS,
    encode_windows as encode_paano_windows,
    load_paano_encoder_cls,
    make_fault_snippet,
    splice_smooth,
    stable_file_hash,
    train_paano_native,
)
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at  # noqa: E402
from run_leakfree_protoB import get_event_spans, load_series_csv  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "stage4_closure" / "exp_A1_leakage"
DEDUP_JSON = REPO_ROOT / "results" / "phase2_experiments" / "pre_stage3_closure" / "dedup_cross_series_cohorts.json"
SEEDS = [2027, 2028, 2029]
DONOR_MODES = ["Naive_SameSuffix", "EventSplit_SameSuffix", "CrossSeries_Dedup_SameSuffix"]
EV_STRIDE_R2 = 16


def sample_burst_schedule(L_tr: int, rho: float, morph: str, rng_pos: np.random.Generator) -> list[tuple[int, int]]:
    """Sample exact (start, length) burst slots independently of donor waveforms."""
    if rho <= 0.0:
        return []
    L_tot = max(16, min(int(round(rho * L_tr)), int(0.40 * L_tr)))
    slots: list[tuple[int, int]] = []
    if morph == "M1_SingleLong":
        lo = int(0.10 * L_tr)
        hi = max(lo + 1, int(0.90 * L_tr) - L_tot)
        st = int(rng_pos.integers(lo, hi))
        slots.append((st, L_tot))
    elif morph == "M2_LocalOutbreak":
        K = 4
        L_seg = max(4, L_tot // K)
        span = max(K * (L_seg + 6), min(int(0.24 * L_tr), int(0.35 * L_tr)))
        span = min(span, L_tr - 20)
        lo_anc = int(0.05 * L_tr)
        hi_anc = max(lo_anc + 1, L_tr - int(0.05 * L_tr) - span)
        anchor = int(rng_pos.integers(lo_anc, hi_anc))
        slot_w = span // K
        for k in range(K):
            s_lo = anchor + k * slot_w
            s_hi = min(L_tr - L_seg, s_lo + max(1, slot_w - L_seg))
            st = int(rng_pos.integers(s_lo, max(s_lo + 1, s_hi)))
            slots.append((st, L_seg))
    elif morph == "M3_HighFreqRecur":
        B = 8
        K = 16
        L_seg = max(3, int(round(L_tot / K)))
        edges = np.linspace(0, L_tr, B + 1, dtype=np.int64)
        for b in range(B):
            blo, bhi = int(edges[b]), int(edges[b + 1])
            bmid = (blo + bhi) // 2
            for s_lo, s_hi in [(blo, max(blo + 1, bmid - L_seg)), (bmid, max(bmid + 1, bhi - L_seg))]:
                st = int(rng_pos.integers(s_lo, max(s_lo + 1, s_hi)))
                slots.append((st, L_seg))
    else:
        raise ValueError(f"Unknown morph: {morph}")
    return slots


def inject_with_locked_schedule(
    X_tr_clean: np.ndarray,
    donor_segs: list[np.ndarray],
    slots: list[tuple[int, int]],
    rng_wav: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject donor waveforms into exact pre-locked (start, length) slots."""
    X_out = X_tr_clean.copy()
    y_out = np.zeros(len(X_tr_clean), dtype=np.int64)
    if not slots:
        return X_out, y_out
    med_clean = np.median(X_tr_clean, axis=0, keepdims=True)
    for st, L_seg in slots:
        snip = make_fault_snippet(donor_segs, L_seg, med_clean, rng_wav)
        splice_smooth(X_out, y_out, st, snip)
    return X_out, y_out


def get_strict_intersection_records(split_key: str) -> tuple[list[dict], set[str]]:
    """Return exact B_EventSplit ∩ B_CrossSeries_Dedup records + dedup keep set."""
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    dedup = json.loads(DEDUP_JSON.read_text())
    keep_key = "U_Eva_keep_290" if split_key == "U_Eva" else "M_Eva_keep_131"
    dedup_keep = set(dedup[keep_key])

    es_dir = REPO_ROOT / f"results/leakfree_protoB_event_split/r3_raw/runs/{split_key}_seed2027"
    es_files = {p.stem + ".csv" for p in es_dir.glob("*.json")}
    inter = dedup_keep & es_files
    recs = [r for r in manifest["splits"][split_key] if r["file"] in inter]
    recs = sorted(recs, key=lambda r: r["length"] * r["channels"], reverse=True)
    return recs, dedup_keep


def build_dedup_donor_pool(split_key: str, dedup_keep: set[str]) -> dict[tuple[str, int], list[tuple[str, str, list[np.ndarray]]]]:
    """
    Build foreign donor pool keyed by (source_group, channels) with per-file SHA-256 hash,
    keeping one representative per unique file content hash so no duplicate file is ever used
    as a donor and every target in dedup_keep has strictly distinct-content foreign peers.
    """
    import hashlib
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    pool: dict[tuple[str, int], list[tuple[str, str, list[np.ndarray]]]] = defaultdict(list)
    seen_hashes: set[str] = set()
    for rec in manifest["splits"][split_key]:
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
        z_segs = [np.clip((X_ev[s:e] - loc_j) / sc_j, -50.0, 50.0) for s, e in spans]
        if z_segs:
            seen_hashes.add(fsha)
            pool[(rec["source_group"], int(rec["channels"]))].append((rec["file"], fsha, z_segs))
    return pool


def score_and_hit_rate(
    zr_dirty: np.ndarray,
    zr_clean: np.ndarray,
    z_ev: np.ndarray,
    bank_dirty_mask: np.ndarray,
    ev_anom_mask: np.ndarray,
    L_ev: int,
    device: torch.device,
    use_chord: bool = False,
    strided_starts: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], float]:
    """Score dirty_3nn, p3a_B10_m4, p3b_B8_m3_std25, p3b_B8_m3_iqr25, oracle_cb + compute top-3 dirty-neighbor hit rate."""
    R = len(zr_dirty)
    Rc = len(zr_clean)
    N_ev = len(z_ev)
    zr_g = torch.tensor(zr_dirty, dtype=torch.float32, device=device)
    zc_g = torch.tensor(zr_clean, dtype=torch.float32, device=device)
    bs10 = make_block_slices(R, 10)
    k3_d, k3_c = min(3, R), min(3, Rc)

    with torch.inference_mode():
        if use_chord:
            rr_d = torch.sqrt(torch.clamp(2.0 * (1.0 - (zr_g @ zr_g.T).clamp(max=1.0)), min=0.0))
        else:
            rr_d = torch.cdist(zr_g, zr_g, compute_mode="use_mm_for_euclid_dist_if_necessary")
        keep_std = compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="std")
        keep_iqr = compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="iqr")
        keep_std_g = torch.tensor(keep_std, dtype=torch.bool, device=device)
        keep_iqr_g = torch.tensor(keep_iqr, dtype=torch.bool, device=device)
        del rr_d

        keys = ["dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb"]
        p_out = {k: np.empty(N_ev, dtype=np.float64) for k in keys}
        top3_idx_all = np.empty((N_ev, k3_d), dtype=np.int64)

        for s in range(0, N_ev, 2048):
            e = min(s + 2048, N_ev)
            qg = torch.tensor(z_ev[s:e], dtype=torch.float32, device=device)
            if use_chord:
                dj = torch.sqrt(torch.clamp(2.0 * (1.0 - (qg @ zr_g.T).clamp(max=1.0)), min=0.0))
                dc = torch.sqrt(torch.clamp(2.0 * (1.0 - (qg @ zc_g.T).clamp(max=1.0)), min=0.0))
            else:
                dj = torch.cdist(qg, zr_g, compute_mode="use_mm_for_euclid_dist_if_necessary")
                dc = torch.cdist(qg, zc_g, compute_mode="use_mm_for_euclid_dist_if_necessary")

            tk_v, tk_i = torch.topk(dj, k3_d, largest=False, dim=1)
            p_out["dirty_3nn"][s:e] = tk_v.mean(dim=1).cpu().numpy()
            top3_idx_all[s:e] = tk_i.cpu().numpy()

            p_out["oracle_cb"][s:e] = torch.topk(dc, k3_c, largest=False, dim=1).values.mean(dim=1).cpu().numpy()

            bmins = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
            p_out["p3a_B10_m4"][s:e] = torch.sort(bmins, dim=1).values[:, min(3, bmins.shape[1] - 1)].cpu().numpy()

            d_std = dj[:, keep_std_g]
            p_out["p3b_B8_m3_std25"][s:e] = torch.topk(d_std, min(3, d_std.shape[1]), largest=False, dim=1).values.mean(dim=1).cpu().numpy()
            d_iqr = dj[:, keep_iqr_g]
            p_out["p3b_B8_m3_iqr25"][s:e] = torch.topk(d_iqr, min(3, d_iqr.shape[1]), largest=False, dim=1).values.mean(dim=1).cpu().numpy()

    # Self-masking neighbor hit rate on anomalous test windows
    if np.any(ev_anom_mask):
        anom_nn = top3_idx_all[ev_anom_mask]  # (n_anom_wins, k3_d)
        hit_rate = float(bank_dirty_mask[anom_nn].mean())
    else:
        hit_rate = float("nan")

    if strided_starts is None:
        pts = {k: distribute_patch_scores_to_points(v, WINDOW, L_ev) for k, v in p_out.items()}
    else:
        pts = {k: distribute_strided_scores_to_points(v, strided_starts, WINDOW, L_ev) for k, v in p_out.items()}
    del zr_g, zc_g
    return pts, hit_rate


def _eval_one(args):
    key, y_ev, sc, period = args
    return key, evaluate_score_official_tsbad(y_ev, sc, period, thre=250)


def run_worker_r1_or_r3(backbone: str, split_key: str, gpu_id: int, shard_id: int, n_shards: int, eval_procs: int) -> None:
    device = torch.device(f"cuda:{gpu_id}")
    recs, dedup_keep = get_strict_intersection_records(split_key)
    donor_pool = build_dedup_donor_pool(split_key, dedup_keep)
    PatchEncoderCls = load_paano_encoder_cls() if backbone == "r1_paano" else None

    run_dir = OUT_DIR / "runs" / backbone / split_key
    run_dir.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None

    my_recs = [r for idx, r in enumerate(recs) if idx % n_shards == shard_id]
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

            # Exact B_EventSplit split boundary (LOCKED across all 3 donor modes!)
            evs = get_event_spans(y_te_full)
            mid_k = len(evs) // 2
            left_end = evs[mid_k - 1][1]
            right_start = evs[mid_k][0]
            split_pt = max(left_end, (left_end + right_start) // 2)
            X_ev, y_ev = X_te_full[split_pt:], y_te_full[split_pt:]

            # 3 donor pools for the exact same target & suffix
            naive_donors = [X_ev[s:e].copy() for (s, e) in get_event_spans(y_ev)]
            es_donors = [X_te_full[s:e].copy() for (s, e) in evs[:mid_k]]
            loc_i, sc_i = fit_scaler(X_tr_clean, "HighBreakdown")
            import hashlib
            tgt_sha = hashlib.sha256(resolve_csv_path(rec).read_bytes()).hexdigest()
            cs_cands = [(df_n, zsegs) for (df_n, df_sha, zsegs) in donor_pool.get((rec["source_group"], int(C)), []) if df_n != fn and df_sha != tgt_sha]
            cs_donors = [loc_i + zs * sc_i for _, zsegs in cs_cands for zs in zsegs]
            assert naive_donors and es_donors and cs_donors, f"Empty donor pool for {fn}"

            donors_by_mode = {
                "Naive_SameSuffix": naive_donors,
                "EventSplit_SameSuffix": es_donors,
                "CrossSeries_Dedup_SameSuffix": cs_donors,
            }

            L_tr, L_ev = len(X_tr_clean), len(y_ev)
            N_tr = L_tr - WINDOW + 1
            R = min(2048, N_tr)
            ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
            ev_ids = np.arange(L_ev - WINDOW + 1, dtype=np.int64)
            ev_anom_mask = np.lib.stride_tricks.sliding_window_view(y_ev, WINDOW).max(axis=1) > 0
            period = find_length_rank_official(X_ev[:, 0], rank=1)
            fhash = stable_file_hash(fn)

            inv_d = 1.0 / math.sqrt(float(C * WINDOW))
            seed_results = {}

            for sd in SEEDS:
                # Encode/scale clean baseline once per seed
                if backbone == "r1_paano":
                    model_clean = train_paano_native(X_tr_clean, PatchEncoderCls, seed=sd, device=device)
                    z_ev_clean = encode_paano_windows(model_clean, X_ev, None, device)
                    zr_clean = encode_paano_windows(model_clean, X_tr_clean, ref_ids, device)
                else:
                    s_tr_c = np.clip((X_tr_clean - loc_i) / sc_i, -1e6, 1e6).astype(np.float32)
                    s_ev_c = np.clip((X_ev - loc_i) / sc_i, -1e6, 1e6).astype(np.float32)
                    zr_clean = flatten_windows_at(s_tr_c, ref_ids)
                    z_ev_clean = flatten_windows_at(s_ev_c, ev_ids)

                # Clean 0% cell (shared across all 3 donor modes)
                pts_clean, _ = score_and_hit_rate(
                    zr_clean, zr_clean, z_ev_clean, np.zeros(R, dtype=bool), ev_anom_mask, L_ev,
                    device=device, use_chord=(backbone == "r1_paano"),
                )
                jobs = [(f"Clean_0::{k}", y_ev, v, period) for k, v in pts_clean.items()]
                hit_map: dict[str, float] = {}

                for m_idx, morph in enumerate(MORPHS):
                    rng_pos = np.random.default_rng(sd * 100003 + fhash + m_idx * 97 + 11)
                    slots = sample_burst_schedule(L_tr, 0.20, morph, rng_pos)

                    for d_idx, dmode in enumerate(DONOR_MODES):
                        rng_wav = np.random.default_rng(sd * 100003 + fhash + m_idx * 97 + 700 + d_idx)
                        X_tr_d, y_tr_d = inject_with_locked_schedule(X_tr_clean, donors_by_mode[dmode], slots, rng_wav)
                        win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr_d, WINDOW).max(axis=1) > 0
                        bank_dirty = win_dirty[ref_ids]
                        clean_idx = np.flatnonzero(~win_dirty)

                        if backbone == "r1_paano":
                            zr_d = encode_paano_windows(model_clean, X_tr_d, ref_ids, device)
                            zr_c_use = zr_clean
                            z_ev_use = z_ev_clean
                        else:
                            loc_d, sc_d = fit_scaler(X_tr_d, "HighBreakdown")
                            s_tr_d = np.clip((X_tr_d - loc_d) / sc_d, -1e6, 1e6).astype(np.float32)
                            s_ev_d = np.clip((X_ev - loc_d) / sc_d, -1e6, 1e6).astype(np.float32)
                            zr_d = flatten_windows_at(s_tr_d, ref_ids)
                            if len(clean_idx) >= 5:
                                c_ids = clean_idx[np.linspace(0, len(clean_idx) - 1, min(2048, len(clean_idx)), dtype=np.int64)]
                                zr_c_use = flatten_windows_at(s_tr_d, c_ids)
                            else:
                                zr_c_use = zr_d
                            z_ev_use = flatten_windows_at(s_ev_d, ev_ids)

                        pts_d, hr = score_and_hit_rate(
                            zr_d, zr_c_use, z_ev_use, bank_dirty, ev_anom_mask, L_ev,
                            device=device, use_chord=(backbone == "r1_paano"),
                        )
                        cell_tag = f"{morph}::{dmode}"
                        hit_map[cell_tag] = hr
                        for k, v in pts_d.items():
                            jobs.append((f"{cell_tag}::{k}", y_ev, v, period))

                res_list = list(pool.map(_eval_one, jobs)) if pool else [_eval_one(j) for j in jobs]
                metrics_nested: dict[str, dict[str, Any]] = defaultdict(dict)
                for full_k, mv in res_list:
                    parts = full_k.split("::")
                    if parts[0] == "Clean_0":
                        metrics_nested["Clean_0"][parts[1]] = mv
                    else:
                        ctag = f"{parts[0]}::{parts[1]}"
                        metrics_nested[ctag][parts[2]] = mv
                seed_results[str(sd)] = {"metrics": dict(metrics_nested), "hit_rates": hit_map}
                if backbone == "r1_paano":
                    del model_clean
                    torch.cuda.empty_cache()

            payload = {"file": fn, "split": split_key, "source_group": rec["source_group"], "backbone": backbone, "seeds": seed_results}
            tmp = out_f.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(payload))
            tmp.replace(out_f)
            print(f"[A1 {backbone} {split_key} sh={shard_id}] done {fn[:32]}", flush=True)
            gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def run_worker_r2(split_key: str, gpu_id: int, shard_id: int, n_shards: int, eval_procs: int) -> None:
    """Run A1 for frozen R2 Chronos-2 (must be executed with TSFM_PY!)."""
    from chronos import Chronos2Pipeline
    from phase2_stream1_protoA_gaps_and_iqr import encode_chronos2_windows

    device = torch.device(f"cuda:{gpu_id}")
    pipe = Chronos2Pipeline.from_pretrained(str(get_chronos2_dir()), device_map=str(device), dtype=torch.bfloat16)
    model = pipe.model.eval()

    recs, dedup_keep = get_strict_intersection_records(split_key)
    donor_pool = build_dedup_donor_pool(split_key, dedup_keep)
    run_dir = OUT_DIR / "runs" / "r2_chronos2" / split_key
    run_dir.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None

    my_recs = [r for idx, r in enumerate(recs) if idx % n_shards == shard_id]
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

            evs = get_event_spans(y_te_full)
            mid_k = len(evs) // 2
            left_end = evs[mid_k - 1][1]
            right_start = evs[mid_k][0]
            split_pt = max(left_end, (left_end + right_start) // 2)
            X_ev, y_ev = X_te_full[split_pt:], y_te_full[split_pt:]

            naive_donors = [X_ev[s:e].copy() for (s, e) in get_event_spans(y_ev)]
            es_donors = [X_te_full[s:e].copy() for (s, e) in evs[:mid_k]]
            loc_i, sc_i = fit_scaler(X_tr_clean, "HighBreakdown")
            import hashlib
            tgt_sha = hashlib.sha256(resolve_csv_path(rec).read_bytes()).hexdigest()
            cs_cands = [(df_n, zsegs) for (df_n, df_sha, zsegs) in donor_pool.get((rec["source_group"], int(C)), []) if df_n != fn and df_sha != tgt_sha]
            cs_donors = [loc_i + zs * sc_i for _, zsegs in cs_cands for zs in zsegs]
            donors_by_mode = {
                "Naive_SameSuffix": naive_donors,
                "EventSplit_SameSuffix": es_donors,
                "CrossSeries_Dedup_SameSuffix": cs_donors,
            }

            L_tr, L_ev = len(X_tr_clean), len(y_ev)
            N_tr = L_tr - WINDOW + 1
            R = min(2048, N_tr)
            ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
            N_ev_full = L_ev - WINDOW + 1
            ev_starts = np.arange(0, N_ev_full, EV_STRIDE_R2, dtype=np.int64)
            if ev_starts[-1] != N_ev_full - 1:
                ev_starts = np.append(ev_starts, N_ev_full - 1)
            win_y_ev_all = np.lib.stride_tricks.sliding_window_view(y_ev, WINDOW).max(axis=1) > 0
            ev_anom_mask = win_y_ev_all[ev_starts]
            period = find_length_rank_official(X_ev[:, 0], rank=1)
            fhash = stable_file_hash(fn)

            # Encode clean bank & evaluation suffix ONCE (frozen Chronos-2!)
            zr_clean = encode_chronos2_windows(model, X_tr_clean, ref_ids, device).astype(np.float32)
            z_ev_clean = encode_chronos2_windows(model, X_ev, ev_starts, device).astype(np.float32)

            pts_clean, _ = score_and_hit_rate(
                zr_clean, zr_clean, z_ev_clean, np.zeros(R, dtype=bool), ev_anom_mask, L_ev,
                device=device, use_chord=False, strided_starts=ev_starts,
            )
            clean_eval = {k: evaluate_score_official_tsbad(y_ev, v, period, thre=250) for k, v in pts_clean.items()}

            seed_results = {}
            for sd in SEEDS:
                jobs = []
                hit_map: dict[str, float] = {}
                for m_idx, morph in enumerate(MORPHS):
                    rng_pos = np.random.default_rng(sd * 100003 + fhash + m_idx * 97 + 11)
                    slots = sample_burst_schedule(L_tr, 0.20, morph, rng_pos)
                    for d_idx, dmode in enumerate(DONOR_MODES):
                        rng_wav = np.random.default_rng(sd * 100003 + fhash + m_idx * 97 + 700 + d_idx)
                        X_tr_d, y_tr_d = inject_with_locked_schedule(X_tr_clean, donors_by_mode[dmode], slots, rng_wav)
                        win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr_d, WINDOW).max(axis=1) > 0
                        bank_dirty = win_dirty[ref_ids]
                        # Bit-exact incremental dirty-window splicing
                        zr_d = zr_clean.copy()
                        dirty_pos = np.flatnonzero(bank_dirty)
                        if len(dirty_pos) > 0:
                            zr_d[dirty_pos] = encode_chronos2_windows(model, X_tr_d, ref_ids[dirty_pos], device).astype(np.float32)

                        pts_d, hr = score_and_hit_rate(
                            zr_d, zr_clean, z_ev_clean, bank_dirty, ev_anom_mask, L_ev,
                            device=device, use_chord=False, strided_starts=ev_starts,
                        )
                        cell_tag = f"{morph}::{dmode}"
                        hit_map[cell_tag] = hr
                        for k, v in pts_d.items():
                            jobs.append((f"{cell_tag}::{k}", y_ev, v, period))

                res_list = list(pool.map(_eval_one, jobs)) if pool else [_eval_one(j) for j in jobs]
                metrics_nested: dict[str, dict[str, Any]] = {"Clean_0": clean_eval}
                for full_k, mv in res_list:
                    m_k, dm_k, meth_k = full_k.split("::")
                    metrics_nested.setdefault(f"{m_k}::{dm_k}", {})[meth_k] = mv
                seed_results[str(sd)] = {"metrics": metrics_nested, "hit_rates": hit_map}

            payload = {"file": fn, "split": split_key, "source_group": rec["source_group"], "backbone": "r2_chronos2", "seeds": seed_results}
            tmp = out_f.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(payload))
            tmp.replace(out_f)
            print(f"[A1 r2_chronos2 {split_key} sh={shard_id}] done {fn[:32]}", flush=True)
            torch.cuda.empty_cache()
            gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def run_near_duplicate_audit(gpu_id: int) -> dict[str, Any]:
    """A1.4: Quantify cross-file partial subsequence near-duplicate similarity on B_CrossSeries_Dedup (290 U / 131 M)."""
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    dedup = json.loads(DEDUP_JSON.read_text())
    out_summary = {}
    all_rows = []

    for sp, k_key in [("U_Eva", "U_Eva_keep_290"), ("M_Eva", "M_Eva_keep_131")]:
        keep_set = set(dedup[k_key])
        # Build donor window bank from ALL valid clean-prefix files (matching run_leakfree_protoB.py),
        # so targets whose peers have distinct SHA-256 hashes (incl. the 3 remaining Exathlon M_Eva targets)
        # are all evaluated inside this single script (full 290/290 U_Eva and 131/131 M_Eva).
        win_bank: dict[str, tuple[str, int, str, np.ndarray]] = {}
        for rec in manifest["splits"][sp]:
            fn = rec["file"]
            tr = int(rec["nominal_tr_index"])
            if tr < 500:
                continue
            raw, labels = load_series_csv(resolve_csv_path(rec))
            if int(labels[:tr].sum()) != 0:
                continue
            X_ev, y_ev = raw[tr:], labels[tr:]
            if len(y_ev) < WINDOW or int(y_ev.sum()) == 0 or int(y_ev.sum()) == len(y_ev):
                continue
            win_y = np.lib.stride_tricks.sliding_window_view(y_ev, WINDOW).max(axis=1) > 0
            a_idx = np.flatnonzero(win_y)
            if len(a_idx) == 0:
                continue
            if len(a_idx) > 256:
                a_idx = a_idx[np.linspace(0, len(a_idx) - 1, 256, dtype=np.int64)]
            view = np.lib.stride_tricks.sliding_window_view(X_ev, WINDOW, axis=0)  # (N, C, W)
            w_arr = np.ascontiguousarray(view[a_idx], dtype=np.float32)  # (n, C, W)
            mu = w_arr.mean(axis=2, keepdims=True)
            sd = np.maximum(w_arr.std(axis=2, keepdims=True), 1e-6)
            wz = ((w_arr - mu) / sd).reshape(len(a_idx), -1)
            norms = np.maximum(np.linalg.norm(wz, axis=1, keepdims=True), 1e-8)
            w_unit = (wz / norms).astype(np.float32)
            win_bank[fn] = (rec["source_group"], int(rec["channels"]), rec["sha256"], w_unit)

        by_group: dict[tuple[str, int], list[str]] = defaultdict(list)
        for fn, (sg, ch, _, _) in win_bank.items():
            by_group[(sg, ch)].append(fn)

        sp_rows = []
        for fn in sorted(keep_set):
            if fn not in win_bank:
                continue
            sg, ch, h_i, wi = win_bank[fn]
            peers = [p for p in by_group[(sg, ch)] if p != fn and win_bank[p][2] != h_i]
            if not peers:
                continue
            wj = np.concatenate([win_bank[p][3] for p in peers], axis=0)
            with torch.inference_mode():
                ti = torch.tensor(wi, device=device)
                tj = torch.tensor(wj, device=device)
                # Max cosine similarity across all (target_anom_win, foreign_anom_win) pairs
                max_cos = -1.0
                for s in range(0, len(wj), 4096):
                    sim = ti @ tj[s : s + 4096].T
                    mc = float(sim.max().item())
                    if mc > max_cos:
                        max_cos = mc
                max_cos = min(1.0, max(-1.0, max_cos))
                min_norm_l2 = float(math.sqrt(max(0.0, 2.0 * (1.0 - max_cos))))
            row = {
                "split": sp, "file": fn, "source_group": sg, "channels": ch,
                "n_target_anom_wins": len(wi), "n_foreign_anom_wins": len(wj),
                "max_cosine": round(max_cos, 6), "min_unit_l2": round(min_norm_l2, 6),
            }
            sp_rows.append(row)
            all_rows.append(row)

        df_sp = pd.DataFrame(sp_rows)
        cos_v = df_sp["max_cosine"].to_numpy()
        l2_v = df_sp["min_unit_l2"].to_numpy()
        out_summary[sp] = {
            "n_targets": int(len(df_sp)),
            "max_cosine_percentiles": {
                k: round(float(np.percentile(cos_v, p)), 4)
                for k, p in [("min", 0), ("p10", 10), ("p25", 25), ("median", 50), ("p75", 75), ("p90", 90), ("p95", 95), ("max", 100)]
            },
            "min_unit_l2_percentiles": {
                k: round(float(np.percentile(l2_v, p)), 4)
                for k, p in [("min", 0), ("p05", 5), ("p10", 10), ("p25", 25), ("median", 50), ("p75", 75), ("max", 100)]
            },
            "frac_cos_gt_090_pct": round(float(np.mean(cos_v > 0.90) * 100.0), 2),
            "frac_cos_gt_095_pct": round(float(np.mean(cos_v > 0.95) * 100.0), 2),
            "frac_cos_gt_099_pct": round(float(np.mean(cos_v > 0.99) * 100.0), 2),
            "n_cos_gt_095": int(np.sum(cos_v > 0.95)),
            "n_cos_gt_099": int(np.sum(cos_v > 0.99)),
            "by_source_gt_095": df_sp[df_sp["max_cosine"] > 0.95].groupby("source_group").size().to_dict(),
        }
        print(f"[A1.4 Near-Dup {sp}] n={len(df_sp)} med_cos={np.median(cos_v):.4f}, >0.95: {np.sum(cos_v>0.95)} ({np.mean(cos_v>0.95)*100:.1f}%), >0.99: {np.sum(cos_v>0.99)} ({np.mean(cos_v>0.99)*100:.1f}%)", flush=True)

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "a1_cross_series_near_dup.csv", index=False)
    (OUT_DIR / "a1_near_dup_summary.json").write_text(json.dumps(out_summary, indent=2))
    return out_summary


def summarize_a1() -> dict[str, Any]:
    """Aggregate all 18/18 rows (3 paradigms x 2 splits x 3 morphologies) + per-file CSV."""
    per_file_rows = []
    summary_rows = []

    for bk in ("r1_paano", "r2_chronos2", "r3_raw"):
        for sp in ("U_Eva", "M_Eva"):
            rdir = OUT_DIR / "runs" / bk / sp
            files = sorted(rdir.glob("*.json"))
            if not files:
                continue
            for jp in files:
                d = json.loads(jp.read_text())
                for sd_s, s_val in d["seeds"].items():
                    c0 = s_val["metrics"]["Clean_0"]
                    for morph in MORPHS:
                        for dmode in DONOR_MODES:
                            ctag = f"{morph}::{dmode}"
                            cm = s_val["metrics"][ctag]
                            per_file_rows.append({
                                "backbone": bk, "split": sp, "file": d["file"], "source_group": d["source_group"],
                                "seed": int(sd_s), "morph": morph, "donor_mode": dmode,
                                "clean0_dirty_AP": c0["dirty_3nn"]["AP"] * 100.0,
                                "clean0_dirty_VUS": c0["dirty_3nn"]["VUS_PR"] * 100.0,
                                "dirty20_AP": cm["dirty_3nn"]["AP"] * 100.0,
                                "dirty20_VUS": cm["dirty_3nn"]["VUS_PR"] * 100.0,
                                "m3a_AP": cm["p3a_B10_m4"]["AP"] * 100.0,
                                "m3a_VUS": cm["p3a_B10_m4"]["VUS_PR"] * 100.0,
                                "m3b_std_AP": cm["p3b_B8_m3_std25"]["AP"] * 100.0,
                                "m3b_std_VUS": cm["p3b_B8_m3_std25"]["VUS_PR"] * 100.0,
                                "m3b_iqr_AP": cm["p3b_B8_m3_iqr25"]["AP"] * 100.0,
                                "m3b_iqr_VUS": cm["p3b_B8_m3_iqr25"]["VUS_PR"] * 100.0,
                                "orcb_AP": cm["oracle_cb"]["AP"] * 100.0,
                                "hit_rate_pct": s_val["hit_rates"][ctag] * 100.0,
                            })

    df = pd.DataFrame(per_file_rows)
    df.to_csv(OUT_DIR / "a1_locked_suffix_all_cells.csv", index=False)

    flip_es_total, flip_cs_total, total_18 = 0, 0, 0
    flip_es_12, flip_cs_12, total_12 = 0, 0, 0

    for bk in ("r1_paano", "r2_chronos2", "r3_raw"):
        for sp in ("U_Eva", "M_Eva"):
            for morph in MORPHS:
                sub = df[(df["backbone"] == bk) & (df["split"] == sp) & (df["morph"] == morph)]
                if sub.empty:
                    continue
                n_files = int(sub["file"].nunique())
                entry: dict[str, Any] = {"backbone": bk, "split": sp, "n_files": n_files, "morph": morph}
                for dmode in DONOR_MODES:
                    dm = sub[sub["donor_mode"] == dmode]
                    # 3-seed mean of cohort averages
                    g = dm.groupby("seed").mean(numeric_only=True)
                    collapse = float((g["dirty20_AP"] - g["clean0_dirty_AP"]).mean())
                    collapse_vus = float((g["dirty20_VUS"] - g["clean0_dirty_VUS"]).mean())
                    d3a = float((g["m3a_AP"] - g["dirty20_AP"]).mean())
                    d3b = float((g["m3b_std_AP"] - g["dirty20_AP"]).mean())
                    d3i = float((g["m3b_iqr_AP"] - g["dirty20_AP"]).mean())
                    hr = float(g["hit_rate_pct"].mean())
                    win = "3a" if d3a > d3b else "3b-std"
                    entry[dmode] = {
                        "dirty_collapse_AP": round(collapse, 2),
                        "dirty_collapse_VUS": round(collapse_vus, 2),
                        "m3a_d20_AP": round(d3a, 2),
                        "m3b_std_d20_AP": round(d3b, 2),
                        "m3b_iqr_d20_AP": round(d3i, 2),
                        "best_d20_AP": round(max(d3a, d3b), 2),
                        "winner_3a_vs_3bstd": win,
                        "hit_rate_pct": round(hr, 2),
                    }
                f_es = entry["Naive_SameSuffix"]["winner_3a_vs_3bstd"] != entry["EventSplit_SameSuffix"]["winner_3a_vs_3bstd"]
                f_cs = entry["Naive_SameSuffix"]["winner_3a_vs_3bstd"] != entry["CrossSeries_Dedup_SameSuffix"]["winner_3a_vs_3bstd"]
                entry["winner_flip_es"] = f_es
                entry["winner_flip_cs"] = f_cs
                total_18 += 1
                flip_es_total += int(f_es)
                flip_cs_total += int(f_cs)
                if bk in ("r1_paano", "r3_raw"):
                    total_12 += 1
                    flip_es_12 += int(f_es)
                    flip_cs_12 += int(f_cs)
                summary_rows.append(entry)

    near_dup = json.loads((OUT_DIR / "a1_near_dup_summary.json").read_text()) if (OUT_DIR / "a1_near_dup_summary.json").exists() else {}
    out = {
        "rows": summary_rows,
        "flip_summary": {
            "total_rows_all3": total_18,
            "flip_naive_vs_es_all3": flip_es_total,
            "flip_naive_vs_cs_all3": flip_cs_total,
            "total_rows_r1_r3": total_12,
            "flip_naive_vs_es_r1_r3": flip_es_12,
            "flip_naive_vs_cs_r1_r3": flip_cs_12,
        },
        "near_dup_audit": near_dup,
    }
    (OUT_DIR / "exp_A1_summary.json").write_text(json.dumps(out, indent=2))
    print(f"EXP_A1_SUMMARIZED: {total_18} rows, flips(all3): ES={flip_es_total}/{total_18}, CS={flip_cs_total}/{total_18}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["worker", "near_dup", "summarize"], required=True)
    parser.add_argument("--backbone", choices=["r1_paano", "r2_chronos2", "r3_raw"], default="r3_raw")
    parser.add_argument("--split", choices=["U_Eva", "M_Eva", "all"], default="all")
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument("--eval-procs", type=int, default=4)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "near_dup":
        run_near_duplicate_audit(args.gpu)
    elif args.mode == "summarize":
        summarize_a1()
    else:
        splits = ("U_Eva", "M_Eva") if args.split == "all" else (args.split,)
        for sp in splits:
            if args.backbone == "r2_chronos2":
                run_worker_r2(sp, args.gpu, args.shard_id, args.n_shards, args.eval_procs)
            else:
                run_worker_r1_or_r3(args.backbone, sp, args.gpu, args.shard_id, args.n_shards, args.eval_procs)


if __name__ == "__main__":
    main()
