#!/usr/bin/env python3
"""
Clean-room end-to-end Protocol A base generator for:
  - R1: PaAno self-trained patch encoder (use_revin=True, W=96, 64-d unit-sphere
        chord-distance bank R<=2,048, 3 seeds 2027/2028/2029, including OrFC vs OrCB
        encoder contamination audit).
  - R2: Frozen Amazon Chronos-2 Only (120M zero-shot embeddings, W=96, stride=16
        evaluation stream, R<=2,048 bank, zero scaler).

Eliminates any dependency on RAW_STAGING_DIR when running `reproduce_tables_and_figs.sh --full`
from scratch using only TSBAD_UPSTREAM_DIR, TSBAD_DATA_DIR, PAANO_SRC_DIR, and CHRONOS2_DIR.
Produces the exact column schemas consumed by downstream Stage 2-10 scripts:
  - results/task1_r1_paano/{U_Eva,M_Eva}_r1_paano_3seed.csv
  - results/task1_r2_chronos2/{U_Eva,M_Eva}_r2_chronos2_only.csv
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

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT, get_chronos2_dir, resolve_csv_path  # noqa: E402
from macro_defenses import (  # noqa: E402
    WINDOW,
    compute_lof_from_dist_matrix,
    compute_macro_3b_keep_mask,
    compute_norma_features,
    gpu_event_knn_chunk,
    make_block_slices,
    rank_norm,
)
from tsbad_eval import (  # noqa: E402
    distribute_patch_scores_to_points,
    distribute_strided_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)
from task2_b2_paano_complete import (  # noqa: E402
    encode_windows as encode_paano_windows,
    load_paano_encoder_cls,
    train_paano_native,
)
from phase2_stream1_protoA_gaps_and_iqr import encode_chronos2_windows, load_series_csv  # noqa: E402

SEEDS = [2027, 2028, 2029]
EV_STRIDE_R2 = 16


def _eval_worker(args):
    k, y_ev, sc, period = args
    return k, evaluate_score_official_tsbad(y_ev, sc, period, thre=250)


def _count_dirty_blocks(win_dirty: np.ndarray, ref_ids: np.ndarray, B: int = 8) -> int:
    bank_dirty = win_dirty[ref_ids]
    bs = make_block_slices(len(ref_ids), B)
    return int(sum(1 for lo, hi in bs if bool(bank_dirty[lo:hi].any())))


def _score_bank_suite(
    zr: np.ndarray,
    zc: np.ndarray,
    ze: np.ndarray,
    ref_ids: np.ndarray,
    n_dirty_in_bank: int,
    L_tr: int,
    L_ev: int,
    seed: int,
    device: torch.device,
    strided_starts: np.ndarray | None = None,
    use_chord: bool = True,
    chunk_q: int = 2048,
) -> dict[str, np.ndarray]:
    """Compute the full Protocol A memory-bank baseline + macro suite."""
    R = int(len(ref_ids))
    Rc = int(len(zc))
    N_ev = int(len(ze))
    zr_g = torch.from_numpy(zr.astype(np.float32)).to(device)
    zc_g = torch.from_numpy(zc.astype(np.float32)).to(device)
    tr_t = torch.tensor(ref_ids, dtype=torch.int64, device=device)

    def pdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if use_chord:
            return torch.sqrt(torch.clamp(2.0 * (1.0 - (a @ b.T).clamp(max=1.0)), min=0.0))
        return torch.cdist(a, b, compute_mode="use_mm_for_euclid_dist_if_necessary")

    with torch.inference_mode():
        rr_d = pdist(zr_g, zr_g)
        rr_np = rr_d.cpu().numpy().astype(np.float64)
        keep_3b_std = torch.from_numpy(
            compute_macro_3b_keep_mask(rr_d, B=8, m=3, kappa=2.5, q_floor=0.65, scale_mode="std")
        ).to(device)

        # B1-SelfTrim 10%: exact match to run_leakfree_protoB.py (3rd self-event NN distance, quantile 0.90)
        rr_ev = gpu_event_knn_chunk(rr_d, tr_t, delta_t=2 * WINDOW, max_events=3)[:, 2].cpu().numpy()
        keep_st = rr_ev <= float(np.quantile(rr_ev, 0.90))
        if int(keep_st.sum()) < 5:
            keep_st = np.ones(R, dtype=bool)
        keep_trim = torch.tensor(keep_st, dtype=torch.bool, device=device)

        # Macro-3b-trim20: drop top-20% highest macro-consensus bank windows
        bs8 = make_block_slices(R, 8)
        B_eff = len(bs8)
        min_to_blk = torch.empty((R, B_eff), dtype=torch.float32, device=device)
        own_blk = torch.empty(R, dtype=torch.int64, device=device)
        for b, (lo, hi) in enumerate(bs8):
            min_to_blk[:, b] = rr_d[:, lo:hi].min(dim=1).values
            own_blk[lo:hi] = b
        min_to_blk[torch.arange(R, device=device), own_blk] = float("inf")
        s_cons = torch.sort(min_to_blk, dim=1).values[:, min(2, max(0, B_eff - 2))]
        n_keep_t20 = max(5, int(round(0.80 * R)))
        keep_t20 = torch.zeros(R, dtype=torch.bool, device=device)
        keep_t20[torch.topk(s_cons, n_keep_t20, largest=False).indices] = True

        # SoftPatch-LOF: exact match to run_leakfree_protoB.py (quantile 0.90 mask + multiplicative clip(LOF,1,5) weight)
        excl = np.abs(ref_ids[:, None] - ref_ids[None, :]) < WINDOW
        lof_vals = compute_lof_from_dist_matrix(rr_np, k=20, excl_mask=excl)
        keep_lof_np = lof_vals <= float(np.quantile(lof_vals, 0.90))
        if int(keep_lof_np.sum()) < 5:
            keep_lof_np = np.ones(R, dtype=bool)
        keep_lof = torch.tensor(keep_lof_np, dtype=torch.bool, device=device)
        lof_w = torch.tensor(np.clip(lof_vals[keep_lof_np], 1.0, 5.0), dtype=torch.float32, device=device)
        del rr_d, rr_np

    bs10 = make_block_slices(R, 10)
    k3_d = min(3, R)
    k3_c = min(3, Rc)
    r5 = min(max(2, int(round(0.05 * R))), R - 1)
    r10 = min(max(3, int(round(0.10 * R))), R - 1)
    r20 = min(max(3, int(round(0.20 * R))), R - 1)
    exact_k = 3 if n_dirty_in_bank == 0 else min(R, max(3, int(n_dirty_in_bank) + 3))

    w_keys = [
        "dirty_3nn", "order_k5", "order_k10", "order_k20",
        "b1_w2_ev3nn", "b1_w2_ev5th", "b1_selftrim_w2_10",
        "softpatch_excl_lof", "p3a_B10_m4", "p3a_B10_m34",
        "p3b_B8_m3_mad25", "p3b_B8_m3_trim20",
        "oracle_exact_rhok_m3", "oracle_cb",
    ]
    w_out = {k: np.empty(N_ev, dtype=np.float64) for k in w_keys}

    with torch.inference_mode():
        for s in range(0, N_ev, chunk_q):
            e = min(s + chunk_q, N_ev)
            qg = torch.from_numpy(ze[s:e].astype(np.float32)).to(device)
            dj = pdist(qg, zr_g)
            dc = pdist(qg, zc_g)
            sj = torch.sort(dj, dim=1).values
            w_out["dirty_3nn"][s:e] = sj[:, :k3_d].mean(dim=1).cpu().numpy()
            w_out["order_k5"][s:e] = sj[:, max(0, r5 - 1):min(R, r5 + 2)].mean(dim=1).cpu().numpy()
            w_out["order_k10"][s:e] = sj[:, max(0, r10 - 1):min(R, r10 + 2)].mean(dim=1).cpu().numpy()
            w_out["order_k20"][s:e] = sj[:, max(0, r20 - 1):min(R, r20 + 2)].mean(dim=1).cpu().numpy()
            w_out["oracle_exact_rhok_m3"][s:e] = sj[:, max(0, exact_k - 3):exact_k].mean(dim=1).cpu().numpy()
            w_out["oracle_cb"][s:e] = torch.topk(dc, k3_c, largest=False).values.mean(dim=1).cpu().numpy()
            del sj

            ev5 = gpu_event_knn_chunk(dj, tr_t, delta_t=2 * WINDOW, max_events=5)
            w_out["b1_w2_ev3nn"][s:e] = ev5[:, :3].mean(dim=1).cpu().numpy()
            w_out["b1_w2_ev5th"][s:e] = ev5[:, 4].cpu().numpy()

            dt = dj[:, keep_trim]
            w_out["b1_selftrim_w2_10"][s:e] = torch.topk(dt, min(3, dt.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()

            dl = dj[:, keep_lof] * lof_w[None, :]
            w_out["softpatch_excl_lof"][s:e] = torch.topk(dl, min(3, dl.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()

            b10_mins = torch.stack([dj[:, lo:hi].min(dim=1).values for lo, hi in bs10], dim=1)
            sb10 = torch.sort(b10_mins, dim=1).values
            w_out["p3a_B10_m4"][s:e] = sb10[:, min(3, sb10.shape[1] - 1)].cpu().numpy()
            w_out["p3a_B10_m34"][s:e] = sb10[:, min(2, sb10.shape[1] - 1):min(4, sb10.shape[1])].mean(dim=1).cpu().numpy()

            d3b = dj[:, keep_3b_std]
            w_out["p3b_B8_m3_mad25"][s:e] = torch.topk(d3b, min(3, d3b.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
            dt20 = dj[:, keep_t20]
            w_out["p3b_B8_m3_trim20"][s:e] = torch.topk(dt20, min(3, dt20.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()

    w_out["norma_feat"] = compute_norma_features(zr, ref_ids, L_tr, ze, seed=seed, n_clusters=20)

    def to_pts(arr: np.ndarray) -> np.ndarray:
        if strided_starts is None:
            return distribute_patch_scores_to_points(arr, WINDOW, L_ev)
        return distribute_strided_scores_to_points(arr, strided_starts, WINDOW, L_ev)

    pts = {k: to_pts(v) for k, v in w_out.items() if k != "order_k5"}
    p_d = pts["dirty_3nn"]
    p_5 = to_pts(w_out["order_k5"])
    p_10 = pts["order_k10"]
    p_20 = pts["order_k20"]
    pts["b2_rank_median"] = np.median(
        np.stack([rank_norm(p_d), rank_norm(p_5), rank_norm(p_10), rank_norm(p_20)], axis=0),
        axis=0,
    )
    return pts


def _train_paano_clean_windows(X_tr: np.ndarray, clean_win_idx: np.ndarray, PatchEncoderCls, seed: int, device):
    """Train PaAno strictly on contiguous clean sliding windows (no discontinuous stitching)."""
    import copy
    import math
    import random
    import torch.nn.functional as F

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    C = X_tr.shape[1]
    view_tr = np.lib.stride_tricks.sliding_window_view(X_tr, WINDOW, axis=0)
    clean_arr = np.asarray(clean_win_idx, dtype=np.int64)
    N_cl = len(clean_arr)
    clean_set = set(int(x) for x in clean_arr.tolist())
    N_tr = len(view_tr)

    model = PatchEncoderCls(in_channels=C, use_revin=True).to(device)
    model.train()
    num_iter = 100
    batch_size = min(512, N_cl)
    initial_lr, final_lr = 1e-4, 1e-5
    offsets = np.array([-2, -1, 1, 2], dtype=np.int64)
    num_rand_patches = 5
    rng = np.random.default_rng(seed)

    optimizer = torch.optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=1e-4)
    criterion_pretext = torch.nn.BCEWithLogitsLoss(reduction="none")
    best_loss = float("inf")
    best_wts = copy.deepcopy(model.state_dict())

    for step in range(1, num_iter + 1):
        lr = final_lr + (initial_lr - final_lr) * 0.5 * (1.0 + math.cos(math.pi * step / num_iter))
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        pick = rng.choice(N_cl, size=batch_size, replace=(N_cl < batch_size))
        batch_idx = clean_arr[pick]
        M = len(batch_idx)
        pos_idx = np.empty(M, dtype=np.int64)
        for i, b in enumerate(batch_idx):
            cands = [int(b + o) for o in offsets if 0 <= int(b + o) < N_tr and int(b + o) in clean_set]
            pos_idx[i] = cands[int(rng.integers(0, len(cands)))] if cands else int(b)

        anchors = torch.from_numpy(np.array(view_tr[batch_idx], dtype=np.float32, order="C", copy=True)).to(device)
        positives = torch.from_numpy(np.array(view_tr[pos_idx], dtype=np.float32, order="C", copy=True)).to(device)

        lambda_pre = (1.0 - step / (num_iter / 5.0)) if step < (num_iter / 5.0) else 0.0
        if lambda_pre > 0.0:
            tgt = batch_idx - WINDOW
            pre_mask_np = np.array([(0 <= int(t) < N_tr and int(t) in clean_set) for t in tgt], dtype=bool)
            tgt_clamped = np.clip(tgt, 0, N_tr - 1)
            pre_arr = np.array(view_tr[tgt_clamped], dtype=np.float32, order="C", copy=True)
            pre_arr[~pre_mask_np] = 0.0
            pretext_patches = torch.from_numpy(pre_arr).to(device)
            pre_mask = torch.from_numpy(pre_mask_np).to(device)
            all_emb = model.embedding(torch.cat([anchors, positives, pretext_patches], dim=0))
            h_anc, h_pos, h_pre = all_emb[:M], all_emb[M : 2 * M], all_emb[2 * M : 3 * M]
        else:
            all_emb = model.embedding(torch.cat([anchors, positives], dim=0))
            h_anc, h_pos = all_emb[:M], all_emb[M : 2 * M]

        z_anc = F.normalize(model.projection(h_anc), dim=1)
        z_pos = F.normalize(model.projection(h_pos), dim=1)
        sim_ap = z_anc @ z_pos.T
        pos_sims = sim_ap.diag()
        sim_ap_f = sim_ap.clone()
        sim_ap_f.diagonal().fill_(float("inf"))
        hard_neg_dists, _ = torch.max(1.0 - sim_ap_f, dim=1)
        triplet_loss = F.relu((1.0 - pos_sims) - hard_neg_dists + 0.1).mean() / 10.0

        if lambda_pre > 0.0 and bool(pre_mask.any()):
            h_cat_pos = torch.cat([h_anc[pre_mask], h_pre[pre_mask]], dim=1)
            all_i = torch.arange(M, device=device).repeat_interleave(num_rand_patches)
            r_off = torch.randint(1, max(2, M), (M * num_rand_patches,), device=device)
            unadj_i = (all_i + r_off) % M
            h_cat_neg = torch.cat([h_anc.repeat_interleave(num_rand_patches, dim=0), h_anc[unadj_i]], dim=1)
            feats = torch.cat([h_cat_pos, h_cat_neg], dim=0)
            lbls = torch.cat([
                torch.ones(h_cat_pos.size(0), device=device),
                torch.zeros(h_cat_neg.size(0), device=device),
            ])
            ploss = criterion_pretext(model.classification_head(feats).squeeze(1), lbls)
            n_pos = h_cat_pos.size(0)
            pretext_loss = ploss[:n_pos].mean() + ploss[n_pos:].mean()
        else:
            pretext_loss = torch.tensor(0.0, device=device)

        loss = triplet_loss + lambda_pre * pretext_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_val = float(loss.item())
        if math.isfinite(loss_val) and loss_val < best_loss:
            best_loss = loss_val
            best_wts = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_wts)
    model.eval()
    del optimizer, best_wts
    return model


def run_r1_paano_protoA(gpu_id: int, eval_procs: int) -> None:
    """Regenerate results/task1_r1_paano/{U_Eva,M_Eva}_r1_paano_3seed.csv from scratch (270 U / 144 M)."""
    out_dir = REPO_ROOT / "results" / "task1_r1_paano"
    out_dir.mkdir(parents=True, exist_ok=True)
    PatchEncoderCls = load_paano_encoder_cls()
    dev = torch.device(f"cuda:{gpu_id}")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    try:
        for sp in ("U_Eva", "M_Eva"):
            rows = []
            recs = manifest["splits"][sp]
            print(f"[R1 ProtoA] {sp}: {len(recs)} manifest candidates on cuda:{gpu_id}", flush=True)
            for idx, rec in enumerate(recs):
                fn = rec["file"]
                raw, labels = load_series_csv(resolve_csv_path(rec))
                T = len(raw)
                tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
                mid = tr + (T - tr) // 2
                X_tr, y_tr = raw[tr:mid], labels[tr:mid]
                X_ev, y_ev = raw[mid:T], labels[mid:T]
                L_tr, L_ev = len(y_tr), len(y_ev)
                if L_tr < WINDOW + 8 or L_ev < WINDOW + 8 or int(y_ev.sum()) == 0 or int(y_ev.sum()) == L_ev:
                    continue
                N_tr = L_tr - WINDOW + 1
                win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr, WINDOW).max(axis=1) > 0
                clean_idx = np.flatnonzero(~win_dirty)
                R = min(2048, N_tr)
                ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
                has_clean = len(clean_idx) > 0
                if has_clean:
                    clean_ids = clean_idx[np.linspace(0, len(clean_idx) - 1, min(2048, len(clean_idx)), dtype=np.int64)]
                else:
                    # All-dirty fallback (11 files: 5 U / 6 M): OrCB falls back to Dirty 3-NN
                    clean_ids = ref_ids
                n_dirty_in_bank = int(win_dirty[ref_ids].sum())
                n_dirty_blocks = _count_dirty_blocks(win_dirty, ref_ids, B=8)
                period = find_length_rank_official(X_ev[:, 0], rank=1)

                seed_metrics: list[dict[str, float]] = []
                imm_2027: dict[str, float] = {}
                for sd in SEEDS:
                    model_d = train_paano_native(X_tr, PatchEncoderCls, seed=sd, device=dev)
                    zr = encode_paano_windows(model_d, X_tr, ref_ids, dev)
                    zc = encode_paano_windows(model_d, X_tr, clean_ids, dev) if has_clean else zr
                    ze = encode_paano_windows(model_d, X_ev, None, dev)
                    del model_d
                    pts = _score_bank_suite(
                        zr, zc, ze, ref_ids, n_dirty_in_bank, L_tr, L_ev, sd, dev,
                        strided_starts=None, use_chord=True,
                    )
                    # Paired single-seed 2027 clean-encoder OrFC ablation (strictly contiguous clean windows)
                    if sd == 2027:
                        if int(y_tr.sum()) > 0 and len(clean_idx) >= 8:
                            model_c = _train_paano_clean_windows(X_tr, clean_idx, PatchEncoderCls, seed=2027, device=dev)
                            zc_fc = encode_paano_windows(model_c, X_tr, clean_ids, dev)
                            ze_fc = encode_paano_windows(model_c, X_ev, None, dev)
                            del model_c
                            zc_g = torch.from_numpy(zc_fc.astype(np.float32)).to(dev)
                            w_fc = np.empty(len(ze_fc), dtype=np.float64)
                            with torch.inference_mode():
                                for s0 in range(0, len(ze_fc), 2048):
                                    e0 = min(s0 + 2048, len(ze_fc))
                                    qg = torch.from_numpy(ze_fc[s0:e0].astype(np.float32)).to(dev)
                                    dc = torch.sqrt(torch.clamp(2.0 * (1.0 - (qg @ zc_g.T).clamp(max=1.0)), min=0.0))
                                    w_fc[s0:e0] = torch.topk(dc, min(3, len(zc_fc)), largest=False).values.mean(dim=1).cpu().numpy()
                            pts["imm_orfc"] = distribute_patch_scores_to_points(w_fc, WINDOW, L_ev)
                        else:
                            pts["imm_orfc"] = pts["oracle_cb"]

                    jobs = [(k, y_ev, sc, period) for k, sc in pts.items()]
                    res_list = list(pool.map(_eval_worker, jobs)) if pool else [_eval_worker(j) for j in jobs]
                    md = {k: v for k, v in res_list}
                    row_s = {}
                    for k in (
                        "dirty_3nn", "order_k10", "p3a_B10_m4", "p3b_B8_m3_mad25",
                        "oracle_exact_rhok_m3", "oracle_cb", "b1_w2_ev3nn",
                        "b1_selftrim_w2_10", "softpatch_excl_lof", "b2_rank_median",
                    ):
                        row_s[f"{k}_AP"] = md[k]["AP"]
                        row_s[f"{k}_VUS"] = md[k]["VUS_PR"]
                    seed_metrics.append(row_s)
                    if sd == 2027:
                        imm_2027 = {
                            "imm_dirty_AP": md["dirty_3nn"]["AP"],
                            "imm_dirty_VUS": md["dirty_3nn"]["VUS_PR"],
                            "imm_orcb_AP": md["oracle_cb"]["AP"],
                            "imm_orcb_VUS": md["oracle_cb"]["VUS_PR"],
                            "imm_orfc_AP": md["imm_orfc"]["AP"],
                            "imm_orfc_VUS": md["imm_orfc"]["VUS_PR"],
                        }

                agg = {
                    "file": fn,
                    "source_group": rec["source_group"],
                    "train_pos": int(y_tr.sum()),
                    "rho_win": float(win_dirty.mean()),
                    "n_dirty_blocks": n_dirty_blocks,
                }
                for mk in seed_metrics[0]:
                    agg[mk] = float(np.mean([sm[mk] for sm in seed_metrics]))
                agg.update(imm_2027)
                rows.append(agg)
                if (idx + 1) % 25 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()
                    print(f"[R1 ProtoA {sp}] processed {idx + 1}/{len(recs)} (kept {len(rows)})", flush=True)

            out_csv = out_dir / f"{sp}_r1_paano_3seed.csv"
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"[R1 ProtoA SAVED] {out_csv} ({len(rows)} rows)", flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True)


def run_r2_chronos2_protoA(gpu_id: int, eval_procs: int) -> None:
    """Regenerate results/task1_r2_chronos2/{U_Eva,M_Eva}_r2_chronos2_only.csv from scratch."""
    from chronos import Chronos2Pipeline

    out_dir = REPO_ROOT / "results" / "task1_r2_chronos2"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(f"cuda:{gpu_id}")
    pipe = Chronos2Pipeline.from_pretrained(str(get_chronos2_dir()), device_map=str(dev), dtype=torch.bfloat16)
    model = pipe.model.eval()
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    try:
        for sp in ("U_Eva", "M_Eva"):
            rows = []
            recs = manifest["splits"][sp]
            print(f"[R2 ProtoA] {sp}: {len(recs)} manifest candidates on cuda:{gpu_id}", flush=True)
            for idx, rec in enumerate(recs):
                fn = rec["file"]
                raw, labels = load_series_csv(resolve_csv_path(rec))
                T = len(raw)
                tr = int(re.search(r"_tr_(\d+)_", fn).group(1))
                mid = tr + (T - tr) // 2
                X_tr, y_tr = raw[tr:mid], labels[tr:mid]
                X_ev, y_ev = raw[mid:T], labels[mid:T]
                L_tr, L_ev = len(y_tr), len(y_ev)
                if L_tr < WINDOW + 8 or L_ev < WINDOW + 8 or int(y_ev.sum()) == 0 or int(y_ev.sum()) == L_ev:
                    continue
                N_tr, N_ev = L_tr - WINDOW + 1, L_ev - WINDOW + 1
                win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr, WINDOW).max(axis=1) > 0
                clean_idx = np.flatnonzero(~win_dirty)
                if len(clean_idx) < 5:
                    continue
                R = min(2048, N_tr)
                ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
                clean_ids = clean_idx[np.linspace(0, len(clean_idx) - 1, min(2048, len(clean_idx)), dtype=np.int64)]
                ev_starts = np.arange(0, N_ev, EV_STRIDE_R2, dtype=np.int64)
                if len(ev_starts) == 0 or ev_starts[-1] != N_ev - 1:
                    ev_starts = np.append(ev_starts, N_ev - 1)
                n_dirty_in_bank = int(win_dirty[ref_ids].sum())
                n_dirty_blocks = _count_dirty_blocks(win_dirty, ref_ids, B=8)
                period = find_length_rank_official(X_ev[:, 0], rank=1)

                uniq_tr = np.unique(np.concatenate([ref_ids, clean_ids]))
                z_tr_u = encode_chronos2_windows(model, X_tr, uniq_tr, dev)
                pos_map = {int(u): i for i, u in enumerate(uniq_tr)}
                zr = z_tr_u[[pos_map[int(u)] for u in ref_ids]]
                zc = z_tr_u[[pos_map[int(u)] for u in clean_ids]]
                ze = encode_chronos2_windows(model, X_ev, ev_starts, dev)

                pts = _score_bank_suite(
                    zr, zc, ze, ref_ids, n_dirty_in_bank, L_tr, L_ev, 2027, dev,
                    strided_starts=ev_starts, use_chord=False,
                )
                jobs = [(k, y_ev, sc, period) for k, sc in pts.items()]
                res_list = list(pool.map(_eval_worker, jobs)) if pool else [_eval_worker(j) for j in jobs]
                md = {k: v for k, v in res_list}

                row = {
                    "file": fn,
                    "split": sp,
                    "source_group": rec["source_group"],
                    "L_tr": int(L_tr),
                    "L_ev": int(L_ev),
                    "C": int(raw.shape[1]),
                    "rho_win": float(win_dirty.mean()),
                    "n_dirty_in_bank": n_dirty_in_bank,
                    "n_dirty_blocks": n_dirty_blocks,
                }
                for k in (
                    "dirty_3nn", "order_k10", "order_k20", "b1_w2_ev3nn", "b1_w2_ev5th",
                    "b1_selftrim_w2_10", "b2_rank_median", "norma_feat", "softpatch_excl_lof",
                    "p3a_B10_m4", "p3a_B10_m34", "p3b_B8_m3_mad25", "p3b_B8_m3_trim20",
                    "oracle_exact_rhok_m3", "oracle_cb",
                ):
                    row[f"{k}_AP"] = md[k]["AP"]
                    row[f"{k}_VUS"] = md[k]["VUS_PR"]
                rows.append(row)
                if (idx + 1) % 25 == 0:
                    torch.cuda.empty_cache()
                    gc.collect()
                    print(f"[R2 ProtoA {sp}] processed {idx + 1}/{len(recs)} (kept {len(rows)})", flush=True)

            out_csv = out_dir / f"{sp}_r2_chronos2_only.csv"
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"[R2 ProtoA SAVED] {out_csv} ({len(rows)} rows)", flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean-room R1 PaAno & R2 Chronos-2 Protocol A base generator.")
    ap.add_argument("--backbone", choices=["r1", "r2", "all"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--eval-procs", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    if args.backbone in ("r1", "all"):
        run_r1_paano_protoA(args.gpu, args.eval_procs)
    if args.backbone in ("r2", "all"):
        run_r2_chronos2_protoA(args.gpu, args.eval_procs)
    print(f"[run_protoA_r1_r2_base DONE] backbone={args.backbone} elapsed={time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
