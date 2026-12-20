#!/usr/bin/env python3
"""
Task 8 Minimal Controlled Experiment: M3 Injection-Grid vs. Defense-Block Alignment Sensitivity.

Protocol: B_EventSplit (U_Eva n=154, M_Eva n=113), Morphologies M2 & M3 at rho_nom=20%,
3 seeds (2027/2028/2029), strictly locked targets, donors, injection slots, representations,
reference bank ref_ids, and test suffixes matching Table 5.

Primary control (fixed B=8, m=3, strictly contiguous chronological slices, ZERO wrap-around):
  - aligned_B8_m3     : standard edges [0, 1/8, 2/8, ..., 7/8, 1] (matches Table 5 Macro-3b-std)
  - shift_half_B8_m3  : exact B=8, m=3 with interior cuts shifted +0.5/8 ([0, 0.5/8, 1.5/8, ..., 6.5/8, 1])
  - shift_qtr_B8_m3   : exact B=8, m=3 with interior cuts shifted -0.25/8 ([0, 0.75/8, 1.75/8, ..., 6.75/8, 1])
  - shift_half_B9_m3  : symmetric +0.5/8 interior cuts ([0, 0.5/8, 1.5/8, ..., 7.5/8, 1], 9 contiguous slices, m=3)

Supplementary bank-level B in {6, 8, 10, 12} sensitivity (explicitly note block-count/length co-vary):
  - grid_B6_m2, grid_B6_m3, grid_B10_m3, grid_B10_m4, grid_B12_m3, grid_B12_m4

Outputs:
  results/stage4_closure/stage13_task8_grid/{backbone}_{split}_sh{s}.csv
  results/stage4_closure/stage13_task8_m3_grid_alignment.json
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
from macro_defenses import WINDOW, make_block_slices  # noqa: E402
from tsbad_eval import (  # noqa: E402
    distribute_patch_scores_to_points,
    distribute_strided_scores_to_points,
    evaluate_score_official_tsbad,
    find_length_rank_official,
)
from task3_r3_protoA_and_scalers import fit_scaler, flatten_windows_at  # noqa: E402
from run_leakfree_protoB import (  # noqa: E402
    MORPHS, RATES, encode_windows, get_event_spans, inject_contamination,
    load_paano_encoder_cls, load_series_csv, stable_file_hash, train_paano_native,
)
from phase2_stream1_protoA_gaps_and_iqr import encode_chronos2_windows  # noqa: E402
from phase2_stream2_r2_chronos2_protoB import EV_STRIDE as EV_STRIDE_R2, incremental_encode_dirty_bank  # noqa: E402
from stage4_partB_aggregations import cluster_boot_ci_and_p  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "stage4_closure" / "stage13_task8_grid"
OUT_JSON = REPO_ROOT / "results" / "stage4_closure" / "stage13_task8_m3_grid_alignment.json"
SEEDS = [2027, 2028, 2029]

GRID_VARIANTS = [
    "aligned_B8_m3",
    "shift_half_B8_m3",
    "shift_qtr_B8_m3",
    "shift_half_B9_m3",
    "grid_B6_m2",
    "grid_B6_m3",
    "grid_B10_m3",
    "grid_B10_m4",
    "grid_B12_m3",
    "grid_B12_m4",
]


def _eval_one(args):
    k, y, s, p = args
    return k, evaluate_score_official_tsbad(y, s, p, thre=250)


def _slices_from_fracs(R: int, fracs: list[float]) -> list[tuple[int, int]]:
    edges = [int(round(f * R)) for f in fracs]
    edges[0] = 0
    edges[-1] = R
    return [(edges[b], edges[b + 1]) for b in range(len(edges) - 1) if edges[b + 1] > edges[b]]


def _macro_3b_keep_mask_custom(rr_d: torch.Tensor, slices: list[tuple[int, int]], m: int, kappa: float = 2.5, q_floor: float = 0.65) -> np.ndarray:
    R = int(rr_d.shape[0])
    B_eff = len(slices)
    if R < max(8, B_eff) or B_eff < 3:
        return np.ones(R, dtype=bool)
    min_to_blk = torch.empty((R, B_eff), dtype=torch.float32, device=rr_d.device)
    own_blk = torch.empty(R, dtype=torch.int64, device=rr_d.device)
    for b, (lo, hi) in enumerate(slices):
        min_to_blk[:, b] = rr_d[:, lo:hi].min(dim=1).values
        own_blk[lo:hi] = b
    min_to_blk[torch.arange(R, device=rr_d.device), own_blk] = float("inf")
    ext_idx = min(max(0, m - 1), max(0, B_eff - 2))
    s_cons = torch.sort(min_to_blk, dim=1).values[:, ext_idx].detach().cpu().numpy().astype(np.float64)
    med_c = float(np.median(s_cons))
    mad_c = 1.4826 * float(np.median(np.abs(s_cons - med_c)))
    scale_c = max(mad_c, 0.25 * float(np.std(s_cons)), 1e-8)
    thr = max(med_c + float(kappa) * scale_c, float(np.quantile(s_cons, q_floor)))
    keep = s_cons <= thr
    if int(keep.sum()) < 5:
        keep = np.ones(R, dtype=bool)
    return keep


def _build_all_masks(rr_d: torch.Tensor) -> dict[str, torch.Tensor]:
    R = int(rr_d.shape[0])
    dev = rr_d.device
    specs = {
        "aligned_B8_m3": (make_block_slices(R, 8), 3),
        "shift_half_B8_m3": (_slices_from_fracs(R, [0.0, 0.5/8, 1.5/8, 2.5/8, 3.5/8, 4.5/8, 5.5/8, 6.5/8, 1.0]), 3),
        "shift_qtr_B8_m3": (_slices_from_fracs(R, [0.0, 0.75/8, 1.75/8, 2.75/8, 3.75/8, 4.75/8, 5.75/8, 6.75/8, 1.0]), 3),
        "shift_half_B9_m3": (_slices_from_fracs(R, [0.0, 0.5/8, 1.5/8, 2.5/8, 3.5/8, 4.5/8, 5.5/8, 6.5/8, 7.5/8, 1.0]), 3),
        "grid_B6_m2": (make_block_slices(R, 6), 2),
        "grid_B6_m3": (make_block_slices(R, 6), 3),
        "grid_B10_m3": (make_block_slices(R, 10), 3),
        "grid_B10_m4": (make_block_slices(R, 10), 4),
        "grid_B12_m3": (make_block_slices(R, 12), 3),
        "grid_B12_m4": (make_block_slices(R, 12), 4),
    }
    return {
        name: torch.from_numpy(_macro_3b_keep_mask_custom(rr_d, sl, m)).to(dev)
        for name, (sl, m) in specs.items()
    }


def _score_variants(
    zr: np.ndarray,
    ze: np.ndarray,
    L_ev: int,
    device: torch.device,
    mode: str,  # "chord" | "nomm" | "gemm"
    strided_starts: np.ndarray | None = None,
    chunk_q: int = 1024,
) -> dict[str, np.ndarray]:
    R = len(zr)
    N_ev = len(ze)
    zr_g = torch.from_numpy(zr.astype(np.float32)).to(device)

    def pdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if mode == "chord":
            return torch.sqrt(torch.clamp(2.0 * (1.0 - (a @ b.T).clamp(max=1.0)), min=0.0))
        if mode == "nomm":
            return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")
        return torch.cdist(a, b, compute_mode="use_mm_for_euclid_dist_if_necessary")

    with torch.inference_mode():
        rr_d = pdist(zr_g, zr_g)
        masks = _build_all_masks(rr_d)
        del rr_d

        keys = ["dirty_3nn"] + GRID_VARIANTS
        out_w = {k: np.empty(N_ev, dtype=np.float64) for k in keys}
        k3 = min(3, R)
        for s in range(0, N_ev, chunk_q):
            e = min(s + chunk_q, N_ev)
            q = torch.from_numpy(ze[s:e].astype(np.float32)).to(device)
            dj = pdist(q, zr_g)
            out_w["dirty_3nn"][s:e] = torch.topk(dj, k3, largest=False).values.mean(dim=1).cpu().numpy()
            for vname, km in masks.items():
                dm = dj[:, km]
                out_w[vname][s:e] = torch.topk(dm, min(3, dm.shape[1]), largest=False).values.mean(dim=1).cpu().numpy()
        del zr_g

    if strided_starts is None:
        return {k: distribute_patch_scores_to_points(v, WINDOW, L_ev) for k, v in out_w.items()}
    return {k: distribute_strided_scores_to_points(v, strided_starts, WINDOW, L_ev) for k, v in out_w.items()}


def run_worker(backbone: str, sp: str, gpu_id: int, shard_id: int, n_shards: int, eval_procs: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{gpu_id}")
    manifest = json.loads(CLEAN_MANIFEST.read_text())

    # Exact B_EventSplit cohort matching Table 5 (154 U / 113 M)
    es_dir = REPO_ROOT / f"results/leakfree_protoB_event_split/r3_raw/runs/{sp}_seed2027"
    valid_files = {p.stem + ".csv" for p in es_dir.glob("*.json")}
    recs = [r for r in manifest["splits"][sp] if r["file"] in valid_files]
    recs = sorted(recs, key=lambda r: r["length"] * r["channels"], reverse=True)
    my_recs = [r for i, r in enumerate(recs) if i % n_shards == shard_id]

    out_csv = OUT_DIR / f"{backbone}_{sp}_sh{shard_id}.csv"
    done_keys: set[tuple[str, int]] = set()
    rows: list[dict[str, Any]] = []
    if out_csv.exists():
        prev_df = pd.read_csv(out_csv)
        rows = prev_df.to_dict("records")
        done_keys = {(str(r["file"]), int(r["seed"])) for r in rows}

    # Exact cells_spec indices matching run_leakfree_protoB.py & phase2_stream2_r2_chronos2_protoB.py
    cells_spec = [("Clean_0", 0.0, "Clean")]
    for m in MORPHS:
        for r in RATES:
            cells_spec.append((f"{m}_r{int(round(r*100)):02d}", r, m))
    target_cells = [(cidx, cname, rho, morph) for cidx, (cname, rho, morph) in enumerate(cells_spec) if rho == 0.20 and morph in ("M2_LocalOutbreak", "M3_HighFreqRecur")]

    PatchEncoderCls = load_paano_encoder_cls() if backbone == "r1_paano" else None
    c2_model = None
    if backbone == "r2_chronos2":
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained(str(get_chronos2_dir()), device_map=str(device), dtype=torch.bfloat16)
        c2_model = pipe.model.eval()

    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    t0 = time.monotonic()
    print(f"[Task8 {backbone} {sp} sh={shard_id}/{n_shards} GPU {gpu_id}] n_recs={len(my_recs)}", flush=True)
    try:
        for idx_r, rec in enumerate(my_recs, 1):
            fn = rec["file"]
            if all((fn, sd) in done_keys for sd in SEEDS):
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
            donor_segs = [X_te_full[s:e].copy() for (s, e) in evs[:mid_k]]

            L_tr, L_ev = len(X_tr_clean), len(y_ev)
            N_tr, N_ev = L_tr - WINDOW + 1, L_ev - WINDOW + 1
            R = min(2048, N_tr)
            ref_ids = np.linspace(0, N_tr - 1, R, dtype=np.int64)
            period = find_length_rank_official(X_ev[:, 0], rank=1)
            fhash = stable_file_hash(fn)

            # Pre-encode R2 clean bank & eval once per file (seed-invariant!)
            r2_zr_clean, r2_ze, r2_ev_starts = None, None, None
            if backbone == "r2_chronos2":
                r2_ev_starts = np.arange(0, N_ev, EV_STRIDE_R2, dtype=np.int64)
                if len(r2_ev_starts) == 0 or r2_ev_starts[-1] != N_ev - 1:
                    r2_ev_starts = np.append(r2_ev_starts, N_ev - 1)
                r2_zr_clean = encode_chronos2_windows(c2_model, X_tr_clean, ref_ids, device, ch_batch=512)
                r2_ze = encode_chronos2_windows(c2_model, X_ev, r2_ev_starts, device, ch_batch=512)

            for sd in SEEDS:
                if (fn, sd) in done_keys:
                    continue
                eval_jobs = []
                if backbone == "r1_paano":
                    model_c = train_paano_native(X_tr_clean, PatchEncoderCls, seed=sd, device=device)
                    z_ev = encode_windows(model_c, X_ev, None, device)
                    for cidx, _cn, rho, morph in target_cells:
                        rng = np.random.default_rng(sd * 100003 + fhash + cidx * 97)
                        X_tr_d, _y_tr_d = inject_contamination(X_tr_clean, donor_segs, rho, morph, rng)
                        zr_d = encode_windows(model_c, X_tr_d, ref_ids, device)
                        pts = _score_variants(zr_d, z_ev, L_ev, device, mode="chord", chunk_q=1024)
                        for vk, sc_arr in pts.items():
                            eval_jobs.append(((morph, vk), y_ev, sc_arr, period))
                    del model_c, z_ev
                elif backbone == "r2_chronos2":
                    for cidx, _cn, rho, morph in target_cells:
                        rng = np.random.default_rng(sd * 100003 + fhash + cidx * 97)
                        X_tr_d, y_tr_d = inject_contamination(X_tr_clean, donor_segs, rho, morph, rng)
                        zr_d = incremental_encode_dirty_bank(c2_model, device, X_tr_clean, r2_zr_clean, X_tr_d, y_tr_d, ref_ids)
                        pts = _score_variants(zr_d, r2_ze, L_ev, device, mode="gemm", strided_starts=r2_ev_starts, chunk_q=1024)
                        for vk, sc_arr in pts.items():
                            eval_jobs.append(((morph, vk), y_ev, sc_arr, period))
                elif backbone == "r3_raw":
                    D_w = C * WINDOW
                    inv_sqrt_dw = 1.0 / math.sqrt(float(D_w))
                    chunk_q = max(128, min(1024, 32768 // max(1, C)))
                    for cidx, _cn, rho, morph in target_cells:
                        rng = np.random.default_rng(sd * 100003 + fhash + cidx * 97)
                        X_tr_d, _y_tr_d = inject_contamination(X_tr_clean, donor_segs, rho, morph, rng)
                        loc, sc = fit_scaler(X_tr_d, "HighBreakdown")
                        Z_tr_d = ((X_tr_d - loc) / sc).astype(np.float32)
                        Z_ev = ((X_ev - loc) / sc).astype(np.float32)
                        zr_d = flatten_windows_at(Z_tr_d, ref_ids)
                        view_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, WINDOW, axis=0)
                        ze = np.ascontiguousarray(view_ev, dtype=np.float32).reshape(N_ev, D_w) * inv_sqrt_dw
                        pts = _score_variants(zr_d, ze, L_ev, device, mode="nomm", chunk_q=chunk_q)
                        for vk, sc_arr in pts.items():
                            eval_jobs.append(((morph, vk), y_ev, sc_arr, period))
                else:
                    raise ValueError(backbone)

                res_list = list(pool.map(_eval_one, eval_jobs)) if pool else [_eval_one(j) for j in eval_jobs]
                rm = {k: v for k, v in res_list}
                for _, _, _, morph in target_cells:
                    row = {
                        "backbone": backbone, "split": sp, "file": fn,
                        "source_group": rec["source_group"], "seed": sd, "morph": morph,
                        "dirty_3nn_AP": rm[(morph, "dirty_3nn")]["AP"] * 100.0,
                        "dirty_3nn_VUS": rm[(morph, "dirty_3nn")]["VUS_PR"] * 100.0,
                    }
                    for vk in GRID_VARIANTS:
                        row[f"{vk}_AP"] = rm[(morph, vk)]["AP"] * 100.0
                        row[f"{vk}_VUS"] = rm[(morph, vk)]["VUS_PR"] * 100.0
                    rows.append(row)
                done_keys.add((fn, sd))

            if idx_r % 10 == 0 or idx_r == len(my_recs):
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                torch.cuda.empty_cache()
                gc.collect()
                print(f"[Task8 {backbone} {sp} sh={shard_id}] {idx_r}/{len(my_recs)} ({time.monotonic()-t0:.1f}s)", flush=True)
    finally:
        if pool:
            pool.shutdown(wait=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[Task8 WORKER DONE] {out_csv} ({len(rows)} rows)", flush=True)


def summarize() -> None:
    all_csvs = sorted(OUT_DIR.glob("*_sh*.csv"))
    if not all_csvs:
        raise FileNotFoundError(f"No Task 8 shard CSVs found in {OUT_DIR}")
    df = pd.concat([pd.read_csv(p) for p in all_csvs], ignore_index=True)
    df = df.drop_duplicates(["backbone", "split", "file", "seed", "morph"])
    df.to_csv(OUT_DIR / "task8_m3_grid_alignment_all_cells.csv", index=False)

    out: dict[str, Any] = {
        "protocol": "B_EventSplit (rho_nom=20%, M2 & M3, 3 seeds 2027-2029, locked banks & test suffixes)",
        "boundary_handling": (
            "All phase-shifted variants use strictly contiguous chronological slices with ZERO wrap-around "
            "temporal adjacency between start and end of the prefix."
        ),
        "tracks": {},
    }

    for bb in ("r1_paano", "r2_chronos2", "r3_raw"):
        for sp in ("U_Eva", "M_Eva"):
            sub_t = df[(df["backbone"] == bb) & (df["split"] == sp)]
            if sub_t.empty:
                continue
            pf = sub_t.groupby(["file", "source_group", "morph"], as_index=False).mean(numeric_only=True)
            tk = f"{bb}__{sp}"
            out["tracks"][tk] = {
                "n_files": int(pf["file"].nunique()),
                "n_sources": int(pf["source_group"].nunique()),
                "morphs": {},
            }
            for mk in ("M2_LocalOutbreak", "M3_HighFreqRecur"):
                sm = pf[pf["morph"] == mk]
                grps = sm["source_group"].tolist()
                dirty = sm["dirty_3nn_AP"].to_numpy(dtype=np.float64)
                aligned = sm["aligned_B8_m3_AP"].to_numpy(dtype=np.float64)
                m_res: dict[str, Any] = {
                    "dirty_3nn_AP": round(float(dirty.mean()), 2),
                    "variants": {},
                }
                for vk in GRID_VARIANTS:
                    arr = sm[f"{vk}_AP"].to_numpy(dtype=np.float64)
                    m_res["variants"][vk] = {
                        "AP": round(float(arr.mean()), 2),
                        "gain_vs_dirty_AP": cluster_boot_ci_and_p(arr - dirty, grps, n_boot=10000, seed=2027),
                        "diff_vs_aligned_B8_m3_AP": cluster_boot_ci_and_p(arr - aligned, grps, n_boot=10000, seed=2027),
                    }
                out["tracks"][tk]["morphs"][mk] = m_res

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[TASK 8 SUMMARY SAVED] {OUT_JSON}")
    for tk, td in out["tracks"].items():
        print(f"\n=== {tk} (n={td['n_files']}, G={td['n_sources']}) ===")
        for mk in ("M2_LocalOutbreak", "M3_HighFreqRecur"):
            md = td["morphs"][mk]
            print(f"  {mk} (Dirty={md['dirty_3nn_AP']:.2f}):")
            for vk in ("aligned_B8_m3", "shift_half_B8_m3", "shift_qtr_B8_m3", "shift_half_B9_m3", "grid_B6_m2", "grid_B6_m3", "grid_B10_m3", "grid_B10_m4", "grid_B12_m4"):
                v = md["variants"][vk]
                g = v["gain_vs_dirty_AP"]
                da = v["diff_vs_aligned_B8_m3_AP"]
                print(f"    {vk:18s}: gain={g['mean']:+.2f} [{g['ci_lo']:+.2f},{g['ci_hi']:+.2f}] | vs_aligned={da['mean']:+.2f} [{da['ci_lo']:+.2f},{da['ci_hi']:+.2f}]")


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 8 M3 Grid Alignment Sensitivity Control Experiment.")
    ap.add_argument("--mode", choices=["worker", "summarize"], required=True)
    ap.add_argument("--backbone", choices=["r1_paano", "r2_chronos2", "r3_raw"], default="r3_raw")
    ap.add_argument("--split", choices=["U_Eva", "M_Eva"], default="U_Eva")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--eval-procs", type=int, default=4)
    args = ap.parse_args()
    if args.mode == "worker":
        run_worker(args.backbone, args.split, args.gpu, args.shard_id, args.n_shards, args.eval_procs)
    else:
        summarize()


if __name__ == "__main__":
    main()
