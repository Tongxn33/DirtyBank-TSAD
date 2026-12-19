#!/usr/bin/env python3
"""
Task 3B: Lightweight Zero-Learning Public Backbone R3 (Raw High-Breakdown Robust Sliding Windows, W=96)
on Official Clean Prefix Controlled Contamination Sweep [0:tr] -> [tr:T] (U_Eva 315 + M_Eva 160).

Evaluates all 13 contamination cells (0% Clean + {2,5,10,20}% x {M1, M2, M3}) across all 14 memory-bank
baselines using strictly official upstream TSB-AD VUS-PR (TSB_AD.evaluation.basic_metrics.generate_curve).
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
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T3B_OUT = ROOT / "results" / "task3_r3_protoB"
CLEAN_MANIFEST = ROOT / "data" / "CLEAN_MANIFEST.json"
PYTHON_BIN = sys.executable

sys.path.insert(0, str(ROOT / "src"))
from paths import resolve_csv_path  # noqa: E402
from tsbad_eval import evaluate_score_official_tsbad, find_length_rank_official  # noqa: E402
from task2_b2_paano_complete import (  # noqa: E402
    MORPHS,
    RATES,
    WINDOW,
    extract_anomaly_segments,
    inject_contamination,
    stable_file_hash,
)
from task3_r3_protoA_and_scalers import fit_scaler, score_r3_full_suite  # noqa: E402


def _eval_one(args):
    key, y_ev, sc, period = args
    return key, evaluate_score_official_tsbad(y_ev, sc, period, thre=250)


def run_worker_shard(split_key: str, seed: int, shard_id: int, num_shards: int, gpu_id: int, eval_procs: int) -> None:
    import torch
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    records = sorted(manifest["splits"][split_key], key=lambda r: r["length"] * r["channels"], reverse=True)
    my_records = records

    case_root = T3B_OUT / "runs" / f"{split_key}_seed{seed}"
    case_root.mkdir(parents=True, exist_ok=True)
    lock_root = T3B_OUT / "locks" / f"{split_key}_seed{seed}"
    lock_root.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=eval_procs) if eval_procs > 1 else None
    try:
        for i, rec in enumerate(my_records, 1):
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
            df = pd.read_csv(resolve_csv_path(rec))
            raw = df.iloc[:, :-1].to_numpy(dtype=np.float64)
            if raw.ndim == 1:
                raw = raw[:, None]
            if not np.isfinite(raw).all():
                raw = pd.DataFrame(raw).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
            labels = df.iloc[:, -1].to_numpy(dtype=np.int64)
            T, C = raw.shape
            tr = int(rec["nominal_tr_index"])
            X_tr_clean, y_tr_clean = raw[:tr], labels[:tr]
            X_ev, y_ev = raw[tr:T], labels[tr:T]
            L_tr, L_ev = len(y_tr_clean), len(y_ev)

            if tr < 500 or L_ev < 128 or int(y_tr_clean.sum()) != 0 or int(y_ev.sum()) == 0 or int(y_ev.sum()) == L_ev:
                continue
            anom_segs = extract_anomaly_segments(X_ev, y_ev)
            if not anom_segs:
                continue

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
            for cidx, (cname, rho, morph) in enumerate(cells_spec):
                rng = np.random.default_rng(seed * 100003 + fhash + cidx * 97)
                X_tr_d, y_tr_d = inject_contamination(X_tr_clean, anom_segs, rho, morph, rng)
                win_dirty = np.lib.stride_tricks.sliding_window_view(y_tr_d, WINDOW).max(axis=1) > 0
                n_dirty_in_bank = int(win_dirty[ref_ids].sum())
                edges8 = np.linspace(0, N_tr, 9, dtype=np.int64)
                n_dirty_blocks = int(sum(1 for b in range(8) if np.any(win_dirty[edges8[b]:edges8[b + 1]])))
                cell_meta[cname] = {
                    "rho_target": rho, "morph": morph,
                    "rho_pt": float(y_tr_d.mean()), "rho_win": float(win_dirty.mean()),
                    "n_dirty_in_bank": n_dirty_in_bank, "n_dirty_blocks": n_dirty_blocks,
                }

                # Fit HighBreakdown robust scaler strictly on X_tr_d
                loc, sc = fit_scaler(X_tr_d, "HighBreakdown")
                Z_tr_d = (X_tr_d - loc) / sc
                Z_tr_c = (X_tr_clean - loc) / sc
                Z_ev = (X_ev - loc) / sc

                # Score dirty bank & clean bank (under same scaler)
                pts = score_r3_full_suite(Z_tr_d, Z_ev, ref_ids, ref_ids, n_dirty_in_bank, L_tr, L_ev, device, seed=seed)
                # Replace oracle_cb with true clean bank Z_tr_c under same scaler
                if rho > 0.0:
                    pts_c = score_r3_full_suite_clean_only(Z_tr_c, Z_ev, ref_ids, L_ev, device)
                    pts["oracle_cb"] = pts_c
                for mk, sc_arr in pts.items():
                    eval_jobs.append(((cname, mk), y_ev, sc_arr, period))

            torch.cuda.empty_cache()
            results = list(pool.map(_eval_one, eval_jobs)) if pool else [_eval_one(j) for j in eval_jobs]
            cells_out = {cn: {**cm, "metrics": {}} for cn, cm in cell_meta.items()}
            for (cname, mk), mv in results:
                cells_out[cname]["metrics"][mk] = mv

            payload = {
                "file": fn, "split": split_key, "seed": seed, "source_group": rec["source_group"],
                "L_tr": L_tr, "L_ev": L_ev, "C": C, "R": R,
                "elapsed_sec": round(time.monotonic() - t0, 2),
                "cells": cells_out,
            }
            tmp = done_file.with_suffix(".tmp.json")
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.replace(done_file)
            if i % 10 == 0 or i == len(my_records):
                print(f"[T3B {split_key} s={seed} sh={shard_id}] {i}/{len(my_records)} {fn} ({payload['elapsed_sec']:.1f}s)", flush=True)
            gc.collect()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


def score_r3_full_suite_clean_only(Z_tr_c: np.ndarray, Z_ev: np.ndarray, ref_ids: np.ndarray, L_ev: int, device) -> np.ndarray:
    import math, torch
    from task3_r3_protoA_and_scalers import flatten_windows_at
    from tsbad_eval import distribute_patch_scores_to_points
    C = Z_tr_c.shape[1]
    N_ev = L_ev - WINDOW + 1
    D_w = C * WINDOW
    inv_s = 1.0 / math.sqrt(float(D_w))
    bc_g = torch.from_numpy(flatten_windows_at(Z_tr_c, ref_ids)).to(device=device, dtype=torch.float32)
    k3_c = min(3, len(ref_ids))
    out = np.empty(N_ev, dtype=np.float64)
    view_ev = np.lib.stride_tricks.sliding_window_view(Z_ev, WINDOW, axis=0)
    chunk = max(128, min(1024, 32768 // max(1, C)))
    with torch.inference_mode():
        for s in range(0, N_ev, chunk):
            e = min(s + chunk, N_ev)
            q_np = np.ascontiguousarray(view_ev[s:e], dtype=np.float32).reshape(e - s, D_w) * inv_s
            q_g = torch.from_numpy(q_np).to(device=device, dtype=torch.float32)
            dc = torch.cdist(q_g, bc_g, compute_mode="donot_use_mm_for_euclid_dist")
            out[s:e] = torch.topk(dc, k3_c, largest=False).values.mean(dim=1).cpu().numpy()
    del bc_g
    return distribute_patch_scores_to_points(out, WINDOW, L_ev)


def summarize_t3b(seeds: list[int]) -> None:
    RATES_PCT = [0, 2, 5, 10, 20]
    MORPH_TITLES = [
        ("M1_SingleLong", "Morphology I: Single Long Burst"),
        ("M2_LocalOutbreak", "Morphology II: Local Outbreak (1–2 Blocks)"),
        ("M3_HighFreqRecur", "Morphology III: High-Freq Recurrence (8 Blocks)"),
    ]
    METHODS = [
        ("dirty_3nn", "Dirty 3-NN"),
        ("order_k10", "Order-k 10%"),
        ("order_k20", "Order-k 20%"),
        ("b1_w2_ev5th", "B1 Event-5th (±2W)"),
        ("b1_selftrim_w2_10", "B1-SelfTrim 10%"),
        ("b2_rank_median", "B2 Rank-Med"),
        ("norma_feat", "NormA (VLDB'21)"),
        ("softpatch_excl_lof", "SoftPatch-LOF"),
        ("p3a_B10_m4", "**Macro 3a (B10_m4)**"),
        ("p3a_B10_m34", "**Macro 3a (B10_m34)**"),
        ("p3b_B8_m3_mad25", "**Macro 3b (mad25)**"),
        ("p3b_B8_m3_trim20", "**Macro 3b (trim20)**"),
        ("oracle_exact_rhok_m3", "ExactRhoK"),
        ("oracle_cb", "Oracle Clean Bank"),
    ]
    summary = {}
    md = [
        "# 任务 3B · 底座 R3（原始高崩溃点稳健滑窗，零学习）官方 `[0:tr] -> [tr:T]` 可控污染扫描报告\n",
        f"- **协议**：严格在官方干净前缀 `[0:tr]` 上注入同故障家族污染并在官方测试集 `[tr:T]` 评测（种子：`{seeds}`），100% 采用官方上游 `TSB-AD` VUS-PR 实现。\n",
    ]
    for sp in ("U_Eva", "M_Eva"):
        rows = []
        for seed in seeds:
            rdir = T3B_OUT / "runs" / f"{sp}_seed{seed}"
            if not rdir.exists():
                continue
            for p in sorted(rdir.glob("*.json")):
                d = json.loads(p.read_text())
                for cn, cv in d["cells"].items():
                    row = {
                        "file": d["file"], "seed": seed, "source_group": d["source_group"],
                        "cell": cn, "morph": cv["morph"], "rho_pct": int(round(cv["rho_target"] * 100)),
                        "rho_pt": cv["rho_pt"], "rho_win": cv["rho_win"], "n_dirty_blocks": cv["n_dirty_blocks"],
                    }
                    for mk, mv in cv["metrics"].items():
                        row[f"{mk}_AP"] = mv["AP"] * 100.0
                        row[f"{mk}_VUS"] = mv["VUS_PR"] * 100.0
                    rows.append(row)
        df = pd.DataFrame(rows)
        num_c = [c for c in df.columns if c.endswith("_AP") or c.endswith("_VUS") or c in ("rho_pt", "rho_win", "n_dirty_blocks")]
        df_m = df.groupby(["file", "source_group", "cell", "morph", "rho_pct"], as_index=False)[num_c].mean()
        df_m.to_csv(T3B_OUT / f"{sp}_r3_protoB_mean.csv", index=False)
        n_files = int(df_m["file"].nunique())
        summary[sp] = {"n_files": n_files, "morphs": {}}
        md.append(f"## {sp} · R3 原始稳健滑窗 `[0:tr] -> [tr:T]` (`n={n_files}`, `AP / VUS-PR`, `pp`)\n")
        for mkey, mtitle in MORPH_TITLES:
            md.append(f"### {sp} · {mtitle}\n")
            md.append("| 方法 | `0% (Clean)` | `2%` | `5%` | `10%` | `20%` | `Δ(20% − 0%)` |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            summary[sp]["morphs"][mkey] = {}
            for mk, ml in METHODS:
                aps, vuss = [], []
                for rp in RATES_PCT:
                    sub = df_m[df_m["cell"] == "Clean_0"] if rp == 0 else df_m[(df_m["morph"] == mkey) & (df_m["rho_pct"] == rp)]
                    aps.append(float(sub[f"{mk}_AP"].mean()))
                    vuss.append(float(sub[f"{mk}_VUS"].mean()))
                summary[sp]["morphs"][mkey][mk] = {"AP": aps, "VUS": vuss}
                md.append(f"| {ml} | " + " | ".join(f"`{a:.2f} / {v:.2f}`" for a, v in zip(aps, vuss)) + f" | `{aps[-1]-aps[0]:+.2f} / {vuss[-1]-vuss[0]:+.2f}` |")
            md.append("")
    (T3B_OUT / "r3_protoB_summary.json").write_text(json.dumps(summary, indent=2))
    (T3B_OUT / "R3_PROTOB_CONTROLLED_REPORT.md").write_text("\n".join(md))
    print(f"[TASK 3B WRITTEN] {T3B_OUT / 'R3_PROTOB_CONTROLLED_REPORT.md'}")


def launch(splits: list[str], seeds: list[int], gpus: list[int], workers_per_gpu: int, eval_procs: int) -> None:
    log_dir = ROOT / "logs" / "task3_protoB"
    log_dir.mkdir(parents=True, exist_ok=True)
    num_shards = len(gpus) * workers_per_gpu
    for seed in seeds:
        for sp in splits:
            lk_dir = T3B_OUT / "locks" / f"{sp}_seed{seed}"
            if lk_dir.exists():
                for lf_p in lk_dir.glob("*.lock"):
                    lf_p.unlink(missing_ok=True)
            t0 = time.monotonic()
            print(f"=== Task 3B R3 ProtoB: {sp} seed={seed} ({num_shards} workers x {eval_procs} CPU eval) ===", flush=True)
            procs = []
            for s_idx in range(num_shards):
                gpu_id = gpus[s_idx % len(gpus)]
                lf = open(log_dir / f"{sp}_s{seed}_sh{s_idx}_gpu{gpu_id}.log", "w")
                cmd = [
                    PYTHON_BIN, __file__,
                    "--mode", "worker",
                    "--split", sp,
                    "--seed", str(seed),
                    "--shard-id", str(s_idx),
                    "--num-shards", str(num_shards),
                    "--gpu", str(gpu_id),
                    "--eval-procs", str(eval_procs),
                ]
                procs.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT), lf, s_idx))
            for p, lf, s_idx in procs:
                rc = p.wait()
                lf.close()
                if rc != 0:
                    raise RuntimeError(f"Worker failed: split={sp} seed={seed} shard={s_idx} rc={rc}")
            print(f"=== Completed Task 3B {sp} seed={seed} in {time.monotonic() - t0:.1f}s ===", flush=True)
    summarize_t3b(seeds)
    print("TASK3B_ALL_DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["launch", "worker", "summarize"], required=True)
    ap.add_argument("--splits", default="U_Eva,M_Eva")
    ap.add_argument("--seeds", default="2027")
    ap.add_argument("--gpus", default="6,6,1,3")
    ap.add_argument("--workers-per-gpu", type=int, default=4)
    ap.add_argument("--eval-procs", type=int, default=4)
    ap.add_argument("--split", default="U_Eva")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=6)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.mode == "launch":
        launch(
            [s.strip() for s in args.splits.split(",") if s.strip()],
            seeds,
            [int(g) for g in args.gpus.split(",") if g.strip()],
            args.workers_per_gpu,
            args.eval_procs,
        )
    elif args.mode == "summarize":
        summarize_t3b(seeds)
    else:
        run_worker_shard(args.split, args.seed, args.shard_id, args.num_shards, args.gpu, args.eval_procs)


if __name__ == "__main__":
    main()
