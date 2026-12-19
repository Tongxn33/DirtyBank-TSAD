#!/usr/bin/env python3
"""Reproduce R1 DirtyEnc AP at EventSplit 20%, all files, seeds and morphs.

Set TSBAD_DATA_DIR, PAANO_SRC_DIR and CUDA_VISIBLE_DEVICES as in the main
pipeline. The original EventSplit R1 JSONs, if present, verify the regenerated
injections. No frozen AP enters the model or scores. The first command
rebuilds membership from raw labels and is optional if the cohort is cached.

  python -B src/revision_dirty.py --build-cohort
  python -B src/revision_dirty.py              # training, inference, AP
  python -B src/revision_dirty_stats.py        # summary from cache

Concurrent workers share a queue via advisory locks. Alternatively, run each
of --shard 0 ... N-1 with --shards N to distribute cells statically. Stick to
one sharding scheme per concurrent run. Cache writes are atomic so restarting
skips completed cells. Use --pilot for a deterministic 36-file subset.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from sklearn.metrics import average_precision_score

from macro_defenses import compute_macro_3b_keep_mask, gpu_event_knn_chunk
from paths import CLEAN_MANIFEST, RESULTS_DIR, resolve_csv_path
from run_leakfree_protoB import (
    MORPHS, RATES, WINDOW, distribute_patch_scores_to_points, encode_windows,
    get_event_spans, inject_contamination, load_paano_encoder_cls,
    load_series_csv, score_paano_full_suite, stable_file_hash, train_paano_native,
)

SEEDS = (2027, 2028, 2029)
OUT = RESULTS_DIR / "revision" / "dirty_runs"
BASE = RESULTS_DIR / "leakfree_protoB_event_split" / "r1_paano" / "runs"
COHORT = OUT.parent / "dirty_cohort.csv"
SIZES = {"U_Eva": 154, "M_Eva": 113}


def extra_scores(bank, queries, ref, n_eval, device):
    """Share the fitted encoder with all methods. Add IQR and Event-3NN."""
    import torch
    with torch.inference_mode():
        z = torch.as_tensor(bank, dtype=torch.float32, device=device)
        t = torch.as_tensor(ref, dtype=torch.int64, device=device)

        def chord(x):
            return (2.0 * (1.0 - (x @ z.T).clamp(max=1.0))).clamp(min=0).sqrt()

        keep = compute_macro_3b_keep_mask(chord(z), scale_mode="iqr")
        mask = torch.as_tensor(keep, dtype=torch.bool, device=device)
        scores = np.empty((2, len(queries)), dtype=np.float64)
        for i in range(0, len(queries), 1024):
            q = torch.as_tensor(queries[i:i+1024], dtype=torch.float32, device=device)
            d = chord(q)
            scores[0, i:i+len(q)] = torch.topk(d[:, mask], 3, largest=False).values.mean(1).cpu().numpy()
            events = gpu_event_knn_chunk(d, t, 2 * WINDOW, max_events=3)
            scores[1, i:i+len(q)] = events.mean(1).cpu().numpy()
    return {m: distribute_patch_scores_to_points(s, WINDOW, n_eval) for m, s in
            zip(("p3b_B8_m3_iqr25", "b1_w2_ev3nn"), scores)}


def build_cohort():
    """Independently recover inclusion from raw labels, without saved runs."""
    import pandas as pd

    manifest = json.loads(CLEAN_MANIFEST.read_bytes())["splits"]
    rows = []
    for split, count in SIZES.items():
        files = set()
        for rec in manifest[split]:
            tr = int(rec["nominal_tr_index"])
            if tr < 500:
                continue
            labels = pd.read_csv(resolve_csv_path(rec), usecols=[rec["channels"]])
            y = labels.iloc[:, 0].to_numpy(dtype=np.int64)
            assert len(y) == rec["length"]
            if y[:tr].any() or len(y)-tr < 128:
                continue
            spans = get_event_spans(y[tr:])
            if len(spans) < 2:
                continue
            mid = len(spans) // 2
            start = tr + (spans[mid-1][1] + spans[mid][0]) // 2
            ev = y[start:]
            if len(ev) >= 128 and 0 < ev.sum() < len(ev):
                files.add(rec["file"])
                rows.append((split, rec["file"], rec["sha256"]))
        if len(files) != count:
            raise ValueError(f"Expected {count} {split} files, got {len(files)}")
        for seed in SEEDS:
            frozen = {p.stem+".csv" for p in (BASE / f"{split}_seed{seed}").glob("*.json")}
            if frozen and files != frozen:
                raise ValueError(f"Original cohort mismatch in {split}, seed {seed}")
        print(f"Recovered {len(files)} {split} files from raw labels", flush=True)
    COHORT.parent.mkdir(parents=True, exist_ok=True)
    tmp = COHORT.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("split","file","sha256"))
        writer.writerows(sorted(rows))
    tmp.replace(COHORT)


def targets():
    manifest = json.loads(CLEAN_MANIFEST.read_bytes())["splits"]
    with COHORT.open(newline="") as f:
        cohort = {(r["split"], r["file"], r["sha256"]) for r in csv.DictReader(f)}
    for split, count in SIZES.items():
        recs = [r for r in manifest[split] if (split,r["file"],r["sha256"]) in cohort]
        if len(recs) != count:
            raise ValueError(f"Incomplete {split} EventSplit cohort")
        for rec in recs:
            yield split, rec


def target_queue(pilot=False):
    # Outcome-independent pilot cohort: first filename in every (split, source).
    reps, extra = {}, []
    for split, rec in sorted(targets(), key=lambda obj: (obj[0], obj[1]["file"])):
        key = (split, rec["source_group"])
        if key in reps:
            extra.append((split, rec))
        else:
            reps[key] = (split, rec)
    assert len(reps) == 36
    queue = list(reps.values())
    if not pilot:
        queue += sorted(extra, key=lambda sr: sr[1]["length"]*sr[1]["channels"], reverse=True)
    return queue


def prepare(rec):
    path = resolve_csv_path(rec)
    if hashlib.sha256(path.read_bytes()).hexdigest() != rec["sha256"]:
        raise ValueError(f"Raw CSV hash mismatch for {rec['file']}")
    x, y = load_series_csv(path)
    tr = int(rec["nominal_tr_index"])
    assert not y[:tr].any()
    events = get_event_spans(y[tr:])
    mid = len(events) // 2
    cut = (events[mid-1][1] + events[mid][0]) // 2
    assert events[mid-1][1] <= cut <= events[mid][0]
    donors = [x[tr+a:tr+b].copy() for a,b in events[:mid]]
    n = tr - WINDOW + 1
    ref = np.linspace(0, n-1, min(n,2048), dtype=np.int64)
    return x[:tr], x[tr+cut:], y[tr+cut:], donors, ref


def run_cell(data, model_cls, orig, morph, device):
    clean, ev, y, donors, ref = data
    fn, seed = orig["file"], orig["seed"]
    # The original 13-cell grid assigns 20% to indices 4, 8 and 12.
    idx = 1 + MORPHS.index(morph)*len(RATES) + RATES.index(0.20)
    rng = np.random.default_rng(seed*100003 + stable_file_hash(fn) + idx*97)
    dirty, flags = inject_contamination(clean, donors, 0.20, morph, rng)
    windows = np.lib.stride_tricks.sliding_window_view(flags, WINDOW).max(axis=1) > 0
    n_bad = int(windows[ref].sum())
    if "cells" in orig:
        old = orig["cells"][morph + "_r20"]
        assert (len(ev), len(ref), n_bad) == (orig["L_ev"], orig["R"], old["n_dirty_in_bank"])
        np.testing.assert_allclose([flags.mean(), windows.mean()], [old["rho_pt"],old["rho_win"]])
    model = train_paano_native(dirty, model_cls, seed=seed, device=device)
    q = encode_windows(model, ev, None, device)
    b = encode_windows(model, dirty, ref, device)
    c = encode_windows(model, clean, ref, device)
    scores = score_paano_full_suite(b, c, q, ref, n_bad, len(clean), len(ev), seed, device)
    scores.update(extra_scores(b, q, ref, len(ev), device))
    return {method: 100*average_precision_score(y,s) for method,s in scores.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-cohort", action="store_true", help="Reconstruct EventSplit membership and exit.")
    ap.add_argument("--limit", type=int, help="Stop after this many new file/seed/morph cells.")
    ap.add_argument("--offset", type=int, default=0, help="Rotate target queue for parallel workers.")
    ap.add_argument("--pilot", action="store_true", help="Only the fixed 36-file cohort.")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1, help="Static assignment by file/seed/morph cell.")
    args = ap.parse_args()
    if args.build_cohort:
        build_cohort()
        return
    if not COHORT.exists():
        ap.error("Run --build-cohort once before starting workers")
    if not 0 <= args.shard < args.shards:
        ap.error("Use 0 <= shard < shards")
    import torch
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.20, device)
    model_cls = load_paano_encoder_cls()
    def rotated(items):
        if not items:
            return []
        offset = args.offset % len(items)
        return items[offset:] + items[:offset]

    queue = list(enumerate(target_queue(args.pilot)))
    # Rotate separately so every worker attempts all pilot files first.
    queue = rotated(queue[:36]) + rotated(queue[36:])
    start = time.monotonic()
    done = 0
    print(torch.cuda.get_device_properties(device), flush=True)
    for file_idx, (split, rec) in queue:
        stem = Path(rec["file"]).stem
        folder = OUT / split / stem
        folder.mkdir(parents=True, exist_ok=True)
        # In static mode lock each shard separately. In shared-queue mode
        # keep the original directory lock while reusing CSV data across seeds.
        lock_dir = folder if args.shards == 1 else folder / f"shard_{args.shard}_of_{args.shards}"
        lock_dir.mkdir(exist_ok=True)
        fd = os.open(lock_dir, os.O_RDONLY)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            data = None
            for seed in SEEDS:
                orig = None
                for morph in MORPHS:
                    cell_idx = file_idx*9 + SEEDS.index(seed)*3 + MORPHS.index(morph)
                    if cell_idx % args.shards != args.shard:
                        continue
                    dest = folder / f"{seed}_{morph[:2]}.json"
                    if dest.exists():
                        continue
                    if data is None:
                        data = prepare(rec)
                    if orig is None:
                        path = BASE / f"{split}_seed{seed}" / f"{stem}.json"
                        orig = json.loads(path.read_bytes()) if path.is_file() else dict(file=rec["file"], seed=seed)
                        assert (orig["seed"], orig["file"]) == (seed, rec["file"])
                    t0 = time.monotonic()
                    scores = run_cell(data, model_cls, orig, morph, device)
                    payload = dict(file=rec["file"], seed=seed, split=split, morph=morph, AP=scores)
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_text(json.dumps(payload, allow_nan=False))
                    tmp.replace(dest)
                    done += 1
                    if done < 5 or done % 9 == 0:
                        print(f"{done} new, {split} {stem[:18]} {seed} {morph[:2]} "
                              f"{time.monotonic()-t0:.2f}s, elapsed {time.monotonic()-start:.1f}s", flush=True)
                    if args.limit and done >= args.limit:
                        return
        finally:
            os.close(fd)
    print(f"Worker completed {done} new cells", flush=True)


if __name__ == "__main__":
    main()
