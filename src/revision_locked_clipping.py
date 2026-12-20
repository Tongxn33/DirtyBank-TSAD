"""Reconstruct the target-level clipping flags used by the locked-suffix audit.

Run once with raw TSB-AD files and TSBAD_DATA_DIR set. The saved flags let
revision_locked.py reproduce the source breakdown without a raw-data install.
"""
import hashlib
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from paths import CLEAN_MANIFEST, RESULTS_DIR, resolve_csv_path
from stage4_exp_A1_leakage_isolation import (
    DONOR_MODES, MORPHS, SEEDS, fit_scaler, get_event_spans, inject_with_locked_schedule,
    load_series_csv, sample_burst_schedule, stable_file_hash,
)


def replay(split, records, targets):
    # Preserve the original manifest order and one copy per eligible byte hash.
    pool = defaultdict(list)
    seen = set()
    for rec in records:
        tr = int(rec["nominal_tr_index"])
        digest = rec["sha256"]
        if tr < 500 or digest in seen:
            continue
        path = resolve_csv_path(rec)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Raw source changed: {rec['file']}")
        raw, y = load_series_csv(path)
        yy = y[tr:]
        if y[:tr].any() or len(yy) < 128 or not 0 < yy.sum() < len(yy):
            continue
        mu, scale = fit_scaler(raw[:tr], "HighBreakdown")
        waves = [(raw[tr+a:tr+b] - mu) / scale for a, b in get_event_spans(yy)]
        pool[rec["source_group"], int(rec["channels"])].append((digest, waves))
        seen.add(digest)
    cs = DONOR_MODES.index("CrossSeries_Dedup_SameSuffix")
    for rec in records:
        fn = rec["file"]
        if fn not in targets:
            continue
        raw, _ = load_series_csv(resolve_csv_path(rec))
        x = raw[:int(rec["nominal_tr_index"])]
        mu, scale = fit_scaler(x, "HighBreakdown")
        peers = pool[rec["source_group"], int(rec["channels"])]
        waves = [seg for sha, segs in peers if sha != rec["sha256"] for seg in segs]
        if not waves:
            raise ValueError(f"No usable peers for {fn}")
        direct = [mu + w * scale for w in waves]
        clipped = [mu + np.clip(w, -50., 50.) * scale for w in waves]
        n_changed = 0
        for sd in SEEDS:
            for idx, morph in enumerate(MORPHS):
                base = sd * 100003 + stable_file_hash(fn) + idx * 97
                slots = sample_burst_schedule(len(x), .2, morph, np.random.default_rng(base + 11))
                def inject(donors):
                    return inject_with_locked_schedule(x, donors, slots, np.random.default_rng(base + 700 + cs))
                a, mask = inject(direct)
                b, _ = inject(clipped)
                n_changed += int(np.any(np.abs(a - b)[mask > 0] > 1e-10))
        yield dict(split=split, file=fn, cells_changed=n_changed, ever_clipped=int(n_changed > 0))


def main():
    manifest = json.loads(CLEAN_MANIFEST.read_text())["splits"]
    locked = pd.read_csv(RESULTS_DIR / "stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv")
    rows = []
    for split, df in locked.groupby("split"):
        rows.extend(replay(split, manifest[split], set(df.file)))
    flags = pd.DataFrame(rows).sort_values(["split", "file"])
    out = RESULTS_DIR / "revision"
    out.mkdir(exist_ok=True)
    print(flags.groupby("split").agg({"ever_clipped":"sum", "cells_changed":"sum", "file":"size"}))
    flags.to_csv(out / "locked_clipping.csv", index=False)


if __name__ == "__main__":
    main()
