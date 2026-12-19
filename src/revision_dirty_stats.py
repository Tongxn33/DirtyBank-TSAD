#!/usr/bin/env python3
"""Summarize paired R1 DirtyEnc AP from revision_dirty.py; no GPU required.

Each row compares methods scored by one jointly rerun dirty encoder. Frozen
Table 6 outputs only supply a numerical drift audit when available. The 36-file pilot uses
one lexicographically first filename per source and split; it cannot replace
the full cohort. An incomplete split has no summary or statistical claims.
For a complete split, aggregate paired seeds within files then files within
hashes. Cluster CIs use 10,000 source resamples with seed 2027, nominal
95% percentile intervals in AP percentage points. The in-cohort
traditional opponent is selected once; reselect_CIs repeat that selection in
every bootstrap draw. LOSO and source counts retain the fixed opponent.
All opponent comparisons are descriptive diagnostics.
"""
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

from revision_b import TRAD, source_counts
from revision_dirty import BASE, MORPHS, OUT, SEEDS, target_queue

SCORES = ["dirty_3nn", *TRAD, "b1_w2_ev3nn", "p3a_B10_m4", "p3b_B8_m3_mad25",
          "p3b_B8_m3_iqr25", "oracle_cb", "order_k_known_rho"]
ALIASES = ["Dirty", "OK10", "OK20", "B1_5th", "SelfTrim", "RankMedian", "WkM",
           "SoftPatch_LOF", "B1_3NN", "3a", "3b_std", "3b_iqr", "OrCB", "KnownRho"]
COMMON = ["Dirty", "3a", "3b_std", "OrCB"]
NAMES = dict(zip(SCORES, ALIASES))


def collect():
    rows, progress = [], []
    reps = {(sp,r["file"]) for sp,r in target_queue(pilot=True)}
    for sp, rec in target_queue():
        fn = rec["file"]
        stem = Path(fn).stem
        info = dict(split=sp, file=fn, source_group=rec["source_group"],
                    sha256=rec["sha256"], pilot=(sp,fn) in reps)
        completed = 0
        for seed in SEEDS:
            frozen = BASE / f"{sp}_seed{seed}" / f"{stem}.json"
            old = json.loads(frozen.read_bytes()) if frozen.exists() else None
            for morph in MORPHS:
                path = OUT / sp / stem / f"{seed}_{morph[:2]}.json"
                if not path.exists():
                    continue
                obj = json.loads(path.read_bytes())
                if (obj["file"],obj["seed"],obj["split"],obj["morph"]) != (fn,seed,sp,morph):
                    raise ValueError(f"Inconsistent cache key: {path}")
                if set(obj["AP"]) != set(SCORES):
                    raise ValueError(f"Partial method set: {path}")
                row = {NAMES[k]: v for k,v in obj["AP"].items()}
                if not all(0 <= v <= 100.000001 for v in row.values()):
                    raise ValueError(f"Invalid AP: {path}")
                if old is not None:
                    for k,v in old["encoder_immunity_r20_dirtyEnc"][morph].items():
                        row[NAMES[k]+"_drift"] = row[NAMES[k]] - 100*v["AP"]
                rows.append(dict(**info, seed=seed, morph=morph[:2], **row))
                completed += 1
        progress.append(dict(**info, completed_cells=completed, expected_cells=9))
    return pd.DataFrame(rows), pd.DataFrame(progress)


def analyze(sub, group, summary, contrasts, drift, by_seed):
    for m, part in sub.groupby("morph"):
        per_file = part.groupby(["source_group","sha256","file"],as_index=False).mean(numeric_only=True)
        hashes = per_file.groupby(["source_group","sha256"],as_index=False).mean(numeric_only=True)
        if len(hashes) != per_file.sha256.nunique():
            raise ValueError("Ambiguous source for SHA")
        for weight,df in (("file",per_file),("sha256",hashes)):
            g = df.groupby("source_group")[ALIASES]
            sizes = g.size().to_numpy()
            agg = g.sum().to_numpy()
            draws = source_counts(len(sizes))
            boot = (draws @ agg) / (draws @ sizes)[:,None]
            means = df[ALIASES].mean().to_numpy()
            # Exclude diagnostic oracles and the three macro variants from opponents.
            trad7 = int(np.argmax(means[1:8])) + 1
            trad8 = int(np.argmax(means[1:9])) + 1
            best = int(np.argmax(means[:12]))
            meta = dict(**group, morph=m, weighting=weight, n_files=len(per_file),
                        n_units=len(df), n_sources=len(sizes))
            summary.append(dict(**meta, **dict(zip(ALIASES,means)),
                                best_table5_trad=ALIASES[trad7], best_expanded_trad=ALIASES[trad8],
                                best_unsupervised=ALIASES[best]))
            replicas = part.groupby(["seed",weight])[ALIASES].mean().groupby("seed").mean()
            assert tuple(replicas.index) == SEEDS
            np.testing.assert_allclose(replicas.mean(), means, atol=1e-9, rtol=0)
            for seed, values in replicas.iterrows():
                by_seed.append(dict(**meta, seed=seed, **values.to_dict(),
                                    fixed_table5_trad=ALIASES[trad7],
                                    fixed_expanded_trad=ALIASES[trad8]))
            refs = [("Dirty",0),("Table5_trad",trad7),("expanded_trad",trad8)]
            pairs = [(i,tag,j) for tag,j in refs for i in (9,10,11)]
            pairs.extend([(10,"3b_iqr",11), (10,"3a",9)])
            for i, tag, j in pairs:
                delta = boot[:,i] - boot[:,j]
                lo, hi = np.percentile(delta,[2.5,97.5])
                rlo, rhi = lo, hi
                if tag in ("Table5_trad", "expanded_trad"):
                    choices = boot[:,1:8 if tag=="Table5_trad" else 9]
                    rlo, rhi = np.percentile(boot[:,i]-choices.max(axis=1),[2.5,97.5])
                src = agg[:,i] - agg[:,j]
                loso = (src.sum() - src) / (sizes.sum() - sizes)
                contrasts.append(dict(**meta, method=ALIASES[i], ref=tag, opponent=ALIASES[j],
                                      delta=means[i]-means[j], ci_lo=lo, ci_hi=hi,
                                      reselect_lo=rlo, reselect_hi=rhi,
                                      positive_sources=int((src>0).sum()),
                                      loso_min=loso.min(), loso_max=loso.max()))
            for method in COMMON:
                col = method + "_drift"
                if col not in part or part[col].isna().any():
                    continue
                drift.append(dict(**meta, method=method, drift_AP=df[col].mean(),
                                  unit_mean_abs_AP=df[col].abs().mean(),
                                  unit_max_abs_AP=df[col].abs().max(),
                                  cell_max_abs_AP=part[col].abs().max()))


def write(name, df):
    path = OUT.parent / f"dirty_{name}.csv"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    df.to_csv(tmp,index=False,float_format="%.10g")
    tmp.replace(path)


def main():
    raw, progress = collect()
    write("progress",progress)
    summary, contrasts, drift, by_seed = [], [], [], []
    if len(raw):
        write("cells",raw)
    for panel in ("pilot","full"):
        sample = progress[progress.pilot] if panel == "pilot" else progress
        for sp, files in sample.groupby("split"):
            done = files.completed_cells.sum()
            expected = files.expected_cells.sum()
            print(f"{panel} {sp} {done}/{expected} cells")
            if done != expected:
                continue
            sub = raw[(raw.split == sp) & raw.file.isin(files.file)]
            if sub.duplicated(["file","seed","morph"]).any() or len(sub) != expected:
                raise ValueError(f"Invalid paired panel {panel}, {sp}")
            analyze(sub, dict(panel=panel,split=sp), summary, contrasts, drift, by_seed)
    if summary:
        write("means",pd.DataFrame(summary))
        write("contrasts",pd.DataFrame(contrasts))
        write("by_seed",pd.DataFrame(by_seed))
        if drift:
            write("drift",pd.DataFrame(drift))
        print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
