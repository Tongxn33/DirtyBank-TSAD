#!/usr/bin/env python3
"""Audit history contamination on the rate sweeps and the common suffix.

Run python -B src/final_exposure.py from the artifact root. Only cached results,
the manifest, NumPy and pandas are needed. See results/final/exposure/README.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from evidence_contrasts import DONORS, MORPHS, SEEDS, SPLITS, TRACKS, complete, summarize
from paths import CLEAN_MANIFEST, RESULTS_DIR

OUT = RESULTS_DIR / "final/exposure"
P2 = RESULTS_DIR / "phase2_experiments"
EVIDENCE = RESULTS_DIR / "evidence"
WINDOW = 96
RATES = (2, 5, 10, 20)
PROTOCOLS = {"ES": "event_split", "CS": "cross_series"}
SIZES = {"ES": {"U": 154, "M": 113}, "CS": {"U": 290, "M": 131}}
SPEC = {"Clean_0": ("Clean", 0), **{
    f"{name}_r{rate:02d}": (name, rate) for name in MORPHS for rate in RATES}}


def load_run(folder, filename, fields):
    path = folder / Path(filename).with_suffix(".json")
    data = json.loads(path.read_bytes())
    for k, v in fields.items():
        if data[k] != v:
            raise ValueError(f"Unexpected {k} in {path}")
    return data["cells"]


def sweep_target(label, split, rec):
    """R1 and R3 log all rates. R2 stores only window exposure in its raw JSON."""
    protocol, file = PROTOCOLS[label], rec["file"]
    common = dict(protocol=protocol, split=split, file=file, source_group=rec["source_group"])
    folder = P2 / "stream2_r2_protoB/runs" / protocol / split
    cells = load_run(folder, file, common)
    r2 = {(c["seed"], c["cell"]): c for c in cells}
    assert len(r2) == len(cells) == len(SPEC) * len(SEEDS)
    base = RESULTS_DIR / f"leakfree_protoB_{protocol}"
    h = rec["nominal_tr_index"]
    n = h - WINDOW + 1
    size = min(2048, n)
    for seed in SEEDS:
        both = []
        for backbone in ("r1_paano", "r3_raw"):
            fields = dict(**common, backbone=backbone, seed=seed, L_tr=h, R=size)
            path = base / backbone / "runs" / f"{split}_seed{seed}"
            both.append(load_run(path, file, fields))
        a, b = both
        assert set(a) == set(b) == set(SPEC)
        for key, (morph, rate) in SPEC.items():
            x, y, z = a[key], b[key], r2[seed, key]
            assert x["morph"] == y["morph"] == z["morph"] == morph
            assert x["rho_target"] == y["rho_target"] == z["rho"] == rate / 100
            assert x["rho_win"] == y["rho_win"] == z["rho_win"]
            assert x["rho_pt"] == y["rho_pt"]
            assert x["n_dirty_in_bank"] == y["n_dirty_in_bank"]
            # Recover integer counts and verify exact denominators.
            points = round(x["rho_pt"] * h)
            wins = round(x["rho_win"] * n)
            affected = x["n_dirty_in_bank"]
            assert points / h == x["rho_pt"] and wins / n == x["rho_win"]
            assert 0 <= points <= h and 0 <= wins <= n
            assert 0 <= affected <= size and 0 <= wins - affected <= n - size
            assert (points == wins == affected == 0) == (rate == 0)
            yield dict(protocol=label, split=split[0], file=file, source=rec["source_group"],
                       seed=seed, morph=morph[:2] if rate else "Clean", nominal_pct=rate,
                       H=h, n_windows=n, bank_size=size, point_n=points,
                       win_n=wins, bank_n=affected, point_pct=100*points/h,
                       win_pct=100*wins/n, bank_pct=100*affected/size,
                       full=int(affected == size))


def sweep():
    manifest = json.loads(CLEAN_MANIFEST.read_bytes())["splits"]
    keep = json.loads((P2 / "pre_stage3_closure/dedup_cross_series_cohorts.json").read_bytes())
    rows = []
    for label, sizes in SIZES.items():
        for side, n in sizes.items():
            sp = side + "_Eva"
            records = {r["file"]: r for r in manifest[sp]}
            if label == "CS":
                names = keep[f"{sp}_keep_{n}"]
                assert len({records[f]["sha256"] for f in names}) == n
            else:
                csv = RESULTS_DIR / "leakfree_protoB_event_split/r1_paano" / f"{sp}_encoder_immunity_r20_allseeds.csv"
                names = pd.read_csv(csv, usecols=["file"]).file.unique()
            assert len(set(names)) == len(names) == n
            for file in sorted(names):
                rows.extend(sweep_target(label, sp, records[file]))
    runs = pd.DataFrame(rows)
    assert len(runs) == 2064 * 13 and not runs.duplicated(
        ["protocol", "split", "file", "seed", "morph", "nominal_pct"]).any()
    return runs


def distributions(runs):
    """One target and seed per workload. Only the display repeats shared clean rows."""
    clean = runs[runs.nominal_pct == 0]
    cell = pd.concat([runs[runs.nominal_pct > 0]] +
                     [clean.assign(morph=m) for m in MORPHS.values()])
    pooled = cell.assign(protocol="pooled", split="both")
    both = pd.concat([cell, pooled], ignore_index=True)
    by_length = both.assign(length=np.where(both.H < WINDOW * 10, "short", "long"))
    panel = pd.concat([by_length, both.assign(length="all")], ignore_index=True)
    keys = ["protocol", "split", "length", "morph", "nominal_pct"]
    result = []
    for group, df in panel.groupby(keys):
        info = dict(zip(keys, group))
        info.update(n=len(df), full_n=df.full.sum(), full_pct=100*df.full.mean())
        for name in ("point", "win", "bank"):
            q = np.percentile(df[name + "_pct"], [0, 25, 50, 75, 100])
            for field, val in zip(("min", "q25", "median", "q75", "max", "iqr"), [*q, q[3]-q[1]]):
                info[f"{name}_{field}"] = val
        result.append(info)
    table = pd.DataFrame(result)
    assert len(table) == 5 * 3 * 3 * 5
    return table


def common_suffix():
    """Flag a file using M3 at 20% across all three seeds. Keep one cohort throughout."""
    history = pd.read_csv(EVIDENCE / "injection_cells.csv").rename(columns={"source_group":"source"})
    history["split"] = history.split.str[0]
    complete(history, SPLITS, morph=MORPHS, donor_mode=DONORS, seed=SEEDS)
    keys = ["split", "file", "seed", "morph"]
    shared = ["source", "history_stop", "eval_start", "eval_stop", "position_seed",
              "n_windows", "bank_size", "point_n", "win_n", "bank_n", "r3_aux_fallback"]
    assert history.groupby(keys)[shared].nunique().eq(1).all().all()
    hist = history.drop_duplicates(keys)[keys+shared].copy()
    assert (hist.history_stop - WINDOW + 1 == hist.n_windows).all()
    assert (hist.bank_size == hist.n_windows.clip(upper=2048)).all()
    hist["full"] = hist.bank_n.eq(hist.bank_size)
    assert (hist.r3_aux_fallback == (hist.n_windows-hist.win_n < 5)).all()
    assert hist.loc[hist.full | hist.r3_aux_fallback.eq(1), "morph"].eq("M3_HighFreqRecur").all()
    m3 = hist[hist.morph == "M3_HighFreqRecur"].copy()
    assert len(m3) == 639
    index = ["split", "file", "source", "history_stop"]
    targets = m3.groupby(index).agg(full_seeds=("full", "sum"),
                                   aux_fallback_seeds=("r3_aux_fallback", "sum"))
    flags = m3.pivot(index=index, columns="seed", values="full").astype(int).add_prefix("full_")
    targets = targets.join(flags).reset_index().rename(columns={"history_stop": "H"})
    targets["retained"] = targets.full_seeds.eq(0).astype(int)
    assert len(targets) == 213 and not targets.isna().any().any()
    sources = targets.groupby(["split", "source"], as_index=False).agg(
        targets=("file", "size"), retained=("retained", "sum"), full_seeds=("full_seeds", "sum"))
    sources["excluded"] = sources.targets - sources.retained
    return targets, sources


def paired(targets):
    """Bootstrap paired Dirty AP gaps before and after the file-level exclusion."""
    a1 = RESULTS_DIR / "stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv"
    scores = pd.read_csv(a1).rename(columns={"source_group": "source"})
    scores["split"] = scores.split.str[0]
    complete(scores, SPLITS, backbone=TRACKS, morph=MORPHS, donor_mode=DONORS, seed=SEEDS)
    joined = scores.merge(targets, on=["split", "file", "source"], how="left", validate="many_to_one")
    assert joined.retained.notna().all() and np.isfinite(joined.dirty20_AP).all()
    rows = []
    for (b, split, m), cell in joined.groupby(["backbone", "split", "morph"]):
        key = dict(track=TRACKS[b], split=split, morph=MORPHS[m])
        obs = cell.pivot(index=["file", "source", "retained", "seed"],
                         columns="donor_mode", values="dirty20_AP").rename(columns=DONORS)
        obs["delta"] = obs.CS - obs.ES
        files = obs.groupby(level=["file", "source", "retained"]).mean()
        for name, frame in (("all", files), ("never_full", files[files.index.get_level_values("retained") == 1])):
            stats = summarize(frame[["delta"]]).loc["delta"]
            rows.append(dict(**key, cohort=name, n=len(frame), sources=int(stats.sources),
                             ES=frame.ES.mean(), CS=frame.CS.mean(), delta=stats["mean"],
                             ci_low=stats.ci_low, ci_high=stats.ci_high))
    result = pd.DataFrame(rows)
    keys = ["track", "split", "morph"]
    full = result[result.cohort == "all"].set_index(keys).sort_index()
    ref = pd.read_csv(EVIDENCE / "paired.csv").query("metric == 'AP'").set_index(keys).sort_index()
    assert full.index.equals(ref.index) and len(result) == 36
    columns = ["n", "sources", "ES", "CS", "delta", "ci_low", "ci_high"]
    np.testing.assert_allclose(full[columns], ref[columns], atol=1e-8, rtol=0)
    return result


def main():
    runs = sweep()
    summary = distributions(runs)
    files, sources = common_suffix()
    effects = paired(files)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in (("sweep_runs", runs), ("sweep_distribution", summary),
                     ("locked_targets", files), ("locked_sources", sources), ("locked_ap", effects)):
        df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10f")
    retained = effects[effects.cohort == "never_full"]
    print(f"Checked {len(runs):,} sweep histories and {len(files)} matched targets. "
          f"Retained {files.retained.sum()} targets. Matched AP gaps after exclusion "
          f"{retained.delta.min():.2f} to {retained.delta.max():.2f} pp "
          f"({(retained.ci_low > 0).sum()}/18 lower limits above zero).")


if __name__ == "__main__":
    main()
