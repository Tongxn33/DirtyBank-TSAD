#!/usr/bin/env python3
"""Check the paired estimates in Figure 1, Table 2(a) and the M1 control.

Use the standard library only. Run bash run.sh verify in the release archive
to regenerate the intervals and multiplicity adjustments from run records.
"""
from collections import defaultdict
from csv import DictReader
from itertools import product
from math import isclose
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
RUNS = ROOT / "recorded" / "results" / "revision2"
SEEDS = ("2027", "2028", "2029")
SPLITS = {"U": (129, 15), "M": (84, 10)}
CELLS = list(product(("R1", "R2", "R3"), SPLITS, ("M1", "M2", "M3"), ("5", "20")))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from DictReader(stream)


def require(test, message):
    if not test:
        raise ValueError(message)


def check(value, reference, where):
    require(isclose(value, float(reference), rel_tol=0, abs_tol=1e-7),
            f"{where} computed {value}, expected {reference}")


def cell(row):
    return row["track"], row["split"], row["morph"], row["rate"]


def paired():
    estimates = list(rows(TABLES / "primary_cells.csv"))
    reference = {cell(r): r for r in estimates}
    require(len(estimates) == len(CELLS) and set(reference) == set(CELLS), "Unexpected grid")
    scores = defaultdict(dict)
    for r in rows(RUNS / "B_seeds.csv"):
        if r["arm"] not in ("ES", "CS"):
            continue
        key = r["file"], r["seed"], r["arm"]
        group = scores[cell(r)]
        require(key not in group, f"Duplicate score for {cell(r)} {key}")
        group[key] = r["source"], float(r["dirty"]), float(r["std"])
    require(set(scores) == set(CELLS), "Incomplete paired measurements")

    targets, gaps = {}, {}
    for key in CELLS:
        _, split, _, _ = key
        files, sources = SPLITS[split]
        block = scores[key]
        names = {name for name, _, _ in block}
        require(len(names) == files and len(block) == files * len(SEEDS) * 2,
                f"Incorrect file or seed count in {key}")
        by_source = defaultdict(list)
        mapping = {}
        for name in sorted(names):
            obs = [block[name, seed, arm] for seed in SEEDS for arm in ("ES", "CS")]
            source = obs[0][0]
            require(all(v[0] == source for v in obs), f"Inconsistent source for {name}")
            mapping[name] = source
            dirty, filtered = (fmean(cs[j] - es[j] for es, cs in zip(obs[::2], obs[1::2]))
                               for j in (1, 2))
            by_source[source].append((dirty, dirty - filtered))
        require(mapping == targets.setdefault(split, mapping), f"Target set changed in {key}")
        require(len(by_source) == sources, f"Unexpected source count in {key}")
        for j, metric in enumerate(("gap", "reduction")):
            groups = {s: [pair[j] for pair in values] for s, values in by_source.items()}
            avg = fmean(x for group in groups.values() for x in group)
            equal = fmean(fmean(group) for group in groups.values())
            omit = [fmean(x for s, group in groups.items() if s != ignored for x in group)
                    for ignored in groups]
            for field, value in (("file_" + metric, avg), ("source_" + metric, equal),
                                 ("file_" + metric + "_loso_min", min(omit)),
                                 ("file_" + metric + "_loso_max", max(omit))):
                check(value, reference[key][field], (key, field))
            if j == 0:
                gaps[key] = avg

    print("CS minus ES AP (pp) | Dirty, equal file weights")
    print("Cell           5%     20%   3b-std gap reduction at 20% (file / source)")
    for key in CELLS:
        t, split, morph, rate = key
        if rate == "20":
            r = reference[key]
            print(f"{t}-{split} {morph}  {gaps[t, split, morph, '5']:7.2f} {gaps[key]:7.2f}"
                  f"   {float(r['file_reduction']):+.2f} / {float(r['source_reduction']):+.2f}")
    for rate in ("5", "20"):
        values = [v for k, v in gaps.items() if k[3] == rate]
        print(f"{rate}%: {len(values)} gaps, {min(values):.2f} to {max(values):.2f} pp")
    return targets


def waveform(targets):
    effects = [r for r in rows(TABLES / "M1_effects.csv")
               if r["subset"] == "all" and r["weight"] == "file"]
    records = list(rows(TABLES / "M1_seeds.csv"))
    obs = {(r["split"], r["file"], r["seed"]): r for r in records}
    keys = {(s, name, seed) for s, files in targets.items() for name in files for seed in SEEDS}
    require(len(records) == len(keys) and set(obs) == keys, "Unexpected M1 file/seed grid")
    for split, files in targets.items():
        values = []
        for arm in ("original", "matched", "rms"):
            matches = [r for r in effects if r["split"] == split and r["contrast"] == arm + "_gap"]
            require(len(matches) == 1, f"Missing or duplicate M1 reference for {split} {arm}")
            def gap(name, seed):
                r = obs[split, name, seed]
                return float(r[arm + "_CS"]) - float(r[arm + "_ES"])
            avg = fmean(fmean(gap(name, seed) for seed in SEEDS) for name in files)
            check(avg, matches[0]["mean"], (split, arm))
            values.append(f"{avg:.2f}")
        print(f"M1 {split}, original / matched / RMS (pp): " + " / ".join(values))


if __name__ == "__main__":
    cohorts = paired()
    waveform(cohorts)
    print("Verified 213 targets, 36 paired cells and 6 M1 means.")
