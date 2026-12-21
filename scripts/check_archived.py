#!/usr/bin/env python3
"""Recompute the 18 paired AP gaps and 3b-std reductions from archived scores.

Usage: python3 scripts/check_archived.py   (Python 3.11, standard library only).
For intervals and multiplicity adjustments, run the full offline analysis.
"""
import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1] / "results"
TRACKS = {"r1_paano": "R1", "r2_chronos2": "R2", "r3_raw": "R3"}
MORPHS = ("M1", "M2", "M3")
POOLS = ("EventSplit", "CrossSeries")
SEEDS = ("2027", "2028", "2029")


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def require(test, message):
    if not test:
        raise ValueError(message)


def compare(value, reference, where):
    require(math.isclose(value, float(reference), rel_tol=0, abs_tol=1e-7),
            f"{where}: {value} differs from {reference}")


def main():
    scores = defaultdict(dict)
    for row in read("stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv"):
        pool = row["donor_mode"].split("_")[0]
        if pool not in POOLS:
            continue
        key = TRACKS[row["backbone"]], row["split"][0], row["morph"][:2]
        record = row["file"], row["seed"], pool
        require(record not in scores[key], f"Duplicate score {key}, {record}")
        scores[key][record] = (row["source_group"], float(row["dirty20_AP"]),
                               float(row["m3b_std_AP"]))
    reference = {(r["track"], r["split"], r["morph"], r["metric"]): r
                 for r in read("v6/controls/sensitivity.csv")
                 if r["subset"] == "all" and r["metric"] in ("AP_delta", "reduction")}
    cells = list(product(TRACKS.values(), ("U", "M"), MORPHS))
    require(set(scores) == set(cells) and len(reference) == 36, "Incomplete grid")
    targets = {}
    print("All values in AP percentage points. Gap = Dirty CS minus Dirty ES.")
    print("Cell       Files  Gap     Reduction:  file mean    source mean    omit SVDB")
    gaps = []
    for key in cells:
        track, split, morph = key
        block = scores[key]
        files = sorted({r[0] for r in block})
        require(len(files) == {"U": 129, "M": 84}[split], f"{key}: target count")
        require(files == targets.setdefault(split, files), f"{key}: target set")
        require(len(block) == len(files) * len(SEEDS) * len(POOLS), f"{key}: pair count")
        by_source = defaultdict(list)
        for filename in files:
            rows = [block[filename, seed, pool] for seed in SEEDS for pool in POOLS]
            require(len({r[0] for r in rows}) == 1, f"{filename}: inconsistent source")
            dirty = fmean(cs[1] - es[1] for es, cs in zip(rows[::2], rows[1::2]))
            filtered = fmean(cs[2] - es[2] for es, cs in zip(rows[::2], rows[1::2]))
            by_source[rows[0][0]].append((dirty, dirty - filtered))
        values = []
        for index, metric in enumerate(("AP_delta", "reduction")):
            groups = {s: [v[index] for v in pairs] for s, pairs in by_source.items()}
            avg = fmean(v for group in groups.values() for v in group)
            equal = fmean(fmean(group) for group in groups.values())
            dropped = {s: fmean(v for t, group in groups.items() if t != s for v in group)
                       for s in groups}
            stats = {"avg": avg, "source_mean": equal, "no_SVDB": dropped["SVDB"],
                     "loso_min": min(dropped.values()), "loso_max": max(dropped.values())}
            for name, value in stats.items():
                compare(value, reference[(*key, metric)][name], f"{key} {metric} {name}")
            values.append(stats)
        gap, red = values
        gaps.append(gap["avg"])
        print(f"{track}-{split} {morph} {len(files):6d}  {gap['avg']:5.2f}"
              f" {red['avg']:20.2f} {red['source_mean']:14.2f} {red['no_SVDB']:12.2f}")
    print(f"Verified {len(cells)} cells, {len(targets['U']) + len(targets['M'])} targets, "
          f"AP gap range {min(gaps):.2f} to {max(gaps):.2f} pp.")


if __name__ == "__main__":
    main()
