"""Verify Figure 1 against the paired experiment. Uses only NumPy and the standard library."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAIRED = ROOT / "results" / "final" / "paired"
TRACE = ROOT / "results" / "evidence"
SPLITS = {"U": ("Univariate", 129, 15), "M": ("Multivariate", 84, 10)}
TRACKS = {"R1": "PaAno", "R2": "Chronos-2", "R3": "Raw"}
MORPHS = ("M1", "M2", "M3")
LIMIT = (-2., 21.)
KEYS = {(s, t, m) for s in SPLITS for t in TRACKS for m in MORPHS}
TARGET = "283_NEK_id_7_WebService_tr_500_1st_777.csv"
EXAMPLE_SHA256 = "9b48de3c1bc490d1b22e1b3110ddd67fd5724c32d580b7f531a26856f2b4e2f6"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def key(row):
    return row["split"], row["track"], row["morph"]


def estimates():
    """Recompute source-weighted sums with the file denominator in every draw."""
    tests = {}
    for r in records(PAIRED / "inference.csv"):
        if r["metric"] != "AP":
            continue
        k = key(r)
        require(k in KEYS and k not in tests, f"Invalid or repeated cell {k}")
        require((int(r["n"]), int(r["sources"])) == SPLITS[k[0]][1:], f"Cohort mismatch in {k}")
        tests[k] = r
    require(set(tests) == KEYS, f"Missing AP cells {KEYS - set(tests)}")
    grouped = {k: {} for k in tests}
    for r in records(PAIRED / "sources.csv"):
        k, name = key(r), r["source"]
        require(k in KEYS and name and name not in grouped[k], f"Invalid source {k}, {name}")
        grouped[k][name] = r

    cohorts, cells = {}, {}
    for k, test in tests.items():
        split = k[0]
        rows = [grouped[k][name] for name in sorted(grouped[k])]
        counts = {r["source"]: int(r["n"]) for r in rows}
        n = np.asarray(list(counts.values()))
        require((n.sum(), len(n)) == SPLITS[split][1:] and (n > 0).all(), f"Source counts in {k}")
        require(cohorts.setdefault(split, counts) == counts, f"Changing sources in {k}")
        scores = np.asarray([[float(r["AP_" + c]) for c in ("ES", "CS", "delta")] for r in rows])
        require(np.isfinite(scores).all(), f"Nonfinite source scores in {k}")
        np.testing.assert_allclose(scores[:, 1] - scores[:, 0], scores[:, 2], atol=3e-11, rtol=0)
        published = [float(test[c]) for c in ("ES", "CS", "delta")]
        np.testing.assert_allclose(np.average(scores, weights=n, axis=0), published, atol=5e-10, rtol=0)
        d, lo, hi = published[2], float(test["ci_low"]), float(test["ci_high"])
        require(LIMIT[0] < lo <= d <= hi < LIMIT[1], f"Interval outside the figure in {k}")
        cells[k] = d, lo, hi

        # Reuse identical draws over all nine settings within a split.
        draw = np.random.default_rng(2027).integers(len(n), size=(10_000, len(n)))
        boot = (n * scores[:, 2])[draw].sum(1) / n[draw].sum(1)
        np.testing.assert_allclose(np.percentile(boot, [2.5, 97.5]), [lo, hi], atol=5e-10, rtol=0)
    print("Verified 18 AP contrasts, 36 interval endpoints and 225 source rows.")
    return cells


def example():
    """Check the distributed waveform and replay the three logged splices."""
    payload = (HERE / "example.json").read_bytes()
    require(hashlib.sha256(payload).hexdigest() == EXAMPLE_SHA256, "Changed example.json")
    e = json.loads(payload)
    require((e["target"], e["seed"], e["history"], e["cutoff"], e["last"], e["slot"])
            == (TARGET, 2027, 500, 886, 1073, [214, 314]), "Unexpected NEK example")
    a, b = e["slot"]
    raw = np.asarray(e["wave"]["Clean"])
    require(raw.shape == (500,) and np.isfinite(raw).all(), "Invalid original prefix")
    tail = np.asarray(e["tail"])
    require(tail.shape == (e["last"] - e["history"],) and np.isfinite(tail).all(),
            "Invalid continuation of target series")
    for code in ("ES", "CS", "Naive"):
        source = e["sources"][code]
        ds, de = source["event"]
        event = np.asarray(source["source"])
        context = np.asarray(source["context"])
        start = source["context_start"]
        require(0 < de - ds < b - a and event.shape == (de - ds,) and source["reflected"],
                f"Invalid {code} event")
        require(context.shape == (125,) and np.isfinite(context).all() and
                start <= ds < de <= start + len(context), f"Invalid {code} context")
        np.testing.assert_array_equal(context[ds-start:de-start], event)
        if code != "CS":
            first = start - e["history"]
            np.testing.assert_array_equal(tail[first:first+len(context)], context)
        # Replay the recorded phase of the forward and reversed event.
        period = np.concatenate((event, event[::-1]))
        require(0 <= source["offset"] < len(period), f"Invalid {code} phase")
        segment = period[(source["offset"] + np.arange(b-a)) % len(period)]
        loc = np.median(raw)
        snippet = loc + source["amplitude"] * (segment - loc)
        w = np.ones(len(snippet))
        fade = min(6, len(snippet) // 4)
        w[:fade] = .5 * (1 - np.cos(np.pi * (np.arange(fade) + .5) / fade))
        w[-fade:] = w[:fade][::-1]
        replay = raw.copy()
        replay[a:b] = w * snippet + (1 - w) * raw[a:b]
        np.testing.assert_allclose(replay, e["wave"][code], atol=1e-14, rtol=0)
    return e


def check_trace(e):
    """Verify donor identity, exposure and reflected event coordinates against the artifact."""
    def select(table):
        rows = [r for r in records(TRACE / f"injection_{table}.csv")
                if r["split"] == "U_Eva" and r["file"] == TARGET
                and int(r["seed"]) == e["seed"] and r["morph"] == "M1_SingleLong"]
        require(len(rows) == 3, f"Missing or repeated M1 {table} records")
        return {r["donor_mode"]: r for r in rows}

    slots, cells = select("slots"), select("cells")
    manifest = json.loads((ROOT / "data" / "CLEAN_MANIFEST.json").read_text())["splits"]["U_Eva"]
    files = {r["file"]: r for r in manifest}
    events = {(r["file"], int(r["start"]), int(r["stop"]))
              for r in records(TRACE / "injection_events.csv") if r["split"] == "U_Eva"}
    target = files[TARGET]
    require((target["source_group"], target["nominal_tr_index"], target["length"]) ==
            ("NEK", e["history"], e["last"]), "Target metadata changed")
    modes = {"ES": "EventSplit_SameSuffix", "CS": "CrossSeries_Dedup_SameSuffix",
             "Naive": "Naive_SameSuffix"}
    a, b = e["slot"]
    starts = np.arange(e["history"] - 96 + 1)
    affected = ((starts < b) & (starts + 96 > a)).sum()
    for code, mode in modes.items():
        r, c, src = slots[mode], cells[mode], e["sources"][code]
        require([int(c[k]) for k in ("history_stop", "eval_start", "eval_stop", "point_n", "bank_n", "bank_size")]
                == [e["history"], e["cutoff"], e["last"], b - a, affected, len(starts)], f"{code} exposure")
        require([int(r[k]) for k in ("start", "stop", "tiled")] == [a, b, 1], f"{code} slot")
        donor = files[r["donor_file"]]
        ds, de = int(r["event_start"]), int(r["event_stop"])
        require(src["file"] == donor["file"] and (src["file"], ds, de) in events
                and src["event"] == [ds, de] and src["offset"] == int(r["offset"])
                and src["context_start"] + len(src["context"]) <= donor["length"]
                and math.isclose(src["amplitude"], float(r["amplitude"]), rel_tol=0, abs_tol=1e-14),
                f"{code} donor metadata")
        if code == "CS":
            require(donor["source_group"] == target["source_group"] and donor["sha256"] != target["sha256"],
                    "Invalid peer")
        else:
            require(src["file"] == TARGET and (de <= e["cutoff"] if code == "ES" else ds >= e["cutoff"]),
                    f"Invalid {code} donor")
    print("Verified NEK file 283, all three M1 events, histories and exposure against the paired trace.")


def load_inputs():
    e = example()
    check_trace(e)
    return e, estimates()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True, help="Run the read-only consistency checks")
    parser.parse_args()
    load_inputs()
