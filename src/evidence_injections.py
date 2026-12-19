"""Reconstruct or verify the Table 2(a) common-suffix injection trace.

--check uses the shipped event boundaries and scores. --rebuild reads the raw
TSB-AD series, verifies the injection arrays, and writes only trace tables.
Neither command trains a model or changes any cached score.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from typing import NamedTuple

import numpy as np
import pandas as pd

from paths import CLEAN_MANIFEST, RESULTS_DIR, resolve_csv_path
from stage4_exp_A1_leakage_isolation import (
    DONOR_MODES, MORPHS, SEEDS, WINDOW, fit_scaler, get_event_spans,
    get_strict_intersection_records, inject_with_locked_schedule,
    load_series_csv, sample_burst_schedule, splice_smooth, stable_file_hash,
)

OUT = RESULTS_DIR / "evidence"
SCORES = RESULTS_DIR / "stage4_closure/exp_A1_leakage/a1_locked_suffix_all_cells.csv"
SPLITS = {"U_Eva": 129, "M_Eva": 84}
MODES = ["naive", "ES", "CS"]
KEYS = ["split", "file", "seed", "morph", "donor_mode"]


class Event(NamedTuple):
    file: str
    start: int
    stop: int


def require(ok, message):
    if not ok:
        raise ValueError(message)


def catalog(split, records):
    """Follow build_dedup_donor_pool's eligibility checks in manifest order."""
    files, events, normalized, seen = [], [], {}, set()
    for rec in records:
        name, tr, digest = rec["file"], rec["nominal_tr_index"], rec["sha256"]
        path = resolve_csv_path(rec)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, name)
        raw, labels = load_series_csv(path)
        require(raw.shape == (rec["length"], rec["channels"]), f"Shape changed for {name}")
        y = labels[tr:]
        spans = [Event(name, tr+a, tr+b) for a, b in get_event_spans(y)]
        valid = tr >= 500 and not labels[:tr].any() and len(y) >= 128 and 0 < y.sum() < len(y)
        kept = valid and digest not in seen
        files.append(dict(split=split, file=name, prefix_positives=int(labels[:tr].sum()),
                          suffix_positives=int(y.sum()), eligible=int(valid), representative=int(kept)))
        if kept:
            seen.add(digest)
            loc, scale = fit_scaler(raw[:tr], "HighBreakdown")
            for event in spans:
                events.append(dict(split=split, **event._asdict()))
                normalized[event] = (raw[event.start:event.stop] - loc) / scale
    return pd.DataFrame(files), pd.DataFrame(events), normalized


def pools(split, records, files, events):
    """Build chronological event lists and a manifest-ordered foreign pool."""
    require(files.file.tolist() == [r["file"] for r in records], f"{split} manifest order")
    by_file, peer_pool, seen = defaultdict(list), defaultdict(list), set()
    for event in events[["file", "start", "stop"]].itertuples(index=False, name=None):
        by_file[event[0]].append(Event(*event))
    for rec, status in zip(records, files.itertuples()):
        name, tr, digest = rec["file"], rec["nominal_tr_index"], rec["sha256"]
        n = rec["length"] - tr
        valid = (tr >= 500 and status.prefix_positives == 0 and n >= 128
                 and 0 < status.suffix_positives < n)
        kept = valid and digest not in seen
        require(status.prefix_positives + status.suffix_positives == rec["full_anomaly_points"],
                f"{name} label count")
        require((valid, kept) == (status.eligible, status.representative), f"{name} eligibility")
        if kept:
            seen.add(digest)
            end = tr - 1
            for e in by_file[name]:
                require(end < e.start < e.stop <= rec["length"], f"{name} event boundaries")
                end = e.stop
            require(sum(e.stop-e.start for e in by_file[name]) == status.suffix_positives,
                    f"{name} event lengths")
            peer_pool[rec["source_group"], rec["channels"]].extend(by_file[name])
        else:
            require(name not in by_file, f"{name} excluded peer")
    require(set(by_file) == set(files.loc[files.representative == 1, "file"]), "Unknown event source")
    digest_counts = Counter(r["sha256"] for r in records)
    group_counts = Counter((r["source_group"], r["channels"]) for r, flag in
                           zip(records, files.eligible) if flag)
    targets = set()
    reasons = []
    for rec, status in zip(records, files.itertuples()):
        name = rec["file"]
        if not status.eligible:
            reason = "ineligible_prefix_or_suffix"
        elif digest_counts[rec["sha256"]] > 1:
            reason = "repeated_target_digest"
        elif group_counts[rec["source_group"], rec["channels"]] < 2:
            reason = "no_foreign_peer"
        elif len(by_file[name]) < 2:
            reason = "fewer_than_two_events"
        else:
            spans = by_file[name]
            mid = len(spans)//2
            stop = (spans[mid-1].stop + spans[mid].start)//2
            n = rec["length"] - stop
            if n < 128 or not 0 < sum(e.stop-e.start for e in spans[mid:]) < n:
                reason = "invalid_evaluation_suffix"
            else:
                reason = "included"
                targets.add(name)
        reasons.append(reason)
    if "target_status" in files:
        require(reasons == files.target_status.tolist(), "Target exclusion reason mismatch")
    files["target_status"] = reasons
    return by_file, peer_pool, targets


def select(pool, slots, seed):
    """Replay event selection without reading the waveform values."""
    rng = np.random.default_rng(seed)
    for i, (start, length) in enumerate(slots):
        choices = [e for e in pool if e.stop - e.start >= min(8, length)] or pool
        idx = int(rng.integers(0, len(choices)))
        donor = choices[idx]
        n = donor.stop - donor.start
        tiled = n < length
        high = (2*n if n > 1 else 1) if tiled else n - length + 1
        offset = int(rng.integers(0, high))
        yield dict(slot=i, start=start, stop=start+length, candidates=len(choices),
                   draw=idx, donor_file=donor.file, event_start=donor.start,
                   event_stop=donor.stop, tiled=int(tiled), offset=offset,
                   amplitude=float(rng.uniform(.9, 1.1)))


def exposure(tr, slots):
    points = np.zeros(tr, dtype=bool)
    windows = np.zeros(tr-WINDOW+1, dtype=bool)
    for pos, length in slots:
        require(0 <= pos < pos+length <= tr and not points[pos:pos+length].any(), "Invalid slots")
        points[pos:pos+length] = True
        windows[max(0, pos-WINDOW+1):pos+length] = True
    ids = np.linspace(0, len(windows)-1, min(2048, len(windows)), dtype=np.int64)
    return points, dict(point_n=points.sum(), win_n=windows.sum(), bank_n=windows[ids].sum(),
                        point_pct=100*points.mean(), win_pct=100*windows.mean(),
                        bank_pct=100*windows[ids].mean(), n_windows=len(windows),
                        bank_size=len(ids), r3_aux_fallback=int((~windows).sum() < 5))


def check_samples(x, waves, direct, slots, draws, seed, mask):
    """Independently reconstruct each splice by index, then check the production sampler."""
    actual, actual_mask = inject_with_locked_schedule(x, list(waves.values()), slots,
                                                       np.random.default_rng(seed))
    require(np.array_equal(mask, actual_mask), "Mismatch in injected point mask")
    loc = np.median(x, axis=0, keepdims=True)
    replay = x.copy()
    y = np.zeros(len(x), dtype=np.int64)
    for row in draws:
        event = Event(row["donor_file"], row["event_start"], row["event_stop"])
        segment = waves[event]
        idx = row["offset"] + np.arange(row["stop"]-row["start"])
        if row["tiled"]:
            period = 2*len(segment)
            phase = idx % period
            idx = np.minimum(phase, period-1-phase)
        snippet = loc + row["amplitude"]*(segment[idx]-loc)
        splice_smooth(replay, y, row["start"], snippet)
    require(np.array_equal(actual, replay) and np.array_equal(y, mask), "Mismatch in replayed signal")
    if direct is None:
        return 0
    unclipped, _ = inject_with_locked_schedule(x, direct, slots, np.random.default_rng(seed))
    return int((np.abs(unclipped - replay)[mask] > 1e-10).any())


def generate(split, records, files, events, normalized):
    by_file, peer_pool, derived = pools(split, records, files, events)
    targets, _ = get_strict_intersection_records(split)
    require(derived == {r["file"] for r in targets}, "Raw and cached cohorts differ")
    digests = {r["file"]: r["sha256"] for r in records}
    require(len({r["sha256"] for r in targets}) == len(targets) == SPLITS[split], "Wrong cohort")
    clipped = pd.read_csv(RESULTS_DIR / "revision/locked_clipping.csv").set_index(["split", "file"])
    for rec in targets:
        name, tr = rec["file"], rec["nominal_tr_index"]
        local = by_file[name]
        mid = len(local)//2
        require(mid > 0, f"{name} no early event")
        cut = (local[mid-1].stop + local[mid].start)//2
        peers = [e for e in peer_pool[rec["source_group"], rec["channels"]]
                 if e.file != name and digests[e.file] != rec["sha256"]]
        require(peers, f"{name} empty CS pool")
        regimes = [local[mid:], local[:mid], peers]
        changed = 0
        if normalized is not None:
            raw, _ = load_series_csv(resolve_csv_path(rec))
            x = raw[:tr]
            loc, scale = fit_scaler(x, "HighBreakdown")
            waves = [{e: raw[e.start:e.stop] for e in group} for group in regimes[:2]]
            waves.append({e: loc + np.clip(normalized[e], -50, 50)*scale for e in peers})
            direct = [loc + normalized[e]*scale for e in peers]
        for sd in SEEDS:
            for m, morph in enumerate(MORPHS):
                base = sd*100003 + stable_file_hash(name) + m*97
                slots = sample_burst_schedule(tr, .20, morph, np.random.default_rng(base+11))
                mask, stats = exposure(tr, slots)
                for i, mode in enumerate(DONOR_MODES):
                    seed = base + 700 + i
                    key = dict(split=split, file=name, seed=sd, morph=morph, donor_mode=mode)
                    draws = list(select(regimes[i], slots, seed))
                    if normalized is not None:
                        changed += check_samples(x, waves[i], direct if i == 2 else None,
                                                 slots, draws, seed, mask)
                    yield (dict(**key, source_group=rec["source_group"], history_stop=tr,
                                eval_start=cut, eval_stop=rec["length"], position_seed=base+11,
                                waveform_seed=seed, pool_events=len(regimes[i]), **stats),
                           [dict(**key, **row) for row in draws])
        if normalized is not None:
            require(changed == clipped.loc[(split, name), "cells_changed"], f"{name} clipping mismatch")


def check_scores(cells):
    """Validate keys, common clean baseline, exposure rates and auxiliary fallback."""
    a1 = pd.read_csv(SCORES)
    require(len(a1) == 17253 and not a1.duplicated(KEYS+["backbone"]).any(), "A1 score grid")
    require(set(a1.backbone) == {"r1_paano", "r2_chronos2", "r3_raw"}, "A1 representations")
    require(np.isfinite(a1.select_dtypes('number')).all().all(), "Nonfinite A1 values")
    joint = a1.merge(cells, on=KEYS+["source_group"], how="outer", indicator=True, validate="many_to_one")
    require(joint._merge.eq("both").all() and joint.groupby(KEYS).size().eq(3).all(), "Unpaired A1")
    groups = a1.groupby(["split","file","seed","backbone"])
    require(groups[["clean0_dirty_AP","clean0_dirty_VUS"]].nunique().eq(1).all().all(), "Clean mismatch")
    z = joint[(joint.backbone=="r3_raw") & (joint.r3_aux_fallback==1)]
    require(z.orcb_AP.eq(z.dirty20_AP).all(), "Unexpected auxiliary OrCB")
    key = ["file", "seed", "cell"]
    cols = ["point_pct", "win_pct", "bank_pct"]
    mech = pd.concat(pd.read_csv(p, usecols=key+cols)
                     for p in (RESULTS_DIR / 'revision/mech_queries').glob('*.csv'))
    matched = cells.assign(cell=cells.morph.str[:2] + '_' + cells.donor_mode.map(dict(zip(DONOR_MODES, MODES))))
    merged = matched.merge(mech, on=key, how="outer", validate="one_to_one")
    for c in cols:
        np.testing.assert_allclose(merged[c+"_x"], merged[c+"_y"], rtol=1e-9, atol=1e-8, equal_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--check', action='store_true', help="Check saved records without raw signals")
    actions.add_argument('--rebuild', action='store_true', help="Reconstruct from TSBAD_DATA_DIR")
    args = parser.parse_args()
    manifest = json.loads(CLEAN_MANIFEST.read_text())["splits"]
    catalog_files, catalog_events, cells, slots = [], [], [], []
    paths = {k: OUT / ("injection_"+k+".csv") for k in ("files", "events", "cells", "slots")}
    for split in SPLITS:
        records = manifest[split]
        if args.rebuild:
            files, events, normalized = catalog(split, records)
        else:
            files = pd.read_csv(paths["files"]).query("split == @split").copy()
            events = pd.read_csv(paths["events"]).query("split == @split").copy()
            require("target_status" in files, "Missing target flags")
            normalized = None
        catalog_files.append(files)
        catalog_events.append(events)
        print(f"{split}  {len(events)} donor events", flush=True)
        for cell, draws in generate(split, records, files, events, normalized):
            cells.append(cell)
            slots.extend(draws)
    require(len(cells) == 5751 and len(slots) == 40257, "Incomplete trace")
    cells = pd.DataFrame(cells)
    check_scores(cells)
    tables = dict(files=pd.concat(catalog_files), events=pd.concat(catalog_events),
                  cells=cells, slots=pd.DataFrame(slots))
    if args.rebuild:
        OUT.mkdir(exist_ok=True, parents=True)
        for name, data in tables.items():
            data.to_csv(paths[name], index=False)
    for name, data in tables.items():
        stored = pd.read_csv(paths[name], float_precision="round_trip")
        pd.testing.assert_frame_equal(data.reset_index(drop=True), stored, check_exact=True)
    print("Verified 213 targets, 5,751 histories, 40,257 slots and 17,253 representation-level score records.")


if __name__ == "__main__":
    main()
