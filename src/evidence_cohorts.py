#!/usr/bin/env python3
"""Audit candidate availability in Protocol A and target weighting in full CS-M.

Run after revision_a.py. All inputs are bundled file-level results. In the
short-history audit, the same retained files are used for all methods within
each track. Bootstrap draws keep all files from a sampled source together.
In CS-M, the encoder contrast uses the clean bank under both encoders. Target
weighting changes aggregation only. Donor pools and scores are left intact.
"""

import json

import numpy as np
import pandas as pd

from paths import CLEAN_MANIFEST, RESULTS_DIR
from revision_a import B, MAC, NAMES, TRACKS, TRAD, resample

OUT = RESULTS_DIR / "evidence"
BASE = RESULTS_DIR / "phase2_experiments" / "pre_stage3_closure"
W, CAP, K = 96, 2048, 20
BLOCK_METHODS = dict(zip(MAC, ("3a", "3b-std", "3b-IQR")))
METRICS = ("AP", "VUS")


def nonoverlap_count(starts):
    """For every reference count starts at least W apart, including equality."""
    left = np.searchsorted(starts, starts - W, side="right")
    right = np.searchsorted(starts, starts + W, side="left")
    return left + (len(starts) - right)


def history_files(split, manifest):
    """Window eligibility and reference locations are common to R1, R2 and R3."""
    meta = pd.DataFrame(manifest[split]).set_index("file", verify_integrity=True)
    records = pd.read_csv(RESULTS_DIR / "task3_r3_protoA" / f"{split}_r3_protoA_per_file.csv")
    assert records.file.is_unique
    rows = []
    for rec in records.itertuples(index=False):
        raw = meta.loc[rec.file]
        length = (int(raw.length) - int(raw.nominal_tr_index)) // 2
        assert rec.L_tr == length and raw.source_group == rec.source_group
        windows = length - W + 1
        clean = windows * (1.0 - rec.rho_win)
        assert np.isclose(clean, round(clean), atol=1e-6, rtol=0)
        clean = round(clean)
        assert 0 <= clean <= windows
        starts = np.linspace(0, windows - 1, min(windows, CAP), dtype=np.int64)
        assert len(starts) > K
        candidates = nonoverlap_count(starts)
        # The implementation drops the overlap mask for the entire bank if
        # even one reference lacks 20 viable neighbors. Self remains excluded.
        fallback = candidates.min() < K
        # Each B1 selection masks at most 4W-1 start locations. These are
        # worst-case capacity bounds, not empirical query fallback counts.
        guaranteed = 1 + (len(starts) - 1) // (4 * W - 1)
        possible = 1 + (windows - 1) // (2 * W)
        rows.append(dict(
            split=split[0], file=rec.file, source=rec.source_group, sha256=raw.sha256,
            matched=clean > 0, L_tr=length, windows=windows, bank_size=len(starts),
            clean_windows=clean, orcb_size=min(CAP, clean),
            min_nonoverlap=candidates.min(), refs_below_20=(candidates < K).sum(),
            lof_fallback=fallback, b1_3_impossible=possible < 3, b1_5_impossible=possible < 5,
            b1_3_guaranteed=guaranteed >= 3, b1_5_guaranteed=guaranteed >= 5,
            known_rank_capped=rec.n_dirty_in_bank + 3 > len(starts)))
    df = pd.DataFrame(rows)
    # At W=96 and the observed lengths, the small banks contain every start.
    assert df.lof_fallback.eq(df.L_tr < 3 * W + K - 2).all()
    assert df.loc[df.matched, "orcb_size"].min() >= 5
    return df


def holm(p):
    ordered = p.sort_values()
    raw = ordered.to_numpy() * np.arange(len(p), 0, -1)
    return pd.Series(np.minimum(1.0, np.maximum.accumulate(raw)), index=ordered.index).reindex(p.index)


def protocol_a(manifest):
    history = {s: history_files(s, manifest) for s in ("U_Eva", "M_Eva")}
    means, contrasts = [], []
    cols = [m + "_" + stat for stat in METRICS for m in NAMES]
    for track_id, split in TRACKS:
        track = track_id[:2] + "-" + split[0]
        d = pd.read_csv(BASE / f"table2_complete_{track_id}.csv")
        h = history[split].query("matched").set_index("file")
        assert d.file.is_unique and set(h.index) == set(d.file)
        assert np.array_equal(h.loc[d.file, "source"], d.source_group)
        assert np.isfinite(d[cols]).all().all() and d[cols].min().min() >= 0 and d[cols].max().max() <= 1
        d[cols] *= 100.0
        nonoverlap = ~h.loc[d.file, "lof_fallback"].to_numpy()
        for cohort, f in (("all", d), ("nonoverlap", d.loc[nonoverlap])):
            x = f[cols].to_numpy()
            labels, draws, _ = resample(f.source_group, x)
            chosen = TRAD[np.argmax(x.mean(axis=0)[TRAD])]
            info = dict(cohort=cohort, track=track, n=len(f), sources=len(labels), opponent=NAMES[chosen])
            for j, name in enumerate(NAMES):
                ap, vus = x[:, [j, j + len(NAMES)]].mean(axis=0)
                means.append(dict(**info, method=name, AP=ap, VUS=vus))
            for offset, metric in enumerate(METRICS):
                j = chosen + offset * len(NAMES)
                for k, name in BLOCK_METHODS.items():
                    i = k + offset * len(NAMES)
                    diff = draws[:, i] - draws[:, j]
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                    p = min(1.0, 2 * (1 + min((diff <= 0).sum(), (diff >= 0).sum())) / (B + 1))
                    contrasts.append(dict(**info, metric=metric, method=name, method_key=NAMES[k],
                                          delta=(x[:, i] - x[:, j]).mean(), ci_low=lo, ci_high=hi, p=p))
    c = pd.DataFrame(contrasts)
    group = ["cohort", "metric"]
    for size, keys in ((6, group + ["method"]), (18, group)):
        assert c.groupby(keys).size().eq(size).all()
        c[f"holm{size}"] = c.groupby(keys).p.transform(holm)
    # Guard against using a different file population, score scale or draw sequence.
    full = pd.read_csv(RESULTS_DIR / "revision" / "a_contrasts.csv")
    full = full.query('weight=="file" and ref=="best_trad"').rename(columns={"method": "method_key"})
    keys = ["track", "method_key", "metric", "opponent", "n", "sources"]
    checks = ["delta", "ci_low", "ci_high", "p", "holm18"]
    ref = full.set_index(keys, verify_integrity=True)[checks].sort_index()
    obs = c.query('cohort=="all"').set_index(keys, verify_integrity=True)[checks].sort_index()
    pd.testing.assert_frame_equal(ref, obs, rtol=0, atol=1e-7)
    return pd.concat(history.values(), ignore_index=True), pd.DataFrame(means), c


def cross_series(manifest):
    """Use the full M suffix at 20% CS and file-level means over all three seeds."""
    meta = pd.DataFrame(manifest["M_Eva"]).set_index("file", verify_integrity=True)
    keep = set(json.loads((BASE / "dedup_cross_series_cohorts.json").read_text())["M_Eva_keep_131"])
    r1 = pd.read_csv(RESULTS_DIR / "leakfree_protoB_cross_series/r1_paano/M_Eva_encoder_immunity_r20_allseeds.csv")
    r2 = pd.read_csv(RESULTS_DIR / "phase2_experiments/stream2_r2_protoB/cross_series_M_Eva_all_cells.csv")
    r2 = r2.loc[r2.rho.eq(0.20)]
    assert set(r1.file) == set(r2.file)
    design = [
        ("R1-M", "encoder", r1, "dirtyEnc_oracle_cb", "cleanEnc_oracle_cb"),
        ("R2-M", "3a", r2, "p3a_B10_m4", "dirty_3nn"),
    ]
    files, summaries = [], []
    for track, effect, frame, method, reference in design:
        assert frame.file.nunique() == 150 and set(frame.seed) == {2027, 2028, 2029}
        assert set(frame.morph.str[:2]) == {"M1", "M2", "M3"}
        assert not frame.duplicated(["file", "seed", "morph"]).any()
        assert frame.groupby("file").size().eq(9).all() and frame.morph.nunique() == 3
        for metric in METRICS:
            cols = [method + "_" + metric, reference + "_" + metric]
            assert np.isfinite(frame[cols]).all().all()
            by_file = frame.groupby(["morph", "file"])[cols].mean()
            for morph in sorted(frame.morph.unique()):
                x = by_file.loc[morph].copy()
                x.columns = ["value", "reference"]
                x["delta"] = x.value - x.reference
                x["sha256"] = meta.loc[x.index, "sha256"]
                x["source"] = meta.loc[x.index, "source_group"]
                x["copies"] = x.groupby("sha256").delta.transform("size")
                single = x.loc[x.copies.eq(1)]
                assert set(single.index) == keep
                assert x.groupby("sha256").source.nunique().eq(1).all()
                info = dict(track=track, contrast=effect, metric=metric, morph=morph[:2])
                files.append(x.reset_index().assign(**info))
                measures = ["value", "reference", "delta"]
                populations = [("file", x[measures]), ("digest", x.groupby("sha256")[measures].mean()),
                               ("singleton", single[measures])]
                assert [len(df) for _, df in populations] == [150, 135, 131]
                for weighting, df in populations:
                    summaries.append(dict(**info, weighting=weighting, n=len(df), **df.mean().to_dict()))
    return pd.concat(files, ignore_index=True), pd.DataFrame(summaries)


def main():
    manifest = json.loads(CLEAN_MANIFEST.read_text())["splits"]
    history, means, differences = protocol_a(manifest)
    files, summaries = cross_series(manifest)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, table in [("short_files", history), ("short_means", means),
                        ("short_contrasts", differences), ("duplicates_files", files),
                        ("duplicates_summary", summaries)]:
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10f")
    print(history.query("matched").groupby("split").agg(
        n=("file", "size"), min_orcb=("orcb_size", "min"), lof_fallback=("lof_fallback", "sum")))
    print(differences.groupby(["cohort", "metric"])[["holm6", "holm18"]].agg(lambda p: (p < 0.05).sum()))
    print(summaries.query('metric=="AP"').pivot(index=["track", "weighting"], columns="morph",
                                               values="delta").round(2))


if __name__ == "__main__":
    main()
