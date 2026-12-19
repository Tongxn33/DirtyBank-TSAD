#!/usr/bin/env python3
"""Recover the paired comparisons and mechanism panels from frozen per-file scores.

Run from any directory with python src/evidence_contrasts.py after the ordinary
summary scripts. The only outputs are CSVs in results/evidence/. The intervals
are marginal source-cluster percentiles. Each source draw includes its full
complement of targets, averaging seeds within targets and weighting files
equally. Only the 18 Dirty CS-minus-ES tests per metric receive Holm correction.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from paths import RESULTS_DIR

STAGE = RESULTS_DIR / "stage4_closure"
REV = RESULTS_DIR / "revision"
OUT = RESULTS_DIR / "evidence"
SEEDS = (2027, 2028, 2029)
DRAWS = 10_000
SPLITS = {"U": 129, "M": 84}
TRACKS = {"r1_paano": "R1", "r2_chronos2": "R2", "r3_raw": "R3"}
MORPHS = {"M1_SingleLong": "M1", "M2_LocalOutbreak": "M2", "M3_HighFreqRecur": "M3"}
DONORS = {"EventSplit_SameSuffix": "ES", "CrossSeries_Dedup_SameSuffix": "CS",
          "Naive_SameSuffix": "naive"}
METRICS = ("AP", "VUS")


def complete(frame, files, **levels):
    """Demand the full Cartesian product for each target, including all seeds."""
    keys = ["split", "file", *levels]
    assert frame[keys + ["source"]].notna().all().all()
    assert not frame.duplicated(keys).any()
    per_file = 1
    for col, labels in levels.items():
        assert set(frame[col]) == set(labels), col
        per_file *= len(labels)
    grouped = frame.groupby(["split", "file"])
    assert grouped.size().eq(per_file).all() and grouped.source.nunique().eq(1).all()
    assert frame.groupby("split").file.nunique().to_dict() == files
    assert frame.groupby("split").source.nunique().min() >= 2
    return frame[["split", "file", "source"]].drop_duplicates().sort_values(["split", "file"])


def summarize(values):
    """Resample the target means in values by whole source, with a common draw grid."""
    assert values.index.is_unique and np.isfinite(values.to_numpy()).all()
    groups = values.groupby(level="source", sort=True)
    sizes, sums = groups.size().to_numpy(), groups.sum().to_numpy()
    ns = len(sizes)
    assert ns >= 2
    rng = np.random.default_rng(2027)
    idx = rng.integers(ns, size=(DRAWS, ns))
    boot = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1, keepdims=True)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    tails = np.minimum((boot <= 0).sum(axis=0), (boot >= 0).sum(axis=0))
    p = np.minimum(1.0, 2.0 * (tails + 1) / (DRAWS + 1))
    return pd.DataFrame(dict(mean=values.mean(), ci_low=lo, ci_high=hi, p=p,
                             n=len(values), sources=ns), index=values.columns)


def holm(p):
    ordered = p.sort_values()
    assert len(ordered) == 18
    adjusted = ordered.mul(np.arange(18, 0, -1)).cummax().clip(upper=1)
    return adjusted.reindex(p.index)


def donor_details(raw):
    """Within each donor pool compare Dirty to clean, and each filter to Dirty."""
    summary = json.loads((STAGE / "stage4_summary.json").read_text())["A1_leakage_isolation"]
    cells = {(row["backbone"], row["split"][0], row["morph"]): row for row in summary["rows"]}
    assert len(cells) == 18
    columns = {"ap_change": "dirty_collapse_AP", "gain_3a": "m3a_d20_AP",
               "gain_std": "m3b_std_d20_AP", "hit_rate_pct": "hit_rate_pct"}
    effects = raw.assign(ap_change=raw.dirty20_AP - raw.clean0_dirty_AP,
                         gain_3a=raw.m3a_AP - raw.dirty20_AP,
                         gain_std=raw.m3b_std_AP - raw.dirty20_AP)
    assert np.isfinite(effects[list(columns)].to_numpy()).all()
    idx = ["backbone", "split", "morph", "donor_mode"]
    files = effects.groupby(idx + ["file"])[list(columns)].mean()
    results = []
    for (bb, split, morph, donor), group in files.groupby(level=idx):
        saved = cells[bb, split, morph]
        assert len(group) == saved["n_files"]
        stats = group.mean()
        np.testing.assert_allclose(stats, [saved[donor][col] for col in columns.values()],
                                   rtol=0, atol=.005001)
        results.append(dict(track=TRACKS[bb], split=split, morph=MORPHS[morph],
                            donor=DONORS[donor], **stats.to_dict()))
    assert len(results) == 54
    return pd.DataFrame(results)


def paired():
    """Table 2(a). Clean scores cancel within each CS-minus-ES pair."""
    raw = pd.read_csv(STAGE / "exp_A1_leakage/a1_locked_suffix_all_cells.csv")
    raw = raw.rename(columns={"source_group": "source"})
    raw["split"] = raw.split.map({"U_Eva": "U", "M_Eva": "M"})
    targets = complete(raw, SPLITS, backbone=TRACKS, morph=MORPHS, donor_mode=DONORS, seed=SEEDS)
    clean = ["clean0_dirty_" + m for m in METRICS]
    dirty = ["dirty20_" + m for m in METRICS]
    assert np.isfinite(raw[clean + dirty].to_numpy()).all()
    assert raw.groupby(["backbone", "split", "file", "seed"])[clean].nunique().eq(1).all().all()
    archived = json.loads((STAGE / "stage10_codex_closure.json").read_text())["locked_suffix_cs_minus_es"]
    loso = pd.read_csv(REV / "locked_source_loso.csv").query("subset == 'all'")
    loso = loso.set_index(["backbone", "split", "morph", "source"], verify_integrity=True)
    results, sources = [], []
    for (bb, split, morph), g in raw.groupby(["backbone", "split", "morph"]):
        key = dict(track=TRACKS[bb], split=split, morph=MORPHS[morph])
        orig = archived["cells"][f"{bb}__{split}_Eva__{morph}"]
        means = g.groupby(["file", "source", "donor_mode"])[dirty].mean().unstack()
        for metric in METRICS:
            obs = means["dirty20_" + metric].rename(columns=DONORS)
            diff = obs.CS - obs.ES
            sub = obs[["ES", "CS"]].assign(delta=diff).groupby(level="source")
            by_source = sub.mean()
            by_source["n"] = sub.size()
            by_source["loso_delta"] = (diff.sum() - sub.delta.sum()) / (len(diff) - sub.size())
            for source, rec in by_source.iterrows():
                if metric == "AP":
                    ref = loso.loc[(TRACKS[bb], split, MORPHS[morph], source)]
                    np.testing.assert_allclose([rec.n, rec.delta, rec.loso_delta],
                                               [ref.n, ref.delta_prov, ref.loso_delta_prov],
                                               rtol=0, atol=6e-9)
                sources.append(dict(**key, metric=metric, source=source, n=int(rec.n),
                                    ES=rec.ES, CS=rec.CS, delta=rec.delta, loso_delta=rec.loso_delta))
            ci = summarize(diff.to_frame("delta")).loc["delta"]
            saved = orig[f"delta_prov_{metric}_cs_minus_es"]
            np.testing.assert_allclose(ci[["mean", "ci_low", "ci_high"]],
                                       [saved[x + "_raw"] for x in ["mean", "ci_lo", "ci_hi"]],
                                       rtol=0, atol=5.1e-7)
            assert int((by_source.delta > 0).sum()) == saved["pos_sources"]
            assert len(by_source) == saved["total_sources"] and len(diff) == orig["n_files"]
            assert round(ci.p, 5) == saved["p_two_sided"]
            results.append(dict(**key, metric=metric, n=len(diff), sources=len(by_source),
                                ES=obs.ES.mean(), CS=obs.CS.mean(), delta=ci["mean"],
                                ci_low=ci.ci_low, ci_high=ci.ci_high, p=ci.p,
                                positive_sources=int((by_source.delta > 0).sum()),
                                source_mean=by_source.delta.mean(), loso_min=by_source.loso_delta.min(),
                                loso_max=by_source.loso_delta.max(),
                                stage10_holm18=orig["holm18_" + metric]["p_holm"]))
    panel = pd.DataFrame(results)
    source_panel = pd.DataFrame(sources)
    assert len(panel) == 36 and len(source_panel) == 2 * len(loso)
    # The older audit fed five-decimal p values into Holm. Check both paths
    # while writing full-precision corrections to the primary holm18 column.
    panel["holm18"] = panel.groupby("metric").p.transform(holm)
    previous = panel.p.round(5).groupby(panel.metric).transform(holm)
    np.testing.assert_allclose(previous, panel.stage10_holm18, rtol=0, atol=1e-12)
    assert (panel.holm18.lt(.05) == previous.lt(.05)).all()
    for metric, g in panel.groupby("metric"):
        for name, is_true in [("positive", g.delta.gt(0)), ("ci95_gt0", g.ci_low.gt(0)),
                              ("holm18_sig", g.holm18.lt(.05))]:
            assert is_true.sum() == archived["summary"][f"n_{name}_{metric}"]
    return targets, panel, source_panel, donor_details(raw)


def trials(task):
    paths = sorted((REV / f"mech_{task}").glob("*.csv"))
    data = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    assert data.morph.eq(task).all()
    return data


def check_interval(summary, row):
    np.testing.assert_allclose(summary[["n", "sources", "mean", "ci_low", "ci_high"]].astype(float),
                               row[["n", "sources", "mean", "ci_low", "ci_high"]].astype(float),
                               rtol=0, atol=3e-8)


def queries(targets, reference):
    """Bounded changes are per-window ratios averaged first within each class."""
    data = trials("queries")
    donors = list(DONORS.values())
    cohort = complete(data, SPLITS, seed=SEEDS, track=["R3"],
                      cell=[f"{m}_{d}" for m in MORPHS.values() for d in donors])
    pd.testing.assert_frame_equal(cohort.reset_index(drop=True), targets.reset_index(drop=True))
    index = ["split", "file", "source"]
    counts = data[index + ["any_n", "normal_n"]].drop_duplicates()
    assert len(counts) == len(cohort) and counts.any_n.gt(0).all() and counts.normal_n.ge(0).all()
    counts["eligible"] = counts.normal_n.gt(0)
    assert data.normal_n.eq(0).equals(data.normal_bounded.isna())
    # Exclude targets without a normal query from BOTH components of every contrast.
    paired = data.loc[data.normal_n > 0].copy()
    assert paired.groupby("split").file.nunique().to_dict() == {"U": 126, "M": 84}
    np.testing.assert_allclose(paired.any_bounded - paired.normal_bounded,
                               paired.any_minus_normal_bounded, rtol=0, atol=2e-8)
    paired[["layout", "donor"]] = paired.cell.str.split("_", expand=True)
    paired = paired.rename(columns={"any_bounded": "anomaly", "normal_bounded": "normal"})
    means = paired.groupby(index + ["layout", "donor"])[["anomaly", "normal"]].mean()
    results = []
    for (split, morph), block in means.groupby(level=["split", "layout"]):
        panels = {d: block.xs(d, level="donor") for d in donors}
        panels["ES-CS"] = panels["ES"] - panels["CS"]
        for donor, panel in panels.items():
            panel = panel.assign(D=panel.anomaly - panel.normal)
            summary = summarize(panel)
            if donor == "ES-CS":
                key = ("query_es_minus_cs", split, "R3", morph)
            else:
                key = ("queries", split, "R3", f"{morph}_{donor}")
            check_interval(summary.loc["D"], reference.loc[(*key, "any_minus_normal_bounded")])
            row = dict(split=split, morph=morph, donor=donor, n=len(panel),
                       sources=panel.index.get_level_values("source").nunique())
            for label, ci in summary.iterrows():
                row.update({label: ci["mean"], label+"_lo": ci.ci_low, label+"_hi": ci.ci_high})
            results.append(row)
    return pd.DataFrame(results), counts.sort_values(["split", "file"])


def placement(reference):
    data = trials("placement")
    blocks = [2, 4, 6, 8]
    complete(data, {"U": 29, "M": 42}, track=["R1", "R3"], seed=SEEDS, cell=blocks)
    assert data.cell.eq(data.bank_blocks).all()
    assert data.groupby(["split", "file", "seed"])[["point_pct", "win_pct"]].nunique().eq(1).all().all()
    metrics = ["3a_gain", "std_gain", "support"]
    assert np.isfinite(data[metrics].to_numpy()).all()
    results = []
    for (track, split), g in data.groupby(["track", "split"]):
        means = g.groupby(["file", "source", "cell"])[metrics].mean().unstack()
        summary = summarize(means.xs(8, level="cell", axis=1) - means.xs(2, level="cell", axis=1))
        for metric, ci in summary.iterrows():
            check_interval(ci, reference.loc[("placement", split, track, "8 minus 2", metric)])
            results.append(dict(track=track, split=split, metric=metric, n=len(means),
                                sources=int(ci.sources), **{f"blocks{b}": means[metric][b].mean() for b in blocks},
                                delta=ci["mean"], ci_low=ci.ci_low, ci_high=ci.ci_high))
    return pd.DataFrame(results)


def main():
    ref = pd.read_csv(REV / "mech_contrasts.csv").set_index(
        ["test", "split", "track", "condition", "metric"], verify_integrity=True)
    targets, contrasts, source_panel, details = paired()
    query_panel, eligibility = queries(targets, ref)
    positions = placement(ref)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, table in [("paired", contrasts), ("paired_sources", source_panel),
                        ("paired_details", details),
                        ("queries", query_panel), ("queries_cohort", eligibility),
                        ("placement", positions)]:
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10f")
        print(f"{name}.csv: {len(table)} rows")


if __name__ == "__main__":
    main()
