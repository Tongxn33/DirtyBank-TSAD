"""Fixed-suffix diagnostics for Table 2(a). Run after revision_locked and evidence_contrasts.

Inputs are cached per-seed scores. Estimates always weight target files equally
unless marked source_mean. See results/final/paired/README.md for assumptions.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from paths import RESULTS_DIR
from evidence_contrasts import DONORS, METRICS, MORPHS, SEEDS, SPLITS, TRACKS, complete, holm
from revision_locked import METHODS

A1 = RESULTS_DIR / "stage4_closure" / "exp_A1_leakage"
OUT = RESULTS_DIR / "final" / "paired"
KEY = ["track", "split", "morph"]
FILE = KEY + ["file", "source"]
FILTERS = {"3a": "m3a_AP", "3b-std": "m3b_std_AP", "3b-IQR": "m3b_iqr_AP"}
MEASURES = ["delta0", "ES_delta20", "CS_delta20", "ES_G20", "CS_G20",
            "D_dirty", "D_filtered", "reduction"]
B = 10_000
B_MC = 1_000_000


def load_targets():
    """Reconcile both caches and pair within file and seed before aggregation."""
    raw = pd.read_csv(A1 / "a1_locked_suffix_all_cells.csv").rename(columns={"source_group": "source"})
    raw["split"] = raw.split.map({"U_Eva": "U", "M_Eva": "M"})
    complete(raw, SPLITS, backbone=TRACKS, morph=MORPHS, donor_mode=DONORS, seed=SEEDS)
    # Clean filter AP is in the nested JSON only. Check key-by-key alignment
    # with the long score CSV using the clean and injected scores of each run.
    records = []
    runs = sorted((A1 / "runs").glob("*/*/*.json"))
    assert len(runs) == sum(SPLITS.values()) * len(TRACKS)
    for path in runs:
        run = json.loads(path.read_text())
        assert set(map(int, run["seeds"])) == set(SEEDS)
        for seed, values in run["seeds"].items():
            scores = values["metrics"]
            clean = scores["Clean_0"]
            for morph in MORPHS:
                for donor in DONORS:
                    test = scores[f"{morph}::{donor}"]
                    row = dict(backbone=run["backbone"], split=run["split"][0], file=run["file"],
                               source=run["source_group"], seed=int(seed), morph=morph, donor_mode=donor,
                               clean0_dirty_AP=100 * clean["dirty_3nn"]["AP"],
                               dirty20_AP=100 * test["dirty_3nn"]["AP"],
                               dirty20_VUS=100 * test["dirty_3nn"]["VUS_PR"])
                    for name, tag in METHODS.items():
                        row[FILTERS[name]] = 100 * test[tag]["AP"]
                        row[name + "_delta0"] = 100 * (clean[tag]["AP"] - clean["dirty_3nn"]["AP"])
                    records.append(row)
    idx = ["backbone", "split", "morph", "file", "source", "seed", "donor_mode"]
    nested = pd.DataFrame(records).set_index(idx, verify_integrity=True).sort_index()
    flat = raw.set_index(idx, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(nested.index, flat.index)
    cols = ["clean0_dirty_AP", "dirty20_AP", "dirty20_VUS", *FILTERS.values()]
    np.testing.assert_allclose(nested[cols], flat[cols], atol=1e-10, rtol=0)
    assert np.isfinite(nested.to_numpy()).all()
    data = nested.reset_index()
    data["track"] = data.backbone.map(TRACKS)
    data["morph"] = data.morph.map(MORPHS)
    data["donor"] = data.donor_mode.map(DONORS)
    by_seed = data.set_index(FILE + ["seed", "donor"])[nested.columns].unstack("donor")
    pairs = pd.DataFrame(index=by_seed.index)
    for metric in METRICS:
        score = by_seed["dirty20_" + metric]
        for d in ("ES", "CS"):
            pairs[metric + "_" + d] = score[d]
        pairs[metric + "_delta"] = score.CS - score.ES
    for name, col in FILTERS.items():
        prefix = name + "_"
        clean = by_seed[prefix + "delta0"]
        assert clean.nunique(axis=1).eq(1).all()
        pairs[prefix + "delta0"] = clean.ES
        for d in ("ES", "CS"):
            gain = by_seed[col][d] - by_seed["dirty20_AP"][d]
            pairs[prefix + d + "_delta20"] = gain
            pairs[prefix + d + "_G20"] = gain - clean.ES
        gap = by_seed[col].CS - by_seed[col].ES
        pairs[prefix + "D_dirty"] = pairs.AP_delta
        pairs[prefix + "D_filtered"] = gap
        pairs[prefix + "reduction"] = pairs.AP_delta - gap
        np.testing.assert_allclose(pairs[prefix + "reduction"],
                                   pairs[prefix + "ES_G20"] - pairs[prefix + "CS_G20"],
                                   atol=1e-10, rtol=0)
    for d in ("naive", "ES"):
        pairs[d] = by_seed["m3a_AP"][d] - by_seed["m3b_std_AP"][d]
    pairs["shift"] = pairs.naive - pairs.ES
    assert len(pairs) == 5751 and np.isfinite(pairs.to_numpy()).all()
    return pairs.groupby(level=FILE).mean().reset_index()


def multiplicities(rng, k):
    """One bootstrap batch, with sources in lexicographic order."""
    draws = rng.integers(k, size=(B, k))
    draws += np.arange(B)[:, None] * k
    return np.bincount(draws.ravel(), minlength=B * k).reshape(B, k).astype(float)


def probabilities(tails, n):
    return np.minimum(1., 2. * (tails.min(axis=0) + 1) / (n + 1))


def tails(values):
    return np.stack([(values <= 0).sum(axis=0), (values >= 0).sum(axis=0)])


def sensitivity(sums):
    """All 9 cells x 2 metrics within a split use the same source draws."""
    k = len(sums)
    assert k in (10, 15) and sums.shape[1] == 18
    # Only signs of bootstrap means are needed. Denominators are positive.
    rng = np.random.default_rng(2027)
    counts = np.zeros((2, sums.shape[1]), dtype=np.int64)
    for _ in range(B_MC // B):
        weights = multiplicities(rng, k)
        counts += tails(np.einsum("ij,jk->ik", weights, sums))
    # Enumerate whole-source sign patterns. Under the symmetry assumption,
    # include tied statistics and both all-equal sign assignments.
    signs = 1 - 2 * ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1)
    stat = np.abs(np.einsum("ij,jk->ik", signs, sums))
    extreme = (stat >= np.abs(sums.sum(axis=0)) - 1e-9).sum(axis=0)
    assert (extreme >= 2).all() and (extreme % 2 == 0).all()
    return probabilities(counts, B_MC), extreme, len(signs)


def intervals(panel):
    groups = panel.groupby(level="source", sort=True)
    sums, sizes = groups.sum(), groups.size()
    w = multiplicities(np.random.default_rng(2027), len(sizes))
    numerator = np.einsum("ij,jk->ik", w, sums.to_numpy())
    boot = numerator / np.einsum("ij,j->i", w, sizes.to_numpy())[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    stats = pd.DataFrame(dict(mean=panel.mean(), lo=lo, hi=hi, p=probabilities(tails(boot), B)))
    sources = groups.mean()
    sources.insert(0, "n", sizes)
    for m in METRICS:
        key = m + "_delta"
        sources[m + "_loso"] = (panel[key].sum() - sums[key]) / (len(panel) - sizes)
    return stats, sources


def estimates(files):
    methods, ranks, inference, contributions = [], [], [], []
    for keys, g in files.groupby(KEY):
        stats, src = intervals(g.set_index(FILE))
        contributions.append(src.reset_index().assign(**dict(zip(KEY, keys))))
        info = dict(zip(KEY, keys), n=len(g), sources=len(src))

        def describe(fields, prefix=""):
            return {field + suffix: stats.loc[prefix + field, col] for field in fields
                    for suffix, col in (("", "mean"), ("_lo", "lo"), ("_hi", "hi"))}

        for name in FILTERS:
            methods.append(dict(**info, method=name, **describe(MEASURES, name + "_")))
        rank = describe(["naive", "ES", "shift"])
        for field in ("naive", "ES", "shift"):
            rank[field + "_excludes_zero"] = int(rank[field + "_lo"] * rank[field + "_hi"] > 0)
        ranks.append(dict(**info, **rank, shift_p=stats.loc["shift", "p"],
                          flip=int(rank["naive"] * rank["ES"] < 0),
                          near_tie=int(min(abs(rank["naive"]), abs(rank["ES"])) < .5)))
        for m in METRICS:
            effect = stats.loc[m + "_delta"]
            loo = src[m + "_loso"]
            inference.append(dict(**info, metric=m, ES=g[m + "_ES"].mean(), CS=g[m + "_CS"].mean(),
                                  delta=effect["mean"], ci_low=effect.lo, ci_high=effect.hi, p=effect.p,
                                  positive_sources=int((src[m + "_delta"] > 0).sum()),
                                  source_mean=src[m + "_delta"].mean(), loso_min=loo.min(), loso_max=loo.max()))
    filters, ranking = pd.DataFrame(methods), pd.DataFrame(ranks)
    ranking["shift_holm18"] = holm(ranking.shift_p)
    sources = pd.concat(contributions, ignore_index=True)
    sources = sources[KEY + [x for x in sources if x not in KEY]]
    sources = sources.rename(columns={c: "rank_" + c for c in ("naive", "ES", "shift")})
    tests = pd.DataFrame(inference)
    for split, subset in tests.groupby("split"):
        cells = files[files.split == split].groupby(["source", "track", "morph"])
        sums = cells[["AP_delta", "VUS_delta"]].sum().unstack(["track", "morph"])
        ordered = [(r.metric + "_delta", r.track, r.morph) for r in subset.itertuples()]
        x = sums[ordered].to_numpy()
        np.testing.assert_allclose(x.sum(axis=0) / SPLITS[split], subset.delta, atol=1e-10, rtol=0)
        p_mc, extreme, total = sensitivity(x)
        tests.loc[subset.index, "p_1M"] = p_mc
        tests.loc[subset.index, "sign_extreme"] = extreme
        tests.loc[subset.index, "sign_total"] = total
        tests.loc[subset.index, "p_sign"] = extreme / total
    for name in ["sign_extreme", "sign_total"]:
        tests[name] = tests[name].astype(int)
    for suffix in ("", "_1M", "_sign"):
        tests["holm18" + suffix] = tests.groupby("metric")["p" + suffix].transform(holm)
    return filters, ranking, tests, sources


def check(filters, rankings, tests, sources):
    """Compare independent reconstructions at their published precision."""
    def compare(x, y, keys, columns):
        a, b = [v.set_index(keys, verify_integrity=True).sort_index()[columns] for v in (x, y)]
        pd.testing.assert_index_equal(a.index, b.index)
        np.testing.assert_allclose(a, b, atol=6e-9, rtol=0)
    evidence = RESULTS_DIR / "evidence"
    old = pd.read_csv(evidence / "paired.csv")
    compare(tests, old, KEY + ["metric"], [x for x in old if x in tests and x not in KEY + ["metric"]])
    for metric in METRICS:
        by_source = pd.read_csv(evidence / "paired_sources.csv")
        cols = ["ES", "CS", "delta", "loso"]
        ref = by_source[by_source.metric == metric].rename(columns={"loso_delta": "loso"})
        compare(sources.rename(columns={metric + "_" + c: c for c in cols}), ref,
                KEY + ["source"], ["n"] + cols)
    old = pd.read_csv(RESULTS_DIR / "revision" / "locked_cost_gain.csv").query('subset=="all"')
    old = old.rename(columns={"backbone": "track", **{"G20_ES_minus_CS" + suffix: "reduction" + suffix
                                                      for suffix in ("", "_lo", "_hi")}})
    cols = [c + suffix for c in MEASURES if not c.startswith("D_") for suffix in ("", "_lo", "_hi")]
    compare(filters, old, KEY + ["method"], ["n", "sources"] + cols)
    # Match the separate donor-specific AP summaries, including the naive arm.
    details = pd.read_csv(evidence / "paired_details.csv")
    order = details.assign(diff=details.gain_3a - details.gain_std).pivot(index=KEY, columns="donor", values="diff")
    compare(rankings, order.reset_index(), KEY, ["naive", "ES"])
    assert len(tests) == 36 and len(filters) == 54 and len(rankings) == 18 and len(sources) == 225


def summarize(filters):
    rows = []
    by_method = filters.assign(morph="all")
    for (method, morph), g in pd.concat([filters, by_method]).groupby(["method", "morph"]):
        narrowed = g.D_filtered.abs() < g.D_dirty.abs()
        win = (g.ES_delta20 > 0) & (g.CS_delta20 > 0)
        loss = (g.ES_delta20 < 0) & (g.CS_delta20 < 0)
        row = dict(method=method, morph=morph, cells=len(g), narrowed=narrowed.sum(),
                   both_improve=win.sum(), narrowed_both_improve=(narrowed & win).sum(),
                   both_lose=loss.sum(), narrowed_both_lose=(narrowed & loss).sum(),
                   ES_loss=(g.ES_delta20 < 0).sum(), CS_loss=(g.CS_delta20 < 0).sum(),
                   CS_positive_G20=(g.CS_G20 > 0).sum(),
                   CS_loss_positive_G20=((g.CS_G20 > 0) & (g.CS_delta20 < 0)).sum(),
                   reduction_positive_CI=(g.reduction_lo > 0).sum())
        for col in MEASURES:
            for stat in ("min", "median", "max"):
                row[col + "_" + stat] = g[col].agg(stat)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    files = load_targets()
    filters, rankings, tests, sources = estimates(files)
    check(filters, rankings, tests, sources)
    summary = summarize(filters)
    OUT.mkdir(exist_ok=True, parents=True)
    outputs = dict(targets=files, filters=filters, rankings=rankings, sources=sources,
                   inference=tests, filter_summary=summary)
    for name, frame in outputs.items():
        assert not frame.isna().any().any()
        frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12f")
    print("Dirty source tests passing Holm at .05")
    print((tests[["holm18", "holm18_1M", "holm18_sign"]] <= .05).groupby(tests.metric).sum())
    print("Opposite mean rankings", rankings.flip.sum(), "of", len(rankings))
    print("Fixed suffix CSVs checked against source, filter and paired summaries.")


if __name__ == "__main__":
    main()
