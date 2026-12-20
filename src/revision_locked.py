"""Paired cost/gain and donor diagnostics on the exact Table 2 population.

AP changes are in points. Each target supplies one shared clean baseline for ES
and CS within each seed. First average paired seed effects per file, then files
equally. The full and long-prefix panels use 10,000 paired source-cluster
percentile draws. CIs are marginal diagnostics. Tiny clipping strata are
reported by source, without significance claims. LOSO removes a source from
aggregation, never retraining the model or changing the donor pools.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from paths import CLEAN_MANIFEST, RESULTS_DIR

A1 = RESULTS_DIR / "stage4_closure/exp_A1_leakage"
OUT = RESULTS_DIR / "revision"
SIZES = {"U_Eva":129, "M_Eva":84}
METHODS = {"3a":"p3a_B10_m4", "3b-std":"p3b_B8_m3_std25", "3b-IQR":"p3b_B8_m3_iqr25"}
DONORS = {"ES":"EventSplit_SameSuffix", "CS":"CrossSeries_Dedup_SameSuffix"}
MORPHS = ["M1_SingleLong", "M2_LocalOutbreak", "M3_HighFreqRecur"]


def targets():
    manifest = json.loads(CLEAN_MANIFEST.read_text())["splits"]
    flags = pd.read_csv(OUT / "locked_clipping.csv").set_index(["split","file"], verify_integrity=True)
    assert set(flags.index.get_level_values("split")) == set(SIZES)
    assert ((flags.cells_changed > 0) == (flags.ever_clipped == 1)).all()
    data = []
    for split, size in SIZES.items():
        records = {rec["file"]:rec for rec in manifest[split]}
        selected = set(flags.loc[split].index)
        assert len({records[fn]["sha256"] for fn in selected}) == len(selected) == size
        for backbone in ("r1_paano", "r2_chronos2", "r3_raw"):
            runs = sorted((A1/"runs"/backbone/split).glob("*.json"))
            assert len(runs) == size and {p.stem+".csv" for p in runs} == selected
            for path in runs:
                obj = json.loads(path.read_text())
                fn = obj["file"]
                rec = records[fn]
                assert obj["source_group"] == rec["source_group"] and fn == path.stem+".csv"
                assert set(obj["seeds"]) == {"2027","2028","2029"}
                for seed in obj["seeds"].values():
                    m = seed["metrics"]
                    clean = m["Clean_0"]
                    for morph in MORPHS:
                        tags = {d: morph+"::"+label for d,label in DONORS.items()}
                        r = dict(split=split, backbone=backbone, morph=morph, file=fn, source=rec["source_group"],
                                 Ltr=int(rec["nominal_tr_index"]), clipped=flags.loc[(split,fn),"ever_clipped"])
                        r["delta_prov"] = 100 * (m[tags["CS"]]["dirty_3nn"]["AP"] - m[tags["ES"]]["dirty_3nn"]["AP"])
                        r["hit_ES_minus_CS"] = 100 * (seed["hit_rates"][tags["ES"]] - seed["hit_rates"][tags["CS"]])
                        for name, method in METHODS.items():
                            d0 = 100 * (clean[method]["AP"] - clean["dirty_3nn"]["AP"])
                            r[name+"_delta0"] = d0
                            for d, tag in tags.items():
                                d20 = 100 * (m[tag][method]["AP"] - m[tag]["dirty_3nn"]["AP"])
                                r[name+"_"+d+"_delta20"] = d20
                                r[name+"_"+d+"_G20"] = d20 - d0
                            # Paired differences of gains and net gains coincide, given the shared clean score.
                            r[name+"_G20_ES_minus_CS"] = r[name+"_ES_G20"] - r[name+"_CS_G20"]
                        data.append(r)
    frame = pd.DataFrame(data)
    assert np.isfinite(frame.select_dtypes("number")).all().all()
    return frame.groupby(["split","backbone","morph","file","source","Ltr","clipped"], as_index=False).mean()


def bootstrap(panel):
    # Same RNG and sorted cluster list as stage4_partB_aggregations.py.
    x = panel.loc[:, "delta_prov":]
    sums = x.groupby(panel.source).sum().to_numpy()
    sizes = panel.groupby("source").size().to_numpy()
    G = len(sizes)
    picks = np.random.default_rng(2027).integers(G, size=(10000, G))
    w = np.array([np.bincount(row, minlength=G) for row in picks])
    draws = (w @ sums) / (w @ sizes)[:,None]
    return pd.DataFrame(np.percentile(draws, [2.5,97.5], axis=0), columns=x.columns, index=["lo","hi"])


def main():
    OUT.mkdir(exist_ok=True)
    df = targets()
    all_cells = json.loads((A1/"exp_A1_summary.json").read_text())["rows"]
    ref = {(c["split"],c["backbone"],c["morph"]):c for c in all_cells}
    strat = json.loads((RESULTS_DIR/"stage4_closure/stage13_scientific_enhancements.json").read_text())
    unclipped_ref = strat["task6_clipping_and_exathlon_pool"]["target_level_stratification"]
    gains, prov, sources = [], [], []
    for (split, b, morph), g in df.groupby(["split","backbone","morph"]):
        assert len(g) == SIZES[split]
        for d, original in DONORS.items():
            for name, col in zip(METHODS, ["m3a_d20_AP","m3b_std_d20_AP","m3b_iqr_d20_AP"]):
                assert abs(g[name+"_"+d+"_delta20"].mean()-ref[split,b,morph][original][col]) <= 0.005001
        for subset, x in [("all",g), ("Ltr_ge_960",g[g.Ltr>=960]), ("never_clipped",g[g.clipped==0])]:
            if subset == "never_clipped":
                key = f"{b}__{split}__{morph}"
                check = unclipped_ref[key]["unclipped_targets"]
                assert abs(x.delta_prov.mean()-check["delta_prov_AP"]["mean_raw"]) < 1e-6
                assert x.source.nunique() == check["n_sources"] and len(x) == check["n_targets"]
            part = dict(subset=subset, split=split[0], backbone=b[:2].upper(), morph=morph[:2])
            info = dict(**part, n=len(x), sources=x.source.nunique(), median_Ltr=x.Ltr.median())
            by_source = x.groupby("source")
            loo = []
            for src, sub in by_source:
                left = x[x.source != src]
                loo.append(left.delta_prov.mean())
                sources.append(dict(**part, source=src, n=len(sub), delta_prov=sub.delta_prov.mean(),
                                    hit_ES_minus_CS=sub.hit_ES_minus_CS.mean(), loso_delta_prov=loo[-1],
                                    loso_hit_ES_minus_CS=left.hit_ES_minus_CS.mean()))
            prov.append(dict(**info, delta_prov=x.delta_prov.mean(), hit_ES_minus_CS=x.hit_ES_minus_CS.mean(),
                             positive_sources=int((by_source.delta_prov.mean()>0).sum()),
                             source_macro=by_source.delta_prov.mean().mean(), min_loso=min(loo), max_loso=max(loo)))
            if subset == "never_clipped":
                continue
            ci = bootstrap(x)
            for name in METHODS:
                cols = [c for c in ci if c.startswith(name+"_")]
                row = dict(**info, method=name)
                for c in cols:
                    k = c[len(name)+1:]
                    row[k] = x[c].mean()
                    row[k+"_lo"],row[k+"_hi"] = ci[c]
                assert abs(row["ES_delta20"] - row["CS_delta20"] - row["G20_ES_minus_CS"]) < 1e-9
                gains.append(row)
    frames = {"cost_gain":pd.DataFrame(gains), "provenance":pd.DataFrame(prov), "source_loso":pd.DataFrame(sources)}
    for name, table in frames.items():
        table.to_csv(OUT/f"locked_{name}.csv", index=False, float_format="%.8f")
    summary = {}
    for (subset, method), group in frames["cost_gain"].groupby(["subset","method"]):
        assert len(group) == 18
        summary[f"{subset}_{method}"] = {
            "ES_losing":int((group.ES_delta20 < 0).sum()), "CS_losing":int((group.CS_delta20 < 0).sum()),
            "CS_losing_despite_positive_gain":int(((group.CS_delta20 < 0) & (group.CS_G20 > 0)).sum()),
            "CS_gain_positive":int((group.CS_G20 > 0).sum()),
            "ES_gain_larger":int((group.G20_ES_minus_CS > 0).sum()),
            "ES_gain_larger_ci_lo_gt0":int((group.G20_ES_minus_CS_lo > 0).sum()),
        }
    for subset, group in frames["provenance"].groupby("subset"):
        summary[subset] = {
            "delta_prov_range": [float(group.delta_prov.min()),float(group.delta_prov.max())],
            "loso_range":[float(group.min_loso.min()),float(group.max_loso.max())],
            "all_loso_positive":int((group.min_loso>0).sum())}
    summary["definition"] = (
        "AP differences in pp. Delta0 uses one shared clean score per target and seed. "
        "ES/CS delta20 = defense minus Dirty at 20%, G20 = delta20 minus delta0. "
        "delta_prov = CS minus ES Dirty AP. hit_ES_minus_CS: fraction of top-3 slots occupied "
        "by injected-window neighbors among evaluation windows overlapping >=1 anomaly, ES minus CS in pp. "
        "Seeds averaged per file before file means. Intervals are 10k source-paired marginal percentile "
        "intervals (seed 2027). LOSO removes one source from aggregation only. Never-clipped targets "
        "have no changed injected entries in any of nine seed/morphology pairs (tolerance 1e-10)."
    )
    payload = json.dumps(summary, indent=2, allow_nan=False)
    (OUT/"locked_summary.json").write_text(payload+"\n")
    print(payload)


if __name__ == "__main__":
    main()
