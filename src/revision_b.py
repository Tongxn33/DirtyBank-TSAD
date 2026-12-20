#!/usr/bin/env python3
"""Rebuild Protocol B Tables 5 and 6 with duplicate and source sensitivity.

Run python -B src/revision_b.py. Inputs are the saved per-run metrics and
CLEAN_MANIFEST. No raw signals, model inference or GPU are required.

All units are percentage points. A file contributes its mean over 3 paired
seeds. In sha256 mode, average those file means within each hash before any
across-unit aggregation. Bootstrap entire sources, preserving all units in
each selected source. The repeated clean comparison counts just once per
track. Holm families are separate by protocol, weighting, metric and
contrast, with 18 cells for bank/macro comparisons, 6 for encoder or clean
comparisons. A second, broader Holm-54 covers all three macro-vs-Dirty
Delta20 comparisons in one protocol, weighting and metric. CIs are nominal.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

for thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_var] = "1"

import numpy as np
import pandas as pd

from paths import CLEAN_MANIFEST, RESULTS_DIR
from phase3_verify_manuscript import RHOS_PCT, SEEDS, breakeven_rate

OUT = RESULTS_DIR / "revision"
P2 = RESULTS_DIR / "phase2_experiments"
S4 = RESULTS_DIR / "stage4_closure"
MORPHS = ("M1_SingleLong", "M2_LocalOutbreak", "M3_HighFreqRecur")
TRACKS = {"R1": "r1_paano", "R2": "r2_chronos2", "R3": "r3_raw"}
PROTOCOLS = {"EventSplit": "event_split", "CrossDedup": "cross_series"}
TRAD = ("order_k10", "order_k20", "b1_w2_ev5th", "b1_selftrim_w2_10",
        "b2_rank_median", "norma_feat", "softpatch_excl_lof")
METHODS = {"dirty": "dirty_3nn", "orcb": "oracle_cb", "3a": "p3a_B10_m4",
           "std": "p3b_B8_m3_mad25"}
KEY = ["file", "seed"]
GROUP = ["protocol", "weighting", "track", "split", "morph"]
BOOT = 10_000


def load_runs(proto, track, split, names):
    """R1/R3 JSONs are in 0..1, R2 cells and A3 paired reruns are in 0..100."""
    if track == "R2":
        raw = pd.read_csv(P2 / f"stream2_r2_protoB/{proto}_{split}_all_cells.csv")
        raw = raw[raw.file.isin(names)].copy()
        raw.columns = raw.columns.str.replace("p3b_B8_m3_std25", METHODS["std"])
    else:
        bb = TRACKS[track]
        rows = []
        for seed in SEEDS:
            folder = RESULTS_DIR / f"leakfree_protoB_{proto}/{bb}/runs/{split}_seed{seed}"
            for path in sorted(folder.glob("*.json")):
                doc = json.loads(path.read_bytes())
                if doc["file"] not in names:
                    continue
                if (doc["protocol"], doc["backbone"], doc["split"], doc["seed"]) != (proto, bb, split, seed):
                    raise ValueError(f"Inconsistent run metadata in {path}")
                for c in doc["cells"].values():
                    row = dict(file=doc["file"], seed=seed, morph=c["morph"], rho=c["rho_target"])
                    for method, scores in c["metrics"].items():
                        row[method + "_AP"] = 100 * scores["AP"]
                        row[method + "_VUS"] = 100 * scores["VUS_PR"]
                    rows.append(row)
        raw = pd.DataFrame(rows)
    raw["rate"] = (100 * raw["rho"]).round().astype(int)
    np.testing.assert_allclose(raw["rate"], 100 * raw["rho"], atol=1e-6)
    return raw.set_index(["morph", "rate", *KEY], verify_integrity=True).sort_index()


def aligned(df, index):
    if not df.index.is_unique or not df.index.sort_values().equals(index):
        raise ValueError(f"Unpaired inputs: missing {index.difference(df.index)[:3]}, "
                         f"extra {df.index.difference(index)[:3]}")
    return df.reindex(index)


def pair_cells(runs, rerun, enc, morph, index):
    """Build per-(file,seed) paired contrasts before taking any means."""
    clean = aligned(runs.loc["Clean", 0], index)
    sweep = {r: aligned(runs.loc[morph, r], index) for r in (2, 5, 10, 20)}
    end = sweep[20]
    alt = aligned(rerun.loc[morph], index) if rerun is not None else None
    data = {}
    for metric in ("AP", "VUS"):
        suffix = "_" + metric
        dirty, orcb = end["dirty_3nn" + suffix], end["oracle_cb" + suffix]
        data["dirty0" + suffix] = clean["dirty_3nn" + suffix]
        data["dirty20" + suffix] = dirty
        data["orcb20" + suffix] = orcb
        data["bank_loss" + suffix] = dirty - orcb
        for tag in ("3a", "std"):
            data[tag + "_d20" + suffix] = end[METHODS[tag] + suffix] - dirty
        if alt is None:
            matched_dirty, matched_std = dirty, end[METHODS["std"] + suffix]
            iqr = end["p3b_B8_m3_iqr25" + suffix]
        else:
            matched_dirty, matched_std = alt["dirty20" + suffix], alt["std20" + suffix]
            iqr = alt["iqr20" + suffix]
        data["iqr_d20" + suffix] = iqr - matched_dirty
        data["std_iqr_d20" + suffix] = matched_std - iqr
        data["std_rerun_drift" + suffix] = matched_std - end[METHODS["std"] + suffix]
        data["dirty_rerun_drift" + suffix] = matched_dirty - dirty

    for tag in ("3a", "std"):
        for r, frame in {0: clean, **sweep}.items():
            if r != 20:
                data[f"{tag}_d{r}_AP"] = frame[METHODS[tag] + "_AP"] - frame["dirty_3nn_AP"]
    if alt is None:
        iqr0 = clean["p3b_B8_m3_iqr25_AP"]
        data["iqr_d0_AP"] = iqr0 - clean["dirty_3nn_AP"]
        data["std_iqr_d0_AP"] = clean[METHODS["std"] + "_AP"] - iqr0
    else:
        data["iqr_d0_AP"] = alt.iqr0_AP - alt.dirty0_AP
        data["std_iqr_d0_AP"] = alt.std0_AP - alt.iqr0_AP
    for tag in ("3a", "std", "iqr", "std_iqr"):
        data[tag + "_G20_AP"] = data[tag + "_d20_AP"] - data[tag + "_d0_AP"]
    for method in TRAD:
        data[method] = end[method + "_AP"] - end["dirty_3nn_AP"]
    if enc is not None:
        e = aligned(enc.loc[morph], index)
        for tag, method in METHODS.items():
            np.testing.assert_allclose(end[method + "_AP"], e["cleanEnc_" + method + "_AP"], atol=1e-8)
            data["DirtyEnc_" + tag + "_AP"] = e["dirtyEnc_" + method + "_AP"]
        cc, cd = data["orcb20_AP"], data["dirty20_AP"]
        dc, dd = data["DirtyEnc_orcb_AP"], data["DirtyEnc_dirty_AP"]
        data["DC_CC_AP"], data["DD_CD_AP"], data["DD_DC_AP"] = dc - cc, dd - cd, dd - dc
        data["encoder_interaction_AP"] = (dd - cd) - (dc - cc)
        for tag in ("3a", "std"):
            m = data["DirtyEnc_" + tag + "_AP"]
            data["DirtyEnc_" + tag + "_d20_AP"] = m - dd
            data[tag + "_enc_shift_AP"] = m - end[METHODS[tag] + "_AP"]
    frame = pd.DataFrame(data, index=index)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Missing or non-finite cells for {morph}")
    return frame


@lru_cache(None)
def source_counts(g):
    # Same draws as stage4_partB_aggregations.cluster_boot_ci_and_p, batched.
    picks = np.random.default_rng(2027).integers(g, size=(BOOT, g))
    return np.stack([(picks == j).sum(axis=1) for j in range(g)], axis=1)


def infer(meta, units, contrasts, effects, loso):
    """Compute all contrasts on identical draws with exact unit-count denominators."""
    agg = units.groupby("source_group", sort=True)[contrasts]
    sums = agg.sum().to_numpy()
    n = agg.size().to_numpy()
    src = agg.size().index.to_numpy()
    w = source_counts(len(src))
    boot = (w @ sums) / (w @ n)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    smaller = np.minimum((boot <= 0).sum(axis=0), (boot >= 0).sum(axis=0))
    p = np.minimum(1.0, 2 * (smaller + 1) / (BOOT + 1))
    estimates = sums.sum(axis=0) / n.sum()
    omit = (sums.sum(axis=0) - sums) / (n.sum() - n[:, None])
    for j, name in enumerate(contrasts):
        contrast, metric = name.rsplit("_", 1)
        # The clean condition is shared by M1, M2 and M3.
        if contrast.endswith("_d0") and meta["morph"] != "M1":
            continue
        ident = dict(meta, contrast=contrast, metric=metric)
        if contrast.endswith("_d0"):
            ident["morph"] = "Clean"
        effects.append(dict(
            **ident, estimate=estimates[j], ci_lo=lo[j], ci_hi=hi[j],
            ci_direction="+" if lo[j] > 0 else "-" if hi[j] < 0 else "overlap",
            p_raw=p[j], positive_sources=int((sums[:, j] > 0).sum()),
            loso_min=omit[:, j].min(), loso_max=omit[:, j].max(),
            source_at_min=src[omit[:, j].argmin()], source_at_max=src[omit[:, j].argmax()],
            all_loso_same_sign=bool(np.all(omit[:, j] * estimates[j] > 0))))
        loso.extend(dict(**ident, excluded_source=s, remaining_units=n.sum()-n[i],
                         estimate=omit[i,j], source_mean=sums[i,j]/n[i]) for i,s in enumerate(src))


def holm(p):
    ordered = p.sort_values(kind="stable")
    corrected = (ordered * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    return corrected.reindex(p.index)


def adjust(effects):
    df = pd.DataFrame(effects)
    keys = ["protocol", "weighting", "metric"]
    families = df.groupby(keys + ["contrast"])["p_raw"]
    df["holm_n"] = families.transform("size")
    df["p_holm"] = families.transform(holm)
    primary = df["contrast"].isin(["3a_d20", "std_d20", "iqr_d20"])
    broad = df[primary].groupby(keys)["p_raw"]
    if not broad.size().eq(54).all() or not df.holm_n.isin([6,18]).all():
        raise ValueError("Incomplete Holm family")
    df.loc[primary, "p_holm54"] = broad.transform(holm)
    return df


def validate_stage9(effects):
    """Match the independent original 36 x 3 nominal bootstrap summaries."""
    original = json.loads((S4 / "stage9_table5_cis.json").read_bytes())["rows"]
    lookup = {(r["protocol"],r["backbone"],r["split"],r["morph"][:2]): r for r in original}
    names = {"3a_d20": "macro_3a_minus_dirty20_AP", "std_d20": "macro_3bstd_minus_dirty20_AP",
             "std_iqr_d20": "macro_3bstd_minus_3biqr20_AP"}
    sub = effects[(effects.weighting == "file") & (effects.metric == "AP") & effects.contrast.isin(names)]
    if len(sub) != 108:
        raise ValueError("Expected 108 stage 9 comparisons")
    for r in sub.itertuples():
        ref = lookup[PROTOCOLS[r.protocol], TRACKS[r.track], r.split, r.morph][names[r.contrast]]
        np.testing.assert_allclose([r.estimate,r.ci_lo,r.ci_hi],
                                   [ref["mean_raw"],ref["ci_lo_raw"],ref["ci_hi_raw"]], rtol=0, atol=5.1e-7)
        np.testing.assert_allclose(r.p_raw, ref["p_two_sided"], rtol=0, atol=5.1e-6)


def summarize(effects):
    keys = ["protocol", "weighting", "metric", "contrast"]
    df = effects.assign(positive=effects.estimate > 0, negative=effects.estimate < 0,
                        ci_pos=effects.ci_lo > 0, ci_neg=effects.ci_hi < 0,
                        holm_pos=(effects.estimate > 0) & (effects.p_holm < .05),
                        holm_neg=(effects.estimate < 0) & (effects.p_holm < .05))
    return df.groupby(keys, as_index=False).agg(
        n=("estimate","size"), positive=("positive","sum"), negative=("negative","sum"),
        ci_pos=("ci_pos","sum"), ci_neg=("ci_neg","sum"), holm_pos=("holm_pos","sum"),
        holm_neg=("holm_neg","sum"), all_loso_same_sign=("all_loso_same_sign","sum"))


def main():
    manifest = json.loads(CLEAN_MANIFEST.read_bytes())["splits"]
    keep = json.loads((P2 / "pre_stage3_closure/dedup_cross_series_cohorts.json").read_bytes())
    a3 = pd.read_csv(S4 / "exp_A3_anchors_iqr/a3_protoB_iqr_r1_r3_all_cells.csv")
    a3 = a3.set_index(["protocol","backbone","split","morph",*KEY], verify_integrity=True).sort_index()
    tables, encoders, effects, loso, sources = [], [], [], [], []
    per_seed = []
    for label, proto in PROTOCOLS.items():
        for split in ("U_Eva", "M_Eva"):
            recs = pd.DataFrame(manifest[split]).set_index("file", verify_integrity=True)
            enc = pd.read_csv(RESULTS_DIR / f"leakfree_protoB_{proto}/r1_paano/{split}_encoder_immunity_r20_allseeds.csv")
            files = set(enc.file) if label == "EventSplit" else set(keep[split + ("_keep_290" if split == "U_Eva" else "_keep_131")])
            ids = recs.loc[sorted(files), ["source_group","sha256"]]
            if ids.isna().any().any() or not ids.groupby("sha256").source_group.nunique().eq(1).all():
                raise ValueError("Each SHA must have exactly one source")
            if label == "CrossDedup" and not ids.sha256.is_unique:
                raise ValueError("CrossDedup targets must be unique")
            index = pd.MultiIndex.from_product([ids.index, SEEDS], names=KEY)
            enc = enc[enc.file.isin(files)].set_index(["morph",*KEY], verify_integrity=True).sort_index()
            print(label, split, len(ids), "files ->", ids.sha256.nunique(), "hashes", flush=True)
            for source, subset in ids.groupby("source_group"):
                sources.append(dict(protocol=label,split=split,source=source,files=len(subset),
                                    hashes=subset.sha256.nunique(),extra_files=len(subset)-subset.sha256.nunique()))
            for track, bb in TRACKS.items():
                raw = load_runs(proto, track, split, files)
                alt = None if track == "R2" else a3.loc[proto, bb, split]
                for morph in MORPHS:
                    paired = pair_cells(raw, alt, enc if track == "R1" else None, morph, index)
                    file_means = paired.groupby("file").mean().join(ids)
                    for weighting in ("file", "sha256"):
                        units = file_means if weighting == "file" else file_means.groupby(
                            ["sha256","source_group"],as_index=False).mean(numeric_only=True)
                        meta = dict(protocol=label,weighting=weighting,track=track,split=split,morph=morph[:2],
                                    n_files=len(ids),n_units=len(units),n_sources=ids.source_group.nunique())
                        means = units[paired.columns].mean()
                        keys = ["bank_loss_AP","3a_d20_AP","std_d20_AP","iqr_d20_AP","std_iqr_d20_AP"]
                        replica = paired[keys].reset_index().join(ids.sha256, on="file")
                        if weighting=="sha256":
                            replica=replica.groupby(["seed","sha256"],as_index=False)[keys].mean()
                        rep_mean=replica.groupby("seed")[keys].mean()
                        np.testing.assert_allclose(rep_mean.mean(), means[keys], atol=1.e-8)
                        for seed, block in rep_mean.iterrows():
                            per_seed.append(dict(**meta,seed=seed,**block.to_dict()))
                        row = dict(meta)
                        for name in paired.columns:
                            if name.startswith(("dirty","orcb","bank_loss","std_rerun","3a_d","std_d","iqr_d","std_iqr_")) or "_G20_" in name:
                                row[name] = means[name]
                        for tag in ("3a","std"):
                            curve = [means[f"{tag}_d{int(r)}_AP"] for r in RHOS_PCT]
                            rate = breakeven_rate([0.0]*len(curve),curve)
                            row[tag+"_rho_star_pct"] = ">20" if rate is None else f"{rate:.6f}"
                        trad = means[list(TRAD)]
                        row.update(best_trad=trad.idxmax(),best_trad_d20_AP=trad.max(),
                                   order_k10_d20_AP=trad.order_k10,order_k20_d20_AP=trad.order_k20)
                        tables.append(row)
                        infer_cols = [c for c in paired if any(t in c for t in ("_d0_", "_d20_", "_G20_", "bank_loss"))]
                        if track == "R1":
                            sd_frame = paired["DC_CC_AP"].unstack("seed")
                            if weighting == "sha256":
                                sd_frame = sd_frame.groupby(ids.sha256).mean()
                            enc_row = dict(meta,CC=means.orcb20_AP,CD=means.dirty20_AP,
                                           DC=means.DirtyEnc_orcb_AP,DD=means.DirtyEnc_dirty_AP,
                                           DC_CC_seed_sd=sd_frame.mean().std(ddof=1))
                            for name in paired:
                                if name.startswith(("DirtyEnc_3a","DirtyEnc_std","DC_CC","DD_","encoder_")) or "_enc_shift" in name:
                                    enc_row[name] = means[name]
                                    if name not in ("DirtyEnc_3a_AP","DirtyEnc_std_AP") and name not in infer_cols:
                                        infer_cols.append(name)
                            encoders.append(enc_row)
                        infer(meta, units, infer_cols, effects, loso)
    effects = adjust(effects)
    validate_stage9(effects)
    OUT.mkdir(exist_ok=True,parents=True)
    for name, df in [("table5",pd.DataFrame(tables)),("table6",pd.DataFrame(encoders)),
                     ("contrasts",effects),("loso",pd.DataFrame(loso)),("sources",pd.DataFrame(sources)),
                     ("summary",summarize(effects)), ("by_seed",pd.DataFrame(per_seed))]:
        if name in ("table5","table6","contrasts"):
            df = df.sort_values(GROUP, kind="stable")
        df.to_csv(OUT / f"b_{name}.csv", index=False, float_format="%.10g")
        print(f"b_{name}.csv  {len(df)} rows")
    print("Reproduced all 108 previous AP estimates, nominal intervals and p-values.")


if __name__ == "__main__":
    main()
