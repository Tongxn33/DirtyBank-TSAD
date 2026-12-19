"""Audit the Protocol A merge and compare paired within-batch score differences.

Reads cached scores and the manifest only. "base" names the archived per-file
export, not a claim that all legacy jobs used a single model instance.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from paths import CLEAN_MANIFEST, RESULTS_DIR

OUT = RESULTS_DIR / "final/batch"
P2 = RESULTS_DIR / "phase2_experiments"
STREAM = P2 / "stream1_protoA_gaps"
BASE = {
    "R1_PaAno": "task1_r1_paano/{}_r1_paano_3seed.csv",
    "R2_Chronos2": "task1_r2_chronos2/{}_r2_chronos2_only.csv",
    "R3_RawRobust": "task3_r3_protoA/{}_r3_protoA_per_file.csv",
}
S1 = {"R1": "r1_gaps_iqr_3seed", "R2": "r2_iqr_grid", "R3": "r3_gaps_iqr"}
D, A, STD, IQR, O = "dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb"
TRAD = ["order_k10", "order_k20", "b1_w2_ev3nn", "b1_w2_ev5th", "b1_selftrim_w2_10",
        "b2_rank_median", "norma_feat", "softpatch_excl_lof"]
ALL = [D, *TRAD, "order_k_known_rho", A, STD, IQR, O]
# Method-level merge in phase2_pre_stage3_closure.run_mine3_table2_and_cis.
USE_S1 = {
    "R1": {D, A, STD, IQR, O, "order_k20", "b1_w2_ev3nn", "b1_w2_ev5th", "norma_feat"},
    "R2": {STD, IQR},
    "R3": {STD, IQR, "b1_w2_ev3nn"},
}
ALIASES = {STD: "p3b_B8_m3_mad25", "order_k_known_rho": "oracle_exact_rhok_m3"}
EPS = 1e-6  # pp, only to avoid counting numerical ties as local ranking reversals


def read(path):
    return pd.read_csv(path).set_index("file", verify_integrity=True).sort_index()


def check_r2(sp, meta, base, stream, r3):
    """Validate saved metadata and scores and reconstruct expected start counts."""
    idx = meta.index
    assert base.index.equals(idx) and (base.split == sp).all()
    lengths = meta.length - meta.nominal_tr_index
    np.testing.assert_array_equal(base.L_tr, lengths // 2)
    np.testing.assert_array_equal(base.L_ev, lengths - lengths // 2)
    np.testing.assert_array_equal(base.C, meta.channels)
    for key in ["L_tr", "L_ev", "C", "n_dirty_in_bank", "n_dirty_blocks", "rho_win"]:
        np.testing.assert_allclose(base[key], r3.loc[idx, key], rtol=0, atol=1e-12)
    starts = []
    for fn in idx:
        run = json.loads((STREAM / "r2_runs" / sp / (fn[:-4] + ".json")).read_bytes())
        assert (run["file"], run["split"], run["source_group"]) == (fn, sp, meta.at[fn, "source_group"])
        assert run["train_pos"] == stream.at[fn, "train_pos"]
        assert abs(run["rho_win"] - base.at[fn, "rho_win"]) < 1e-12
        assert set(run["metrics"]) == {D, A, STD, IQR, O}
        for method, scores in run["metrics"].items():
            for metric, key in (("AP", "AP"), ("VUS", "VUS_PR")):
                assert abs(scores[key] - stream.at[fn, method + "_" + metric]) < 1e-12
        n = int(base.at[fn, "L_tr"]) - 95
        nq = int(base.at[fn, "L_ev"]) - 95
        refs = np.linspace(0, n - 1, min(n, 2048), dtype=np.int64)
        queries = np.arange(0, nq, 16, dtype=np.int64)
        if queries[-1] != nq - 1:
            queries = np.append(queries, nq - 1)
        assert (np.diff(refs) > 0).all() and 0 <= base.at[fn, "n_dirty_in_bank"] <= len(refs)
        starts.append(dict(file=fn, history=int(base.at[fn, "L_tr"]), evaluation=int(base.at[fn, "L_ev"]),
                           C=int(base.at[fn, "C"]), n_refs=len(refs), n_queries=len(queries)))
    return pd.DataFrame(starts).set_index("file")


def ranges(meta, arrays):
    """Equal file means. Resample sources jointly across the contrast columns."""
    values = pd.DataFrame(arrays, index=meta.index)
    for subset, mask in [("all", meta.train_pos >= 0), ("RD", meta.train_pos > 0), ("ZD", meta.train_pos == 0)]:
        x = values.loc[mask]
        grouped = x.groupby(meta.loc[mask, "source_group"], sort=True)
        counts = grouped.size().to_numpy()
        g = len(counts)
        draws = np.random.default_rng(2027).integers(g, size=(10_000, g))
        weights = np.zeros((len(draws), g), dtype=np.int64)
        np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
        boot = (weights @ grouped.sum().to_numpy()) / (weights @ counts)[:, None]
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        for j, (lhs, rhs, batch) in enumerate(x.columns):
            delta = x[(lhs, rhs, batch)]
            primary = x[(lhs, rhs, "table")]
            tied = delta.abs() <= EPS
            primary_tied = primary.abs() <= EPS
            flips = (~tied & ~primary_tied & ((delta > 0) != (primary > 0)))
            yield dict(subset=subset, n=len(x), sources=g, lhs=lhs, rhs=rhs, batch=batch,
                       mean=delta.mean(), lo=lo[j], hi=hi[j], wins=int((delta > EPS).sum()),
                       ties=int(tied.sum()), losses=int((delta < -EPS).sum()), reversals=int(flips.sum()),
                       tie_changes=int((tied != primary_tied).sum()),
                       mean_change_from_table=(delta - primary).mean(),
                       max_abs_change_from_table=(delta - primary).abs().max())


def main():
    manifest = json.loads(CLEAN_MANIFEST.read_text())["splits"]
    drift, provenance, contrasts, r2_scores = [], [], [], []
    for sp, n in [("U_Eva", 265), ("M_Eva", 138)]:
        bases = {k: read(RESULTS_DIR / path.format(sp)) for k, path in BASE.items()}
        idx = pd.Index(sorted(set.intersection(*(set(b.index) for b in bases.values()))), name="file")
        assert len(idx) == n
        meta = pd.DataFrame(manifest[sp]).set_index("file", verify_integrity=True).loc[idx]
        meta = meta.assign(train_pos=bases["R3_RawRobust"].loc[idx, "train_pos"])
        for name, raw in bases.items():
            rep = name[:2]
            track = rep + "-" + sp[0]
            mix = read(P2 / f"pre_stage3_closure/table2_complete_{name}_{sp}.csv")
            stream = read(STREAM / f"{sp}_{S1[rep]}.csv")
            assert mix.index.equals(idx) and stream.index.equals(idx)
            for frame in [mix, raw.loc[idx], stream]:
                assert frame.source_group.equals(meta.source_group)
                if "train_pos" in frame:
                    np.testing.assert_array_equal(frame.train_pos, meta.train_pos)
            if rep == "R2":
                layout = check_r2(sp, meta, raw, stream, bases["R3_RawRobust"])
            base = raw.loc[idx].rename(columns={
                f"{old}_{metric}": f"{new}_{metric}" for new, old in ALIASES.items() for metric in ("AP", "VUS")})
            assert base.columns.is_unique
            best = max(TRAD, key=lambda m: mix[m + "_AP"].mean())
            for metric in ["AP", "VUS"]:
                batch = {}
                for tag, frame in [("table", mix), ("base", base), ("stream1", stream)]:
                    vals = {m: frame[f"{m}_{metric}"] for m in ALL if f"{m}_{metric}" in frame}
                    scores = pd.DataFrame(vals) * 100.
                    assert np.isfinite(scores.to_numpy()).all() and scores.min().min() >= 0 and scores.max().max() <= 100
                    batch[tag] = scores
                primary = batch["table"]
                assert set(primary) == set(ALL)
                for method in ALL:
                    tag = "stream1" if method in USE_S1[rep] else "base"
                    src = method if tag == "stream1" else ALIASES.get(method, method)
                    np.testing.assert_allclose(primary[method], batch[tag][method], atol=1e-10, rtol=0)
                    provenance.append(dict(track=track, metric=metric, method=method, n=n, batch=tag,
                                           column=f"{src}_{metric}", mean=primary[method].mean(), best_trad_AP=best))
                    if method not in batch["base"] or method not in batch["stream1"]:
                        continue
                    diff = batch["base"][method] - batch["stream1"][method]
                    mag = diff.abs()
                    q = np.percentile(mag, [25, 50, 75, 95])
                    drift.append(dict(track=track, metric=metric, method=method, n=n, mean=diff.mean(),
                                      abs_mean=mag.mean(), abs_q25=q[0], abs_median=q[1], abs_q75=q[2], abs_q95=q[3],
                                      abs_max=mag.max(), max_file=mag.idxmax(), abs_gt_1pp=int((mag > 1).sum())))
                if rep == "R2" and sp == "U_Eva" and metric == "AP":
                    replay = pd.read_csv(RESULTS_DIR / "revision/stride_A.csv")
                    g = replay[replay.stride == 16].set_index("file", verify_integrity=True).sort_index()
                    assert g.index.equals(idx) and g.source.equals(meta.source_group)
                    np.testing.assert_array_equal(g[["Ltr", "Lev", "C"]], layout[["history", "evaluation", "C"]])
                    batch["replay16"] = g[[m for m in ALL if m in g]]
                if rep == "R2":
                    for method in [D, A, STD, IQR, O, best]:
                        x = layout.assign(track=track, source=meta.source_group, train_pos=meta.train_pos,
                                          metric=metric, method=method)
                        for tag, frame in batch.items():
                            if method in frame:
                                x[tag] = frame[method]
                        if "base" in x and "stream1" in x:
                            x["base_minus_stream1"] = x.base - x.stream1
                        r2_scores.append(x.reset_index())
                pairs = [(f, ref) for ref in [D, best] for f in [A, STD, IQR]] + [(A, STD), (A, IQR), (STD, IQR), (O, D)]
                arrays = {(a, b, tag): frame[a] - frame[b] for a, b in pairs for tag, frame in batch.items()
                          if a in frame and b in frame}
                for result in ranges(meta, arrays):
                    contrasts.append(dict(track=track, metric=metric, **result))

    dfs = {"provenance": pd.DataFrame(provenance), "drift": pd.DataFrame(drift),
           "r2_scores": pd.concat(r2_scores, ignore_index=True), "contrasts": pd.DataFrame(contrasts)}
    assert len(dfs["provenance"]) == 6 * 2 * 14 and len(dfs["r2_scores"]) == 403 * 2 * 6
    c = dfs["contrasts"]
    assert (c.wins + c.ties + c.losses == c.n).all()
    # Compare independently reconstructed file-weighted contrasts to the main
    # analysis. revision_a uses differences of means on the same source draws.
    ref = pd.read_csv(RESULTS_DIR / "revision/a_contrasts.csv")
    ref = ref[ref.weight == "file"].rename(columns={"method": "lhs", "opponent": "rhs"})
    audit = ref.merge(c[(c.batch == "table") & (c.subset == "all")],
                      on=["track", "metric", "lhs", "rhs"], validate="one_to_one")
    assert len(audit) == len(ref) == 96
    np.testing.assert_allclose(audit[["mean", "lo", "hi"]], audit[["delta", "ci_low", "ci_high"]],
                               atol=1e-7, rtol=0)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in dfs.items():
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10f")
    print(c.loc[(c.metric == "AP") & (c.subset == "all") & (c.lhs == STD) & (c.rhs == D),
                ["track", "batch", "mean", "lo", "hi", "reversals"]].to_string(index=False))


if __name__ == "__main__":
    main()
