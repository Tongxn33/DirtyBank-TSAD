#!/usr/bin/env python3
"""
Stage 9 Zero-Retrain Table 5 (Protocol B) 10,000-resample source-cluster Bootstrap 95% CIs.
Computes paired source-cluster CIs (seed=2027, n_boot=10000) across all 36 rows of Table 5
(18 B_EventSplit + 18 B_CrossSeries_Dedup) for:
  1) Macro-3a - Dirty 3-NN (Delta_20 AP)
  2) Macro-3b-std - Dirty 3-NN (Delta_20 AP)
  3) Macro-3b-std - Macro-3b-IQR (Delta_20 AP)
Writes results/stage4_closure/stage9_table5_cis.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT  # noqa: E402
from stage4_partB_aggregations import cluster_boot_ci_and_p  # noqa: E402

DEDUP_JSON = REPO_ROOT / "results/phase2_experiments/pre_stage3_closure/dedup_cross_series_cohorts.json"
A3_IQR_CSV = REPO_ROOT / "results/stage4_closure/exp_A3_anchors_iqr/a3_protoB_iqr_r1_r3_all_cells.csv"
OUT_JSON = REPO_ROOT / "results/stage4_closure/stage9_table5_cis.json"

MORPHS = ["M1_SingleLong", "M2_LocalOutbreak", "M3_HighFreqRecur"]


def load_r1_r3_per_file(proto: str, bb: str, sp: str, keep_files: set[str] | None) -> pd.DataFrame:
    p = REPO_ROOT / f"results/leakfree_protoB_{proto}/{bb}/{sp}_leakfree_{proto}_{bb}_mean.csv"
    df = pd.read_csv(p)
    df = df[df["rho_pct"] == 20].copy()
    if keep_files is not None:
        df = df[df["file"].isin(keep_files)].copy()
    return df[["file", "source_group", "morph", "dirty_3nn_AP", "p3a_B10_m4_AP", "p3b_B8_m3_mad25_AP"]].rename(
        columns={"p3b_B8_m3_mad25_AP": "p3b_std_AP"}
    )


def load_r2_per_file(proto: str, sp: str, src_map: dict[str, str], keep_files: set[str] | None) -> pd.DataFrame:
    p = REPO_ROOT / f"results/phase2_experiments/stream2_r2_protoB/{proto}_{sp}_all_cells.csv"
    df = pd.read_csv(p)
    df = df[np.isclose(df["rho"], 0.20)].copy()
    if keep_files is not None:
        df = df[df["file"].isin(keep_files)].copy()
    g = df.groupby(["file", "morph"], as_index=False)[
        ["dirty_3nn_AP", "p3a_B10_m4_AP", "p3b_B8_m3_std25_AP", "p3b_B8_m3_iqr25_AP"]
    ].mean()
    g["source_group"] = g["file"].map(src_map)
    return g.rename(columns={"p3b_B8_m3_std25_AP": "p3b_std_AP", "p3b_B8_m3_iqr25_AP": "p3b_iqr_AP"})


def main() -> None:
    manifest = json.loads(CLEAN_MANIFEST.read_text())
    dedup = json.loads(DEDUP_JSON.read_text())
    src_map = {
        sp: {r["file"]: r["source_group"] for r in manifest["splits"][sp]}
        for sp in ("U_Eva", "M_Eva")
    }
    a3_all = pd.read_csv(A3_IQR_CSV)

    rows_out: list[dict[str, Any]] = []
    for proto in ("event_split", "cross_series"):
        for bb in ("r1_paano", "r2_chronos2", "r3_raw"):
            for sp in ("U_Eva", "M_Eva"):
                keep = None
                if proto == "cross_series":
                    keep = set(dedup["U_Eva_keep_290" if sp == "U_Eva" else "M_Eva_keep_131"])

                if bb == "r2_chronos2":
                    df_base = load_r2_per_file(proto, sp, src_map[sp], keep)
                    df_iqr = df_base[["file", "morph", "p3b_std_AP", "p3b_iqr_AP"]].rename(
                        columns={"p3b_std_AP": "std20_AP", "p3b_iqr_AP": "iqr20_AP"}
                    )
                else:
                    df_base = load_r1_r3_per_file(proto, bb, sp, keep)
                    sub_a3 = a3_all[
                        (a3_all["protocol"] == proto)
                        & (a3_all["backbone"] == bb)
                        & (a3_all["split"] == sp)
                    ]
                    if keep is not None:
                        sub_a3 = sub_a3[sub_a3["file"].isin(keep)]
                    df_iqr = sub_a3.groupby(["file", "morph"], as_index=False)[["std20_AP", "iqr20_AP"]].mean()

                merged = df_base.merge(df_iqr, on=["file", "morph"], how="inner")
                assert len(merged) == len(df_base), f"Merge mismatch {proto} {bb} {sp}: {len(merged)} vs {len(df_base)}"

                for morph in MORPHS:
                    sub = merged[merged["morph"] == morph].sort_values("file").reset_index(drop=True)
                    groups = sub["source_group"].tolist()
                    ci_3a = cluster_boot_ci_and_p((sub["p3a_B10_m4_AP"] - sub["dirty_3nn_AP"]).to_numpy(), groups, n_boot=10000, seed=2027)
                    ci_3b = cluster_boot_ci_and_p((sub["p3b_std_AP"] - sub["dirty_3nn_AP"]).to_numpy(), groups, n_boot=10000, seed=2027)
                    ci_std_vs_iqr = cluster_boot_ci_and_p((sub["std20_AP"] - sub["iqr20_AP"]).to_numpy(), groups, n_boot=10000, seed=2027)
                    rows_out.append({
                        "protocol": proto,
                        "backbone": bb,
                        "split": sp,
                        "morph": morph,
                        "n_files": int(len(sub)),
                        "n_sources": int(len(set(groups))),
                        "macro_3a_minus_dirty20_AP": ci_3a,
                        "macro_3bstd_minus_dirty20_AP": ci_3b,
                        "macro_3bstd_minus_3biqr20_AP": ci_std_vs_iqr,
                    })

    # Compute exact summary counts for prose using unrounded CI bounds
    def summarize_regime(proto_name: str) -> dict[str, Any]:
        sub = [r for r in rows_out if r["protocol"] == proto_name]
        m12 = [r for r in sub if r["morph"] in ("M1_SingleLong", "M2_LocalOutbreak")]
        def _lo(d: dict[str, Any]) -> float:
            return float(d.get("ci_lo_raw", d["ci_lo"]))
        def _hi(d: dict[str, Any]) -> float:
            return float(d.get("ci_hi_raw", d["ci_hi"]))
        def _mu(d: dict[str, Any]) -> float:
            return float(d.get("mean_raw", d["mean"]))
        return {
            "total_rows": len(sub),
            "3a_gt_dirty_point": sum(1 for r in sub if _mu(r["macro_3a_minus_dirty20_AP"]) > 0),
            "3a_lt_dirty_point": sum(1 for r in sub if _mu(r["macro_3a_minus_dirty20_AP"]) < 0),
            "3a_gt_dirty_ci_sig": sum(1 for r in sub if _lo(r["macro_3a_minus_dirty20_AP"]) > 0),
            "3a_lt_dirty_ci_sig": sum(1 for r in sub if _hi(r["macro_3a_minus_dirty20_AP"]) < 0),
            "3a_m12_gt_dirty_ci_sig": sum(1 for r in m12 if _lo(r["macro_3a_minus_dirty20_AP"]) > 0),
            "3bstd_gt_dirty_point": sum(1 for r in sub if _mu(r["macro_3bstd_minus_dirty20_AP"]) > 0),
            "3bstd_gt_dirty_ci_sig": sum(1 for r in sub if _lo(r["macro_3bstd_minus_dirty20_AP"]) > 0),
            "3bstd_lt_dirty_ci_sig": sum(1 for r in sub if _hi(r["macro_3bstd_minus_dirty20_AP"]) < 0),
            "3bstd_m12_gt_dirty_ci_sig": sum(1 for r in m12 if _lo(r["macro_3bstd_minus_dirty20_AP"]) > 0),
            "3bstd_ge_3biqr_point": sum(1 for r in sub if _mu(r["macro_3bstd_minus_3biqr20_AP"]) >= 0),
            "3bstd_gt_3biqr_ci_sig": sum(1 for r in sub if _lo(r["macro_3bstd_minus_3biqr20_AP"]) > 0),
            "3bstd_lt_3biqr_ci_sig": sum(1 for r in sub if _hi(r["macro_3bstd_minus_3biqr20_AP"]) < 0),
            "3bstd_m12_gt_3biqr_ci_sig": sum(1 for r in m12 if _lo(r["macro_3bstd_minus_3biqr20_AP"]) > 0),
        }

    out = {
        "n_boot": 10000,
        "seed": 2027,
        "summary": {
            "event_split": summarize_regime("event_split"),
            "cross_series": summarize_regime("cross_series"),
        },
        "rows": rows_out,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[SAVED] {OUT_JSON}")
    print("\n=== STAGE 9 TABLE 5 CI SUMMARY ===")
    print(json.dumps(out["summary"], indent=2))
    print("\n=== PER-ROW TABLE 5 CIs (10,000-resample cluster bootstrap) ===")
    for r in rows_out:
        a = r["macro_3a_minus_dirty20_AP"]
        b = r["macro_3bstd_minus_dirty20_AP"]
        q = r["macro_3bstd_minus_3biqr20_AP"]
        print(
            f"{r['protocol']:12s} {r['backbone']:11s} {r['split']:5s} {r['morph'][:2]} (n={r['n_files']:3d}) | "
            f"3a-D: {a['mean']:+6.2f} [{a['ci_lo']:+6.2f},{a['ci_hi']:+6.2f}] {'*' if a['ci_sig'] else ' '} | "
            f"3b-D: {b['mean']:+6.2f} [{b['ci_lo']:+6.2f},{b['ci_hi']:+6.2f}] {'*' if b['ci_sig'] else ' '} | "
            f"std-iqr: {q['mean']:+5.2f} [{q['ci_lo']:+5.2f},{q['ci_hi']:+5.2f}] {'*' if q['ci_sig'] else ' '}"
        )


if __name__ == "__main__":
    main()
