#!/usr/bin/env python3
"""
Clean, archive-free builder for the active fields of
results/phase1_audit/phase1_audit_summary.json consumed by
downstream figure and verification scripts:
  - task_1_1.scaler_3cohort_summary (from results/task3_scaler_poisoning/M_Eva_scaler_poisoning_per_file.csv)
  - task_1_2_3.static_vs_left_mp_cis (from results/vldb_db_anchors/{U_Eva,M_Eva}_db_anchors_per_file.csv)

Zero dependency on archive_superseded_pre_audit/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import REPO_ROOT  # noqa: E402
from tsbad_eval import cluster_bootstrap_ci  # noqa: E402

OUT_PATH = REPO_ROOT / "results" / "phase1_audit" / "phase1_audit_summary.json"


def build_clean_phase1_summary() -> dict:
    sc_m = pd.read_csv(REPO_ROOT / "results/task3_scaler_poisoning/M_Eva_scaler_poisoning_per_file.csv")
    rd = sc_m["train_pos"].to_numpy() > 0
    zd = ~rd
    scalers = ("StandardScaler", "RobustScaler_sklearn", "MAD_std005", "HighBreakdown")
    sum_c: dict = {}
    for sk in scalers:
        sum_c[sk] = {}
        for qname, mask in [
            ("All-Valid (144)", np.ones(len(sc_m), dtype=bool)),
            ("Real-Dirty (114)", rd),
            ("Zero-Dirty (30)", zd),
        ]:
            sub = sc_m.loc[mask]
            d_a, d_v = float(sub[f"{sk}_dirty_3nn_AP"].mean()), float(sub[f"{sk}_dirty_3nn_VUS"].mean())
            m_a, m_v = float(sub[f"{sk}_p3a_B10_m4_AP"].mean()), float(sub[f"{sk}_p3a_B10_m4_VUS"].mean())
            os_a, os_v = float(sub[f"{sk}_orcb_same_scaler_AP"].mean()), float(sub[f"{sk}_orcb_same_scaler_VUS"].mean())
            oc_a, oc_v = float(sub[f"{sk}_orcb_clean_scaler_AP"].mean()), float(sub[f"{sk}_orcb_clean_scaler_VUS"].mean())
            n_pois = int((sub[f"{sk}_n_poisoned"] > 0).sum())
            pct_pois = float((sub[f"{sk}_n_poisoned"] > 0).mean() * 100.0)
            dist = np.abs(sub[f"{sk}_orcb_clean_scaler_AP"] - sub[f"{sk}_orcb_same_scaler_AP"]) > 5.0
            sum_c[sk][qname] = {
                "n": int(len(sub)),
                "dirty": [d_a, d_v],
                "macro3a": [m_a, m_v],
                "orcb_same": [os_a, os_v],
                "orcb_clean": [oc_a, oc_v],
                "delta_scaler": [oc_a - os_a, oc_v - os_v],
                "n_poisoned_files": n_pois,
                "pct_poisoned_files": pct_pois,
                "n_distort_5pp_files": int(dist.sum()),
                "pct_distort_5pp_files": float(dist.mean() * 100.0),
            }

    mp_cis: dict = {}
    for sp in ("U_Eva", "M_Eva"):
        df = pd.read_csv(REPO_ROOT / f"results/vldb_db_anchors/{sp}_db_anchors_per_file.csv")
        rd_mp = df["train_pos"].to_numpy() > 0
        nb = df["n_dirty_blocks"].to_numpy()
        masks = {
            "All-Valid": np.ones(len(df), dtype=bool),
            "Real-Dirty": rd_mp,
            "Zero-Dirty": ~rd_mp,
            "High(5-8)": rd_mp & (nb >= 5),
        }
        mp_cis[sp] = {}
        for bn, msk in masks.items():
            sub = df.loc[msk]
            da, alo, ahi, apg, ag = cluster_bootstrap_ci(sub, "static_mp_AP", "left_mp_AP", n_boot=5000, seed=2027)
            dv, vlo, vhi, vpg, vg = cluster_bootstrap_ci(sub, "static_mp_VUS", "left_mp_VUS", n_boot=5000, seed=2027)
            mp_cis[sp][bn] = {
                "n": int(len(sub)),
                "static_AP": float(sub["static_mp_AP"].mean() * 100.0),
                "left_AP": float(sub["left_mp_AP"].mean() * 100.0),
                "dAP": [da, alo, ahi, apg, ag],
                "dVUS": [dv, vlo, vhi, vpg, vg],
            }

    out = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    out.setdefault("task_1_1", {})["scaler_3cohort_summary"] = sum_c
    out.setdefault("task_1_2_3", {})["static_vs_left_mp_cis"] = mp_cis
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[CLEAN PHASE1 SUMMARY UPDATED] {OUT_PATH}")
    return out


if __name__ == "__main__":
    build_clean_phase1_summary()
