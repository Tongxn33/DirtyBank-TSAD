#!/usr/bin/env python3
"""
Task 4: Generate 100% Clean, Zero-Overlap Publication Figures (300 DPI PNG + Vector PDF):
  - Fig 1 (fig_cross_paradigm_AP / _VUS): 3 public paradigms ONLY
      R1 Native PaAno (Pure Shape), R2 Frozen Chronos-2 Only, R3 Raw Robust Windows (No Learning)
      on [tr:mid] -> [mid:T] (U_Eva + M_Eva).
  - Fig 2 (fig_controlled_degradation_AP / _VUS): 2x3 controlled contamination degradation curves
      on official [0:tr] -> [tr:T] for R1 Native PaAno (3 seeds, U_Eva 315 + M_Eva 160).
  - Fig 2-R3 (fig_controlled_degradation_r3_AP / _VUS): Companion 2x3 curves for R3 Raw Robust Windows.
  - Fig 3 (fig_scaler_poisoning_M): M_Eva 4-scaler poisoning & silent-channel distortion comparison on R3.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"

RATES_PCT = [0, 2, 5, 10, 20]
MORPHS = [
    ("M1_SingleLong", "Morphology I: Single Long Burst"),
    ("M2_LocalOutbreak", "Morphology II: Local Outbreak (1–2 Blocks)"),
    ("M3_HighFreqRecur", "Morphology III: High-Freq Recurrence (8 Blocks)"),
]
CURVE_STYLES = [
    ("oracle_cb", "Oracle Clean Bank", "#111111", "--", "none", 1.8),
    ("dirty_3nn", "Dirty 3-NN", "#D55E00", "-", "o", 2.0),
    ("order_k10", "Order-k 10%", "#E69F00", "-.", "s", 1.7),
    ("order_k20", "Order-k 20%", "#CC79A7", ":", "^", 1.7),
    ("b1_w2_ev5th", "B1 Event-5th (±2W)", "#999933", "--", "v", 1.6),
    ("norma_feat", "NormA (VLDB'21)", "#888888", ":", "D", 1.4),
    ("softpatch_excl_lof", "SoftPatch-LOF", "#8C564B", "-.", "x", 1.4),
    ("p3a_B10_m4", "Macro-Block 3a (B10_m4)", "#0072B2", "-", "o", 2.4),
    ("p3b_B8_m3_mad25", "Macro-Block 3b (mad25)", "#009E73", "-", "D", 2.4),
]


def plot_fig1_cross_paradigm() -> None:
    r1 = json.loads((ROOT / "results/task1_r1_paano/r1_paano_summary.json").read_text())
    r2 = json.loads((ROOT / "results/task1_r2_chronos2/r2_chronos2_only_summary.json").read_text())
    r3 = json.loads((ROOT / "results/task3_r3_protoA/r3_protoA_summary.json").read_text())

    paradigms = [
        ("R1: Native PaAno\n(Trained, Pure Shape)", r1),
        ("R2: Chronos-2 Only\n(Frozen TSFM, Zero-Scaler)", r2),
        ("R3: Raw Robust Windows\n(Zero Learning, W=96)", r3),
    ]
    trad_cands = ["order_k10", "order_k20", "b1_w2_ev3nn", "b1_w2_ev5th", "b1_selftrim_w2_10", "b2_rank_median", "norma_feat", "softpatch_excl_lof"]

    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
        "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    })

    for metric, ylabel, stem in [
        ("AP", "Average Precision (AP, %)", "fig_cross_paradigm_AP"),
        ("VUS", "VUS-PR (%)", "fig_cross_paradigm_VUS"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=False)
        for ax, (sp, title) in zip(axes, [("U_Eva", "TSB-AD-U (Univariate Eva)"), ("M_Eva", "TSB-AD-M (Multivariate Eva)")]):
            x = np.arange(len(paradigms))
            w = 0.16
            v_d, v_t, v_a, v_b, v_o = [], [], [], [], []
            for _, src in paradigms:
                tbl = src[sp]["table"]
                v_d.append(tbl["dirty_3nn"]["All-Valid"][metric])
                avail_t = [k for k in trad_cands if k in tbl]
                best_t = max(avail_t, key=lambda k: tbl[k]["All-Valid"][metric])
                v_t.append(tbl[best_t]["All-Valid"][metric])
                v_a.append(tbl["p3a_B10_m4"]["All-Valid"][metric])
                v_b.append(tbl["p3b_B8_m3_mad25"]["All-Valid"][metric])
                v_o.append(tbl["oracle_cb"]["All-Valid"][metric])

            bars_all = [
                ax.bar(x - 2*w, v_d, w, label="Dirty 3-NN", color="#D55E00", edgecolor="white", linewidth=0.6),
                ax.bar(x - 1*w, v_t, w, label="Best Trad. Baseline (B1 / Order-k / NormA)", color="#E69F00", edgecolor="white", linewidth=0.6),
                ax.bar(x + 0*w, v_a, w, label="10-Line Macro 3a (B10_m4)", color="#0072B2", edgecolor="white", linewidth=0.6),
                ax.bar(x + 1*w, v_b, w, label="10-Line Macro 3b (mad25)", color="#009E73", edgecolor="white", linewidth=0.6),
                ax.bar(x + 2*w, v_o, w, label="Oracle Clean Bank (Upper Bound)", color="#333333", edgecolor="white", linewidth=0.6, alpha=0.85),
            ]
            for bars in bars_all:
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2, h + 0.45, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, rotation=90)

            ax.set_title(title, fontweight="bold", pad=10)
            ax.set_xticks(x)
            ax.set_xticklabels([p[0] for p in paradigms], fontsize=9.2)
            ax.set_ylabel(ylabel, fontweight="bold")
            ax.set_ylim(max(25.0, min(v_d) - 6.0), max(v_o) + 7.5)
            ax.grid(axis="y", linestyle="--", alpha=0.35)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.04))
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    print("[FIG 1 WRITTEN] fig_cross_paradigm_{AP,VUS}")


def plot_controlled_grid(summary_json: Path, backbone_tag: str, out_prefix: str) -> None:
    data = json.loads(summary_json.read_text())
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    })
    for metric, ylabel in [("AP", "Average Precision (AP, %)"), ("VUS", "VUS-PR (%)")]:
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), sharex=True)
        for r_idx, sp in enumerate(["U_Eva", "M_Eva"]):
            n_f = data[sp]["n_files"]
            sp_label = f"TSB-AD-{sp[0]} Official [0:tr] ({backbone_tag}, n={n_f})"
            for c_idx, (mkey, mtitle) in enumerate(MORPHS):
                ax = axes[r_idx, c_idx]
                mdict = data[sp]["morphs"][mkey]
                for mk, lbl, col, ls, mrk, lw in CURVE_STYLES:
                    if mk not in mdict:
                        continue
                    ys = mdict[mk][metric]
                    ax.plot(
                        RATES_PCT, ys, label=lbl, color=col, linestyle=ls,
                        marker=(None if mrk == "none" else mrk), markersize=5.2, linewidth=lw, alpha=0.95,
                    )
                if r_idx == 0:
                    ax.set_title(mtitle, fontweight="bold", pad=8)
                if c_idx == 0:
                    ax.set_ylabel(f"{sp[0]}\n{ylabel}", fontweight="bold")
                    ax.text(0.03, 0.04, sp_label, transform=ax.transAxes, fontsize=7.8, color="#444444",
                            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cccccc", alpha=0.88))
                if r_idx == 1:
                    ax.set_xlabel("Injected Contamination Rate ρ (%)")
                ax.set_xticks(RATES_PCT)
                ax.set_xticklabels([f"{p}%" for p in RATES_PCT])
                ax.grid(True, linestyle="--", alpha=0.35)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.01))
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        stem = FIG_DIR / f"{out_prefix}_{metric}"
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"[FIG 2 WRITTEN] {out_prefix}_{{AP,VUS}}")


def plot_fig3_scaler_poisoning() -> None:
    sc = json.loads((ROOT / "results/task3_scaler_poisoning/scaler_poisoning_summary.json").read_text())
    scalers = [
        ("StandardScaler", "StandardScaler\n(z-score+1e-8)"),
        ("RobustScaler_sklearn", "sklearn\nRobustScaler"),
        ("MAD_std005", "MAD +\n0.05·std"),
        ("HighBreakdown", "High-Breakdown\n(MAD/IQR/floor)"),
    ]
    q = "Real-Dirty (114)"
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 8.8, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    x = np.arange(len(scalers))
    w = 0.20

    d_ap = [sc[k][q]["dirty"][0] for k, _ in scalers]
    m_ap = [sc[k][q]["macro3a"][0] for k, _ in scalers]
    os_ap = [sc[k][q]["orcb_same"][0] for k, _ in scalers]
    oc_ap = [sc[k][q]["orcb_clean"][0] for k, _ in scalers]

    for off, vals, lbl, col in [
        (-1.5*w, d_ap, "Dirty 3-NN", "#D55E00"),
        (-0.5*w, m_ap, "Macro 3a (B10_m4)", "#0072B2"),
        (+0.5*w, os_ap, "OrCB (Dirty-Fit Scaler)", "#009E73"),
        (+1.5*w, oc_ap, "OrCB (Clean-Fit Scaler)", "#333333"),
    ]:
        bars = ax1.bar(x + off, vals, w, label=lbl, color=col, edgecolor="white")
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width()/2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, rotation=90)
    ax1.set_title("M_Eva Real-Dirty (n=114, R3 Raw Windows): AP (%)", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in scalers], fontsize=8.8)
    ax1.set_ylabel("Average Precision (AP, %)", fontweight="bold")
    ax1.set_ylim(20, max(oc_ap + os_ap) + 9)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True)

    p_pois = [sc[k][q]["pct_poisoned_files"] for k, _ in scalers]
    p_dist = [sc[k][q]["pct_distort_5pp_files"] for k, _ in scalers]
    w2 = 0.34
    b1 = ax2.bar(x - w2/2, p_pois, w2, label="Silent-Ch Scale Blowup (>10×)", color="#D55E00", edgecolor="white")
    b2 = ax2.bar(x + w2/2, p_dist, w2, label="Severe AP Distortion (|ΔAP| > 5 pp)", color="#CC79A7", edgecolor="white")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width()/2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2)
    ax2.set_title("Silent-Channel Scaler Poisoning Rate (% of Real-Dirty Files)", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([l for _, l in scalers], fontsize=8.8)
    ax2.set_ylabel("Affected Files (%)", fontweight="bold")
    ax2.set_ylim(0, max(p_pois + p_dist + [15]) * 1.22)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_scaler_poisoning_M.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_scaler_poisoning_M.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[FIG 3 WRITTEN] fig_scaler_poisoning_M")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_cross_paradigm()
    plot_controlled_grid(ROOT / "results/task2_b2_paano/b2_paano_summary.json", "R1 Native PaAno", "fig_controlled_degradation")
    plot_controlled_grid(ROOT / "results/task3_r3_protoB/r3_protoB_summary.json", "R3 Raw Robust Windows", "fig_controlled_degradation_r3")
    plot_fig3_scaler_poisoning()
    print("TASK4_FIGURES_ALL_DONE")


if __name__ == "__main__":
    main()
