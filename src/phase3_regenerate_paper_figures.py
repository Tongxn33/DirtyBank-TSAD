#!/usr/bin/env python3
"""PVLDB Vol. 20 EA&B publication vector figure generator (Figs. 1-5).

Reads exclusively from verified frozen JSON/CSV artifacts (zero fabricated
numbers, zero local username paths). Uses the classic Okabe-Ito publication
visual style while reflecting all latest cohorts, six-scaler Table 9 results,
and strict integrity assertions.

Run from the project root:
    python src/phase3_regenerate_paper_figures.py [--previews]

Outputs vector PDFs to paper_vldb2027/VLDB-Template-main/figures/:
    1. fig_cross_paradigm_AP.pdf / fig_cross_paradigm_VUS.pdf
    2. fig_protoB_eventsplit_3paradigms_AP.pdf / _VUS.pdf
    3. fig_protoB_crossseries_dedup_3paradigms_AP.pdf / _VUS.pdf
    4. fig_scaler_poisoning_M.pdf
    5. fig_vldb_overhead_scalability.pdf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import REPO_ROOT  # noqa: E402

# ==============================================================================
# Configuration & Colorblind-Safe Okabe-Ito Visual Design System
# ==============================================================================
PAPER_FIG_DIR = REPO_ROOT / "paper_vldb2027" / "VLDB-Template-main" / "figures"
RESULTS_DIR = REPO_ROOT / "results"
PREVIEW_DIR = RESULTS_DIR / "phase2_experiments" / "stage3_figure_previews"
CLOSURE_JSON = RESULTS_DIR / "phase2_experiments" / "pre_stage3_closure" / "pre_stage3_closure.json"
STAGE4_JSON = RESULTS_DIR / "stage4_closure" / "stage4_summary.json"
SCALER_TABLE9_CSV = RESULTS_DIR / "revision" / "scaler_table9.csv"

SEEDS = [2027, 2028, 2029]
RATES = [0.02, 0.05, 0.10, 0.20]
RATES_PCT = [0, 2, 5, 10, 20]
MORPHS = [
    ("M1_SingleLong", "M1: Single Long"),
    ("M2_LocalOutbreak", "M2: Local Outbreak"),
    ("M3_HighFreqRecur", "M3: High-Freq (8 Blk)"),
]

PALETTE = {
    "dirty_3nn": "#D55E00",          # vermilion
    "best_trad": "#E69F00",          # orange
    "order_k10": "#CC79A7",          # reddish purple
    "b1_selftrim_w2_10": "#7A5195",  # muted purple
    "p3a_B10_m4": "#0072B2",         # strong blue
    "p3b_std": "#009E73",            # bluish green
    "p3b_iqr": "#56B4E9",            # sky blue
    "oracle_cb": "#222222",          # near-black
}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "savefig.facecolor": "white",
}

PREVIEWS = False


def save_fig(fig: plt.Figure, stem: str) -> None:
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        PAPER_FIG_DIR / f"{stem}.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None},
    )
    if PREVIEWS:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PREVIEW_DIR / f"{stem}.png", dpi=260, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG SAVED] {PAPER_FIG_DIR / f'{stem}.pdf'}", flush=True)


# ==============================================================================
# 1. Cross-Paradigm Protocol A (Synced with Table 3)
# ==============================================================================
def plot_cross_paradigm() -> None:
    cl = json.loads(CLOSURE_JSON.read_text())["mine3"]

    short_trad = {
        "b1_w2_ev5th": "B1-5th",
        "b1_w2_ev3nn": "B1-3NN",
        "order_k10": "OK10",
        "order_k20": "OK20",
        "b1_selftrim_w2_10": "Trim",
    }

    for metric_key, ylabel, stem in [
        ("All_AP", "Average Precision (AP, %)", "fig_cross_paradigm_AP"),
        ("All_VUS", "VUS-PR (%)", "fig_cross_paradigm_VUS"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.45), sharey=False)
        for ax, (sp, n_exp, title) in zip(
            axes,
            [
                ("U_Eva", 265, "TSB-AD-U Matched Cohort (n=265, 22 sources)"),
                ("M_Eva", 138, "TSB-AD-M Matched Cohort (n=138, 17 sources)"),
            ],
        ):
            tracks = [
                (f"R1_PaAno_{sp}", "R1: PaAno Encoder\n(Unified Bank, 3-Seed)"),
                (f"R2_Chronos2_{sp}", "R2: Chronos-2 Only\n(Frozen TSFM)"),
                (f"R3_RawRobust_{sp}", "R3: Raw Robust\n(Zero Learning, W=96)"),
            ]
            x = np.arange(len(tracks))
            w = 0.132

            v_d, v_bt, v_3a, v_3bs, v_3bi, v_or = [], [], [], [], [], []
            bt_labels = []
            for tkey, _ in tracks:
                d = cl[tkey]
                assert int(d["n"]) == n_exp
                ms = d["methods"]
                bt = d["best_trad_nondirty"]
                bt_labels.append(short_trad.get(bt, bt))
                v_d.append(float(ms["dirty_3nn"][metric_key]))
                v_bt.append(float(ms[bt][metric_key]))
                v_3a.append(float(ms["p3a_B10_m4"][metric_key]))
                v_3bs.append(float(ms["p3b_B8_m3_std25"][metric_key]))
                v_3bi.append(float(ms["p3b_B8_m3_iqr25"][metric_key]))
                v_or.append(float(ms["oracle_cb"][metric_key]))

            all_vals = np.array(v_d + v_bt + v_3a + v_3bs + v_3bi + v_or)
            assert np.isfinite(all_vals).all() and all_vals.min() > 0

            lo_y = max(25.0, min(v_d) - 6.0)
            hi_y = max(v_or) + 8.5

            series_cfg = [
                (-2.5 * w, v_d, "Dirty 3-NN", PALETTE["dirty_3nn"], ""),
                (-1.5 * w, v_bt, "Best Trad. Baseline", PALETTE["best_trad"], ""),
                (-0.5 * w, v_3a, "Macro-3a (B10, m4)", PALETTE["p3a_B10_m4"], ""),
                (+0.5 * w, v_3bs, "Macro-3b-std", PALETTE["p3b_std"], ""),
                (+1.5 * w, v_3bi, "Macro-3b-IQR (Variant)", PALETTE["p3b_iqr"], "//"),
                (+2.5 * w, v_or, "Oracle Clean Bank (OrCB)", PALETTE["oracle_cb"], ""),
            ]
            for off, vals, lbl, col, hatch in series_cfg:
                bars = ax.bar(
                    x + off,
                    vals,
                    w * 0.94,
                    label=lbl,
                    color=col,
                    edgecolor="white",
                    linewidth=0.6,
                    hatch=hatch,
                    alpha=0.92 if col != PALETTE["oracle_cb"] else 0.85,
                )
                for idx_b, bar in enumerate(bars):
                    h = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        h + 0.55,
                        f"{h:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        rotation=90,
                        color="#222222",
                    )
                    if lbl == "Best Trad. Baseline":
                        y_in = lo_y + 1.0
                        ax.text(
                            bar.get_x() + bar.get_width() / 2.0,
                            y_in,
                            bt_labels[idx_b],
                            ha="center",
                            va="bottom",
                            fontsize=6.8,
                            rotation=90,
                            color="white",
                            fontweight="bold",
                        )

            ax.set_title(title, fontsize=11.0, fontweight="bold", pad=8)
            ax.set_xticks(x)
            ax.set_xticklabels([t[1] for t in tracks], fontsize=9.2)
            ax.set_ylabel(ylabel, fontsize=10.0, fontweight="bold")
            ax.set_ylim(lo_y, hi_y)
            ax.grid(axis="y", linestyle="--", alpha=0.30)
            ax.set_axisbelow(True)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=6,
            frameon=True,
            fontsize=8.8,
            bbox_to_anchor=(0.5, 1.04),
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        save_fig(fig, stem)


# ==============================================================================
# 2. Protocol B 3-Paradigm Curves with ±1 SD Shaded Error Bands & Shared Row Scales
# ==============================================================================
def seed_means(df: pd.DataFrame, n_exp: int) -> pd.DataFrame:
    """Validate complete file/seed grid before computing equal-file seed means."""
    assert set(df["seed"]) == set(SEEDS) and df["file"].nunique() == n_exp
    groups = df.groupby(["seed", "morph", "rho"], as_index=False)
    assert groups.ngroups == 39 and len(df) == n_exp * 39
    assert not df.duplicated(["seed", "morph", "rho", "file"]).any()
    assert not df.filter(regex="_(AP|VUS)$").isna().any().any()
    return groups.mean(numeric_only=True)


def load_event_split_seed_stats(backbone: str, sp: str) -> pd.DataFrame:
    """Return DataFrame with columns: seed, morph, rho, <method>_AP, <method>_VUS."""
    n_exp = 154 if sp == "U_Eva" else 113
    if backbone == "R2_Chronos2":
        df = pd.read_csv(RESULTS_DIR / f"phase2_experiments/stream2_r2_protoB/event_split_{sp}_all_cells.csv")
        return seed_means(df, n_exp)

    bdir = "r1_paano" if backbone == "R1_PaAno" else "r3_raw"
    rows = []
    for sd in SEEDS:
        rdir = RESULTS_DIR / f"leakfree_protoB_event_split/{bdir}/runs/{sp}_seed{sd}"
        for jp in sorted(rdir.glob("*.json")):
            d = json.loads(jp.read_text())
            for cval in d["cells"].values():
                row = {"file": d["file"], "seed": sd, "morph": cval["morph"], "rho": float(cval["rho_target"])}
                for mk, mv in cval["metrics"].items():
                    row[f"{mk}_AP"] = mv["AP"] * 100.0
                    row[f"{mk}_VUS"] = mv["VUS_PR"] * 100.0
                rows.append(row)
    return seed_means(pd.DataFrame(rows), n_exp)


def load_cross_series_dedup_seed_stats(backbone: str, sp: str) -> pd.DataFrame:
    n_exp = 290 if sp == "U_Eva" else 131
    bdir = {"R1_PaAno": "r1_paano", "R2_Chronos2": "r2_chronos2", "R3_RawRobust": "r3_raw"}[backbone]
    df = pd.read_csv(RESULTS_DIR / f"phase2_experiments/pre_stage3_closure/cross_series_dedup_{bdir}_{sp}_allseeds.csv")
    return seed_means(df, n_exp)


def extract_mean_sd_curve(seed_df: pd.DataFrame, morph: str, col: str) -> tuple[np.ndarray, np.ndarray]:
    select = (seed_df["rho"] == 0.0) | (seed_df["morph"] == morph)
    table = seed_df[select].pivot(index="rho", columns="seed", values=col)
    vals = table.loc[[0.0, *RATES], SEEDS].to_numpy(dtype=float)
    assert vals.shape == (5, 3) and np.isfinite(vals).all()
    return vals.mean(axis=1), vals.std(axis=1, ddof=1)


def plot_protoB_3paradigms(protocol: str) -> None:
    is_es = protocol == "event_split"
    loader = load_event_split_seed_stats if is_es else load_cross_series_dedup_seed_stats
    u_n, m_n = (154, 113) if is_es else (290, 131)
    p_lbl = "B_EventSplit" if is_es else "B_CrossSeries_Dedup"
    stem_base = "fig_protoB_eventsplit_3paradigms" if is_es else "fig_protoB_crossseries_dedup_3paradigms"

    backbones = [
        ("R1_PaAno", "R1: PaAno (CleanEnc)"),
        ("R2_Chronos2", "R2: Chronos-2 Only"),
        ("R3_RawRobust", "R3: Raw Robust"),
    ]
    cache = {(bk, sp): loader(bk, sp) for bk, _ in backbones for sp in ("U_Eva", "M_Eva")}
    a3_df = pd.read_csv(RESULTS_DIR / "stage4_closure/exp_A3_anchors_iqr/a3_protoB_iqr_r1_r3_all_cells.csv")
    dedup_keep_map = json.loads((CLOSURE_JSON.parent / "dedup_cross_series_cohorts.json").read_text())
    bk_to_a3 = {"R1_PaAno": "r1_paano", "R3_RawRobust": "r3_raw"}

    for metric, mlabel in [("AP", "AP (%)"), ("VUS", "VUS-PR (%)")]:
        fig, axes = plt.subplots(3, 6, figsize=(15.0, 6.55), sharex=True)
        for r_i, (bk, bk_lbl) in enumerate(backbones):
            std_col = "p3b_B8_m3_std25" if bk == "R2_Chronos2" else "p3b_B8_m3_mad25"
            curves = [
                ("oracle_cb", "OrCB (Oracle)", PALETTE["oracle_cb"], "--", "", 1.6),
                ("dirty_3nn", "Dirty 3-NN", PALETTE["dirty_3nn"], "-", "o", 1.9),
                ("order_k10", "Order-k 10%", PALETTE["order_k10"], ":", "s", 1.4),
                ("b1_selftrim_w2_10", "B1-SelfTrim", PALETTE["b1_selftrim_w2_10"], "-.", "^", 1.5),
                ("p3a_B10_m4", "Macro-3a", PALETTE["p3a_B10_m4"], "-", "s", 2.1),
                (std_col, "Macro-3b-std", PALETTE["p3b_std"], "-", "D", 2.2),
            ]
            if bk == "R2_Chronos2":
                curves.append(("p3b_B8_m3_iqr25", "Macro-3b-IQR", PALETTE["p3b_iqr"], "--", "v", 1.7))

            for sp_i, (sp, n_sp) in enumerate([("U_Eva", u_n), ("M_Eva", m_n)]):
                sdf = cache[(bk, sp)]
                group_axes = [axes[r_i, sp_i * 3 + m_i] for m_i in range(3)]
                for m_i, (mk, mlbl) in enumerate(MORPHS):
                    c_i = sp_i * 3 + m_i
                    ax = axes[r_i, c_i]
                    for m_col, lbl, col, ls, mrk, lw in curves:
                        cname = f"{m_col}_{metric}"
                        if cname not in sdf.columns:
                            continue
                        mu, sd = extract_mean_sd_curve(sdf, mk, cname)
                        ax.plot(
                            RATES_PCT,
                            mu,
                            label=lbl,
                            color=col,
                            linestyle=ls,
                            marker=mrk if mrk else None,
                            markersize=3.8,
                            linewidth=lw,
                        )
                        if m_col != "oracle_cb":
                            ax.fill_between(RATES_PCT, mu - sd, mu + sd, color=col, alpha=0.16, linewidth=0)

                    # Direct 0% and 20% Macro-3b-IQR endpoint means ±1 SD on R1 and R3
                    if bk in bk_to_a3:
                        sub_a3 = a3_df[
                            (a3_df["protocol"] == protocol)
                            & (a3_df["backbone"] == bk_to_a3[bk])
                            & (a3_df["split"] == sp)
                            & (a3_df["morph"] == mk)
                        ]
                        if not is_es:
                            keep_s = set(dedup_keep_map[f"{sp}_keep_{n_sp}"])
                            sub_a3 = sub_a3[sub_a3["file"].isin(keep_s)]
                        assert len(sub_a3) == 3 * n_sp and sub_a3["file"].nunique() == n_sp
                        assert not sub_a3.duplicated(["file", "seed"]).any()
                        x_ep = [0, 20] if metric == "AP" else [20]
                        cols_ep = [f"iqr{r}_{metric}" for r in x_ep]
                        vals_ep = sub_a3.groupby("seed")[cols_ep].mean().loc[SEEDS].to_numpy(dtype=float)
                        assert np.isfinite(vals_ep).all()
                        ax.errorbar(
                            x_ep,
                            vals_ep.mean(axis=0),
                            yerr=vals_ep.std(axis=0, ddof=1),
                            color=PALETTE["p3b_iqr"],
                            linestyle="None",
                            marker="v",
                            markersize=4.9,
                            markeredgecolor="#1A3A4A",
                            markeredgewidth=0.55,
                            elinewidth=1.0,
                            capsize=2.2,
                            zorder=6,
                        )

                    ax.set_xticks(RATES_PCT)
                    ax.tick_params(axis="both", labelsize=10.2)
                    ax.grid(True, linestyle="--", alpha=0.25)
                    if r_i == 0:
                        ax.set_title(mlbl, fontsize=11.0, fontweight="bold", pad=5)
                    if r_i == 2:
                        ax.set_xlabel(r"Nominal $\rho_{\mathrm{nom}}$ (%)", fontsize=10.4)
                    if c_i == 0:
                        ax.set_ylabel(f"{bk_lbl}\n{mlabel}", fontsize=10.2, fontweight="bold")

                # Share y-scale across M1/M2/M3 within each (track, split) group
                lo = min(ax.dataLim.y0 for ax in group_axes)
                hi = max(ax.dataLim.y1 for ax in group_axes)
                pad = max(0.7, 0.075 * (hi - lo))
                for ax in group_axes:
                    ax.set_ylim(lo - pad, hi + pad)

        fig.text(0.28, 0.945, f"TSB-AD-U ({p_lbl}, n={u_n})", ha="center", va="bottom", fontsize=12.0, fontweight="bold")
        fig.text(0.76, 0.945, f"TSB-AD-M ({p_lbl}, n={m_n})", ha="center", va="bottom", fontsize=12.0, fontweight="bold")

        handles, labels = axes[1, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=7,
            frameon=True,
            fontsize=10.1,
            bbox_to_anchor=(0.515, 1.028),
        )
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])
        fig.subplots_adjust(wspace=0.22)

        pos_l = axes[0, 2].get_position()
        pos_r = axes[0, 3].get_position()
        x_mid = 0.5 * (pos_l.x1 + pos_r.x0) - 0.008
        fig.add_artist(
            plt.Line2D([x_mid, x_mid], [0.05, 0.96], transform=fig.transFigure, color="#888888", linestyle="--", linewidth=0.9)
        )

        save_fig(fig, f"{stem_base}_{metric}")


# ==============================================================================
# 3. Multivariate Scaler Poisoning (All 6 Table 9 Scalers in Classic Bar Style)
# ==============================================================================
def plot_scaler_poisoning() -> None:
    table = pd.read_csv(SCALER_TABLE9_CSV)
    data = table[table["weight"] == "file"].set_index(["cohort", "method"], verify_integrity=True)

    scalers = [
        ("Zscore", "z-score (std+1e-8)", "#D55E00", ""),
        ("MADstd", "MAD+0.05·std", "#CC79A7", ""),
        ("Robust", "RobustScaler\n(sklearn)", "#0072B2", ""),
        ("HB", "Plain HB\n(25%-BP)", "#E69F00", ""),
        ("Prefix", "Prefix HB\n(History-Only)", "#56B4E9", ""),
        ("Oracle", "Oracle\n(Full-File)", "#009E73", "//"),
    ]
    cohorts = [
        ("All", 144, "All-Valid (144)"),
        ("RD", 114, "Real-Dirty (114)"),
        ("ZD", 30, "Zero-Dirty (30)"),
    ]

    for ck, n_exp, _ in cohorts:
        part = data.loc[ck].loc[[s[0] for s in scalers]]
        assert (part["n"] == n_exp).all() and part["orcb_same_AP"].between(31, 63).all()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.35), gridspec_kw={"width_ratios": [1.50, 1.12]})

    # (a) Grouped vertical bars of OrCB (SameSc) AP across All / RD / ZD
    x = np.arange(len(cohorts))
    w = 0.136
    offsets = (np.arange(len(scalers)) - (len(scalers) - 1) / 2.0) * w
    for idx, (skey, slbl, col, hatch) in enumerate(scalers):
        vals = [float(data.loc[(ck, skey), "orcb_same_AP"]) for ck, _, _ in cohorts]
        ax1.bar(
            x + offsets[idx],
            vals,
            w * 0.90,
            label=slbl.replace("\n", " "),
            color=col,
            edgecolor="white",
            linewidth=0.6,
            hatch=hatch,
        )

    hb_zd = float(data.loc[("ZD", "HB"), "orcb_same_AP"])
    rob_zd = float(data.loc[("ZD", "Robust"), "orcb_same_AP"])
    pref_zd = float(data.loc[("ZD", "Prefix"), "orcb_same_AP"])
    orac_zd = float(data.loc[("ZD", "Oracle"), "orcb_same_AP"])
    hb_drop = hb_zd - rob_zd
    pref_gain = pref_zd - hb_zd
    orac_gain = orac_zd - hb_zd

    ax1.annotate(
        f"Plain HB: {hb_drop:+.2f} pp\n(1e-3 floor on {{0,1}})",
        xy=(2 + offsets[3], hb_zd + 0.9),
        xytext=(1.43, 49.0),
        fontsize=7.9,
        color="#B22222",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.2, connectionstyle="arc3,rad=-0.16"),
        bbox=dict(boxstyle="round,pad=0.24", fc="#FFF5F5", ec="#D55E00", lw=0.85),
    )
    ax1.annotate(
        f"Prefix HB: {pref_gain:+.2f} pp\nOracle: {orac_gain:+.2f} pp vs. HB",
        xy=(2 + offsets[5], orac_zd + 0.9),
        xytext=(2.61, 69.5),
        ha="right",
        fontsize=8.0,
        color="#006B4F",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.2, connectionstyle="arc3,rad=-0.22"),
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0FBF7", ec="#009E73", lw=0.85),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in cohorts], fontsize=10.0, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=9.5)
    ax1.set_ylabel("OrCB (SameSc) AP (%)", fontsize=10.2, fontweight="bold")
    ax1.set_xlim(-0.52, 2.64)
    ax1.set_ylim(20.0, 91.5)
    ax1.set_title("(a) Accuracy Split: All (144) vs. RD (114) vs. ZD (30)", fontsize=10.6, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.30)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, ncol=2, columnspacing=0.9, handletextpad=0.5)

    # (b) Horizontal bars of RD(114) Scaler Poisoning Δ_sc & >10x silent-channel blowup count
    y_pos = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.25])
    dsc_vals = [float(data.loc[("RD", skey), "delta_sc_AP"]) for skey, _, _, _ in scalers]
    blow_cnts = [int(data.loc[("RD", skey), "blowups"]) for skey, _, _, _ in scalers]
    assert all(-0.5 <= v <= 1.75 for v in dsc_vals)

    bars2 = ax2.barh(
        y_pos,
        dsc_vals,
        height=0.56,
        color=[c for _, _, c, _ in scalers],
        edgecolor="white",
        linewidth=0.6,
    )
    bars2[-1].set_hatch("//")
    ax2.axvline(0.0, color="#333333", linewidth=0.9)
    ax2.axhline(4.62, color="#777777", linestyle="--", linewidth=0.85)
    for idx, (bar, dsc, cnt) in enumerate(zip(bars2, dsc_vals, blow_cnts)):
        x_txt = max(dsc, 0.0) + 0.08
        ax2.text(
            x_txt,
            bar.get_y() + bar.get_height() / 2.0,
            f"{dsc:+.2f} pp ({cnt}/114 >10×)",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if idx == 5 else "normal",
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl, _, _ in scalers], fontsize=9.0)
    ax2.tick_params(axis="x", labelsize=9.5)
    ax2.set_xlim(-0.55, 3.85)
    ax2.set_ylim(-0.6, 5.85)
    ax2.set_xlabel(r"RD (114) Scaler Poisoning $\Delta_{\mathrm{sc}}$ (pp)", fontsize=10.0, fontweight="bold")
    ax2.set_title("(b) RD Poisoning & Silent >10× Blowups", fontsize=10.6, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.30)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    save_fig(fig, "fig_scaler_poisoning_M")


# ==============================================================================
# 4. Systems Scalability: Real High-Dim FAISS (D=64/768/2880) + Same-Kernel GEMM 3b + E2E
# ==============================================================================
def plot_vldb_systems() -> None:
    s4 = json.loads(STAGE4_JSON.read_text())["A2_systems_faiss"]["highdim_faiss_and_samekernel_3b"]
    cl2 = json.loads(CLOSURE_JSON.read_text())["mine2"]

    df_f = pd.DataFrame(s4["faiss_rows"])
    df_m = pd.DataFrame(s4["macro_gemm_rows"])
    e2e = cl2["e2e_reconciled_gpu"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.0), gridspec_kw={"width_ratios": [1.10, 1.02, 1.24]})

    # (a) Real-Embedding CPU FAISS (8T, N_ev=10k, R=50k) Latency & Recall@3 across D=64, 768, 2880
    dims = [64, 768, 2880]
    dim_lbls = ["D=64\n(PaAno)", "D=768\n(Chronos-2)", "D=2,880\n(SWaT Raw)"]
    sub50 = df_f[df_f["R"] == 50000]
    x = np.arange(len(dims))
    w = 0.25
    idx_cfg = [
        ("FAISS-FlatL2", "FlatL2 (Exact)", PALETTE["dirty_3nn"]),
        ("FAISS-IVFFlat", "IVFFlat (np=32)", PALETTE["p3a_B10_m4"]),
        ("FAISS-HNSWFlat", "HNSWFlat (ef=64)", PALETTE["p3b_std"]),
    ]
    for k_i, (pref, lbl, col) in enumerate(idx_cfg):
        q_vals, r_vals = [], []
        for dv in dims:
            row = sub50[(sub50["D"] == dv) & (sub50["index"].str.startswith(pref))].iloc[0]
            q_vals.append(float(row["query_med_ms"]))
            r_vals.append(float(row["recall_at_3_pct"]))
        assert all(v > 0 for v in q_vals)
        bars = ax1.bar(x + (k_i - 1) * w, q_vals, w * 0.90, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for dv_j, (bar, qv, rv) in zip(dims, zip(bars, q_vals, r_vals)):
            h = bar.get_height()
            txt = f"{rv:.1f}%" if pref != "FAISS-FlatL2" else "100%"
            x_off = 0.04 if (dv_j == 2880 and pref == "FAISS-HNSWFlat") else 0.0
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0 + x_off,
                h * 1.15,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold" if (dv_j == 2880 or pref == "FAISS-HNSWFlat") else "normal",
                color="#B22222" if rv < 85.0 else "#222222",
            )
    ax1.set_yscale("log")
    ax1.set_ylim(15.0, 48000.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dim_lbls, fontsize=8.4, fontweight="bold")
    ax1.set_ylabel("10k-Query Latency at R=50k (ms, log)", fontsize=9.0, fontweight="bold")
    ax1.set_title("(a) Real CPU FAISS (8T, R=50k) & Recall@3", fontsize=9.8, fontweight="bold")
    ax1.grid(axis="y", which="both", linestyle="--", alpha=0.25)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", fontsize=7.4, frameon=True)

    # (b) Same-Kernel GPU GEMM Macro-3b Offline Cleaning: Exact Tiled vs Approx (m_sub=512)
    for dv, ls, mk, col_ex, col_ap in [
        (64, "-", "o", "#D55E00", "#0072B2"),
        (768, "--", "s", "#E69F00", "#009E73"),
    ]:
        sub_m = df_m[df_m["D"] == dv].sort_values("R")
        assert list(sub_m["R"]) == [2048, 8192, 20000, 50000]
        ax2.plot(
            sub_m["R"] / 1000.0,
            sub_m["exact_gemm_med_ms"],
            label=f"Exact GEMM (D={dv})",
            color=col_ex,
            linestyle=ls,
            marker=mk,
            lw=1.9,
            ms=5.0,
        )
        ax2.plot(
            sub_m["R"] / 1000.0,
            sub_m["approx_gemm_med_ms"],
            label=f"Approx m=512 (D={dv})",
            color=col_ap,
            linestyle=ls,
            marker=mk,
            lw=1.9,
            ms=5.0,
        )
        r50 = sub_m[sub_m["R"] == 50000].iloc[0]
        dy_ex = 8 if dv == 768 else -15
        dy_ap = 10 if dv == 768 else -16
        ax2.annotate(
            f"{r50['same_kernel_speedup']:.1f}× ({r50['mask_agree_pct']:.1f}%)",
            (50.0, r50["approx_gemm_med_ms"]),
            textcoords="offset points",
            xytext=(-28, dy_ap),
            ha="center",
            fontsize=7.2,
            color=col_ap,
            fontweight="bold",
        )
        ax2.annotate(
            f"{r50['exact_gemm_med_ms']:.0f} ms",
            (50.0, r50["exact_gemm_med_ms"]),
            textcoords="offset points",
            xytext=(-12, dy_ex),
            ha="center",
            fontsize=7.2,
            color=col_ex,
            fontweight="bold",
        )
    ax2.set_yscale("log")
    ax2.set_ylim(0.7, 520.0)
    ax2.set_xlim(0.0, 55.0)
    ax2.set_xticks([2, 8, 20, 50])
    ax2.set_xticklabels(["2k", "8k", "20k", "50k"], fontsize=8.8)
    ax2.set_xlabel("Reference Bank Size R", fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("Same-Kernel GPU GEMM Time (ms, log)", fontsize=9.0, fontweight="bold")
    ax2.set_title("(b) Same-Kernel Macro-3b (RTX 4090) & Agree%", fontsize=9.8, fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.1, frameon=True)

    # (c) End-to-End GPU (RTX 4090) Component Latency (Unified GEMM + .cpu())
    e2e_items = [
        ("R3_Raw_C1_D96_RTX4090", "R3 Raw (C=1, D=96)"),
        ("R1_PaAno_C1_RTX4090", "R1 PaAno (C=1, D=64)"),
        ("R2_C1_stride16_RTX4090", "R2 Chronos-2 (C=1, s=16)"),
        ("R1_PaAno_C19_RTX4090", "R1 PaAno (C=19, D=64)"),
        ("R3_Raw_C30_D2880_RTX4090", "R3 Raw (C=30, D=2880)"),
        ("R2_C1_stride1_RTX4090", "R2 Chronos-2 (C=1, s=1)"),
        ("R2_C19_stride16_RTX4090", "R2 Chronos-2 (C=19, s=16)"),
        ("R2_C19_stride1_RTX4090", "R2 Chronos-2 (C=19, s=1)"),
    ]
    y_idx = np.arange(len(e2e_items))
    enc_vals = np.array([float(e2e[k]["encode_med_ms"]) for k, _ in e2e_items])
    sch_vals = np.array([float(e2e[k]["search_gemm_ms"]) for k, _ in e2e_items])
    tot_vals = enc_vals + sch_vals
    assert (enc_vals > 0).all() and (sch_vals > 0).all()
    np.testing.assert_allclose(tot_vals, [float(e2e[k]["e2e_gemm_ms"]) for k, _ in e2e_items])

    ax3.barh(
        y_idx,
        enc_vals,
        height=0.58,
        label="Encoding / Feature Prep",
        color=PALETTE["p3a_B10_m4"],
        edgecolor="white",
    )
    ax3.barh(
        y_idx,
        sch_vals,
        left=enc_vals,
        height=0.58,
        label="3-NN Search (GEMM+.cpu)",
        color=PALETTE["best_trad"],
        edgecolor="white",
    )
    ax3.set_xscale("log")
    ax3.set_xlim(0.5, 250000.0)
    for i, (tot, enc) in enumerate(zip(tot_vals, enc_vals)):
        pct = 100.0 * enc / max(tot, 1e-6)
        pct_s = f"{pct:.1f}%" if pct >= 99.0 else f"{pct:.0f}%"
        ax3.text(tot * 1.15, i, f"{tot:,.1f} ms ({pct_s} enc)", va="center", ha="left", fontsize=7.3, color="#222222")
    ax3.set_yticks(y_idx)
    ax3.set_yticklabels([lbl for _, lbl in e2e_items], fontsize=8.0)
    ax3.invert_yaxis()
    ax3.set_xlabel("Estimated Batch Latency (ms, log)", fontsize=9.2, fontweight="bold")
    ax3.set_title("(c) E2E GPU Microbench (Synth. Inputs, R=2k)", fontsize=9.8, fontweight="bold")
    ax3.grid(axis="x", which="both", linestyle="--", alpha=0.25)
    ax3.legend(loc="upper right", fontsize=7.4, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig_vldb_overhead_scalability")


def main() -> None:
    global PREVIEWS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previews", action="store_true", help="Also write PNG previews to the preview directory.")
    PREVIEWS = parser.parse_args().previews
    with plt.rc_context(STYLE):
        plot_cross_paradigm()
        plot_protoB_3paradigms("event_split")
        plot_protoB_3paradigms("cross_series")
        plot_scaler_poisoning()
        plot_vldb_systems()
    print("[ALL PAPER FIGURES GENERATED SUCCESSFULLY]", flush=True)


if __name__ == "__main__":
    main()
