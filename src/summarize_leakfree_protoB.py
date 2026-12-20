#!/usr/bin/env python3
"""
Summarize Leak-Free Protocol B sweeps (`event_split` and `cross_series`) for R1 Native PaAno
and R3 Raw Robust Windows, compute exact Clean Safety Cost (0%), Break-Even Contamination Rate rho*,
3-seed Encoder Contamination Immunity (mean +/- SD), and regenerate all calibrated publication figures
(including Matched-Cohort Fig 1 on U_Eva n=265 & M_Eva n=138).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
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
METHODS_TABLE = [
    ("dirty_3nn", "Dirty 3-NN"),
    ("order_k10", "Order-k 10%"),
    ("order_k20", "Order-k 20%"),
    ("b1_w2_ev5th", "B1 Event-5th (±2W)"),
    ("b1_selftrim_w2_10", "B1-SelfTrim 10%"),
    ("b2_rank_median", "B2 Rank-Med"),
    ("norma_feat", "NormA (VLDB'21)"),
    ("softpatch_excl_lof", "SoftPatch-LOF"),
    ("p3a_B10_m4", "**Macro 3a (B10_m4)**"),
    ("p3b_B8_m3_mad25", "**Macro 3b (mad25)**"),
    ("order_k_known_rho", "Order-k (known ρ)"),
    ("oracle_cb", "Oracle Clean Bank"),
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


def compute_breakeven_rho(rates: list[int], method_vals: list[float], dirty_vals: list[float]) -> str:
    """Linearly interpolated first contamination rate rho* where method >= dirty_3nn."""
    diffs = [m - d for m, d in zip(method_vals, dirty_vals)]
    if diffs[0] >= 0.0:
        return "0.0%"
    for i in range(len(rates) - 1):
        if diffs[i] < 0.0 and diffs[i + 1] >= 0.0:
            frac = (-diffs[i]) / max(diffs[i + 1] - diffs[i], 1e-12)
            r_star = rates[i] + frac * (rates[i + 1] - rates[i])
            return f"{r_star:.1f}%"
    return ">20%"


def summarize_one_protocol_backbone(protocol: str, backbone: str) -> dict | None:
    base_dir = ROOT / "results" / f"leakfree_protoB_{protocol}" / backbone
    runs_dir = base_dir / "runs"
    if not runs_dir.exists():
        return None

    summary = {}
    proto_label = (
        "按事件严格时间前后切分（`B_EventSplit`：仅前半事件注入，仅后半未见事件评测）"
        if protocol == "event_split"
        else "同数据源跨序列取源（`B_CrossSeries`：仅同源其他序列 `j ≠ i` 异常注入，本序列完整 `[tr:T]` 评测）"
    )
    bb_label = "R1 原生纯形状 PaAno（RevIN, 零标尺）" if backbone == "r1_paano" else "R3 原始高崩溃点稳健滑窗（零学习）"

    md = [
        f"# 无泄漏协议 B 报告：{proto_label} · {bb_label}\n",
        "- **零测试泄漏保证**：注入异常片段与被测异常集合严格不相交（代码断言核验），100% 采用官方上游 `TSB-AD` VUS-PR 评测。",
        "- **口径校准**：明确汇报 `0%` 干净代价 `Δ(0% vs Dirty)`、盈亏平衡污染率 `ρ*`（首次反超 `Dirty 3-NN` 的污染率）、`Order-k (known ρ)` 命名，以及 R1 上完整 3 种子 `ρ=20%` 编码器污染免疫均值 ± SD。\n",
    ]

    found_any = False
    for sp in ("U_Eva", "M_Eva"):
        rows = []
        imm_rows = []
        seeds_found = []
        for seed in (2027, 2028, 2029):
            sdir = runs_dir / f"{sp}_seed{seed}"
            if not sdir.exists():
                continue
            jfiles = sorted(sdir.glob("*.json"))
            if not jfiles:
                continue
            seeds_found.append(seed)
            for p in jfiles:
                d = json.loads(p.read_text())
                fn, sg = d["file"], d["source_group"]
                for cn, cv in d["cells"].items():
                    row = {
                        "file": fn, "seed": seed, "source_group": sg,
                        "cell": cn, "morph": cv["morph"], "rho_pct": int(round(cv["rho_target"] * 100)),
                        "rho_pt": cv["rho_pt"], "rho_win": cv["rho_win"], "n_dirty_blocks": cv["n_dirty_blocks"],
                    }
                    for mk, mv in cv["metrics"].items():
                        row[f"{mk}_AP"] = mv["AP"] * 100.0
                        row[f"{mk}_VUS"] = mv["VUS_PR"] * 100.0
                    rows.append(row)

                if d.get("encoder_immunity_r20_dirtyEnc"):
                    for morph, de in d["encoder_immunity_r20_dirtyEnc"].items():
                        ce = d["cells"][f"{morph}_r20"]["metrics"]
                        irow = {"file": fn, "seed": seed, "source_group": sg, "morph": morph}
                        for mk in ("dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_mad25", "oracle_cb"):
                            irow[f"cleanEnc_{mk}_AP"] = ce[mk]["AP"] * 100.0
                            irow[f"cleanEnc_{mk}_VUS"] = ce[mk]["VUS_PR"] * 100.0
                            irow[f"dirtyEnc_{mk}_AP"] = de[mk]["AP"] * 100.0
                            irow[f"dirtyEnc_{mk}_VUS"] = de[mk]["VUS_PR"] * 100.0
                        imm_rows.append(irow)

        if not rows:
            continue
        found_any = True
        df = pd.DataFrame(rows)
        num_c = [c for c in df.columns if c.endswith("_AP") or c.endswith("_VUS") or c in ("rho_pt", "rho_win", "n_dirty_blocks")]
        df_m = df.groupby(["file", "source_group", "cell", "morph", "rho_pct"], as_index=False)[num_c].mean()
        df_m.to_csv(base_dir / f"{sp}_leakfree_{protocol}_{backbone}_mean.csv", index=False)
        n_files = int(df_m["file"].nunique())
        summary[sp] = {"n_files": n_files, "seeds": seeds_found, "morphs": {}, "breakeven": {}, "encoder_immunity_r20": {}}

        md.append(f"## {sp} (`n={n_files}`, 种子 `{seeds_found}`, `AP / VUS-PR`, `pp`)\n")
        for mkey, mtitle in MORPHS:
            md.append(f"### {sp} · {mtitle}\n")
            md.append("| 方法 | `0% (Clean)` | `2%` | `5%` | `10%` | `20%` | `0% 干净代价` | `盈亏平衡 ρ*` | `20% 相对 Dirty` |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            summary[sp]["morphs"][mkey] = {}
            summary[sp]["breakeven"][mkey] = {}

            dirty_aps = [
                float((df_m[df_m["cell"] == "Clean_0"] if rp == 0 else df_m[(df_m["morph"] == mkey) & (df_m["rho_pct"] == rp)])["dirty_3nn_AP"].mean())
                for rp in RATES_PCT
            ]
            for mk, ml in METHODS_TABLE:
                if f"{mk}_AP" not in df_m.columns:
                    continue
                aps, vuss = [], []
                for rp in RATES_PCT:
                    sub = df_m[df_m["cell"] == "Clean_0"] if rp == 0 else df_m[(df_m["morph"] == mkey) & (df_m["rho_pct"] == rp)]
                    aps.append(float(sub[f"{mk}_AP"].mean()))
                    vuss.append(float(sub[f"{mk}_VUS"].mean()))
                summary[sp]["morphs"][mkey][mk] = {"AP": aps, "VUS": vuss}
                cost0 = aps[0] - dirty_aps[0]
                rstar = "—" if mk in ("dirty_3nn", "oracle_cb") else compute_breakeven_rho(RATES_PCT, aps, dirty_aps)
                summary[sp]["breakeven"][mkey][mk] = {"clean_cost_0pct_AP": cost0, "breakeven_rho": rstar, "gain_vs_dirty_20pct_AP": aps[-1] - dirty_aps[-1]}
                cells_s = [f"`{a:.2f} / {v:.2f}`" for a, v in zip(aps, vuss)]
                md.append(f"| {ml} | " + " | ".join(cells_s) + f" | `{cost0:+.2f}` | `{rstar}` | `{aps[-1]-dirty_aps[-1]:+.2f}` |")
            md.append("")

        if imm_rows:
            df_imm = pd.DataFrame(imm_rows)
            df_imm.to_csv(base_dir / f"{sp}_encoder_immunity_r20_allseeds.csv", index=False)
            imm_seeds = sorted(df_imm["seed"].unique().tolist())
            md.append(f"### {sp} · `ρ=20%` 编码器污染免疫核验（`{len(imm_seeds)}` 种子 `{imm_seeds}` 均值 ± SD，`AP / VUS-PR`, `pp`）\n")
            md.append("| 形态 | `CleanEnc+CleanBank` | `DirtyEnc+CleanBank` | **`Δ(编码器污染)` (mean ± SD)** | **`Δ(参考库污染)` (Dirty−Clean Bank)** | `DirtyEnc+Macro3a` | `DirtyEnc+Macro3b` |")
            md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for mkey, _ in MORPHS:
                sub = df_imm[df_imm["morph"] == mkey]
                per_seed = sub.groupby("seed", as_index=False).mean(numeric_only=True)
                d_enc_ap = per_seed["dirtyEnc_oracle_cb_AP"] - per_seed["cleanEnc_oracle_cb_AP"]
                d_enc_v = per_seed["dirtyEnc_oracle_cb_VUS"] - per_seed["cleanEnc_oracle_cb_VUS"]
                d_bnk_ap = per_seed["dirtyEnc_dirty_3nn_AP"] - per_seed["dirtyEnc_oracle_cb_AP"]
                cc_a, cc_v = per_seed["cleanEnc_oracle_cb_AP"].mean(), per_seed["cleanEnc_oracle_cb_VUS"].mean()
                dc_a, dc_v = per_seed["dirtyEnc_oracle_cb_AP"].mean(), per_seed["dirtyEnc_oracle_cb_VUS"].mean()
                m3a_a, m3a_v = per_seed["dirtyEnc_p3a_B10_m4_AP"].mean(), per_seed["dirtyEnc_p3a_B10_m4_VUS"].mean()
                m3b_a, m3b_v = per_seed["dirtyEnc_p3b_B8_m3_mad25_AP"].mean(), per_seed["dirtyEnc_p3b_B8_m3_mad25_VUS"].mean()
                sd_a = float(d_enc_ap.std(ddof=0)) if len(per_seed) > 1 else 0.0
                sd_v = float(d_enc_v.std(ddof=0)) if len(per_seed) > 1 else 0.0
                summary[sp]["encoder_immunity_r20"][mkey] = {
                    "n_seeds": len(imm_seeds),
                    "cleanEnc_cleanBank": [cc_a, cc_v],
                    "dirtyEnc_cleanBank": [dc_a, dc_v],
                    "delta_enc_AP_mean_sd": [float(d_enc_ap.mean()), sd_a],
                    "delta_enc_VUS_mean_sd": [float(d_enc_v.mean()), sd_v],
                    "delta_bank_AP_mean": float(d_bnk_ap.mean()),
                    "dirtyEnc_p3a": [m3a_a, m3a_v],
                    "dirtyEnc_p3b": [m3b_a, m3b_v],
                }
                md.append(
                    f"| `{mkey}` | `{cc_a:.2f} / {cc_v:.2f}` | `{dc_a:.2f} / {dc_v:.2f}` | "
                    f"**`{d_enc_ap.mean():+.2f} ± {sd_a:.2f}` / `{d_enc_v.mean():+.2f} ± {sd_v:.2f}`** | "
                    f"**`{d_bnk_ap.mean():+.2f}`** | `{m3a_a:.2f} / {m3a_v:.2f}` | `{m3b_a:.2f} / {m3b_v:.2f}` |"
                )
            md.append("")

    if not found_any:
        return None
    (base_dir / f"leakfree_{protocol}_{backbone}_summary.json").write_text(json.dumps(summary, indent=2))
    (base_dir / f"LEAKFREE_{protocol.upper()}_{backbone.upper()}_REPORT.md").write_text("\n".join(md))
    print(f"[WRITTEN] {base_dir / f'LEAKFREE_{protocol.upper()}_{backbone.upper()}_REPORT.md'}")
    return summary


def plot_fig1_matched_cohort() -> None:
    """Regenerate Fig 1 strictly on Matched Cohort (U_Eva n=265, M_Eva n=138)."""
    data = json.loads((ROOT / "results/calibrated_protoA/calibrated_protoA_summary.json").read_text())["matched"]
    paradigms = [
        ("R1_PaAno", "R1: Native PaAno\n(Trained, Pure Shape)"),
        ("R2_Chronos2", "R2: Chronos-2 Only\n(Frozen TSFM, Zero-Scaler)"),
        ("R3_RawRobust", "R3: Raw Robust Windows\n(Zero Learning, W=96)"),
    ]
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
        "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    })
    for metric, ylabel, stem in [
        ("AP", "Average Precision (AP, %)", "fig_cross_paradigm_AP"),
        ("VUS", "VUS-PR (%)", "fig_cross_paradigm_VUS"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=False)
        for ax, (sp, base_title) in zip(axes, [("U_Eva", "TSB-AD-U Matched Cohort"), ("M_Eva", "TSB-AD-M Matched Cohort")]):
            n_m = data[sp]["n_matched"]
            x = np.arange(len(paradigms))
            w = 0.16
            v_d, v_t, v_a, v_b, v_o = [], [], [], [], []
            for bk, _ in paradigms:
                s = data[sp]["backbones"][bk]
                t = s["table"]
                bt = s["best_trad"]
                v_d.append(t["dirty_3nn"]["All-Valid"][metric])
                v_t.append(t[bt]["All-Valid"][metric])
                v_a.append(t["p3a_B10_m4"]["All-Valid"][metric])
                v_b.append(t["p3b_B8_m3_mad25"]["All-Valid"][metric])
                v_o.append(t["oracle_cb"]["All-Valid"][metric])

            bars_all = [
                ax.bar(x - 2*w, v_d, w, label="Dirty 3-NN", color="#D55E00", edgecolor="white", linewidth=0.6),
                ax.bar(x - 1*w, v_t, w, label="Best Trad. Baseline (B1 / Order-k)", color="#E69F00", edgecolor="white", linewidth=0.6),
                ax.bar(x + 0*w, v_a, w, label="10-Line Macro 3a (B10_m4)", color="#0072B2", edgecolor="white", linewidth=0.6),
                ax.bar(x + 1*w, v_b, w, label="10-Line Macro 3b (mad25)", color="#009E73", edgecolor="white", linewidth=0.6),
                ax.bar(x + 2*w, v_o, w, label="Oracle Clean Bank (Upper Bound)", color="#333333", edgecolor="white", linewidth=0.6, alpha=0.85),
            ]
            for bars in bars_all:
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2, h + 0.45, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, rotation=90)

            ax.set_title(f"{base_title} (n={n_m})", fontweight="bold", pad=10)
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl in paradigms], fontsize=9.2)
            ax.set_ylabel(ylabel, fontweight="bold")
            ax.set_ylim(max(25.0, min(v_d) - 6.0), max(v_o) + 7.5)
            ax.grid(axis="y", linestyle="--", alpha=0.35)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.04))
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    print("[MATCHED FIG 1 WRITTEN] fig_cross_paradigm_{AP,VUS}")


def plot_leakfree_grid(summary: dict, protocol: str, backbone: str) -> None:
    if not ("U_Eva" in summary and "M_Eva" in summary):
        return
    ptag = "Disjoint Event-Split" if protocol == "event_split" else "Cross-Series Donor"
    btag = "R1 Native PaAno" if backbone == "r1_paano" else "R3 Raw Robust"
    out_prefix = f"fig_leakfree_{protocol}_{backbone}"
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    })
    for metric, ylabel in [("AP", "Average Precision (AP, %)"), ("VUS", "VUS-PR (%)")]:
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), sharex=True)
        for r_idx, sp in enumerate(["U_Eva", "M_Eva"]):
            n_f = summary[sp]["n_files"]
            sp_label = f"TSB-AD-{sp[0]} [{ptag}] ({btag}, n={n_f})"
            for c_idx, (mkey, mtitle) in enumerate(MORPHS):
                ax = axes[r_idx, c_idx]
                mdict = summary[sp]["morphs"][mkey]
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
                    ax.text(0.03, 0.04, sp_label, transform=ax.transAxes, fontsize=7.6, color="#444444",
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
    print(f"[LEAKFREE FIG WRITTEN] {out_prefix}_{{AP,VUS}}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_matched_cohort()
    for proto in ("event_split", "cross_series"):
        for bb in ("r1_paano", "r3_raw"):
            s = summarize_one_protocol_backbone(proto, bb)
            if s is not None:
                plot_leakfree_grid(s, proto, bb)
    print("LEAKFREE_SUMMARIZE_DONE")


if __name__ == "__main__":
    main()
