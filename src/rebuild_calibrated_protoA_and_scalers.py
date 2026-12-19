#!/usr/bin/env python3
"""
Rebuild Calibrated Protocol A Summary (Matched-Cohort R1 / R2 / R3 + Full-Cohort Footnotes)
and Unified Appendix Scaler-Poisoning Report.

Applies all reviewer-audit calibrations:
  1) Exact matched cohort intersection across R1, R2, R3: U_Eva (n=265) & M_Eva (n=138)
     (excluding the 5 U_Eva and 6 M_Eva series where 100% of D_train windows are dirty so OrCB is undefined).
  2) Renames ExactRhoK -> `Order-k (known ρ)` (ceiling diagnostic for global k-skipping, NOT an upper bound).
  3) Exact headline wording: at least one of Macro 3a / Macro 3b leads on all 6 tracks (3a on R1 & R2; 3b on R3),
     with explicit 5,000-resample source-cluster Bootstrap 95% CIs for BOTH 3a and 3b vs best traditional baseline.
  4) Strict parallel presentation of R1 / R2 / R3 (zero cross-backbone amplitude-mechanism speculation).
  5) Unified M_Eva 4-scaler poisoning appendix report (explicitly including sklearn RobustScaler,
     clearly separating All-Valid (144) vs Real-Dirty (114)).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tsbad_eval import cluster_bootstrap_ci  # noqa: E402

OUT_DIR = ROOT / "results" / "calibrated_protoA"
TRAD_CANDS = [
    "order_k10", "order_k20", "b1_w2_ev3nn", "b1_w2_ev5th",
    "b1_selftrim_w2_10", "b2_rank_median", "norma_feat", "softpatch_excl_lof",
]


def load_backbone_df(backbone: str, sp: str) -> pd.DataFrame:
    if backbone == "R1_PaAno":
        df = pd.read_csv(ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv")
    elif backbone == "R2_Chronos2":
        df = pd.read_csv(ROOT / f"results/task1_r2_chronos2/{sp}_r2_chronos2_only.csv")
    elif backbone == "R3_RawRobust":
        df = pd.read_csv(ROOT / f"results/task3_r3_protoA/{sp}_r3_protoA_per_file.csv")
    else:
        raise ValueError(backbone)
    return df


def summarize_one(df: pd.DataFrame) -> dict:
    avail_methods = sorted({c[:-3] for c in df.columns if c.endswith("_AP") and not c.startswith("imm_")})
    rd = (df["train_pos"].to_numpy() > 0) if "train_pos" in df.columns else (df["n_dirty_in_bank"].to_numpy() > 0)
    nb = df["n_dirty_blocks"].to_numpy()
    masks = {
        "All-Valid": np.ones(len(df), dtype=bool),
        "Real-Dirty": rd,
        "Zero-Dirty": ~rd,
        "Low(1-2)": rd & (nb <= 2),
        "Mid(3-4)": rd & (nb >= 3) & (nb <= 4),
        "High(5-8)": rd & (nb >= 5),
    }
    table = {}
    for mk in avail_methods:
        table[mk] = {}
        for bn, bm in masks.items():
            table[mk][bn] = {
                "AP": float(df.loc[bm, f"{mk}_AP"].mean() * 100.0),
                "VUS": float(df.loc[bm, f"{mk}_VUS"].mean() * 100.0),
            }
    avail_trad = [k for k in TRAD_CANDS if k in table]
    best_trad = max(avail_trad, key=lambda k: table[k]["All-Valid"]["AP"])

    cis = {}
    pairs = [
        ("orcb_vs_dirty_all", "oracle_cb", "dirty_3nn", "All-Valid"),
        ("orcb_vs_dirty_rd", "oracle_cb", "dirty_3nn", "Real-Dirty"),
        ("m3a_vs_dirty_all", "p3a_B10_m4", "dirty_3nn", "All-Valid"),
        ("m3a_vs_trad_all", "p3a_B10_m4", best_trad, "All-Valid"),
        ("m3b_vs_dirty_all", "p3b_B8_m3_mad25", "dirty_3nn", "All-Valid"),
        ("m3b_vs_trad_all", "p3b_B8_m3_mad25", best_trad, "All-Valid"),
        ("m3a_zero_cost", "p3a_B10_m4", "dirty_3nn", "Zero-Dirty"),
        ("m3b_zero_cost", "p3b_B8_m3_mad25", "dirty_3nn", "Zero-Dirty"),
    ]
    for tag, ka, kb, bn in pairs:
        sub = df.loc[masks[bn]]
        da, alo, ahi, apg, ag = cluster_bootstrap_ci(sub, f"{ka}_AP", f"{kb}_AP")
        dv, vlo, vhi, vpg, vg = cluster_bootstrap_ci(sub, f"{ka}_VUS", f"{kb}_VUS")
        cis[tag] = {"dAP": [da, alo, ahi, apg, ag], "dVUS": [dv, vlo, vhi, vpg, vg]}

    return {
        "n": int(len(df)),
        "counts": {k: int(v.sum()) for k, v in masks.items()},
        "best_trad": best_trad,
        "table": table,
        "cis": cis,
    }


def fmt_ci(c: list) -> str:
    return f"`{c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}] ({c[3]}/{c[4]})`"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    matched_summary = {}
    full_summary = {}

    for sp in ("U_Eva", "M_Eva"):
        dfs = {b: load_backbone_df(b, sp) for b in ("R1_PaAno", "R2_Chronos2", "R3_RawRobust")}
        common_files = sorted(set(dfs["R1_PaAno"]["file"]) & set(dfs["R2_Chronos2"]["file"]) & set(dfs["R3_RawRobust"]["file"]))
        matched_summary[sp] = {"n_matched": len(common_files), "backbones": {}}
        full_summary[sp] = {"backbones": {}}
        for b, df in dfs.items():
            full_summary[sp]["backbones"][b] = summarize_one(df)
            df_m = df[df["file"].isin(common_files)].sort_values("file").reset_index(drop=True)
            matched_summary[sp]["backbones"][b] = summarize_one(df_m)

    # Write unified calibrated Markdown report
    md = [
        "# 协议 A（`[tr:mid] -> [mid:T]`）严格对齐口径跨范式终审汇总报告\n",
        "- **严格共有序列对齐（Matched Cohort）**：三大公开表征范式（R1 原生纯形状 PaAno、R2 纯冻结 Chronos-2 Only、R3 原始高崩溃点稳健滑窗）在完全一致的共有序列集上并列评测——**`U_Eva: n=265`**（`Real-Dirty 155 / Zero-Dirty 110`）、**`M_Eva: n=138`**（`Real-Dirty 108 / Zero-Dirty 30`）；被排除的 `5` 条 U 与 `6` 条 M 序列在 `D_train` 中 `100%` 滑窗均含异常（不存在任何干净参考窗，无法定义 `OrCB`）。R1/R3 含回退全量口径（`270 / 144`）同步附于文末。",
        "- **命名与口径校准**：",
        "  1. `ExactRhoK` 正式更名为 **`Order-k (known ρ)`**（已知真实窗口污染率的全局跳近邻方法，仅用于揭示全局 `Order-k` 机制本身的结构天花板，而非上界）；",
        "  2. 准确表述为：**`Macro 3a` 或 `Macro 3b` 至少其一在全部 6/6 赛道取得第一**（R1 与 R2 上 `Macro 3a` 领先；R3 上 `Macro 3b` 领先，而 R3·U 上 `Macro 3a` 略低于 `B1-SelfTrim`）；",
        "  3. R1 / R2 / R3 三种公开表征严格并列呈现，不对跨表征性能绝对高低作额外机理延伸。\n",
        "## 一、严格共有序列主榜（`U_Eva n=265` / `M_Eva n=138`，`All-Valid` 均值 `AP / VUS-PR`, `pp`）\n",
        "| 公开表征范式 | 数据集 | `Dirty 3-NN` | 最强传统基线 | `Order-k (known ρ)` | **`Macro 3a (B10_m4)`** | **`Macro 3b (mad25)`** | 上界 `OrCB` | 追回率（最优 Macro / 纯库损失） |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    b_labels = {
        "R1_PaAno": "R1: 原生纯形状 PaAno (3 种子)",
        "R2_Chronos2": "R2: 纯冻结 Chronos-2 Only",
        "R3_RawRobust": "R3: 原始稳健滑窗 (零学习)",
    }
    for b in ("R1_PaAno", "R2_Chronos2", "R3_RawRobust"):
        for sp in ("U_Eva", "M_Eva"):
            s = matched_summary[sp]["backbones"][b]
            t = s["table"]
            bt = s["best_trad"]
            d_ap, d_v = t["dirty_3nn"]["All-Valid"]["AP"], t["dirty_3nn"]["All-Valid"]["VUS"]
            bt_ap, bt_v = t[bt]["All-Valid"]["AP"], t[bt]["All-Valid"]["VUS"]
            ok_ap, ok_v = t["oracle_exact_rhok_m3"]["All-Valid"]["AP"], t["oracle_exact_rhok_m3"]["All-Valid"]["VUS"]
            a_ap, a_v = t["p3a_B10_m4"]["All-Valid"]["AP"], t["p3a_B10_m4"]["All-Valid"]["VUS"]
            b_ap, b_v = t["p3b_B8_m3_mad25"]["All-Valid"]["AP"], t["p3b_B8_m3_mad25"]["All-Valid"]["VUS"]
            o_ap, o_v = t["oracle_cb"]["All-Valid"]["AP"], t["oracle_cb"]["All-Valid"]["VUS"]
            best_m = max(a_ap, b_ap)
            rec_pct = 100.0 * (best_m - d_ap) / max(o_ap - d_ap, 1e-6)
            win_tag = "3a" if a_ap >= b_ap else "3b"
            md.append(
                f"| {b_labels[b]} | `{sp} ({s['n']})` | `{d_ap:.2f} / {d_v:.2f}` | `{bt_ap:.2f} / {bt_v:.2f}` (`{bt}`) | "
                f"`{ok_ap:.2f} / {ok_v:.2f}` | `{a_ap:.2f} / {a_v:.2f}` | `{b_ap:.2f} / {b_v:.2f}` | "
                f"`{o_ap:.2f} / {o_v:.2f}` | `{win_tag}: +{best_m-d_ap:.2f} / +{o_ap-d_ap:.2f} ({rec_pct:.0f}%)` |"
            )
    md.append("")

    md.append("## 二、全 6 赛道跨源聚类 Bootstrap 95% CI（5,000 次重采样，严格共有序列）\n")
    md.append("| 范式 & 数据集 | `OrCB − Dirty`（纯库污染损失）`ΔAP` | `Macro 3a − 最强传统` `ΔAP` | `Macro 3b − 最强传统` `ΔAP` | `Macro 3b − 最强传统` `ΔVUS` | `Zero-Dirty` 代价 (`3a` / `3b`, `ΔAP`) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for b in ("R1_PaAno", "R2_Chronos2", "R3_RawRobust"):
        for sp in ("U_Eva", "M_Eva"):
            s = matched_summary[sp]["backbones"][b]
            c = s["cis"]
            md.append(
                f"| {b_labels[b]} · `{sp}` | {fmt_ci(c['orcb_vs_dirty_all']['dAP'])} | "
                f"{fmt_ci(c['m3a_vs_trad_all']['dAP'])} | {fmt_ci(c['m3b_vs_trad_all']['dAP'])} | "
                f"{fmt_ci(c['m3b_vs_trad_all']['dVUS'])} | "
                f"`{c['m3a_zero_cost']['dAP'][0]:+.2f}` / `{c['m3b_zero_cost']['dAP'][0]:+.2f}` |"
            )
    md.append("")

    md.append("## 三、附注：R1 与 R3 全量有效集（含 5 条 U / 6 条 M `ρ_win=100%` 序列，`U=270 / M=144`）关键 Bootstrap CI\n")
    md.append("| 范式 & 数据集 | `Dirty 3-NN` | 最强传统 | `Macro 3a` | `Macro 3b` | `OrCB` | `Macro 3b − 最强传统` `ΔAP` [95% CI] | `Macro 3b − 最强传统` `ΔVUS` [95% CI] |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for b in ("R1_PaAno", "R3_RawRobust"):
        for sp in ("U_Eva", "M_Eva"):
            s = full_summary[sp]["backbones"][b]
            t, c, bt = s["table"], s["cis"], s["best_trad"]
            md.append(
                f"| {b_labels[b]} · `{sp} ({s['n']})` | `{t['dirty_3nn']['All-Valid']['AP']:.2f} / {t['dirty_3nn']['All-Valid']['VUS']:.2f}` | "
                f"`{t[bt]['All-Valid']['AP']:.2f}` (`{bt}`) | `{t['p3a_B10_m4']['All-Valid']['AP']:.2f} / {t['p3a_B10_m4']['All-Valid']['VUS']:.2f}` | "
                f"`{t['p3b_B8_m3_mad25']['All-Valid']['AP']:.2f} / {t['p3b_B8_m3_mad25']['All-Valid']['VUS']:.2f}` | "
                f"`{t['oracle_cb']['All-Valid']['AP']:.2f} / {t['oracle_cb']['All-Valid']['VUS']:.2f}` | "
                f"{fmt_ci(c['m3b_vs_trad_all']['dAP'])} | {fmt_ci(c['m3b_vs_trad_all']['dVUS'])} |"
            )
    md.append("")

    (OUT_DIR / "calibrated_protoA_summary.json").write_text(json.dumps({"matched": matched_summary, "full": full_summary}, indent=2))
    (OUT_DIR / "CALIBRATED_PROTOA_REPORT.md").write_text("\n".join(md))

    # Also update SCALER_POISONING_REPORT.md cleanly as Appendix Practical Note (clear All-Valid 144 vs Real-Dirty 114, incl. RobustScaler)
    sc_dir = ROOT / "results" / "task3_scaler_poisoning"
    sc_sum = json.loads((sc_dir / "scaler_poisoning_summary.json").read_text())
    sc_md = [
        "# 附录实践提示：多变量公开预处理标尺中毒对照（`M_Eva`, R3 原始滑窗）\n",
        "- **定位**：作为多变量记忆库部署中的**附录工程实践提示**（而非主贡献），量化常见非高崩溃点缩放器在脏历史拟合 vs 干净正常点拟合之间的静默通道畸变。",
        "- **数值口径说明**：为防止 `StandardScaler (z-score+1e-8)` 在常值通道上产生 `float32` 溢出，本对照对全部 4 种缩放器统一施加 `±1e6` 截断保护；下表严格区分 **`All-Valid (n=144)`**（对应主表 `M_Eva` 全量口径）与 **`Real-Dirty (n=114)`** 子集，完整包含 `sklearn RobustScaler`。\n",
        "| 公开预处理标尺 | 队列 | `Dirty 3-NN` | `Macro 3a (B10_m4)` | `OrCB_SameScaler`（脏拟合） | `OrCB_CleanScaler`（净拟合） | **`Δ(CleanSc − SameSc)`** | 静默通道爆炸 (`>10×`) | 严重畸变 (`|ΔAP|>5pp`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sk, slabel in [
        ("StandardScaler", "StandardScaler (`z-score + 1e-8`)"),
        ("RobustScaler_sklearn", "sklearn `RobustScaler` (`IQR=0 → 1.0`)"),
        ("MAD_std005", "`MAD + 0.05·std` 兜底"),
        ("HighBreakdown", "**高崩溃点 `max(MAD, IQR/1.349, floor)`**"),
    ]:
        for qname in ("All-Valid (144)", "Real-Dirty (114)"):
            v = sc_sum[sk][qname]
            n_tot = 144 if "144" in qname else 114
            sc_md.append(
                f"| {slabel} | `{qname}` | `{v['dirty'][0]:.2f} / {v['dirty'][1]:.2f}` | `{v['macro3a'][0]:.2f} / {v['macro3a'][1]:.2f}` | "
                f"`{v['orcb_same'][0]:.2f} / {v['orcb_same'][1]:.2f}` | `{v['orcb_clean'][0]:.2f} / {v['orcb_clean'][1]:.2f}` | "
                f"**`{v['delta_scaler'][0]:+.2f} / {v['delta_scaler'][1]:+.2f}`** | "
                f"`{v['n_poisoned_files']}/{n_tot} ({v['pct_poisoned_files']:.1f}%)` | `{v['n_distort_5pp_files']}/{n_tot} ({v['pct_distort_5pp_files']:.1f}%)` |"
            )
    sc_md.append("\n> **工程建议**：`StandardScaler` 与 `MAD+0.05·std` 在 `10/114 (8.8%)` 的真实污染多变量序列上触发静默通道 `>10×` 尺幅爆炸，造成 `+1.19 ~ +1.58 pp` 的标尺中毒差；`sklearn RobustScaler` 虽避免 `>10×` 爆炸，但用未标定常数 `1.0` 替换 `IQR=0` 通道仍引起 `2/114 (1.8%)` 严重畸变且令 `Macro 3a` 略低于 `Dirty 3-NN`（`53.79` vs `54.00`）；采用高崩溃点 `max(1.4826·MAD, IQR/1.349, 1e-3·(1+|med|))` 可将标尺中毒差压至 `-0.00 / +0.02 pp`（`0/114` 畸变）。")
    (sc_dir / "SCALER_POISONING_REPORT.md").write_text("\n".join(sc_md))
    print(f"[CALIBRATED PROTO A & APPENDIX SCALER WRITTEN] {OUT_DIR / 'CALIBRATED_PROTOA_REPORT.md'}")


if __name__ == "__main__":
    main()
