#!/usr/bin/env python3
"""
Phase 1 Audit & Zero-Retraining Tables/Figures Generator for VLDB 2027 EA&B Revision.

Covers:
  - Task 1.1:
      (a) Exact decomposition of Table 2 (R3 M=138) vs CALIBRATED_PROTOA (M=144) vs Table 7 (All 144, +-1e6 clip)
      (b) Explicit All (144) / RD (114) / ZD (30) breakdown of M_Eva 4-scaler poisoning,
          root-cause diagnosis of High-Breakdown -11.19 pp drop on ZD (30),
          updated SCALER_POISONING_REPORT.md, scaler_poisoning_summary.json,
          and updated figures/fig_scaler_poisoning_M.{pdf,png}.
  - Task 1.2:
      (1) Anti-leakage quantitative comparison table (naive self-copy archive vs B_EventSplit & B_CrossSeries)
      (2) Complete Protocol B VUS-PR table (3-seed mean +- SD) for B_EventSplit & B_CrossSeries
      (3) Protocol A missing tables:
          - 6 defense families x 6 tracks matched-cohort table (U=265, M=138)
          - Low(1-2) / Mid(3-4) / High(5-8) stratified table (matched cohort)
          - Static-MP vs Left-MP 5,000-resample cluster Bootstrap 95% CIs on U_Eva (265) & M_Eva (138)
      (4) Table 4 vs Table 5 reconciliation:
          - Realized mean rho_win per (morph, rho) cell
          - Fixed-rho_win matched-slice analysis (decoupling window inflation from 8-block spread)
          - Exact definition reconciliation of Bank Loss @20% (Table 4) vs Delta(Bank) (Table 5)
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent


def cluster_bootstrap_ci(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    n_boot: int = 5000,
    seed: int = 2027,
    scale: float = 100.0,
) -> tuple[float, float, float, int, int]:
    """5,000-resample source-group cluster bootstrap 95% CI for mean(col_a - col_b)."""
    rng = np.random.default_rng(seed)
    diffs = (df[col_a].to_numpy(dtype=np.float64) - df[col_b].to_numpy(dtype=np.float64)) * scale
    groups = df["source_group"].to_numpy()
    uniq = np.unique(groups)
    g_idx = [np.flatnonzero(groups == g) for g in uniq]
    obs = float(np.mean(diffs))
    pos_g = int(sum(1 for ix in g_idx if float(np.mean(diffs[ix])) > 0.0))
    G = len(uniq)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, G, size=G)
        vals = np.concatenate([diffs[g_idx[p]] for p in pick])
        boots[b] = float(np.mean(vals))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi), pos_g, G

OUT_DIR = ROOT / "results" / "phase1_audit"
FIG_DIR = ROOT / "figures"
PAPER_FIG_DIR = ROOT / "paper_vldb2027" / "VLDB-Template-main" / "figures"

RATES_PCT = [0, 2, 5, 10, 20]
MORPHS = [
    ("M1_SingleLong", "M1 Long"),
    ("M2_LocalOutbreak", "M2 Outbreak"),
    ("M3_HighFreqRecur", "M3 Recur-8"),
]


def compute_breakeven_rho(rates: list[int], method_vals: list[float], dirty_vals: list[float]) -> str:
    diffs = [m - d for m, d in zip(method_vals, dirty_vals)]
    if diffs[0] >= 0.0:
        return "0.0%"
    for i in range(len(rates) - 1):
        if diffs[i] < 0.0 and diffs[i + 1] >= 0.0:
            frac = (-diffs[i]) / max(diffs[i + 1] - diffs[i], 1e-12)
            return f"{rates[i] + frac * (rates[i + 1] - rates[i]):.1f}%"
    return ">20%"


# ============================================================================
# Task 1.1: Table 7 vs Table 2 Decomposition & ZD(30) Scaler Root Cause
# ============================================================================
def run_task_1_1() -> dict:
    r1_u = pd.read_csv(ROOT / "results/task1_r1_paano/U_Eva_r1_paano_3seed.csv")
    r2_u = pd.read_csv(ROOT / "results/task1_r2_chronos2/U_Eva_r2_chronos2_only.csv")
    r3_u = pd.read_csv(ROOT / "results/task3_r3_protoA/U_Eva_r3_protoA_per_file.csv")

    r1_m = pd.read_csv(ROOT / "results/task1_r1_paano/M_Eva_r1_paano_3seed.csv")
    r2_m = pd.read_csv(ROOT / "results/task1_r2_chronos2/M_Eva_r2_chronos2_only.csv")
    r3_m = pd.read_csv(ROOT / "results/task3_r3_protoA/M_Eva_r3_protoA_per_file.csv")
    sc_m = pd.read_csv(ROOT / "results/task3_scaler_poisoning/M_Eva_scaler_poisoning_per_file.csv")

    common_u = sorted(set(r1_u["file"]) & set(r2_u["file"]) & set(r3_u["file"]))
    common_m = sorted(set(r1_m["file"]) & set(r2_m["file"]) & set(r3_m["file"]))
    excl_u = sorted(set(r3_u["file"]) - set(common_u))
    excl_m = sorted(set(r3_m["file"]) - set(common_m))

    # Full vs Matched shift across R1 and R3 (disproving "<0.7 pp" claim in Sec 3.1)
    cohort_shift = {}
    for name, df, comm in [
        ("R1_U", r1_u, common_u),
        ("R1_M", r1_m, common_m),
        ("R3_U", r3_u, common_u),
        ("R3_M", r3_m, common_m),
    ]:
        dm = df[df["file"].isin(comm)]
        cohort_shift[name] = {
            "n_matched": int(len(dm)),
            "n_full": int(len(df)),
            "n_excluded": int(len(df) - len(dm)),
            "dirty_matched_AP": float(dm["dirty_3nn_AP"].mean() * 100.0),
            "dirty_full_AP": float(df["dirty_3nn_AP"].mean() * 100.0),
            "dirty_shift_pp": float((df["dirty_3nn_AP"].mean() - dm["dirty_3nn_AP"].mean()) * 100.0),
            "orcb_matched_AP": float(dm["oracle_cb_AP"].mean() * 100.0),
            "orcb_full_AP": float(df["oracle_cb_AP"].mean() * 100.0),
            "orcb_shift_pp": float((df["oracle_cb_AP"].mean() - dm["oracle_cb_AP"].mean()) * 100.0),
        }

    # Exact Table 2 (R3 M=138) -> CALIBRATED_PROTOA (R3 M=144) -> Table 7 (HB M=144, +-1e6 clip)
    m_join = r3_m.merge(sc_m, on="file", suffixes=("_r3", "_sc"))
    m_join["r3_dirty_AP"] = m_join["dirty_3nn_AP"] * 100.0
    m_join["r3_orcb_AP"] = m_join["oracle_cb_AP"] * 100.0
    m_join["clip_diff_dirty"] = m_join["HighBreakdown_dirty_3nn_AP"] - m_join["r3_dirty_AP"]
    m_join["clip_diff_orcb"] = m_join["HighBreakdown_orcb_same_scaler_AP"] - m_join["r3_orcb_AP"]
    clip_affected = m_join[m_join["clip_diff_dirty"].abs() > 1e-4].sort_values("clip_diff_dirty")

    decomp = {
        "r3_m138_dirty": float(r3_m[r3_m["file"].isin(common_m)]["dirty_3nn_AP"].mean() * 100.0),
        "r3_m138_orcb": float(r3_m[r3_m["file"].isin(common_m)]["oracle_cb_AP"].mean() * 100.0),
        "r3_m144_dirty": float(r3_m["dirty_3nn_AP"].mean() * 100.0),
        "r3_m144_orcb": float(r3_m["oracle_cb_AP"].mean() * 100.0),
        "t7_m144_dirty": float(sc_m["HighBreakdown_dirty_3nn_AP"].mean()),
        "t7_m144_orcb": float(sc_m["HighBreakdown_orcb_same_scaler_AP"].mean()),
        "effect1_6files_dirty_pp": float((r3_m["dirty_3nn_AP"].mean() - r3_m[r3_m["file"].isin(common_m)]["dirty_3nn_AP"].mean()) * 100.0),
        "effect1_6files_orcb_pp": float((r3_m["oracle_cb_AP"].mean() - r3_m[r3_m["file"].isin(common_m)]["oracle_cb_AP"].mean()) * 100.0),
        "effect2_clip_dirty_pp": float(sc_m["HighBreakdown_dirty_3nn_AP"].mean() - r3_m["dirty_3nn_AP"].mean() * 100.0),
        "effect2_clip_orcb_pp": float(sc_m["HighBreakdown_orcb_same_scaler_AP"].mean() - r3_m["oracle_cb_AP"].mean() * 100.0),
        "total_diff_dirty_pp": float(sc_m["HighBreakdown_dirty_3nn_AP"].mean() - r3_m[r3_m["file"].isin(common_m)]["dirty_3nn_AP"].mean() * 100.0),
        "total_diff_orcb_pp": float(sc_m["HighBreakdown_orcb_same_scaler_AP"].mean() - r3_m[r3_m["file"].isin(common_m)]["oracle_cb_AP"].mean() * 100.0),
        "excluded_6_m_files": [
            {
                "file": row["file"],
                "source_group": row["source_group"],
                "rho_win": float(row["rho_win"]),
                "dirty_AP": float(row["dirty_3nn_AP"] * 100.0),
                "orcb_AP": float(row["oracle_cb_AP"] * 100.0),
            }
            for _, row in r3_m[r3_m["file"].isin(excl_m)].iterrows()
        ],
        "excluded_5_u_files": [
            {
                "file": row["file"],
                "source_group": row["source_group"],
                "rho_win": float(row["rho_win"]),
                "dirty_AP": float(row["dirty_3nn_AP"] * 100.0),
                "orcb_AP": float(row["oracle_cb_AP"] * 100.0),
            }
            for _, row in r3_u[r3_u["file"].isin(excl_u)].iterrows()
        ],
        "clip_affected_files": [
            {
                "file": row["file"],
                "source_group": row["source_group_r3"],
                "train_pos": int(row["train_pos_r3"]),
                "r3_unclipped_AP": float(row["r3_dirty_AP"]),
                "t7_clipped_AP": float(row["HighBreakdown_dirty_3nn_AP"]),
                "diff_dirty_pp": float(row["clip_diff_dirty"]),
                "diff_orcb_pp": float(row["clip_diff_orcb"]),
            }
            for _, row in clip_affected.iterrows()
        ],
    }

    # Explicit All (144) / RD (114) / ZD (30) Scaler Poisoning Table + update SCALER_POISONING_REPORT.md & figure
    rd = sc_m["train_pos"].to_numpy() > 0
    zd = ~rd
    scalers = [
        ("StandardScaler", "StandardScaler (`z-score + 1e-8`)"),
        ("RobustScaler_sklearn", "sklearn `RobustScaler` (`IQR=0 → 1.0`)"),
        ("MAD_std005", "`MAD + 0.05·std` 兜底"),
        ("HighBreakdown", "**High-Breakdown `max(MAD, IQR/1.349, floor)`**"),
    ]
    sum_c = {}
    for sk, _ in scalers:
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
            n_dist = int(dist.sum())
            pct_dist = float(dist.mean() * 100.0)
            sum_c[sk][qname] = {
                "n": int(len(sub)),
                "dirty": [d_a, d_v],
                "macro3a": [m_a, m_v],
                "orcb_same": [os_a, os_v],
                "orcb_clean": [oc_a, oc_v],
                "delta_scaler": [oc_a - os_a, oc_v - os_v],
                "n_poisoned_files": n_pois,
                "pct_poisoned_files": pct_pois,
                "n_distort_5pp_files": n_dist,
                "pct_distort_5pp_files": pct_dist,
            }

    # ZD (30) root cause breakdown
    zd_df = sc_m.loc[zd].copy()
    zd_df["HB_minus_Rob"] = zd_df["HighBreakdown_dirty_3nn_AP"] - zd_df["RobustScaler_sklearn_dirty_3nn_AP"]
    zd_by_src = []
    for sg, grp in zd_df.groupby("source_group"):
        zd_by_src.append({
            "source_group": sg,
            "n": int(len(grp)),
            "StandardScaler_AP": float(grp["StandardScaler_dirty_3nn_AP"].mean()),
            "RobustScaler_AP": float(grp["RobustScaler_sklearn_dirty_3nn_AP"].mean()),
            "MAD_std005_AP": float(grp["MAD_std005_dirty_3nn_AP"].mean()),
            "HighBreakdown_AP": float(grp["HighBreakdown_dirty_3nn_AP"].mean()),
            "HB_minus_Rob_mean_pp": float(grp["HB_minus_Rob"].mean()),
            "ZD30_weighted_contrib_pp": float(grp["HB_minus_Rob"].sum() / 30.0),
        })
    zd_by_src.sort(key=lambda x: x["ZD30_weighted_contrib_pp"])

    # Update results/task3_scaler_poisoning/scaler_poisoning_summary.json & SCALER_POISONING_REPORT.md
    sc_dir = ROOT / "results" / "task3_scaler_poisoning"
    (sc_dir / "scaler_poisoning_summary.json").write_text(json.dumps(sum_c, indent=2))
    sc_md = [
        "# 附录实践提示：多变量公开预处理标尺中毒对照（`M_Eva`, R3 原始滑窗）\n",
        "- **定位**：作为多变量记忆库部署中的工程权衡指南，同时呈现 **`All-Valid (n=144)`**、**`Real-Dirty (n=114)`** 与 **`Zero-Dirty (n=30)`** 三队列（不隐藏负面结果）。",
        "- **与主表 Table 2 (`R3 M=138`: Dirty `52.40`, OrCB `55.85`) 的精确对齐说明**：本表 `High-Breakdown All (144)` 为 `50.67 / 54.07`，总差值 `-1.73 / -1.78 pp` 精确分解为两项：",
        f"  1. **6 条 `ρ_win=100%` 全脏 TAO 序列（`OrCB` 回退至 `Dirty 3-NN`）**：将 `M=138` 拉低至 `M=144` 的 `50.94 / 54.24`（贡献 **`{decomp['effect1_6files_dirty_pp']:+.2f} / {decomp['effect1_6files_orcb_pp']:+.2f} pp`**）；",
        f"  2. **统一 `±1e6` float32 截断保护**：在 8 条含 `IQR=0` 极端大值通道的序列上触发（主导为 `001_Genesis_id_1` `-24.72 pp` 与 4 条 `Exathlon` 各 `-3.35 pp`），进一步贡献 **`{decomp['effect2_clip_dirty_pp']:+.2f} / {decomp['effect2_clip_orcb_pp']:+.2f} pp`**。\n",
        "## 一、四类公开标尺在 `All (144) / RD (114) / ZD (30)` 三队列的完整对比（`AP / VUS-PR`, `pp`）\n",
        "| 公开预处理标尺 | 队列 | `Dirty 3-NN` | `Macro 3a (B10_m4)` | `OrCB_SameSc`（脏拟合） | `OrCB_CleanSc`（净拟合） | **`Δ(CleanSc − SameSc)`** | 静默通道爆炸 (`>10×`) | 严重畸变 (`|ΔAP|>5pp`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sk, slabel in scalers:
        for qname in ("All-Valid (144)", "Real-Dirty (114)", "Zero-Dirty (30)"):
            v = sum_c[sk][qname]
            n_tot = v["n"]
            sc_md.append(
                f"| {slabel} | `{qname}` | `{v['dirty'][0]:.2f} / {v['dirty'][1]:.2f}` | `{v['macro3a'][0]:.2f} / {v['macro3a'][1]:.2f}` | "
                f"`{v['orcb_same'][0]:.2f} / {v['orcb_same'][1]:.2f}` | `{v['orcb_clean'][0]:.2f} / {v['orcb_clean'][1]:.2f}` | "
                f"**`{v['delta_scaler'][0]:+.2f} / {v['delta_scaler'][1]:+.2f}`** | "
                f"`{v['n_poisoned_files']}/{n_tot} ({v['pct_poisoned_files']:.1f}%)` | `{v['n_distort_5pp_files']}/{n_tot} ({v['pct_distort_5pp_files']:.1f}%)` |"
            )

    sc_md.extend([
        "\n## 二、负面结果剖析：`High-Breakdown` 在 `Zero-Dirty (30)` 上落后 `sklearn RobustScaler` `-11.19 pp`（`33.23` vs `44.42`）的根因\n",
        "- **机理**：`floor = 1e-3 · (1 + |med|)` 在 `MAD=IQR=0` 的稀疏离散 `0/1` 开关/指令通道（如 `MSL` 54/55 通道、`SMAP` 24/25 通道、`Genesis` 13/18 通道）上取 `sc=0.001`，将正常的 `0→1` 开关脉冲放大 **1,000×**（L2 平方距离权重放大 **$10^6\times$**），从而彻底淹没连续遥测主通道中的真实异常；而 `sklearn RobustScaler` 对 `IQR=0` 通道置 `scale=1.0`，保持开关通道与连续通道同量级。",
        "- **按数据源分解（对 `ZD (30)` 总差 `-11.19 pp` 的加权贡献）**：\n",
        "| 数据源 | `ZD` 序列数 | `StandardScaler` | `RobustScaler` | `MAD+0.05·std` | `High-Breakdown` | `HB − Robust` 均值 (`pp`) | 对 `ZD(30)` 贡献 (`pp`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in zd_by_src:
        sc_md.append(
            f"| `{r['source_group']}` | {r['n']} | `{r['StandardScaler_AP']:.2f}` | `{r['RobustScaler_AP']:.2f}` | "
            f"`{r['MAD_std005_AP']:.2f}` | `{r['HighBreakdown_AP']:.2f}` | `{r['HB_minus_Rob_mean_pp']:+.2f}` | **`{r['ZD30_weighted_contrib_pp']:+.2f}`** |"
        )
    sc_md.append(
        "\n> **条件化工程建议**：不存在无条件主导的单一标尺——在**存在静默模拟通道污染风险**的场景（`RD (114)`）下，`High-Breakdown` 彻底消除 `>10×` 爆炸（`0/114` vs `10/114`）并取得最高 `RD` AP（`55.26` vs `54.00`）；但在**富含稀疏 `0/1` 离散开关通道且历史较干净**的场景（如 `SMAP/MSL` 的 `ZD` 子集）中，小相对下界 `1e-3` 会过度放大正常开关跳变导致 `-11.19 pp` 退化，此时应将离散 `0/1` 开关通道与连续通道分流处理（或对离散通道采用 `scale=1.0` / `RobustScaler`）。"
    )
    (sc_dir / "SCALER_POISONING_REPORT.md").write_text("\n".join(sc_md))

    # Regenerate fig_scaler_poisoning_M.{pdf,png} showing All (144) / RD (114) / ZD (30) explicitly!
    plot_fig_scaler_poisoning_3cohort(sum_c)

    return {
        "cohort_shift_full_vs_matched": cohort_shift,
        "table2_vs_table7_decomposition": decomp,
        "scaler_3cohort_summary": sum_c,
        "zd30_by_source": zd_by_src,
    }


def plot_fig_scaler_poisoning_3cohort(sc: dict) -> None:
    scalers = [
        ("StandardScaler", "StandardScaler\n(z-score+1e-8)"),
        ("RobustScaler_sklearn", "sklearn\nRobustScaler"),
        ("MAD_std005", "MAD +\n0.05·std"),
        ("HighBreakdown", "High-Breakdown\n(floor=1e-3)"),
    ]
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.8,
        "legend.fontsize": 8.4, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))
    x = np.arange(len(scalers))
    w = 0.25

    all_ap = [sc[k]["All-Valid (144)"]["dirty"][0] for k, _ in scalers]
    rd_ap = [sc[k]["Real-Dirty (114)"]["dirty"][0] for k, _ in scalers]
    zd_ap = [sc[k]["Zero-Dirty (30)"]["dirty"][0] for k, _ in scalers]

    for off, vals, lbl, col in [
        (-w, all_ap, "All-Valid (n=144)", "#4C72B0"),
        (0.0, rd_ap, "Real-Dirty (n=114)", "#009E73"),
        (+w, zd_ap, "Zero-Dirty (n=30)", "#D55E00"),
    ]:
        bars = ax1.bar(x + off, vals, w, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_title("(a) Dirty 3-NN AP across All / Real-Dirty / Zero-Dirty", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in scalers], fontsize=8.6)
    ax1.set_ylabel("Average Precision (AP, %)", fontweight="bold")
    ax1.set_ylim(25, 64)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True)

    q_rd = "Real-Dirty (114)"
    p_pois = [sc[k][q_rd]["pct_poisoned_files"] for k, _ in scalers]
    p_dist = [sc[k][q_rd]["pct_distort_5pp_files"] for k, _ in scalers]
    d_sc = [sc[k][q_rd]["delta_scaler"][0] for k, _ in scalers]
    w2 = 0.34
    b1 = ax2.bar(x - w2 / 2, p_pois, w2, label="Silent-Ch Blowup >10× (RD %)", color="#D55E00", edgecolor="white")
    b2 = ax2.bar(x + w2 / 2, p_dist, w2, label="Severe Distortion |ΔAP|>5pp (RD %)", color="#CC79A7", edgecolor="white")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)
    for i, dv in enumerate(d_sc):
        ax2.text(x[i], max(p_pois[i], p_dist[i]) + 1.8, f"Δsc={dv:+.2f}pp", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#333333")
    ax2.set_title("(b) Real-Dirty (n=114) Silent-Channel Scaler Poisoning", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([l for _, l in scalers], fontsize=8.6)
    ax2.set_ylabel("Affected Real-Dirty Files (%)", fontweight="bold")
    ax2.set_ylim(0, 14.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    for out_dir in (FIG_DIR, PAPER_FIG_DIR):
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / "fig_scaler_poisoning_M.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig_scaler_poisoning_M.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# Task 1.2.1: Anti-Leakage Quantitative Comparison Table
# ============================================================================
def run_task_1_2_1() -> dict:
    arch_r1 = json.loads((ROOT / "archive_superseded_pre_audit/results/task2_b2_paano/b2_paano_summary.json").read_text())
    arch_r3 = json.loads((ROOT / "archive_superseded_pre_audit/results/task3_r3_protoB/r3_protoB_summary.json").read_text())
    es_r1 = json.loads((ROOT / "results/leakfree_protoB_event_split/r1_paano/leakfree_event_split_r1_paano_summary.json").read_text())
    es_r3 = json.loads((ROOT / "results/leakfree_protoB_event_split/r3_raw/leakfree_event_split_r3_raw_summary.json").read_text())
    cs_r1 = json.loads((ROOT / "results/leakfree_protoB_cross_series/r1_paano/leakfree_cross_series_r1_paano_summary.json").read_text())
    cs_r3 = json.loads((ROOT / "results/leakfree_protoB_cross_series/r3_raw/leakfree_cross_series_r3_raw_summary.json").read_text())

    # Full-cohort comparison AND exact matched-series intersection comparison!
    rows_full = []
    rows_matched = []

    configs = [
        ("R1 PaAno", "r1_paano", "U_Eva", arch_r1, es_r1, cs_r1,
         ROOT / "archive_superseded_pre_audit/results/task2_b2_paano/U_Eva_b2_paano_3seed_mean.csv",
         ROOT / "results/leakfree_protoB_event_split/r1_paano/U_Eva_leakfree_event_split_r1_paano_mean.csv",
         ROOT / "results/leakfree_protoB_cross_series/r1_paano/U_Eva_leakfree_cross_series_r1_paano_mean.csv"),
        ("R1 PaAno", "r1_paano", "M_Eva", arch_r1, es_r1, cs_r1,
         ROOT / "archive_superseded_pre_audit/results/task2_b2_paano/M_Eva_b2_paano_3seed_mean.csv",
         ROOT / "results/leakfree_protoB_event_split/r1_paano/M_Eva_leakfree_event_split_r1_paano_mean.csv",
         ROOT / "results/leakfree_protoB_cross_series/r1_paano/M_Eva_leakfree_cross_series_r1_paano_mean.csv"),
        ("R3 Raw", "r3_raw", "U_Eva", arch_r3, es_r3, cs_r3,
         ROOT / "archive_superseded_pre_audit/results/task3_r3_protoB/U_Eva_r3_protoB_mean.csv",
         ROOT / "results/leakfree_protoB_event_split/r3_raw/U_Eva_leakfree_event_split_r3_raw_mean.csv",
         ROOT / "results/leakfree_protoB_cross_series/r3_raw/U_Eva_leakfree_cross_series_r3_raw_mean.csv"),
        ("R3 Raw", "r3_raw", "M_Eva", arch_r3, es_r3, cs_r3,
         ROOT / "archive_superseded_pre_audit/results/task3_r3_protoB/M_Eva_r3_protoB_mean.csv",
         ROOT / "results/leakfree_protoB_event_split/r3_raw/M_Eva_leakfree_event_split_r3_raw_mean.csv",
         ROOT / "results/leakfree_protoB_cross_series/r3_raw/M_Eva_leakfree_cross_series_r3_raw_mean.csv"),
    ]

    def extract_from_summary(s: dict, sp: str, mkey: str) -> dict:
        md = s[sp]["morphs"][mkey]
        d0, d20 = md["dirty_3nn"]["AP"][0], md["dirty_3nn"]["AP"][-1]
        a20 = md["p3a_B10_m4"]["AP"][-1]
        b20 = md["p3b_B8_m3_mad25"]["AP"][-1]
        winner = "3a" if a20 >= b20 else "3b"
        return {
            "n": s[sp]["n_files"],
            "dirty_collapse": d20 - d0,
            "m3a_gain20": a20 - d20,
            "m3b_gain20": b20 - d20,
            "best_gain20": max(a20, b20) - d20,
            "winner": winner,
        }

    def extract_from_df(df: pd.DataFrame, files: set[str], mkey: str) -> dict:
        sub = df[df["file"].isin(files)]
        # Scale check: archive CSVs might be 0..1 or 0..100
        scale = 100.0 if float(sub["dirty_3nn_AP"].max()) <= 1.5 else 1.0
        c0 = sub[sub["cell"] == "Clean_0"]
        c20 = sub[(sub["morph"] == mkey) & (sub["rho_pct"] == 20)]
        d0 = float(c0["dirty_3nn_AP"].mean() * scale)
        d20 = float(c20["dirty_3nn_AP"].mean() * scale)
        a20 = float(c20["p3a_B10_m4_AP"].mean() * scale)
        b20 = float(c20["p3b_B8_m3_mad25_AP"].mean() * scale)
        return {
            "n": int(sub["file"].nunique()),
            "dirty_collapse": d20 - d0,
            "m3a_gain20": a20 - d20,
            "m3b_gain20": b20 - d20,
            "best_gain20": max(a20, b20) - d20,
            "winner": "3a" if a20 >= b20 else "3b",
        }

    for bb_lbl, bb_key, sp, s_arch, s_es, s_cs, p_arch, p_es, p_cs in configs:
        df_arch = pd.read_csv(p_arch)
        df_es = pd.read_csv(p_es)
        df_cs = pd.read_csv(p_cs)
        common_all = set(df_arch["file"]) & set(df_es["file"]) & set(df_cs["file"])
        for mkey, mlbl in MORPHS:
            fa = extract_from_summary(s_arch, sp, mkey)
            fe = extract_from_summary(s_es, sp, mkey)
            fc = extract_from_summary(s_cs, sp, mkey)
            rows_full.append({
                "track": f"{bb_lbl} · {sp[0]}",
                "morph": mlbl,
                "leaked": fa,
                "event_split": fe,
                "cross_series": fc,
                "collapse_inflation_vs_es_pp": abs(fa["dirty_collapse"]) - abs(fe["dirty_collapse"]),
                "collapse_inflation_vs_cs_pp": abs(fa["dirty_collapse"]) - abs(fc["dirty_collapse"]),
                "gain_inflation_vs_es_pp": fa["best_gain20"] - fe["best_gain20"],
                "gain_inflation_vs_cs_pp": fa["best_gain20"] - fc["best_gain20"],
                "rank_flip_es": fa["winner"] != fe["winner"],
                "rank_flip_cs": fa["winner"] != fc["winner"],
            })
            ma = extract_from_df(df_arch, common_all, mkey)
            me = extract_from_df(df_es, common_all, mkey)
            mc = extract_from_df(df_cs, common_all, mkey)
            rows_matched.append({
                "track": f"{bb_lbl} · {sp[0]} (n={len(common_all)})",
                "morph": mlbl,
                "leaked": ma,
                "event_split": me,
                "cross_series": mc,
                "collapse_inflation_vs_es_pp": abs(ma["dirty_collapse"]) - abs(me["dirty_collapse"]),
                "collapse_inflation_vs_cs_pp": abs(ma["dirty_collapse"]) - abs(mc["dirty_collapse"]),
                "gain_inflation_vs_es_pp": ma["best_gain20"] - me["best_gain20"],
                "gain_inflation_vs_cs_pp": ma["best_gain20"] - mc["best_gain20"],
                "rank_flip_es": ma["winner"] != me["winner"],
                "rank_flip_cs": ma["winner"] != mc["winner"],
            })

    return {"full_cohort": rows_full, "matched_intersection": rows_matched}


# ============================================================================
# Task 1.2.2 & 1.2.4: Complete Protocol B VUS-PR + rho_win + Fixed-rho_win Slice + Table 4/5 Reconciliation
# ============================================================================
def run_task_1_2_2_and_4() -> dict:
    vus_rows = []
    rho_win_table = []
    fixed_rhowin_slices = {}
    t4_t5_reconcile = []

    trad_cands = ["order_k10", "order_k20", "b1_w2_ev5th", "b1_selftrim_w2_10", "b2_rank_median", "norma_feat", "softpatch_excl_lof"]

    for proto, plbl in [("event_split", "B_EventSplit"), ("cross_series", "B_CrossSeries")]:
        for bb, blbl in [("r1_paano", "R1 PaAno"), ("r3_raw", "R3 Raw")]:
            base = ROOT / f"results/leakfree_protoB_{proto}/{bb}"
            for sp in ("U_Eva", "M_Eva"):
                df = pd.read_csv(base / f"{sp}_leakfree_{proto}_{bb}_mean.csv")
                n_f = int(df["file"].nunique())

                c0 = df[df["cell"] == "Clean_0"]
                d0_ap, d0_vus = float(c0["dirty_3nn_AP"].mean()), float(c0["dirty_3nn_VUS"].mean())
                a0_vus = float(c0["p3a_B10_m4_VUS"].mean())
                b0_vus = float(c0["p3b_B8_m3_mad25_VUS"].mean())

                for mkey, mlbl in MORPHS:
                    # VUS-PR curves across [0, 2, 5, 10, 20]
                    d_vus_curve, a_vus_curve, b_vus_curve = [], [], []
                    rw_by_rho = {}
                    for rp in RATES_PCT:
                        sub = c0 if rp == 0 else df[(df["morph"] == mkey) & (df["rho_pct"] == rp)]
                        d_vus_curve.append(float(sub["dirty_3nn_VUS"].mean()))
                        a_vus_curve.append(float(sub["p3a_B10_m4_VUS"].mean()))
                        b_vus_curve.append(float(sub["p3b_B8_m3_mad25_VUS"].mean()))
                        rw_by_rho[rp] = float(sub["rho_win"].mean() * 100.0) if rp > 0 else 0.0

                    c20 = df[(df["morph"] == mkey) & (df["rho_pct"] == 20)]
                    d20_ap, d20_vus = float(c20["dirty_3nn_AP"].mean()), float(c20["dirty_3nn_VUS"].mean())
                    o20_ap, o20_vus = float(c20["oracle_cb_AP"].mean()), float(c20["oracle_cb_VUS"].mean())
                    a20_vus = float(c20["p3a_B10_m4_VUS"].mean())
                    b20_vus = float(c20["p3b_B8_m3_mad25_VUS"].mean())
                    ok_vus = float(c20["order_k_known_rho_VUS"].mean())

                    best_t_k = max([k for k in trad_cands if f"{k}_VUS" in c20.columns], key=lambda k: float(c20[f"{k}_VUS"].mean()))
                    best_t_d20_vus = float(c20[f"{best_t_k}_VUS"].mean()) - d20_vus

                    vus_rows.append({
                        "protocol": plbl,
                        "track": f"{blbl} · {sp[0]} ({n_f})",
                        "morph": mlbl,
                        "rho_win_20_pct": rw_by_rho[20],
                        "dirty_0_vus": d0_vus,
                        "dirty_20_vus": d20_vus,
                        "orcb_20_vus": o20_vus,
                        "bank_loss_20_vus": d20_vus - o20_vus,
                        "m3a_d0_vus": a0_vus - d0_vus,
                        "m3a_rstar_vus": compute_breakeven_rho(RATES_PCT, a_vus_curve, d_vus_curve),
                        "m3a_d20_vus": a20_vus - d20_vus,
                        "m3b_d0_vus": b0_vus - d0_vus,
                        "m3b_rstar_vus": compute_breakeven_rho(RATES_PCT, b_vus_curve, d_vus_curve),
                        "m3b_d20_vus": b20_vus - d20_vus,
                        "best_trad_name": best_t_k,
                        "best_trad_d20_vus": best_t_d20_vus,
                        "ordknown_d20_vus": ok_vus - d20_vus,
                    })

                    rho_win_table.append({
                        "protocol": plbl,
                        "track": f"{blbl} · {sp[0]} ({n_f})",
                        "morph": mlbl,
                        "rho_win_2": rw_by_rho[2],
                        "rho_win_5": rw_by_rho[5],
                        "rho_win_10": rw_by_rho[10],
                        "rho_win_20": rw_by_rho[20],
                    })

                    # Table 4 vs Table 5 reconciliation entry
                    rec_item = {
                        "protocol": plbl,
                        "track": f"{blbl} · {sp[0]} ({n_f})",
                        "morph": mlbl,
                        "clean0_AP": d0_ap,
                        "orcb20_cleanEnc_AP": o20_ap,
                        "orcb_shrinkage_pp": o20_ap - d0_ap,
                        "dirty20_cleanEnc_AP": d20_ap,
                        "t4_bank_loss_orcb20_minus_dirty20": d20_ap - o20_ap,
                        "t4_dirty_collapse_0_to_20": d20_ap - d0_ap,
                    }
                    # Add Table 5 (DirtyEnc) if R1
                    imm_csv = base / f"{sp}_encoder_immunity_r20_allseeds.csv"
                    if imm_csv.exists():
                        idf = pd.read_csv(imm_csv)
                        isub = idf[idf["morph"] == mkey]
                        per_s = isub.groupby("seed", as_index=False).mean(numeric_only=True)
                        rec_item["t5_cleanEnc_cleanBank_AP"] = float(per_s["cleanEnc_oracle_cb_AP"].mean())
                        rec_item["t5_dirtyEnc_cleanBank_AP"] = float(per_s["dirtyEnc_oracle_cb_AP"].mean())
                        rec_item["t5_dirtyEnc_dirtyBank_AP"] = float(per_s["dirtyEnc_dirty_3nn_AP"].mean())
                        rec_item["t5_delta_enc_AP"] = float((per_s["dirtyEnc_oracle_cb_AP"] - per_s["cleanEnc_oracle_cb_AP"]).mean())
                        rec_item["t5_delta_bank_dirtyEnc_AP"] = float((per_s["dirtyEnc_dirty_3nn_AP"] - per_s["dirtyEnc_oracle_cb_AP"]).mean())
                    t4_t5_reconcile.append(rec_item)

                # Fixed-rho_win matched slice analysis (decoupling window inflation from 8-block spread!)
                # Compare M1/M2 vs M3 at MATCHED realized rho_win bins: [10%, 25%] and [25%, 45%]
                key_slice = f"{plbl} | {blbl} · {sp[0]}"
                slices_out = []
                # 1) Cell-level matched rho_win pairs: M1@20% vs M3@5% (and M2@10% vs M3@2%/5%)
                m1_20 = df[(df["morph"] == "M1_SingleLong") & (df["rho_pct"] == 20)]
                m2_10 = df[(df["morph"] == "M2_LocalOutbreak") & (df["rho_pct"] == 10)]
                m2_20 = df[(df["morph"] == "M2_LocalOutbreak") & (df["rho_pct"] == 20)]
                m3_2 = df[(df["morph"] == "M3_HighFreqRecur") & (df["rho_pct"] == 2)]
                m3_5 = df[(df["morph"] == "M3_HighFreqRecur") & (df["rho_pct"] == 5)]
                m3_10 = df[(df["morph"] == "M3_HighFreqRecur") & (df["rho_pct"] == 10)]
                for tag, sub in [
                    ("M1 @ ρ_pt=20%", m1_20),
                    ("M2 @ ρ_pt=10%", m2_10),
                    ("M2 @ ρ_pt=20%", m2_20),
                    ("M3 @ ρ_pt=2%", m3_2),
                    ("M3 @ ρ_pt=5%", m3_5),
                    ("M3 @ ρ_pt=10%", m3_10),
                ]:
                    d_ap = float(sub["dirty_3nn_AP"].mean())
                    o_ap = float(sub["oracle_cb_AP"].mean())
                    a_ap = float(sub["p3a_B10_m4_AP"].mean())
                    b_ap = float(sub["p3b_B8_m3_mad25_AP"].mean())
                    slices_out.append({
                        "cell": tag,
                        "mean_rho_win_pct": float(sub["rho_win"].mean() * 100.0),
                        "mean_dirty_blocks": float(sub["n_dirty_blocks"].mean()),
                        "dirty_AP": d_ap,
                        "bank_loss_pp": d_ap - o_ap,
                        "m3a_vs_dirty_pp": a_ap - d_ap,
                        "m3b_vs_dirty_pp": b_ap - d_ap,
                        "m3a_rec_pct": 100.0 * (a_ap - d_ap) / max(o_ap - d_ap, 1e-6),
                        "m3b_rec_pct": 100.0 * (b_ap - d_ap) / max(o_ap - d_ap, 1e-6),
                    })
                # 2) Strict per-file matched rho_win bin [0.15, 0.35]: for each file present in both M1/M2 and M3 within [0.15, 0.35]
                in_bin = df[(df["rho_win"] >= 0.15) & (df["rho_win"] <= 0.35)].copy()
                # Pick closest to 0.25 per (file, morph)
                in_bin["dist25"] = (in_bin["rho_win"] - 0.25).abs()
                best_in_bin = in_bin.sort_values("dist25").groupby(["file", "morph"], as_index=False).first()
                f_m1 = set(best_in_bin[best_in_bin["morph"] == "M1_SingleLong"]["file"])
                f_m2 = set(best_in_bin[best_in_bin["morph"] == "M2_LocalOutbreak"]["file"])
                f_m3 = set(best_in_bin[best_in_bin["morph"] == "M3_HighFreqRecur"]["file"])
                common_bin = f_m1 & f_m2 & f_m3
                paired_bin = {}
                if len(common_bin) >= 10:
                    for mk, ml in MORPHS:
                        s_b = best_in_bin[(best_in_bin["morph"] == mk) & (best_in_bin["file"].isin(common_bin))]
                        d_a, o_a = float(s_b["dirty_3nn_AP"].mean()), float(s_b["oracle_cb_AP"].mean())
                        a_a, b_a = float(s_b["p3a_B10_m4_AP"].mean()), float(s_b["p3b_B8_m3_mad25_AP"].mean())
                        paired_bin[ml] = {
                            "n_files": int(len(common_bin)),
                            "mean_rho_win_pct": float(s_b["rho_win"].mean() * 100.0),
                            "mean_dirty_blocks": float(s_b["n_dirty_blocks"].mean()),
                            "bank_loss_pp": d_a - o_a,
                            "m3a_vs_dirty_pp": a_a - d_a,
                            "m3b_vs_dirty_pp": b_a - d_a,
                        }
                fixed_rhowin_slices[key_slice] = {"cell_level": slices_out, "paired_bin_15_35": paired_bin}

    return {
        "protocolB_vus_table": vus_rows,
        "protocolB_rho_win_table": rho_win_table,
        "fixed_rhowin_slices": fixed_rhowin_slices,
        "table4_vs_table5_reconciliation": t4_t5_reconcile,
    }


# ============================================================================
# Task 1.2.3: Protocol A Full 6x6 Matrix, Low/Mid/High Stratified Table, Static-MP vs Left-MP CI
# ============================================================================
def run_task_1_2_3() -> dict:
    cal = json.loads((ROOT / "results/calibrated_protoA/calibrated_protoA_summary.json").read_text())["matched"]
    all_methods = [
        ("dirty_3nn", "Dirty 3-NN"),
        ("order_k10", "Order-k 10%"),
        ("order_k20", "Order-k 20%"),
        ("b1_w2_ev3nn", "B1 Event-3NN"),
        ("b1_w2_ev5th", "B1 Event-5th"),
        ("b1_selftrim_w2_10", "B1-SelfTrim 10%"),
        ("b2_rank_median", "B2 Rank-Med"),
        ("norma_feat", "NormA (VLDB'21)"),
        ("softpatch_excl_lof", "SoftPatch-LOF"),
        ("p3a_B10_m4", "Macro-3a (B10_m4)"),
        ("p3b_B8_m3_mad25", "Macro-3b (mad25)"),
        ("oracle_exact_rhok_m3", "Order-k (known ρ)"),
        ("oracle_cb", "OrCB (Oracle)"),
    ]

    full_6x6 = {}
    strat_tables = {}
    missing_cells = []

    for b in ("R1_PaAno", "R2_Chronos2", "R3_RawRobust"):
        for sp in ("U_Eva", "M_Eva"):
            track = f"{b}_{sp[0]}"
            s = cal[sp]["backbones"][b]
            tbl = s["table"]
            full_6x6[track] = {}
            strat_tables[track] = {"counts": s["counts"], "rows": {}}
            for mk, ml in all_methods:
                if mk in tbl:
                    full_6x6[track][mk] = tbl[mk]["All-Valid"]
                    strat_tables[track]["rows"][mk] = {
                        bk: tbl[mk][bk]
                        for bk in ("All-Valid", "Real-Dirty", "Zero-Dirty", "Low(1-2)", "Mid(3-4)", "High(5-8)")
                    }
                else:
                    full_6x6[track][mk] = None
                    missing_cells.append((track, mk))

    # Recompute Static-MP vs Left-MP 5,000-resample cluster Bootstrap 95% CIs directly from per-file CSVs
    mp_cis = {}
    for sp in ("U_Eva", "M_Eva"):
        df = pd.read_csv(ROOT / f"results/vldb_db_anchors/{sp}_db_anchors_per_file.csv")
        rd = df["train_pos"].to_numpy() > 0
        nb = df["n_dirty_blocks"].to_numpy()
        masks = {
            "All-Valid": np.ones(len(df), dtype=bool),
            "Real-Dirty": rd,
            "Zero-Dirty": ~rd,
            "High(5-8)": rd & (nb >= 5),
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

    # Also compute matched-cohort (U=265, M=138) R1 OrFC vs OrCB encoder immunity (for Minor Concern #4)
    r1_imm_matched = {}
    for sp in ("U_Eva", "M_Eva"):
        r1 = pd.read_csv(ROOT / f"results/task1_r1_paano/{sp}_r1_paano_3seed.csv")
        r2 = pd.read_csv(ROOT / f"results/task1_r2_chronos2/{sp}_r2_chronos2_only.csv")
        r3 = pd.read_csv(ROOT / f"results/task3_r3_protoA/{sp}_r3_protoA_per_file.csv")
        comm = set(r1["file"]) & set(r2["file"]) & set(r3["file"])
        sub = r1[r1["file"].isin(comm)].reset_index(drop=True)
        da_enc, alo_e, ahi_e, apg_e, ag_e = cluster_bootstrap_ci(sub, "imm_orfc_AP", "imm_orcb_AP", n_boot=5000, seed=2027)
        da_bnk, alo_b, ahi_b, apg_b, ag_b = cluster_bootstrap_ci(sub, "imm_orcb_AP", "imm_dirty_AP", n_boot=5000, seed=2027)
        r1_imm_matched[sp] = {
            "n_matched": int(len(sub)),
            "imm_dirty_AP": float(sub["imm_dirty_AP"].mean() * 100.0),
            "imm_orcb_AP": float(sub["imm_orcb_AP"].mean() * 100.0),
            "imm_orfc_AP": float(sub["imm_orfc_AP"].mean() * 100.0),
            "d_enc_AP_CI": [da_enc, alo_e, ahi_e, apg_e, ag_e],
            "d_bank_AP_CI": [da_bnk, alo_b, ahi_b, apg_b, ag_b],
        }

    return {
        "full_6x6": full_6x6,
        "missing_cells": missing_cells,
        "stratified_tables": strat_tables,
        "static_vs_left_mp_cis": mp_cis,
        "r1_orfc_vs_orcb_matched": r1_imm_matched,
    }


def write_markdown_report(t11: dict, t121: dict, t1224: dict, t123: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    md = ["# Phase 1 审计与零重跑补齐汇总报告\n"]

    # 1.1a
    d = t11["table2_vs_table7_decomposition"]
    md.append("## 1.1(a) Table 2 vs CALIBRATED_PROTOA vs Table 7 差值精确分解（`M_Eva` R3）\n")
    md.append(f"- **Table 2 (`R3 M=138` matched)**：`Dirty 3-NN = {d['r3_m138_dirty']:.2f}`，`OrCB = {d['r3_m138_orcb']:.2f}`")
    md.append(f"- **CALIBRATED_PROTOA (`R3 M=144` full, 无截断)**：`Dirty 3-NN = {d['r3_m144_dirty']:.2f}`，`OrCB = {d['r3_m144_orcb']:.2f}` → **效应 ①（6 条 `ρ_win=100%` TAO 序列加入且 `OrCB` 回退至 `Dirty 3-NN`）：`{d['effect1_6files_dirty_pp']:+.4f} pp` (Dirty) / `{d['effect1_6files_orcb_pp']:+.4f} pp` (OrCB)**")
    md.append(f"- **Table 7 (`High-Breakdown M=144`, 含 `±1e6` 截断)**：`Dirty 3-NN = {d['t7_m144_dirty']:.2f}`，`OrCB = {d['t7_m144_orcb']:.2f}` → **效应 ②（`±1e6` 截断压平 8 条序列的极端 `IQR=0` 通道，主导为 `001_Genesis_id_1` `-24.72 pp` 与 4 条 `Exathlon` 各 `-3.35 pp`）：`{d['effect2_clip_dirty_pp']:+.4f} pp` (Dirty) / `{d['effect2_clip_orcb_pp']:+.4f} pp` (OrCB)**")
    md.append(f"- **总计**：`{d['total_diff_dirty_pp']:+.4f} pp`（`52.40 → 50.67`，`-1.73 pp`）与 `{d['total_diff_orcb_pp']:+.4f} pp`（`55.85 → 54.07`，`-1.78 pp`）。")
    md.append("- **§3.1 `< 0.7 pp` 错误声明核查**：全量 (`270/144`) vs 匹配 (`265/138`) 的实际 `Dirty 3-NN` 差值为：")
    for k, v in t11["cohort_shift_full_vs_matched"].items():
        md.append(f"  - `{k}` (`{v['n_matched']}→{v['n_full']}`): Dirty `{v['dirty_shift_pp']:+.2f} pp`, OrCB `{v['orcb_shift_pp']:+.2f} pp`")
    md.append("")

    # 1.1b
    md.append("## 1.1(b) `M_Eva` 四标尺 `All (144) / RD (114) / ZD (30)` 完整表与 `ZD(30)` 暴跌根因\n")
    md.append("| 标尺 | `All (144)` Dirty / OrCB_S | `RD (114)` Dirty / OrCB_S | `ZD (30)` Dirty / M3a | `RD Δ_sc` | `>10×` 爆炸 (`RD`) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for sk in ("StandardScaler", "RobustScaler_sklearn", "MAD_std005", "HighBreakdown"):
        v_all = t11["scaler_3cohort_summary"][sk]["All-Valid (144)"]
        v_rd = t11["scaler_3cohort_summary"][sk]["Real-Dirty (114)"]
        v_zd = t11["scaler_3cohort_summary"][sk]["Zero-Dirty (30)"]
        md.append(
            f"| `{sk}` | `{v_all['dirty'][0]:.2f} / {v_all['orcb_same'][0]:.2f}` | `{v_rd['dirty'][0]:.2f} / {v_rd['orcb_same'][0]:.2f}` | "
            f"`{v_zd['dirty'][0]:.2f} / {v_zd['macro3a'][0]:.2f}` | `{v_rd['delta_scaler'][0]:+.2f}` | `{v_rd['n_poisoned_files']}/114 ({v_rd['pct_poisoned_files']:.1f}%)` |"
        )
    md.append("")

    # 1.2.1
    md.append("## 1.2.1 反泄漏定量对照表（朴素自拷贝注入 vs 无泄漏 `B_EventSplit` / `B_CrossSeries`，`AP`, `pp`）\n")
    md.append("### (A) 全队列对比（反映评测协议总差异）\n")
    md.append("| 赛道 | 形态 | 朴素泄漏 (`Dirty 0→20%` / `Best Δ20` / 胜者) | `B_EventSplit` (`0→20%` / `Best Δ20` / 胜者) | `B_CrossSeries` (`0→20%` / `Best Δ20` / 胜者) | 崩溃夸大 (`vs ES / vs CS`) | 增益夸大 (`vs ES / vs CS`) | 排序翻转? |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in t121["full_cohort"]:
        la, es, cs = r["leaked"], r["event_split"], r["cross_series"]
        flip = f"ES:{'YES' if r['rank_flip_es'] else 'no'}, CS:{'YES' if r['rank_flip_cs'] else 'no'}"
        md.append(
            f"| `{r['track']}` | `{r['morph']}` | `{la['dirty_collapse']:+.2f}` / `{la['best_gain20']:+.2f}` (`{la['winner']}`) | "
            f"`{es['dirty_collapse']:+.2f}` / `{es['best_gain20']:+.2f}` (`{es['winner']}`) | "
            f"`{cs['dirty_collapse']:+.2f}` / `{cs['best_gain20']:+.2f}` (`{cs['winner']}`) | "
            f"`{r['collapse_inflation_vs_es_pp']:+.2f}` / `{r['collapse_inflation_vs_cs_pp']:+.2f}` | "
            f"`{r['gain_inflation_vs_es_pp']:+.2f}` / `{r['gain_inflation_vs_cs_pp']:+.2f}` | `{flip}` |"
        )
    md.append("\n### (B) 严格共有序列交集对比（剥离队列差异，纯测注入泄漏效应）\n")
    md.append("| 共有赛道 | 形态 | 朴素泄漏 (`Dirty 0→20%` / `Best Δ20` / 胜者) | `B_EventSplit` (`0→20%` / `Best Δ20` / 胜者) | `B_CrossSeries` (`0→20%` / `Best Δ20` / 胜者) | 崩溃夸大 (`vs ES / vs CS`) | 增益夸大 (`vs ES / vs CS`) | 排序翻转? |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in t121["matched_intersection"]:
        la, es, cs = r["leaked"], r["event_split"], r["cross_series"]
        flip = f"ES:{'YES' if r['rank_flip_es'] else 'no'}, CS:{'YES' if r['rank_flip_cs'] else 'no'}"
        md.append(
            f"| `{r['track']}` | `{r['morph']}` | `{la['dirty_collapse']:+.2f}` / `{la['best_gain20']:+.2f}` (`{la['winner']}`) | "
            f"`{es['dirty_collapse']:+.2f}` / `{es['best_gain20']:+.2f}` (`{es['winner']}`) | "
            f"`{cs['dirty_collapse']:+.2f}` / `{cs['best_gain20']:+.2f}` (`{cs['winner']}`) | "
            f"`{r['collapse_inflation_vs_es_pp']:+.2f}` / `{r['collapse_inflation_vs_cs_pp']:+.2f}` | "
            f"`{r['gain_inflation_vs_es_pp']:+.2f}` / `{r['gain_inflation_vs_cs_pp']:+.2f}` | `{flip}` |"
        )
    md.append("")

    # 1.2.2 Protocol B Complete VUS-PR Table
    md.append("## 1.2.2 Protocol B 完整 `VUS-PR` 主表（3 种子均值，`pp`）\n")
    md.append("| 协议 / 赛道 | 形态 | 实测 `ρ_win @20%` | `Dirty (0%→20%)` | `Bank Loss @20%` | `Macro-3a (Δ0 / ρ* / Δ20)` | `Macro-3b (Δ0 / ρ* / Δ20)` | 最强传统 `Δ20` | `Order-k(known ρ) Δ20` |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in t1224["protocolB_vus_table"]:
        md.append(
            f"| `{r['protocol']}` · `{r['track']}` | `{r['morph']}` | `{r['rho_win_20_pct']:.1f}%` | "
            f"`{r['dirty_0_vus']:.2f} → {r['dirty_20_vus']:.2f}` | `{r['bank_loss_20_vus']:+.2f}` | "
            f"`{r['m3a_d0_vus']:+.2f} / {r['m3a_rstar_vus']} / {r['m3a_d20_vus']:+.2f}` | "
            f"`{r['m3b_d0_vus']:+.2f} / {r['m3b_rstar_vus']} / {r['m3b_d20_vus']:+.2f}` | "
            f"`{r['best_trad_d20_vus']:+.2f}` (`{r['best_trad_name']}`) | `{r['ordknown_d20_vus']:+.2f}` |"
        )
    md.append("")

    # 1.2.3 Protocol A Full 6x6 & Low/Mid/High & Static-MP vs Left-MP CI
    md.append("## 1.2.3 Protocol A 完整 6 类防御 × 6 赛道主表（Matched Cohort: `U=265`, `M=138`, `AP / VUS-PR`）\n")
    tracks = ["R1_PaAno_U", "R1_PaAno_M", "R2_Chronos2_U", "R2_Chronos2_M", "R3_RawRobust_U", "R3_RawRobust_M"]
    md.append("| 方法 | " + " | ".join(tracks) + " |")
    md.append("| :--- | " + " | ".join([":---:"] * len(tracks)) + " |")
    for mk, ml in [
        ("dirty_3nn", "Dirty 3-NN"), ("order_k10", "Order-k 10%"), ("order_k20", "Order-k 20%"),
        ("b1_w2_ev3nn", "B1 Event-3NN"), ("b1_w2_ev5th", "B1 Event-5th"), ("b1_selftrim_w2_10", "B1-SelfTrim 10%"),
        ("b2_rank_median", "B2 Rank-Med"), ("norma_feat", "NormA (VLDB'21)"), ("softpatch_excl_lof", "SoftPatch-LOF"),
        ("p3a_B10_m4", "**Macro-3a (B10_m4)**"), ("p3b_B8_m3_mad25", "**Macro-3b (mad25)**"),
        ("oracle_exact_rhok_m3", "Order-k (known ρ)"), ("oracle_cb", "OrCB (Oracle)"),
    ]:
        cells = []
        for tr in tracks:
            val = t123["full_6x6"][tr][mk]
            cells.append("`MISSING`" if val is None else f"`{val['AP']:.2f} / {val['VUS']:.2f}`")
        md.append(f"| {ml} | " + " | ".join(cells) + " |")
    md.append(f"\n> 缺失单元格清单（需在阶段 2 补齐以消灭 `---`）：`{t123['missing_cells']}`\n")

    md.append("### Protocol A `Low(1-2) / Mid(3-4) / High(5-8)` 完整分层表（Matched Cohort，`AP / VUS-PR`）\n")
    for tr in tracks:
        st = t123["stratified_tables"][tr]
        cnt = st["counts"]
        md.append(f"#### `{tr}` (`All={cnt['All-Valid']}, RD={cnt['Real-Dirty']}, ZD={cnt['Zero-Dirty']}, Low={cnt['Low(1-2)']}, Mid={cnt['Mid(3-4)']}, High={cnt['High(5-8)']}`)\n")
        md.append("| 方法 | `Zero-Dirty` | `Low(1-2)` | `Mid(3-4)` | `High(5-8)` | `Real-Dirty` | `All-Valid` |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mk in ("dirty_3nn", "order_k10", "b1_selftrim_w2_10", "softpatch_excl_lof", "p3a_B10_m4", "p3b_B8_m3_mad25", "oracle_exact_rhok_m3", "oracle_cb"):
            if mk not in st["rows"]:
                continue
            r = st["rows"][mk]
            md.append(
                f"| `{mk}` | `{r['Zero-Dirty']['AP']:.2f}/{r['Zero-Dirty']['VUS']:.2f}` | "
                f"`{r['Low(1-2)']['AP']:.2f}/{r['Low(1-2)']['VUS']:.2f}` | "
                f"`{r['Mid(3-4)']['AP']:.2f}/{r['Mid(3-4)']['VUS']:.2f}` | "
                f"`{r['High(5-8)']['AP']:.2f}/{r['High(5-8)']['VUS']:.2f}` | "
                f"`{r['Real-Dirty']['AP']:.2f}/{r['Real-Dirty']['VUS']:.2f}` | "
                f"`{r['All-Valid']['AP']:.2f}/{r['All-Valid']['VUS']:.2f}` |"
            )
        md.append("")

    md.append("### `Static-MP vs Left-MP` 5,000 次跨源聚类 Bootstrap 95% CI\n")
    md.append("| Split | 队列 | `n` | `Static-MP AP` | `Left-MP AP` | `ΔAP [95% CI] (正源比)` | `ΔVUS-PR [95% CI] (正源比)` |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for sp in ("U_Eva", "M_Eva"):
        for bn in ("All-Valid", "Real-Dirty", "Zero-Dirty", "High(5-8)"):
            v = t123["static_vs_left_mp_cis"][sp][bn]
            da, dv = v["dAP"], v["dVUS"]
            md.append(
                f"| `{sp}` | `{bn}` | {v['n']} | `{v['static_AP']:.2f}` | `{v['left_AP']:.2f}` | "
                f"`{da[0]:+.2f} [{da[1]:+.2f}, {da[2]:+.2f}] ({da[3]}/{da[4]})` | "
                f"`{dv[0]:+.2f} [{dv[1]:+.2f}, {dv[2]:+.2f}] ({dv[3]}/{dv[4]})` |"
            )
    md.append("")

    md.append("### R1 `OrFC vs OrCB` 匹配队列（`U=265, M=138`）口径核验\n")
    for sp in ("U_Eva", "M_Eva"):
        v = t123["r1_orfc_vs_orcb_matched"][sp]
        de, db = v["d_enc_AP_CI"], v["d_bank_AP_CI"]
        md.append(
            f"- `{sp} (n={v['n_matched']})`: `Dirty={v['imm_dirty_AP']:.2f}`, `OrCB={v['imm_orcb_AP']:.2f}`, `OrFC={v['imm_orfc_AP']:.2f}` | "
            f"`Δ(OrFC−OrCB) = {de[0]:+.2f} [{de[1]:+.2f}, {de[2]:+.2f}] ({de[3]}/{de[4]})` | "
            f"`Δ(OrCB−Dirty) = {db[0]:+.2f} [{db[1]:+.2f}, {db[2]:+.2f}] ({db[3]}/{db[4]})`"
        )
    md.append("")

    # 1.2.4
    md.append("## 1.2.4 Table 4 `ρ_win`、固定 `ρ_win` 匹配切片分析与 Table 4 / Table 5 口径对齐\n")
    md.append("### (A) Protocol B 各 `(morph, ρ_pt)` 实测平均 `ρ_win (%)`\n")
    md.append("| 协议 / 赛道 | 形态 | `ρ_pt=2%` | `ρ_pt=5%` | `ρ_pt=10%` | `ρ_pt=20%` |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in t1224["protocolB_rho_win_table"]:
        md.append(f"| `{r['protocol']}` · `{r['track']}` | `{r['morph']}` | `{r['rho_win_2']:.1f}%` | `{r['rho_win_5']:.1f}%` | `{r['rho_win_10']:.1f}%` | `{r['rho_win_20']:.1f}%` |")
    md.append("")

    md.append("### (B) 固定 `ρ_win` 匹配切片分析（解耦“窗膨胀效应”与“跨 8 块分布效应”）\n")
    for key_s, sval in t1224["fixed_rhowin_slices"].items():
        if "B_EventSplit" not in key_s:
            continue
        md.append(f"#### `{key_s}`\n")
        md.append("| 单元 | 实测 `ρ_win` | 污染块数 `/8` | `Bank Loss (pp)` | `Macro-3a ΔAP` (`追回%`) | `Macro-3b ΔAP` (`追回%`) |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for c in sval["cell_level"]:
            md.append(
                f"| `{c['cell']}` | `{c['mean_rho_win_pct']:.1f}%` | `{c['mean_dirty_blocks']:.2f}` | `{c['bank_loss_pp']:+.2f}` | "
                f"`{c['m3a_vs_dirty_pp']:+.2f}` (`{c['m3a_rec_pct']:.0f}%`) | `{c['m3b_vs_dirty_pp']:+.2f}` (`{c['m3b_rec_pct']:.0f}%`) |"
            )
        if sval["paired_bin_15_35"]:
            md.append("\n*同文件严格匹配 `ρ_win ∈ [15%, 35%]` 切片：*")
            for ml, pv in sval["paired_bin_15_35"].items():
                md.append(
                    f"- `{ml}` (`n={pv['n_files']}`): mean `ρ_win={pv['mean_rho_win_pct']:.1f}%`, blocks=`{pv['mean_dirty_blocks']:.2f}/8`, "
                    f"`Bank Loss={pv['bank_loss_pp']:+.2f}`, `3a Δ={pv['m3a_vs_dirty_pp']:+.2f}`, `3b Δ={pv['m3b_vs_dirty_pp']:+.2f}`"
                )
        md.append("")

    md.append("### (C) Table 4 `Bank Loss @20%` vs Table 5 `Δ(Bank)` 口径精确对照（`AP`, `pp`）\n")
    md.append("| 协议 / 赛道 | 形态 | `0% Clean` | `OrCB@20%` (CleanEnc) | 剔窗池缩效应 (`OrCB20−Clean0`) | Table 4 `Dirty20−OrCB20` (CleanEnc) | Table 5 `Δ(Bank)` (DirtyEnc) | Table 5 `Δ(Enc)` |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in t1224["table4_vs_table5_reconciliation"]:
        t5_b = f"`{r['t5_delta_bank_dirtyEnc_AP']:+.2f}`" if "t5_delta_bank_dirtyEnc_AP" in r else "`N/A (0-L)`"
        t5_e = f"`{r['t5_delta_enc_AP']:+.2f}`" if "t5_delta_enc_AP" in r else "`N/A (0-L)`"
        md.append(
            f"| `{r['protocol']}` · `{r['track']}` | `{r['morph']}` | `{r['clean0_AP']:.2f}` | `{r['orcb20_cleanEnc_AP']:.2f}` | "
            f"`{r['orcb_shrinkage_pp']:+.2f}` | `{r['t4_bank_loss_orcb20_minus_dirty20']:+.2f}` | {t5_b} | {t5_e} |"
        )
    md.append("")

    (OUT_DIR / "PHASE1_AUDIT_REPORT.md").write_text("\n".join(md))
    (OUT_DIR / "phase1_audit_summary.json").write_text(json.dumps({
        "task_1_1": t11,
        "task_1_2_1": t121,
        "task_1_2_2_and_4": t1224,
        "task_1_2_3": t123,
    }, indent=2))
    print(f"[PHASE 1 AUDIT COMPLETE] {OUT_DIR / 'PHASE1_AUDIT_REPORT.md'}")


def main():
    t11 = run_task_1_1()
    t121 = run_task_1_2_1()
    t1224 = run_task_1_2_2_and_4()
    t123 = run_task_1_2_3()
    write_markdown_report(t11, t121, t1224, t123)


if __name__ == "__main__":
    main()
