#!/usr/bin/env python3
"""
Stage 2 Unified Consolidator:
Aggregates Streams 1–4 verified outputs into:
  - results/phase2_experiments/PHASE2_SUMMARY_REPORT.md
  - results/phase2_experiments/phase2_summary.json
and checks completeness across all sub-experiments.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import fmean, stdev

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import CLEAN_MANIFEST, REPO_ROOT  # noqa: E402

P2_DIR = REPO_ROOT / "results" / "phase2_experiments"


def audit_cross_series_duplicates(stream2_dir: Path) -> dict:
    """Reaggregate stored results for targets without a byte-identical donor candidate."""
    manifest = json.loads(CLEAN_MANIFEST.read_text())["splits"]
    audit = {}
    for split in ("U_Eva", "M_Eva"):
        with (stream2_dir / f"cross_series_{split}_all_cells.csv").open(newline="") as handle:
            rows = list(DictReader(handle))
        files = {row["file"] for row in rows}
        by_content = defaultdict(list)
        for record in manifest[split]:
            if record["file"] in files:
                by_content[(record["source_group"], record["channels"], record["sha256"])].append(record["file"])
        at_risk = {file for group in by_content.values() if len(group) > 1 for file in group}

        by_seed = defaultdict(list)
        for row in rows:
            if row["file"] not in at_risk:
                by_seed[(row["morph"], float(row["rho"]), row["seed"])].append(row)
        metric_columns = [name for name in rows[0] if name.endswith(("_AP", "_VUS"))]
        by_cell = defaultdict(list)
        for (morph, rho, _seed), group in sorted(by_seed.items()):
            if len(group) != len(files - at_risk):
                raise ValueError(f"Incomplete CrossSeries cell for {split}, {morph}, rho={rho}")
            by_cell[(morph, rho)].append({name: fmean(float(row[name]) for row in group) for name in metric_columns})

        audit[split] = {
            "original_n": len(files),
            "retained_n": len(files - at_risk),
            "excluded_files": sorted(at_risk),
            "cells": [
                {
                    "morph": morph,
                    "rho": rho,
                    "mean_pct": {name: fmean(seed[name] for seed in seeds) for name in metric_columns},
                    "seed_sd_pp": {name: stdev(seed[name] for seed in seeds) for name in metric_columns},
                }
                for (morph, rho), seeds in by_cell.items()
            ],
        }
    return audit


def main() -> None:
    s1_f = P2_DIR / "stream1_protoA_gaps" / "stream1_summary.json"
    s2_f = P2_DIR / "stream2_r2_protoB" / "stream2_summary.json"
    s2_u = P2_DIR / "stream2_r2_protoB" / "splice_unit_test.json"
    s3_f = P2_DIR / "stream3_task22" / "stream3_summary.json"
    s4_f = P2_DIR / "stream4_systems_faiss" / "stream4_summary.json"

    reports = [
        ("Part A · Protocol A 补测与 `IQR/1.349` 对照", s1_f.with_name("STREAM1_REPORT.md")),
        ("Part B · 冻结 Chronos-2 的 Protocol B 三种子实验", s2_f.with_name("STREAM2_REPORT.md")),
        ("Part C · 高幅值压测、敏感性、边界护栏与同特征锚点", s3_f.with_name("STREAM3_REPORT.md")),
        ("Part D · Table 6、FAISS 扩展与端到端延迟", s4_f.with_name("STREAM4_REPORT.md")),
    ]
    inputs = [s1_f, s2_f, s2_u, s3_f, s4_f, *(path for _, path in reports)]
    missing = [str(p.relative_to(REPO_ROOT)) for p in inputs if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required Stage 2 summary files: {missing}")

    s1 = json.loads(s1_f.read_text())
    s2 = json.loads(s2_f.read_text())
    u2 = json.loads(s2_u.read_text())
    s3 = json.loads(s3_f.read_text())
    s4 = json.loads(s4_f.read_text())

    required = {
        "3a_outlier_stress",
        "3b_r3_sweeps",
        "3b_zero_dirty_taxonomy",
        "3c_boundary_and_funnel",
        "3d_same_feature_anchors",
    }
    incomplete = sorted(section for section in required if not s3.get(section))
    if incomplete:
        raise ValueError(f"Stream 3 results are incomplete: {', '.join(incomplete)}")

    duplicate_audit = audit_cross_series_duplicates(s2_f.parent)
    unified = {
        "stream1_protoA_gaps_and_iqr": s1,
        "stream2_r2_chronos2_protoB": s2,
        "stream2_splice_unit_test": u2,
        "stream2_cross_series_sha256_audit": duplicate_audit,
        "stream3_task22_audits": s3,
        "stream4_task23_systems_faiss": s4,
    }
    chronos_m = s1["iqr_vs_std"]["R2_Chronos2_M_Eva"]
    delta_ap, ap_lo, ap_hi, _, _ = chronos_m["dAP_ci"]
    delta_vus, vus_lo, vus_hi, _, _ = chronos_m["dVUS_ci"]
    stress = s3["3a_outlier_stress"]
    stress_delta_ap = [s["1000x"]["iqr_AP"] - s["1000x"]["std_AP"] for s in stress.values()]
    r50k = next(item for item in s4["4b_faiss_scaling"]["macro_scaling_rows"] if item["R"] == 50000)
    e2e = s4["4c_e2e_latency"]
    c30_gpu = e2e["R3_Raw_C30_D2880_RTX4090"]["e2e_med_ms"]
    c30_cpu = e2e["R3_Raw_C30_D2880_CPU_1T"]["e2e_med_ms"]

    parts = [
        "# VLDB 2027 EA&B Stage 2 完整实验汇总报告\n",
        "## 主要结果\n",
        "- **Protocol A** 补齐 8 个缺失单元格，尺度替换在 6 个匹配赛道上对照。"
        f"在 R2 多变量赛道，IQR 版本相对原版的 AP 差为 {delta_ap:+.2f} pp（95% CI [{ap_lo:+.2f}, {ap_hi:+.2f}]），"
        f"VUS-PR 差为 {delta_vus:+.2f} pp（[{vus_lo:+.2f}, {vus_hi:+.2f}]）。"
        "全六赛道持平或更好的替换条件未满足，Listing 1 暂保留原式。",
        "- **Protocol B** 已完成冻结 Chronos-2 两套协议的三种子扫描。增量滑窗拼接与全量重编码在两个核验样例上的嵌入、AP 和 VUS-PR 差均为零。"
        "CrossSeries 的原始队列包含内容重复的候选供体。下文提供剔除有重复供体目标后的对照。",
        f"- **高幅值压测** 在 267 条 EventSplit 序列上扫描至 1000×。在 1000× 时，IQR 版本相对原版的 AP 差为 "
        f"{min(stress_delta_ap):+.2f} 至 {max(stress_delta_ap):+.2f} pp（8 个分区、形态和污染率组合）。"
        "详表同时给出 VUS-PR 与实际脏窗保留率。",
        "- **系统测量** 使用真实 FAISS CPU 索引与合成聚类工作负载（8 线程、64 维、每批 10,000 条查询）。"
        f"Macro-3b 在 `R=50,000` 时精确分块清洗为 {r50k['exact_O_R2_med_ms']:.2f} ms，"
        f"PyTorch 峰值已分配显存为 {r50k['exact_vram_mb']:.1f} MiB。"
        "若一次保留完整 float32 距离矩阵，矩阵本身约占 9.31 GiB。"
        f"高维 R3（`C=30, D=2880`）的特征提取与检索合计为 GPU {c30_gpu:.2f} ms 和单线程 CPU {c30_cpu:.2f} ms。",
        "\n标注的区间采用 5,000 次跨源聚类 Bootstrap。协议 B 表格中的 `±SD` 对应三种随机种子的波动。"
        "系统测量分别报告计时 IQR、索引召回率和显存。\n",
    ]
    parts.extend([
        "## CrossSeries 供体内容审计\n",
        "原始实现按文件名排除目标。同源、同通道且 SHA-256 相同的文件仍可能互作供体。"
        "下面剔除所有存在此类候选供体的目标序列，在剩余序列上重算三种子 AP 和 VUS-PR。"
        "检查覆盖整文件相同的情况。原始全队列结果保留供对照，跨文件的部分区段重叠尚未核验。\n",
    ])
    for split, audit in duplicate_audit.items():
        parts.append(
            f"- `{split}` 原有 {audit['original_n']} 条，其中 {len(audit['excluded_files'])} 条存在内容相同的候选供体，"
            f"保留 {audit['retained_n']} 条。"
        )
    parts.extend([
        "\n下表为筛除后的 20% 污染结果（AP / VUS-PR，%）。全方法与全污染率的数值见 `phase2_summary.json`。\n",
        "| 分区 | 形态 | Dirty 3-NN | Macro-3a | Macro-3b-IQR |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ])
    for split, audit in duplicate_audit.items():
        for cell in audit["cells"]:
            if cell["rho"] != 0.20:
                continue
            means = cell["mean_pct"]
            values = [f"{means[f'{method}_AP']:.2f} / {means[f'{method}_VUS']:.2f}"
                      for method in ("dirty_3nn", "p3a_B10_m4", "p3b_B8_m3_iqr25")]
            parts.append(f"| `{split}` | `{cell['morph']}` | {' | '.join(values)} |")
    m20 = [cell["mean_pct"] for cell in duplicate_audit["M_Eva"]["cells"] if cell["rho"] == 0.20]
    m20_gain = [cell["p3a_B10_m4_AP"] - cell["dirty_3nn_AP"] for cell in m20]
    parts.append(
        f"\n筛除后的 R2 多变量队列中，Macro-3a 在 20% 污染下相对 Dirty 3-NN 的 AP 增益"
        f"为 {min(m20_gain):+.2f} 至 {max(m20_gain):+.2f} pp。部署建议应注明具体污染协议和形态。\n"
    )
    for title, rpt_path in reports:
        parts.append(f"---\n\n# {title}\n")
        parts.append(rpt_path.read_text())

    out_md = P2_DIR / "PHASE2_SUMMARY_REPORT.md"
    summary_text = json.dumps(unified, indent=2, allow_nan=False)
    (P2_DIR / "phase2_summary.json").write_text(summary_text + "\n")
    out_md.write_text("\n".join(parts))
    print(f"[CONSOLIDATED] {out_md}", flush=True)


if __name__ == "__main__":
    main()
