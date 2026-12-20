#!/usr/bin/env python3
"""
Unit test verifying exact numerical equivalence (< 1e-12) between standalone rank-cached
tsbad_vus_fast.volume_rank_cache_tsbad and raw official upstream TSB_AD.evaluation.basic_metrics.generate_curve
across 10 variable-length U_Eva + M_Eva series (short, medium, and long up to 350k+ points).
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from paths import get_tsbad_upstream_dir, resolve_csv_path  # noqa: E402
TSBAD_UPSTREAM_DIR = get_tsbad_upstream_dir()
sys.path.insert(0, str(TSBAD_UPSTREAM_DIR))

from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve  # noqa: E402
from tsbad_eval import find_length_rank_official  # noqa: E402
from tsbad_vus_fast import volume_rank_cache_tsbad  # noqa: E402


def main():
    manifest = json.loads((ROOT / "data/CLEAN_MANIFEST.json").read_text())
    metricor = basic_metricor()
    rng = np.random.default_rng(2027)

    # Pick 10 variable-length series spanning short (~1k), medium (~10k-50k), and long (100k-350k+)
    picks = []
    for sp in ("U_Eva", "M_Eva"):
        recs = sorted(manifest["splits"][sp], key=lambda r: r["length"])
        # Pick 5 quantiles (short, med-low, med, med-high, very long)
        n = len(recs)
        for q_idx in [int(0.05 * n), int(0.30 * n), int(0.55 * n), int(0.80 * n), int(0.97 * n)]:
            for off in range(0, 20):
                rec = recs[min(n - 1, q_idx + off)]
                df = pd.read_csv(resolve_csv_path(rec))
                y = df.iloc[:, -1].to_numpy(dtype=np.int64)
                tr = int(rec["nominal_tr_index"])
                y_ev = y[tr:]
                if len(y_ev) >= 200 and 0 < y_ev.sum() < len(y_ev) and rec["file"] not in {p[1]["file"] for p in picks}:
                    picks.append((sp, rec))
                    break

    rows = []
    for sp, rec in picks[:10]:
        df = pd.read_csv(resolve_csv_path(rec))
        raw = df.iloc[:, :-1].to_numpy(dtype=np.float64)
        if raw.ndim == 1:
            raw = raw[:, None]
        raw = pd.DataFrame(raw).ffill().bfill().fillna(0.0).to_numpy(dtype=np.float64)
        y = df.iloc[:, -1].to_numpy(dtype=np.int64)
        tr = int(rec["nominal_tr_index"])
        x0 = raw[tr:, 0]
        y_ev = y[tr:]
        p = find_length_rank_official(x0, rank=1)
        sc = np.abs((x0 - np.median(x0)) ** 2 + rng.normal(0.0, 0.2, size=len(y_ev)))

        t0 = time.perf_counter()
        _, _, _, _, _, _, roc_raw, pr_raw = generate_curve(y_ev.astype(int), sc, p, version="opt", thre=250)
        t_raw = time.perf_counter() - t0

        t1 = time.perf_counter()
        _, _, _, _, roc_fast, pr_fast = volume_rank_cache_tsbad(metricor, y_ev.astype(int), sc, p, thre=250)
        t_fast = time.perf_counter() - t1

        err_pr = abs(float(pr_raw) - float(pr_fast))
        err_roc = abs(float(roc_raw) - float(roc_fast))
        spd = t_raw / max(t_fast, 1e-9)
        rows.append((sp, rec["file"], len(y_ev), p, pr_raw, pr_fast, err_pr, err_roc, t_raw, t_fast, spd))
        print(
            f"{sp} {rec['file'][:34]:34s} L={len(y_ev):6d} P={p:3d} "
            f"|ΔPR|={err_pr:.3e} |ΔROC|={err_roc:.3e} raw={t_raw:6.2f}s fast={t_fast:5.3f}s ({spd:5.1f}x)",
            flush=True,
        )

    max_err_pr = max(r[6] for r in rows)
    max_err_roc = max(r[7] for r in rows)
    med_spd = float(np.median([r[10] for r in rows]))
    tot_spd = sum(r[8] for r in rows) / max(sum(r[9] for r in rows), 1e-9)
    print(f"\nMAX |ΔVUS-PR|  = {max_err_pr:.3e} (threshold 1e-12)")
    print(f"MAX |ΔVUS-ROC| = {max_err_roc:.3e} (threshold 1e-12)")
    print(f"TOTAL SPEEDUP  = {tot_spd:.1f}x (median {med_spd:.1f}x)")

    assert max_err_pr < 1e-12, f"VUS-PR error {max_err_pr} >= 1e-12!"
    assert max_err_roc < 1e-12, f"VUS-ROC error {max_err_roc} >= 1e-12!"

    md = [
        "# 方案 1A 秩缓存 VUS-PR 数值等价性单元测试报告（10 条长短序列）\n",
        "- **校验对象**：`src/tsbad_vus_fast.py` vs 官方上游 `TSB_AD.evaluation.basic_metrics.generate_curve(version='opt', thre=250)`。",
        f"- **最大绝对误差**：`MAX |ΔVUS-PR| = {max_err_pr:.3e} < 1e-12`，`MAX |ΔVUS-ROC| = {max_err_roc:.3e} < 1e-12`（**PASS ✅**）。",
        f"- **实测加速比**：总耗时加速 **`{tot_spd:.1f}×`**（中位 `{med_spd:.1f}×`）。\n",
        "| Split | 序列 | `L_ev` | `P` | `VUS-PR (Official)` | `VUS-PR (RankCache)` | `|ΔVUS-PR|` | `|ΔVUS-ROC|` | `t_raw` | `t_fast` | 加速比 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(
            f"| `{r[0]}` | `{r[1][:34]}` | `{r[2]}` | `{r[3]}` | `{r[4]:.8f}` | `{r[5]:.8f}` | "
            f"`{r[6]:.2e}` | `{r[7]:.2e}` | `{r[8]:.2f}s` | `{r[9]:.3f}s` | **`{r[10]:.1f}×`** |"
        )
    out = ROOT / "results" / "VUS_FAST_EQUIVALENCE_TEST.md"
    out.write_text("\n".join(md))
    print(f"[EQUIVALENCE TEST PASSED & WRITTEN] {out}")


if __name__ == "__main__":
    main()
