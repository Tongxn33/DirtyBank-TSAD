#!/usr/bin/env python3
"""
Consolidate Stage 4 Part A (A1, A2, A3, A4) and Part B (B1, B2, B3, B4) into:
  - results/stage4_closure/stage4_summary.json
  - results/stage4_closure/STAGE4_EXPERIMENTS_REPORT.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from paths import REPO_ROOT  # noqa: E402
from stage4_exp_A1_leakage_isolation import summarize_a1  # noqa: E402
from stage4_exp_A3_anchors_and_iqr import summarize_a3  # noqa: E402

OUT_ROOT = REPO_ROOT / "results" / "stage4_closure"


def load_json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text()) if p.exists() else {}


def build_report(summary: dict[str, Any]) -> str:
    md: list[str] = []
    md.append("# Stage 4 Closure Experiments & Zero-Compute Aggregation Report (PVLDB Vol. 20 EA&B)\n")
    md.append("Frozen authoritative Stage 4 data artifact: `results/stage4_closure/stage4_summary.json`.\n")

    # ------------------------------------------------------------------
    # Part A1
    # ------------------------------------------------------------------
    a1 = summary["A1_leakage_isolation"]
    md.append("## Experiment A1: Controlled Leakage Isolation (Locked Suffix, Locked Positions, 3 Seeds)\n")
    fl = a1.get("flip_summary", {})
    md.append(
        f"- **Exact 3-way intersection**: `B_EventSplit ∩ B_CrossSeries_Dedup` (`129 U / 84 M`), locked suffix `[tr+t_split:T]`, "
        f"locked burst positions, 3 seeds (`2027–2029`), all 3 paradigms × 2 splits × 3 morphologies (**{fl.get('total_rows_all3', 0)}/18 rows**).\n"
    )
    md.append(
        f"- **Winner-flip count (`Macro-3a` vs `Macro-3b-std`)**: "
        f"All 3 paradigms: Naive vs EventSplit = **{fl.get('flip_naive_vs_es_all3')}/{fl.get('total_rows_all3')}**, "
        f"Naive vs CrossSeries_Dedup = **{fl.get('flip_naive_vs_cs_all3')}/{fl.get('total_rows_all3')}**; "
        f"R1+R3: ES = **{fl.get('flip_naive_vs_es_r1_r3')}/{fl.get('total_rows_r1_r3')}**, "
        f"CS = **{fl.get('flip_naive_vs_cs_r1_r3')}/{fl.get('total_rows_r1_r3')}**.\n"
    )
    md.append("| Backbone | Split (n) | Morph | Naive Collapse / Best(win) / Hit% | EventSplit Collapse / Best(win) / Hit% | CrossDedup Collapse / Best(win) / Hit% | Flip (ES/CS) |")
    md.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in a1.get("rows", []):
        nv = r["Naive_SameSuffix"]
        es = r["EventSplit_SameSuffix"]
        cs = r["CrossSeries_Dedup_SameSuffix"]
        md.append(
            f"| `{r['backbone']}` | {r['split']} ({r['n_files']}) | {r['morph']} | "
            f"{nv['dirty_collapse_AP']:+.2f} / {nv['best_d20_AP']:+.2f} ({nv['winner_3a_vs_3bstd']}) / {nv['hit_rate_pct']:.1f}% | "
            f"{es['dirty_collapse_AP']:+.2f} / {es['best_d20_AP']:+.2f} ({es['winner_3a_vs_3bstd']}) / {es['hit_rate_pct']:.1f}% | "
            f"{cs['dirty_collapse_AP']:+.2f} / {cs['best_d20_AP']:+.2f} ({cs['winner_3a_vs_3bstd']}) / {cs['hit_rate_pct']:.1f}% | "
            f"{'Y' if r['winner_flip_es'] else 'N'}/{'Y' if r['winner_flip_cs'] else 'N'} |"
        )
    md.append("")
    nd = a1.get("near_dup_audit", {})
    md.append("### A1.4 Cross-File Partial Subsequence Near-Duplicate Audit (`B_CrossSeries_Dedup`)\n")
    for sp, v in nd.items():
        pc = v["max_cosine_percentiles"]
        pl = v["min_unit_l2_percentiles"]
        md.append(
            f"- **{sp} (`n={v['n_targets']}`)**: max per-window z-norm cosine median = **{pc['median']:.4f}** "
            f"(p25={pc['p25']:.4f}, p75={pc['p75']:.4f}, p90={pc['p90']:.4f}); "
            f"`cos > 0.95`: **{v['n_cos_gt_095']}/{v['n_targets']} ({v['frac_cos_gt_095_pct']:.1f}%)**; "
            f"`cos > 0.99`: **{v['n_cos_gt_099']}/{v['n_targets']} ({v['frac_cos_gt_099_pct']:.1f}%)**; "
            f"min unit-L2 median = **{pl['median']:.4f}**."
        )
    md.append("")

    # ------------------------------------------------------------------
    # Part A2
    # ------------------------------------------------------------------
    a2 = summary["A2_systems_faiss"]
    t7 = a2.get("table7_steady_clock", {})
    md.append("## Experiment A2: Steady-Clock Table 7, Real High-Dim FAISS, Same-Kernel Macro-3b-Approx\n")
    md.append(
        f"- **Table 7 input**: `{t7.get('source_series')}`, `{t7.get('contamination')}` "
        f"(actual dirty bank windows = **{t7.get('actual_bank_dirty_pct')}%**), 3s GPU steady-clock warmup + 20 interleaved shuffled rounds.\n"
    )
    md.append("| Method | R_eff | Bank (KiB) | GEMM Build (ms) | GEMM Infer (ms) | no-MM Build (ms) | no-MM Infer (ms) |")
    md.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    gm = t7.get("gemm_default", {})
    nm = t7.get("exact_nomm", {})
    for m in gm:
        g, n = gm[m], nm[m]
        md.append(
            f"| `{m}` | {g['R_eff']} | {g['bank_kib']:.1f} | "
            f"{g['build_med_ms']:.2f} ± {g['build_iqr_ms']:.2f} | {g['infer_med_ms']:.2f} ± {g['infer_iqr_ms']:.2f} | "
            f"{n['build_med_ms']:.2f} ± {n['build_iqr_ms']:.2f} | {n['infer_med_ms']:.2f} ± {n['infer_iqr_ms']:.2f} |"
        )
    md.append("")

    md.append("### A2.2 Real-Embedding High-Dim CPU FAISS (8T, `N_ev=10,000`) & Same-Kernel GPU GEMM `Macro-3b-Approx`\n")
    md.append("| D | R | Index | Build (ms) | Query (ms) | Mem (MiB) | Recall@3 (%) |")
    md.append("| ---: | ---: | :--- | ---: | ---: | ---: | ---: |")
    for r in a2.get("highdim_faiss_and_samekernel_3b", {}).get("faiss_rows", []):
        if r["R"] in (2048, 50000):
            md.append(f"| {r['D']} | {r['R']:,} | `{r['index']}` | {r['build_ms']:.2f} | {r['query_med_ms']:.2f} | {r['mem_mib']:.2f} | {r['recall_at_3_pct']:.2f}% |")
    md.append("")
    md.append("| D | R | Exact GEMM (ms / MiB) | Approx m_sub=512 GEMM (ms / MiB) | Same-Kernel Speedup | Mask Agree (%) |")
    md.append("| ---: | ---: | :--- | :--- | ---: | ---: |")
    for r in a2.get("highdim_faiss_and_samekernel_3b", {}).get("macro_gemm_rows", []):
        md.append(
            f"| {r['D']} | {r['R']:,} | {r['exact_gemm_med_ms']:.2f} ms / {r['exact_vram_mib']:.1f} MiB | "
            f"{r['approx_gemm_med_ms']:.2f} ms / {r['approx_vram_mib']:.1f} MiB | **{r['same_kernel_speedup']:.1f}x** | {r['mask_agree_pct']:.2f}% |"
        )
    md.append("")
    md.append("### A2.3 Full Long-Series (`N_tr >= 8,192`) `Macro-3b-std` Exact vs Approx (`m_sub=512`) Accuracy Audit\n")
    for k, v in a2.get("long_series_r8192_exact_vs_approx", {}).items():
        md.append(
            f"- **{k} (`n={v['n_files']}`)**: Exact={v['exact_mean_AP']:.2f} / Approx={v['approx_mean_AP']:.2f} AP "
            f"(mean ΔAP={v['mean_dAP_pp']:+.2f}, median={v['median_dAP_pp']:+.2f}, IQR={v['iqr_dAP_pp']:.2f}, "
            f"range=[{v['min_dAP_pp']:+.2f}, {v['max_dAP_pp']:+.2f}]); mean ΔVUS={v['mean_dVUS_pp']:+.2f}, med={v['median_dVUS_pp']:+.2f}; "
            f"mask agree={v['mean_mask_agree_pct']:.2f}%."
        )
    md.append("")

    # ------------------------------------------------------------------
    # Part A3
    # ------------------------------------------------------------------
    a3 = summary["A3_anchors_and_iqr"]
    md.append("## Experiment A3: Clean Same-Feature Table 4(b) (`Macro-3b-std` Added, Strawman SAND Removed) & R1/R3 Protocol B `Macro-3b-IQR`\n")
    md.append(f"- **SAND Audit**: {a3.get('sand_audit', {}).get('action')}\n")
    sf = a3.get("same_feature_znorm_clean", {})
    if sf:
        md.append("| Method (Per-Window z-norm) | U All (265) AP/VUS | U RD (155) | M All (138) AP/VUS | M RD (108) | 3b-std vs m CI (U / M AP) |")
        md.append("| :--- | :--- | ---: | :--- | ---: | :--- |")
        for m in ("static_mp_1nn", "dirty_3nn", "order_k10", "b1_selftrim", "sub_kmeans", "sub_pca", "sub_iforest", "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb"):
            u, mv = sf["U_Eva"][m], sf["M_Eva"][m]
            cu = u.get("ci_p3b_B8_m3_std25_minus_m_AP")
            cm = mv.get("ci_p3b_B8_m3_std25_minus_m_AP")
            ci_str = "---" if cu is None else f"{cu[0]:+.2f}[{cu[1]:+.2f},{cu[2]:+.2f}] / {cm[0]:+.2f}[{cm[1]:+.2f},{cm[2]:+.2f}]"
            md.append(f"| `{m}` | {u['All_AP']:.2f} / {u['All_VUS']:.2f} | {u['RD_AP']:.2f} | {mv['All_AP']:.2f} / {mv['All_VUS']:.2f} | {mv['RD_AP']:.2f} | {ci_str} |")
        md.append("")

    md.append("### A3.3 Symmetric `Macro-3b-IQR` on R1 & R3 Protocol B (`ρ=0%, 20%`, 3 Seeds) & `q_floor=0.65` Trigger Rates\n")
    md.append("| Protocol · Backbone · Split | Morph | `3b-std` Δ0 / Δ20 (AP, VUS) | `3b-IQR` Δ0 / Δ20 (AP, VUS) | IQR − std @20% | `q_floor` Trigger @20% |")
    md.append("| :--- | :--- | :--- | :--- | ---: | ---: |")
    qtr = a3.get("qfloor_065_trigger_rates", {})
    for k, node in a3.get("protoB_iqr_r1_r3", {}).items():
        for morph, v in node["morphs"].items():
            trig = qtr.get(k, {}).get("r20_by_morph_pct", {}).get(morph, 0.0)
            md.append(
                f"| `{k}` (n={node['n_files']}) | {morph} | "
                f"{v['std_d0_AP']:+.2f} / {v['std_d20_AP']:+.2f}, {v['std_d20_VUS']:+.2f} | "
                f"{v['iqr_d0_AP']:+.2f} / {v['iqr_d20_AP']:+.2f}, {v['iqr_d20_VUS']:+.2f} | "
                f"{v['iqr_minus_std_d20_AP']:+.2f} | {trig:.1f}% |"
            )
    md.append("")

    # ------------------------------------------------------------------
    # Part A4 + B2
    # ------------------------------------------------------------------
    a4 = summary["A4_ablations_and_B2_guard"]
    md.append("## Experiment A4 & B2: Type-Routed Scaler, R2 Stride Audit, R3-M 2×2 Scaler×Bank, `±W` Exclusion, R1/R2 Guard-Band\n")
    if "a4_1_type_routed_scaler" in a4:
        tr_s = a4["a4_1_type_routed_scaler"]
        md.append(
            f"- **A4.1 Type-Routed High-Breakdown (`M_Eva`)**: "
            f"`All(144)` = **{tr_s['All_144']['dirty_AP']:.2f} / {tr_s['All_144']['orcb_same_AP']:.2f}** (AP); "
            f"`RD(114)` = **{tr_s['RD_114']['dirty_AP']:.2f} / {tr_s['RD_114']['orcb_same_AP']:.2f}** "
            f"(`Δ_sc = {tr_s['RD_114']['delta_sc_AP']:+.2f} / {tr_s['RD_114']['delta_sc_VUS']:+.2f}`, "
            f"silent-channel `>10×` blowups = **{tr_s['RD_114'].get('n_silent_blowup_gt10x', tr_s['RD_114']['n_blowup_gt10x'])}/114**); "
            f"`ZD(30)` = **{tr_s['ZD_30']['dirty_AP']:.2f} / {tr_s['ZD_30']['dirty_VUS']:.2f}** (vs High-Breakdown `33.23 / 36.18`, RobustScaler `44.42 / 48.89`).\n"
        )
    if "a4_2_stride_audit" in a4:
        md.append("- **A4.2 R2 Chronos-2 `stride=1` vs `stride=16` Stratified Audit**:")
        for sp, v in a4["a4_2_stride_audit"].items():
            md.append(f"  - `{sp}` (`n={v['n_series']}`, `{v['n_sources']}` sources): Spearman ρ = **{v['rank_spearman_rho']:.4f}**, order(s1)={v['order_s1']}, order(s16)={v['order_s16']}.")
    if "a4_3_r3m_2x2" in a4:
        md.append("- **A4.3 R3-M Protocol B `2×2` Scaler × Bank Decomposition (`OrCB@20% - Clean0` = `pool_shrink` + `dirty_scaler`)**:")
        for proto, node in a4["a4_3_r3m_2x2"].items():
            for morph, v in node["morphs"].items():
                md.append(
                    f"  - `{proto}` {morph} (n={node['n_files']}): total=`{v['total_OrCB20_minus_Clean0']:+.2f}` = "
                    f"pool_shrink(`{v['pool_shrinkage_effect']:+.2f}`) + dirty_scaler(`{v['dirty_scaler_effect']:+.2f}`); "
                    f"pure bank loss CleanSc=`{v['pure_bank_loss_under_CleanSc']:+.2f}` vs DirtySc=`{v['pure_bank_loss_under_DirtySc']:+.2f}`."
                )
    if "a4_4_pmW_exclusion" in a4:
        md.append("- **A4.4 Listing 1 `±W` Temporal Exclusion Ablation (Protocol A)**:")
        for k, v in a4["a4_4_pmW_exclusion"].items():
            ci = v["std_diff_ci_AP"]
            md.append(f"  - `{k}` (n={v['n_files']}): `Macro-3b-std` `{v['std_no_excl_AP']:.2f} → {v['std_with_excl_AP']:.2f}` (Δ={ci[0]:+.2f} [{ci[1]:+.2f},{ci[2]:+.2f}], mask agree={v['mean_mask_agree_pct']:.2f}%).")
    if "b2_guard_R1" in a4 or "b2_guard_R2" in a4:
        md.append("- **B2 Protocol A `mid ± W` Guard-Band Audit (R1 & R2)**:")
        for tag in ("b2_guard_R1", "b2_guard_R2"):
            for sp, v in a4.get(tag, {}).items():
                md.append(f"  - `{tag}` `{sp}` (n={v['n_valid']}): Dirty={v['grd_dirty_AP']:.2f}, 3a={v['grd_3a_AP']:.2f}, 3b-std={v['grd_3b_std_AP']:.2f}, 3b-IQR={v['grd_3b_iqr_AP']:.2f}.")
    md.append("")

    # ------------------------------------------------------------------
    # Part B
    # ------------------------------------------------------------------
    pb = summary["PartB_aggregations"]
    b1 = pb["B1_table3_strengthened"]
    md.append("## Part B: Zero-Compute Secondary Aggregations\n")
    md.append("### B1 Fixed-Single-Method Significance (Holm-Bonferroni across 6 Tracks) & Source-Macro Means\n")
    md.append("| Method | Track | ΔAP vs BestTrad [95% CI] (Pos Srcs) | p_raw | p_holm | Sig(Holm)? | Source-Macro AP (Dirty / BestTrad / Method / OrCB) |")
    md.append("| :--- | :--- | :--- | ---: | ---: | :---: | :--- |")
    bt_map = {
        "R1_PaAno_U_Eva": "b1_w2_ev5th", "R1_PaAno_M_Eva": "order_k10",
        "R2_Chronos2_U_Eva": "b1_w2_ev5th", "R2_Chronos2_M_Eva": "order_k20",
        "R3_RawRobust_U_Eva": "b1_w2_ev3nn", "R3_RawRobust_M_Eva": "b1_w2_ev5th",
    }
    for m in ("p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25"):
        for tk in bt_map:
            st = b1["fixed_method_vs_best_trad"][m][tk]["AP"]
            hm = b1["holm_bonferroni_vs_best_trad"][m][tk] if tk in b1["holm_bonferroni_vs_best_trad"][m] else b1["holm_bonferroni_vs_best_trad"][m]["AP"][tk]
            sm = b1["source_macro"][tk]["methods"]
            bt = bt_map[tk]
            md.append(
                f"| `{m}` | `{tk}` | {st['mean']:+.2f} [{st['ci_lo']:+.2f}, {st['ci_hi']:+.2f}] ({st['pos_sources']}/{st['total_sources']}) | "
                f"{hm['p_raw']:.4f} | {hm['p_holm']:.4f} | {'**YES**' if hm['sig_holm_005'] else 'No'} | "
                f"{sm['dirty_3nn']['AP']:.2f} / {sm[bt]['AP']:.2f} / **{sm[m]['AP']:.2f}** / {sm['oracle_cb']['AP']:.2f} |"
            )
    md.append("")

    b3 = pb["B3_encoder_2x2_and_diagnostics"]
    md.append("### B3 Table 6 `2×2` Encoder × Bank Decomposition & Leave-Exathlon-Out\n")
    for morph, v in b3["leave_exathlon_out_M_EventSplit"].items():
        md.append(
            f"- `M_Eva B_EventSplit` **{morph}**: `Exathlon (n={v['n_exathlon']})` Δ(Enc)=**{v['exathlon_dEnc_AP']:+.2f} pp** "
            f"vs `Non-Exathlon (n={v['n_non_exathlon']})` Δ(Enc)=**{v['non_exathlon_dEnc_AP']:+.2f} pp**."
        )
    md.append("")
    return "\n".join(md)


def main() -> None:
    a1 = summarize_a1()
    a2 = load_json(OUT_ROOT / "exp_A2_systems" / "exp_A2_summary.json")
    a3 = summarize_a3()
    a4_1 = load_json(OUT_ROOT / "exp_A4_ablations" / "a4_1_summary.json")
    a4_2 = load_json(OUT_ROOT / "exp_A4_ablations" / "a4_2_and_b2_r2_summary.json")
    a4_3 = load_json(OUT_ROOT / "exp_A4_ablations" / "a4_3_summary.json")
    a4_4 = load_json(OUT_ROOT / "exp_A4_ablations" / "a4_4_b2_r1_summary.json")
    partB = load_json(OUT_ROOT / "partB_aggregations" / "partB_summary.json")

    summary = {
        "A1_leakage_isolation": a1,
        "A2_systems_faiss": a2,
        "A3_anchors_and_iqr": a3,
        "A4_ablations_and_B2_guard": {
            "a4_1_type_routed_scaler": a4_1,
            "a4_2_stride_audit": a4_2.get("a4_2_stride_audit", {}),
            "b2_guard_R2": a4_2.get("b2_guard_R2", {}),
            "a4_3_r3m_2x2": a4_3,
            "a4_4_pmW_exclusion": a4_4.get("pmW_exclusion", {}),
            "b2_guard_R1": a4_4.get("b2_guard_R1", {}),
        },
        "PartB_aggregations": partB,
    }
    (OUT_ROOT / "stage4_summary.json").write_text(json.dumps(summary, indent=2))
    (OUT_ROOT / "STAGE4_EXPERIMENTS_REPORT.md").write_text(build_report(summary))
    print("STAGE4_CONSOLIDATION_COMPLETE")


if __name__ == "__main__":
    main()
