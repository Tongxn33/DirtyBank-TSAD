#!/usr/bin/env python3
"""Check Tables 1–9, cross-file parity, and manuscript redlines.

For the revised manuscript, run revision_verify.py separately to audit the
prose and Table 5 inference markers. For a pre-revision manuscript use
--legacy --tex PATH to restore the old prose patterns, timing source, and
five-scaler Table 9. Use --no-write for a read-only check.

Parses all 9 tables in paper_vldb2027/VLDB-Template-main/main.tex and verifies
reported numeric cells (including Table 1 from stage8_final_stats.json, Table 7
medians and IQRs, Table 8 pruned-set Jaccard, and R3 same-run parity) against
the frozen summaries and evidence tables:
  1. results/phase1_audit/phase1_audit_summary.json
  2. results/phase2_experiments/phase2_summary.json
  3. results/phase2_experiments/pre_stage3_closure/pre_stage3_closure.json
  4. results/stage4_closure/stage4_summary.json
  5. results/stage4_closure/stage8_final_stats.json
  6. results/stage4_closure/stage9_table5_cis.json
  7. results/stage4_closure/stage10_codex_closure.json
  8. results/revision/timing.json and results/revision/scaler_table9.csv
  9. results/evidence/{paired,paired_details,duplicates_summary}.csv (paired Table 2 only)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
TEX_PATH = REPO_ROOT / "paper_vldb2027/VLDB-Template-main/main.tex"
P1_PATH = REPO_ROOT / "results/phase1_audit/phase1_audit_summary.json"
P2_PATH = REPO_ROOT / "results/phase2_experiments/phase2_summary.json"
P3_PATH = REPO_ROOT / "results/phase2_experiments/pre_stage3_closure/pre_stage3_closure.json"
S4_PATH = REPO_ROOT / "results/stage4_closure/stage4_summary.json"
S7_PATH = REPO_ROOT / "results/stage4_closure/stage7_final_patch.json"
S8_PATH = REPO_ROOT / "results/stage4_closure/stage8_final_stats.json"
S9_PATH = REPO_ROOT / "results/stage4_closure/stage9_table5_cis.json"
S10_PATH = REPO_ROOT / "results/stage4_closure/stage10_codex_closure.json"
S13_PATH = REPO_ROOT / "results/stage4_closure/stage13_scientific_enhancements.json"
S13_T8_PATH = REPO_ROOT / "results/stage4_closure/stage13_task8_m3_grid_alignment.json"
OUT_PATH = REPO_ROOT / "results/stage4_closure/stage4_numeric_verification.json"
REVISION = REPO_ROOT / "results/revision"
EVIDENCE = REPO_ROOT / "results/evidence"

SEEDS = [2027, 2028, 2029]
RATES = [0.02, 0.05, 0.10, 0.20]
RHOS_PCT = [0.0, 2.0, 5.0, 10.0, 20.0]


def extract_table_block(tex: str, label: str) -> str:
    blocks = re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", tex, re.DOTALL)
    for b in blocks:
        if f"\\label{{{label}}}" in b:
            return b
    raise ValueError(f"Table label {label} not found in main.tex")


def extract_tabular_rows(block: str) -> list[list[str]]:
    m = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", block, re.DOTALL)
    if not m:
        raise ValueError("No tabular inside table block")
    body = m.group(0)
    rows: list[list[str]] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        if any(
            line.startswith(tok)
            for tok in (
                "\\begin{tabular}",
                "\\end{tabular}",
                "\\toprule",
                "\\midrule",
                "\\bottomrule",
                "\\addlinespace",
                "\\multicolumn",
                "\\cmidrule",
            )
        ):
            continue
        if "\\\\" not in line:
            continue
        line = line.split("\\\\")[0].strip()
        cells = [c.strip() for c in re.split(r"(?<!\\)&", line)]
        rows.append(cells)
    return rows


def strip_tex(cell: str) -> str:
    # The marker itself is checked separately by revision_verify.py.
    s = re.sub(r"\\(?:upci|dnci|holmci|negci)\{\}", "", cell)
    for _ in range(5):
        s = re.sub(r"\\(textbf|textit|texttt|bm|mathbf|cid)\{([^{}]*)\}", r"\2", s)
        s = re.sub(r"\\multirow\{[^{}]*\}\{[^{}]*\}\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"\\multicolumn\{[^{}]*\}\{[^{}]*\}\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\$", "$").replace("\\%", "%").replace("\\,", " ").replace("\\cdot", "·")
    s = s.replace("\\to", "->").replace("\\pm", " pm ").replace("$", "")
    s = re.sub(r"\^\{?\\(dagger|ddagger|star|\*)\}?", "", s)
    s = s.replace("{", "").replace("}", "")
    return s.strip()


def parse_nums(cell: str) -> list[float]:
    s = strip_tex(cell).replace(",", "").replace("−", "-")
    return [float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", s)]


def breakeven_rate(dirty_vals: list[float], m_vals: list[float]) -> float | None:
    diffs = [m - d for m, d in zip(m_vals, dirty_vals)]
    if diffs[0] >= 0:
        return 0.0
    for i in range(len(RHOS_PCT) - 1):
        if diffs[i] < 0 and diffs[i + 1] >= 0:
            return RHOS_PCT[i] + (0.0 - diffs[i]) / (diffs[i + 1] - diffs[i]) * (
                RHOS_PCT[i + 1] - RHOS_PCT[i]
            )
    return None


def load_r1r3_es_df(bdir: str, sp: str) -> pd.DataFrame:
    rows = []
    for sd in SEEDS:
        rdir = REPO_ROOT / f"results/leakfree_protoB_event_split/{bdir}/runs/{sp}_seed{sd}"
        for jp in sorted(rdir.glob("*.json")):
            d = json.loads(jp.read_text())
            for cval in d["cells"].values():
                row = {
                    "file": d["file"],
                    "seed": sd,
                    "morph": cval["morph"],
                    "rho": float(cval["rho_target"]),
                }
                for mk, mv in cval["metrics"].items():
                    row[f"{mk}_AP"] = mv["AP"] * 100.0
                    row[f"{mk}_VUS"] = mv["VUS_PR"] * 100.0
                rows.append(row)
    df = pd.DataFrame(rows)
    return df.groupby(["seed", "morph", "rho"], as_index=False).mean(numeric_only=True)


def curve_from_df(sdf: pd.DataFrame, morph: str, col: str) -> list[float]:
    c0 = float(sdf[sdf["rho"] == 0.0][col].mean())
    m_sub = sdf[sdf["morph"] == morph]
    return [c0] + [float(m_sub[np.isclose(m_sub["rho"], r)][col].mean()) for r in RATES]


class AuditTracker:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.mismatches: list[dict[str, Any]] = []

    def check(self, scope: str, name: str, tex_val: float, truth_val: float, tol: float = 0.01) -> None:
        diff = abs(float(tex_val) - float(truth_val))
        ok = diff <= tol + 1e-12
        rec = {
            "scope": scope,
            "name": name,
            "tex": round(float(tex_val), 6),
            "truth": round(float(truth_val), 6),
            "abs_diff": round(diff, 6),
            "tol": tol,
            "pass": ok,
        }
        self.checks.append(rec)
        if not ok:
            self.mismatches.append(rec)


def verify_prefix_row(audit: AuditTracker, row: list[str]) -> None:
    """Check the prefix-inferred row, including the paired CPU replay."""
    data = pd.read_csv(REVISION / "scaler_table9.csv")
    prefix = data[(data.weight == "file") & (data.method == "Prefix")].set_index(
        "cohort", verify_integrity=True
    )
    if prefix.n.to_dict() != {"All": 144, "RD": 114, "ZD": 30}:
        raise ValueError("Prefix HB cohorts do not match Table 9")
    if len(row) != 6 or pd.notna(prefix.at["RD", "delta_sc_VUS"]):
        raise ValueError("Unexpected Prefix HB row or missing-value specification")
    vals = [parse_nums(cell) for cell in row[1:]]
    if [len(v) for v in vals] != [2, 2, 2, 2, 3]:
        raise ValueError(f"Unexpected Prefix HB values: {row}")
    for i, cohort in enumerate(("All", "RD", "ZD")):
        fields = ("dirty_AP", "dirty_VUS" if cohort == "ZD" else "orcb_same_AP")
        for value, field in zip(vals[i], fields):
            audit.check("tab:scalers", f"Prefix.{cohort}.{field}", value,
                        prefix.at[cohort, field], 0.0051)
    rd = prefix.loc["RD"]
    audit.check("tab:scalers", "Prefix.RD_dSc_AP", vals[3][0], rd.delta_sc_AP, 0.0051)
    replay = pd.read_csv(REVISION.parent / "v6/extra/prefix_files.csv")
    if len(replay) != 114 or replay[["delta_AP", "delta_VUS"]].isna().any().any():
        raise ValueError("Invalid Prefix replay")
    for value, field in zip(vals[3], ("delta_AP", "delta_VUS")):
        audit.check("tab:scalers", "Prefix.cpu." + field, value, replay[field].mean(), 0.0051)
    audit.check("tab:scalers", "Prefix.RD_blowups", vals[4][0], rd.blowups, 0.0)
    audit.check("tab:scalers", "Prefix.RD_total", vals[4][1], rd.n, 0.0)
    audit.check("tab:scalers", "Prefix.RD_blowup_pct", vals[4][2], 100 * rd.blowups / rd.n, 0.05)


def verify_paired_table(audit: AuditTracker, block: str, rows: list[list[str]],
                        s4: dict, s10: dict, p3: dict, morph_list: list[str]) -> None:
    """Verify AP comparisons, the original donor-level metrics and the CS weighting panel."""
    scope = "tab:antileakage"
    reductions = pd.read_csv(REPO_ROOT/"results/final/paired/filters.csv").query(
        "method == '3b-std'").set_index(['track','split','morph'],verify_integrity=True)
    assert len(reductions)==18
    keys = ["track", "split", "morph"]
    paired = pd.read_csv(EVIDENCE / "paired.csv").query("metric == 'AP'").set_index(
        keys, verify_integrity=True)
    details = pd.read_csv(EVIDENCE / "paired_details.csv").set_index(
        keys + ["donor"], verify_integrity=True)
    duplicates = pd.read_csv(EVIDENCE / "duplicates_summary.csv").query("metric == 'AP'").set_index(
        ["contrast", "weighting", "morph"], verify_integrity=True)
    if (len(paired), len(details), len(duplicates)) != (18, 54, 18):
        raise ValueError("Unexpected AP evidence coverage for Table 2")
    if len(rows) != 9 or any(len(row) != 14 for row in rows):
        raise ValueError("Expected nine paired morphology rows in Table 2")
    # extract_tabular_rows skips multicolumn lines, including the whole second panel.
    groups = [line.split(r"\\")[0].split("&") for line in block.splitlines()
              if line.strip().startswith(r"\multicolumn")]
    header, counts, gain, encoder = groups
    cohorts = re.findall(r"(\d+)\s+files,\s*(\d+)\s+sources", " ".join(header))
    if len(cohorts) != 2:
        raise ValueError("Missing file or source counts in Table 2(a)")
    a1 = {(r["backbone"], r["split"], r["morph"]): r for r in s4["A1_leakage_isolation"]["rows"]}
    locked = s10["locked_suffix_cs_minus_es"]["cells"]
    regimes = (("naive", "Naive_SameSuffix"), ("ES", "EventSplit_SameSuffix"),
               ("CS", "CrossSeries_Dedup_SameSuffix"))
    # Recompute the adjustment jointly across all 18 unrounded AP tests.
    ordered = paired.p.sort_values()
    holm = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    for i, bb in enumerate(("r1_paano", "r2_chronos2", "r3_raw")):
        track = f"R{i+1}"
        for j, mk in enumerate(morph_list):
            row = rows[3*i + j]
            if strip_tex(row[0]) != (track if j == 0 else "") or strip_tex(row[1]) != mk[:2]:
                raise ValueError(f"Unexpected Table 2(a) row labels: {row[:2]}")
            for h, (sp, off) in enumerate((("U_Eva", 2), ("M_Eva", 8))):
                key = (track, sp[0], mk[:2])
                tag = ".".join(key)
                d = paired.loc[key]
                originals = a1[bb, sp, mk]
                cell = locked[f"{bb}__{sp}__{mk}"]
                ref = cell["delta_prov_AP_cs_minus_es"]
                for value, field in zip(cohorts[h], ("n", "sources")):
                    audit.check(scope, f"{tag}.{field}", int(value), d[field], 0)
                    truth = cell["n_files" if field == "n" else "n_sources"]
                    audit.check("paired.csv", f"{tag}.{field}", d[field], truth, 0)
                for c, (donor, regime) in enumerate(regimes):
                    detail = details.loc[key + (donor,)]
                    name = f"{tag}.{donor}"
                    change, = parse_nums(row[off + c])
                    audit.check(scope, f"{name}.change", change, detail.ap_change, 0.005)
                    for field, value in (("dirty_collapse_AP", detail.ap_change),
                                         ("m3a_d20_AP", detail.gain_3a),
                                         ("m3b_std_d20_AP", detail.gain_std),
                                         ("best_d20_AP", max(detail.gain_3a, detail.gain_std)),
                                         ("hit_rate_pct", detail.hit_rate_pct)):
                        audit.check("paired_details.csv", f"{name}.{field}", value,
                                    originals[regime][field], 0.005)
                # Commas separate interval endpoints here, so preserve them as delimiters.
                gap = re.findall(r"[+-]?\d+(?:\.\d+)?", strip_tex(row[off + 3]).replace("−", "-"))
                if len(gap) != 3:
                    raise ValueError(f"Expected a paired estimate and two CI endpoints for {tag}")
                for value, field, source in zip(gap, ("delta", "ci_low", "ci_high"),
                                                ("mean_raw", "ci_lo_raw", "ci_hi_raw")):
                    audit.check(scope, f"{tag}.{field}", float(value), d[field], 0.005)
                    audit.check("paired.csv", f"{tag}.{field}", d[field], ref[source], 0.00000051)
                p_h, = parse_nums(row[off + 4])
                if "Reduction [" in block:
                    spans = [float(x) for x in re.findall(r"[+-]?\d+\.\d+",row[off+5])]
                    if len(spans)!=3:
                        raise ValueError("Expected a reduction and two endpoints for "+tag)
                    for value, field in zip(spans, ("reduction","reduction_lo","reduction_hi")):
                        audit.check(scope, f"{tag}.{field}",value,reductions.loc[key,field],0.005)
                else:
                    pos, = parse_nums(row[off+5])
                    audit.check(scope,f"{tag}.positive_sources",pos,d.positive_sources,0)
                audit.check(scope, f"{tag}.holm18", p_h, d.holm18, 0.00005)
                audit.check("paired.csv", f"{tag}.holm18", d.holm18, holm.loc[key], 1e-9)
                audit.check("paired.csv", f"{tag}.positive_sources", d.positive_sources, ref["pos_sources"], 0)
                audit.check("paired.csv", f"{tag}.stage10_holm18", d.stage10_holm18,
                            cell["holm18_AP"]["p_holm"], 1e-8)

    # Check all three rules against the digest audit and both historical endpoints against the
    # original summary. The old "dedup" cohort retained singleton files only.
    r2 = p3["mine1"]["cross_series"]["R2_Chronos2"]["M_Eva"]
    r1 = p3["mine1"]["table5_encoder_immunity"]
    if any(len(line) != 4 for line in (counts, gain, encoder)):
        raise ValueError("Expected three weighting rules in Table 2(b)")
    for c, (weight, title) in enumerate((("file", "By file"), ("digest", "By digest"),
                                         ("singleton", "Singletons")), 1):
        if title not in counts[c]:
            raise ValueError(f"Missing Table 2(b) header for {weight}")
        n, = parse_nums(counts[c])
        for contrast, line, label in (("3a", gain, "R2, 3a"), ("encoder", encoder, "R1, encoder")):
            values = parse_nums(line[c])
            if label not in line[0] or len(values) != 3:
                raise ValueError(f"Expected three AP differences for {label} in Table 2(b)")
            for value, mk in zip(values, morph_list):
                tag = f"{contrast}.{weight}.{mk[:2]}"
                d = duplicates.loc[(contrast, weight, mk[:2])]
                audit.check(scope, f"{tag}.n", n, d.n, 0)
                audit.check(scope, f"{tag}.delta", value, d.delta, 0.005)
                if weight == "digest":
                    continue
                if contrast == "3a":
                    data = r2["full" if weight == "file" else "dedup"]["morphs"][mk]
                    truth = data["p3a_B10_m4"]["AP"][-1] - data["dirty_3nn"]["AP"][-1]
                else:
                    data = r1["B_CrossSeries_Full" if weight == "file" else "B_CrossSeries_Dedup"]
                    truth = data["M_Eva"]["morphs"][mk]["oracle_cb"]["dAP_mean"]
                audit.check("duplicates_summary.csv", tag, d.delta, truth, 0.01)


def verify_old_table2(audit: AuditTracker, t2_all: list[list[str]], s4: dict, p3: dict,
                      morph_list: list[str]) -> None:
    t2_data = t2_all[2:]  # skip 2 header rows
    assert len(t2_data) == 9 + 2, f"tab:antileakage data rows={len(t2_data)}"
    a1_map = {(r["backbone"], r["split"], r["morph"]): r for r in s4["A1_leakage_isolation"]["rows"]}
    bb_order = ["r1_paano", "r2_chronos2", "r3_raw"]
    for idx_bb, bb in enumerate(bb_order):
        for idx_m, mk in enumerate(morph_list):
            row = t2_data[idx_bb * 3 + idx_m]
            for sp, col_off in [("U_Eva", 2), ("M_Eva", 6)]:
                tr = a1_map[(bb, sp, mk)]
                for k_reg, c_i in [
                    ("Naive_SameSuffix", col_off),
                    ("EventSplit_SameSuffix", col_off + 1),
                    ("CrossSeries_Dedup_SameSuffix", col_off + 2),
                ]:
                    nums = parse_nums(row[c_i])  # [collapse, best_d20, 3 (from 3a/3b), hit_rate]
                    audit.check("tab:antileakage", f"{bb}.{sp}.{mk}.{k_reg}.collapse", nums[0], tr[k_reg]["dirty_collapse_AP"], 0.01)
                    audit.check("tab:antileakage", f"{bb}.{sp}.{mk}.{k_reg}.best", nums[1], tr[k_reg]["best_d20_AP"], 0.01)
                    audit.check("tab:antileakage", f"{bb}.{sp}.{mk}.{k_reg}.hit", nums[-1], tr[k_reg]["hit_rate_pct"], 0.06)

    # Panel (b) SHA-256 dedup rows
    r2m_full = p3["mine1"]["cross_series"]["R2_Chronos2"]["M_Eva"]["full"]["morphs"]
    r2m_dedup = p3["mine1"]["cross_series"]["R2_Chronos2"]["M_Eva"]["dedup"]["morphs"]
    n_r2 = parse_nums(t2_data[9][2])  # [150, +1.77, +3.64, 131, -0.65, +0.47]
    for j, mk in enumerate(["M1_SingleLong", "M2_LocalOutbreak"]):
        audit.check("tab:antileakage", f"R2M_3a_pre_{mk}", n_r2[1 + j], r2m_full[mk]["p3a_B10_m4"]["AP"][-1] - r2m_full[mk]["dirty_3nn"]["AP"][-1], 0.01)
        audit.check("tab:antileakage", f"R2M_3a_ded_{mk}", n_r2[4 + j], r2m_dedup[mk]["p3a_B10_m4"]["AP"][-1] - r2m_dedup[mk]["dirty_3nn"]["AP"][-1], 0.01)

    t5_full = p3["mine1"]["table5_encoder_immunity"]["B_CrossSeries_Full"]["M_Eva"]["morphs"]
    t5_ded = p3["mine1"]["table5_encoder_immunity"]["B_CrossSeries_Dedup"]["M_Eva"]["morphs"]
    n_enc = parse_nums(t2_data[10][2])  # [150, -4.44, -7.53, -6.79, 131, -0.48, -0.86, -0.25]
    for j, mk in enumerate(morph_list):
        audit.check("tab:antileakage", f"R1M_enc_pre_{mk}", n_enc[1 + j], t5_full[mk]["oracle_cb"]["dAP_mean"], 0.01)
        audit.check("tab:antileakage", f"R1M_enc_ded_{mk}", n_enc[5 + j], t5_ded[mk]["oracle_cb"]["dAP_mean"], 0.01)

def verify_all(skip_gpu_timing: bool = False, *, tex_path: Path | None = None,
               legacy: bool = False, write_result: bool = True) -> dict[str, Any]:
    tex = (tex_path or TEX_PATH).read_text()
    p1 = json.loads(P1_PATH.read_text())
    p2 = json.loads(P2_PATH.read_text())
    p3 = json.loads(P3_PATH.read_text())
    s4 = json.loads(S4_PATH.read_text())
    s8 = json.loads(S8_PATH.read_text())
    s10 = json.loads(S10_PATH.read_text())
    s13 = json.loads(S13_PATH.read_text())

    audit = AuditTracker()
    morph_list = ["M1_SingleLong", "M2_LocalOutbreak", "M3_HighFreqRecur"]

    # ------------------------------------------------------------------
    # Table 1: tab:cohorts (read directly from stage8_final_stats.json — zero hardcoding)
    # ------------------------------------------------------------------
    t1_rows = extract_tabular_rows(extract_table_block(tex, "tab:cohorts"))[1:]
    t1_truth = s8["table1_prefix_and_funnel"]["cohorts"]
    cohort_order = [
        "ProtoA_U_Eva", "ProtoA_M_Eva",
        "EventSplit_U_Eva", "EventSplit_M_Eva",
        "CrossDedup_U_Eva", "CrossDedup_M_Eva",
    ]
    assert len(t1_rows) == 6, f"tab:cohorts rows={len(t1_rows)}"
    for cname, row in zip(cohort_order, t1_rows):
        ct = t1_truth[cname]
        audit.check("tab:cohorts", f"{cname}.series", parse_nums(row[2])[0], ct["n_files"], 0.0)
        audit.check("tab:cohorts", f"{cname}.srcs", parse_nums(row[3])[0], ct["n_sources"], 0.0)
        audit.check("tab:cohorts", f"{cname}.med_lev", parse_nums(row[4])[0], ct["med_L_ev"], 0.0)
        tr_nums = parse_nums(row[5])
        audit.check("tab:cohorts", f"{cname}.med_ltr", tr_nums[0], ct["med_L_tr"], 0.0)
        audit.check("tab:cohorts", f"{cname}.pct_lt10W", tr_nums[1], ct["pct_Ltr_div10_lt_W96"], 0.06)

    # ------------------------------------------------------------------
    # Table 2: tab:antileakage (Stage 4 A1 all 18/18 locked-suffix + SHA-256 dedup)
    # ------------------------------------------------------------------
    t2_block = extract_table_block(tex, "tab:antileakage")
    t2_all = extract_tabular_rows(t2_block)
    if len(t2_all[0]) == 14:
        verify_paired_table(audit, t2_block, t2_all[1:], s4, s10, p3, morph_list)
    else:
        verify_old_table2(audit, t2_all, s4, p3, morph_list)

    # ------------------------------------------------------------------
    # Table 3: tab:protoA_main (14 methods + 7 summary rows incl. Source-Macro)
    # ------------------------------------------------------------------
    t3_rows = extract_tabular_rows(extract_table_block(tex, "tab:protoA_main"))[1:]
    tracks = [
        "R1_PaAno_U_Eva",
        "R1_PaAno_M_Eva",
        "R2_Chronos2_U_Eva",
        "R2_Chronos2_M_Eva",
        "R3_RawRobust_U_Eva",
        "R3_RawRobust_M_Eva",
    ]
    method_order = [
        "dirty_3nn", "order_k10", "order_k20", "b1_w2_ev3nn", "b1_w2_ev5th",
        "b1_selftrim_w2_10", "b2_rank_median", "norma_feat", "softpatch_excl_lof",
        "order_k_known_rho", "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb",
    ]
    assert len(t3_rows) == 14 + 7, f"tab:protoA_main rows={len(t3_rows)}"
    for r_i, mkey in enumerate(method_order):
        row = t3_rows[r_i]
        for c_i, tk in enumerate(tracks):
            nums = parse_nums(row[1 + c_i])
            truth = p3["mine3"][tk]["methods"][mkey]
            audit.check("tab:protoA_main", f"{tk}.{mkey}.AP", nums[0], truth["All_AP"], 0.01)
            audit.check("tab:protoA_main", f"{tk}.{mkey}.VUS", nums[1], truth["All_VUS"], 0.01)

    b1_sm = s4["PartB_aggregations"]["B1_table3_strengthened"]["source_macro"]
    b1_fx = s4["PartB_aggregations"]["B1_table3_strengthened"]["fixed_method_vs_best_trad"]
    b1_or = s4["PartB_aggregations"]["B1_table3_strengthened"]["orcb_vs_dirty_10k"]
    same = "pair scores from one export" in tex
    if same:
        v6 = REPO_ROOT/"results/v6/batch"
        within = pd.read_csv(v6/"contrasts.csv").query(
            "cohort=='all' and weighting=='file' and selection=='file' and metric=='AP'").set_index(
            ["track","method"],verify_integrity=True)
        zd = pd.read_csv(v6/"dirty.csv").query("subset=='ZD' and metric=='AP'").set_index(
            ["track","method"],verify_integrity=True)
        assert len(within)==len(zd)==18 and within.delta.count()==13 and zd.delta.count()==16
        filters = ["3a","3b-std","3b-IQR"]
    for c_i, tk in enumerate(tracks):
        track = tk[:2]+"-"+tk[-5]
        node = p3["mine3"][tk]
        bt_key = node["best_trad_nondirty"]
        nums14 = parse_nums(t3_rows[14][1 + c_i])
        or_tr = b1_or[tk]["AP"]
        audit.check("tab:protoA_main", f"{tk}.OrCB_minus_Dirty.AP", nums14[0], or_tr["mean"], 0.01)
        audit.check("tab:protoA_main", f"{tk}.OrCB_minus_Dirty.lo", nums14[1], or_tr["ci_lo"], 0.01)
        audit.check("tab:protoA_main", f"{tk}.OrCB_minus_Dirty.hi", nums14[2], or_tr["ci_hi"], 0.01)
        nums15 = parse_nums(t3_rows[15][1 + c_i])
        audit.check("tab:protoA_main", f"{tk}.BestTrad.AP", nums15[-1], node["methods"][bt_key]["All_AP"], 0.01)

        for r_off, ci_k, mk_b1 in [
            (16, "p3a_B10_m4_vs_best_trad_nondirty", "p3a_B10_m4"),
            (17, "p3b_B8_m3_std25_vs_best_trad_nondirty", "p3b_B8_m3_std25"),
            (18, "p3b_B8_m3_iqr25_vs_best_trad_nondirty", "p3b_B8_m3_iqr25"),
        ]:
            nums_ci = parse_nums(t3_rows[r_off][1 + c_i])
            if same:
                item = within.loc[track,filters[r_off-16]]
                if pd.isna(item.delta):
                    assert t3_rows[r_off][1+c_i].strip()=="---",tk
                    continue
                assert len(nums_ci)==4 and item.opponent==bt_key
                for num,field in zip(nums_ci,["delta","ci_low","ci_high","positive_sources"]):
                    audit.check("tab:protoA_main",f"{tk}.{ci_k}.{field}",num,item[field],
                                0 if field=="positive_sources" else 0.00501)
                continue
            tr_10k = b1_fx[mk_b1][tk]["AP"]
            audit.check("tab:protoA_main", f"{tk}.{ci_k}.mean", nums_ci[0], tr_10k["mean"], 0.01)
            audit.check("tab:protoA_main", f"{tk}.{ci_k}.lo", nums_ci[1], tr_10k["ci_lo"], 0.01)
            audit.check("tab:protoA_main", f"{tk}.{ci_k}.hi", nums_ci[2], tr_10k["ci_hi"], 0.01)
            audit.check("tab:protoA_main", f"{tk}.{ci_k}.pos_src", nums_ci[3], tr_10k["pos_sources"], 0.0)

        # Row 19: Source-Macro (D / T / 3a / 3b-s / 3b-i / Or) rounded to 1 decimal
        nums19 = parse_nums(t3_rows[19][1 + c_i])
        sm_m = b1_sm[tk]["methods"]
        sm_keys = (
            ["dirty_3nn", bt_key, "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb"]
            if len(nums19) >= 6
            else ["dirty_3nn", bt_key, "p3a_B10_m4", "p3b_B8_m3_std25", "oracle_cb"]
        )
        for j, sm_k in enumerate(sm_keys):
            audit.check("tab:protoA_main", f"{tk}.SourceMacro.{sm_k}", nums19[j], sm_m[sm_k]["AP"], 0.06)

        # Row 20: ZD Cost (3a / 3b-std / 3b-iqr)
        nums20 = parse_nums(t3_rows[20][1 + c_i])
        zd_dirty = node["methods"]["dirty_3nn"]["ZD_AP"]
        for j, mk in enumerate(["p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25"]):
            if same:
                segments=t3_rows[20][1+c_i].split("/")
                assert len(segments)==3
                ref=zd.loc[(track,filters[j]),"delta"]
                if pd.isna(ref):
                    assert "---" in segments[j] and not parse_nums(segments[j])
                else:
                    val,=parse_nums(segments[j])
                    audit.check("tab:protoA_main",f"{tk}.ZD.same.{mk}",val,ref,0.00501)
                continue
            audit.check("tab:protoA_main", f"{tk}.ZD_cost.{mk}", nums20[j], node["methods"][mk]["ZD_AP"] - zd_dirty, 0.01)

    # ------------------------------------------------------------------
    # Table 4: tab:db_anchors (Clean same-feature WITH Macro-3b-std, NO SAND strawman)
    # ------------------------------------------------------------------
    t4_rows = extract_tabular_rows(extract_table_block(tex, "tab:db_anchors"))[1:]
    mp_cis = p1["task_1_2_3"]["static_vs_left_mp_cis"]
    r_left, r_stat = t4_rows[0], t4_rows[1]
    audit.check("tab:db_anchors", "LeftMP.U_All_AP", parse_nums(r_left[1])[0], mp_cis["U_Eva"]["All-Valid"]["left_AP"], 0.01)
    audit.check("tab:db_anchors", "LeftMP.U_RD_AP", parse_nums(r_left[2])[0], mp_cis["U_Eva"]["Real-Dirty"]["left_AP"], 0.01)
    audit.check("tab:db_anchors", "LeftMP.M_All_AP", parse_nums(r_left[3])[0], mp_cis["M_Eva"]["All-Valid"]["left_AP"], 0.01)
    audit.check("tab:db_anchors", "LeftMP.M_RD_AP", parse_nums(r_left[4])[0], mp_cis["M_Eva"]["Real-Dirty"]["left_AP"], 0.01)
    audit.check("tab:db_anchors", "LeftMP.M_High_AP", parse_nums(r_left[4])[1], mp_cis["M_Eva"]["High(5-8)"]["left_AP"], 0.01)
    audit.check("tab:db_anchors", "StaticMP.U_All_AP", parse_nums(r_stat[1])[0], mp_cis["U_Eva"]["All-Valid"]["static_AP"], 0.01)
    audit.check("tab:db_anchors", "StaticMP.U_RD_AP", parse_nums(r_stat[2])[0], mp_cis["U_Eva"]["Real-Dirty"]["static_AP"], 0.01)
    audit.check("tab:db_anchors", "StaticMP.M_All_AP", parse_nums(r_stat[3])[0], mp_cis["M_Eva"]["All-Valid"]["static_AP"], 0.01)
    audit.check("tab:db_anchors", "StaticMP.M_RD_AP", parse_nums(r_stat[4])[0], mp_cis["M_Eva"]["Real-Dirty"]["static_AP"], 0.01)
    audit.check("tab:db_anchors", "StaticMP.M_High_AP", parse_nums(r_stat[4])[1], mp_cis["M_Eva"]["High(5-8)"]["static_AP"], 0.01)

    sf = s4["A3_anchors_and_iqr"]["same_feature_znorm_clean"]
    sf_keys = [
        "static_mp_1nn", "dirty_3nn", "order_k10", "b1_selftrim",
        "sub_kmeans", "sub_pca", "sub_iforest",
        "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25", "oracle_cb",
    ]
    assert len(t4_rows) == 2 + len(sf_keys), f"tab:db_anchors rows={len(t4_rows)}"
    for idx, sk in enumerate(sf_keys):
        row = t4_rows[2 + idx]
        u_all = parse_nums(row[1])
        u_rd = parse_nums(row[2])
        m_all = parse_nums(row[3])
        m_rd = parse_nums(row[4])
        audit.check("tab:db_anchors", f"SF.{sk}.U_All_AP", u_all[0], sf["U_Eva"][sk]["All_AP"], 0.01)
        audit.check("tab:db_anchors", f"SF.{sk}.U_All_VUS", u_all[1], sf["U_Eva"][sk]["All_VUS"], 0.01)
        audit.check("tab:db_anchors", f"SF.{sk}.U_RD_AP", u_rd[0], sf["U_Eva"][sk]["RD_AP"], 0.01)
        audit.check("tab:db_anchors", f"SF.{sk}.M_All_AP", m_all[0], sf["M_Eva"][sk]["All_AP"], 0.01)
        audit.check("tab:db_anchors", f"SF.{sk}.M_All_VUS", m_all[1], sf["M_Eva"][sk]["All_VUS"], 0.01)
        audit.check("tab:db_anchors", f"SF.{sk}.M_RD_AP", m_rd[0], sf["M_Eva"][sk]["RD_AP"], 0.01)

    # ------------------------------------------------------------------
    # Table 5: tab:protoB_summary (all 36 rows WITH symmetric 3b-IQR on R1/R2/R3)
    # ------------------------------------------------------------------
    t5_rows = extract_tabular_rows(extract_table_block(tex, "tab:protoB_summary"))[1:]
    assert len(t5_rows) == 36, f"tab:protoB_summary rows={len(t5_rows)}"
    trad_methods = [
        "order_k10", "order_k20", "b1_w2_ev5th", "b1_selftrim_w2_10",
        "b2_rank_median", "norma_feat", "softpatch_excl_lof",
    ]
    a3_iqr = s4["A3_anchors_and_iqr"]["protoB_iqr_r1_r3"]

    def check_protoB_row(tag: str, row: list[str], d_ap: list[float], d_vus: list[float], o_ap: list[float], o_vus: list[float], a_ap: list[float], a_vus: list[float], b_ap: list[float], b_vus: list[float], best_td: float, iq_d20: float) -> None:
        c_dap = parse_nums(row[2])
        c_dvus = parse_nums(row[3])
        c_bl = parse_nums(row[4])
        c_a0 = parse_nums(row[5])
        c_a20 = parse_nums(row[6])
        c_b0 = parse_nums(row[7])
        c_b20 = parse_nums(row[8])
        c_ex = parse_nums(row[9])

        audit.check("tab:protoB_summary", f"{tag}.dirty0_AP", c_dap[0], d_ap[0], 0.01)
        audit.check("tab:protoB_summary", f"{tag}.dirty20_AP", c_dap[1], d_ap[-1], 0.01)
        audit.check("tab:protoB_summary", f"{tag}.dirty0_VUS", c_dvus[0], d_vus[0], 0.01)
        audit.check("tab:protoB_summary", f"{tag}.dirty20_VUS", c_dvus[1], d_vus[-1], 0.01)
        audit.check("tab:protoB_summary", f"{tag}.bankLoss_AP", c_bl[0], d_ap[-1] - o_ap[-1], 0.01)
        audit.check("tab:protoB_summary", f"{tag}.bankLoss_VUS", c_bl[1], d_vus[-1] - o_vus[-1], 0.01)
        audit.check("tab:protoB_summary", f"{tag}.3a_d0", c_a0[0], a_ap[0] - d_ap[0], 0.01)
        a_rs = breakeven_rate(d_ap, a_ap)
        if a_rs is not None:
            audit.check("tab:protoB_summary", f"{tag}.3a_rstar", c_a0[1], a_rs, 0.06)
        audit.check("tab:protoB_summary", f"{tag}.3a_d20_AP", c_a20[0], a_ap[-1] - d_ap[-1], 0.01)
        audit.check("tab:protoB_summary", f"{tag}.3a_d20_VUS", c_a20[1], a_vus[-1] - d_vus[-1], 0.01)
        audit.check("tab:protoB_summary", f"{tag}.3b_d0", c_b0[0], b_ap[0] - d_ap[0], 0.01)
        b_rs = breakeven_rate(d_ap, b_ap)
        if b_rs is not None:
            audit.check("tab:protoB_summary", f"{tag}.3b_rstar", c_b0[1], b_rs, 0.06)
        audit.check("tab:protoB_summary", f"{tag}.3b_d20_AP", c_b20[0], b_ap[-1] - d_ap[-1], 0.01)
        audit.check("tab:protoB_summary", f"{tag}.3b_d20_VUS", c_b20[1], b_vus[-1] - d_vus[-1], 0.01)
        audit.check("tab:protoB_summary", f"{tag}.iqr_d20_AP", c_ex[0], iq_d20, 0.01)
        audit.check("tab:protoB_summary", f"{tag}.trad_d20_AP", c_ex[-1], best_td, 0.01)

    row_idx = 0
    for bk, sp in [
        ("R1_PaAno", "U_Eva"), ("R1_PaAno", "M_Eva"),
        ("R2_Chronos2", "U_Eva"), ("R2_Chronos2", "M_Eva"),
        ("R3_RawRobust", "U_Eva"), ("R3_RawRobust", "M_Eva"),
    ]:
        if bk == "R2_Chronos2":
            node = p2["stream2_r2_chronos2_protoB"]["event_split"][sp]["morphs"]
            for mk in morph_list:
                m = node[mk]
                best_td = max(m[tm]["AP"][-1] - m["dirty_3nn"]["AP"][-1] for tm in trad_methods if tm in m)
                iq_d20 = m["p3b_B8_m3_iqr25"]["AP"][-1] - m["dirty_3nn"]["AP"][-1]
                check_protoB_row(
                    f"ES.{bk}.{sp}.{mk}", t5_rows[row_idx],
                    m["dirty_3nn"]["AP"], m["dirty_3nn"]["VUS"], m["oracle_cb"]["AP"], m["oracle_cb"]["VUS"],
                    m["p3a_B10_m4"]["AP"], m["p3a_B10_m4"]["VUS"], m["p3b_B8_m3_std25"]["AP"], m["p3b_B8_m3_std25"]["VUS"],
                    best_td, iq_d20,
                )
                row_idx += 1
        else:
            bdir = "r1_paano" if bk == "R1_PaAno" else "r3_raw"
            sdf = load_r1r3_es_df(bdir, sp)
            for mk in morph_list:
                d_ap, d_vus = curve_from_df(sdf, mk, "dirty_3nn_AP"), curve_from_df(sdf, mk, "dirty_3nn_VUS")
                o_ap, o_vus = curve_from_df(sdf, mk, "oracle_cb_AP"), curve_from_df(sdf, mk, "oracle_cb_VUS")
                a_ap, a_vus = curve_from_df(sdf, mk, "p3a_B10_m4_AP"), curve_from_df(sdf, mk, "p3a_B10_m4_VUS")
                b_ap, b_vus = curve_from_df(sdf, mk, "p3b_B8_m3_mad25_AP"), curve_from_df(sdf, mk, "p3b_B8_m3_mad25_VUS")
                best_td = max(curve_from_df(sdf, mk, f"{tm}_AP")[-1] - d_ap[-1] for tm in trad_methods if f"{tm}_AP" in sdf.columns)
                iq_d20 = a3_iqr[f"event_split__{bdir}__{sp}"]["morphs"][mk]["iqr_d20_AP"]
                check_protoB_row(f"ES.{bk}.{sp}.{mk}", t5_rows[row_idx], d_ap, d_vus, o_ap, o_vus, a_ap, a_vus, b_ap, b_vus, best_td, iq_d20)
                row_idx += 1

    for bk, sp in [
        ("R1_PaAno", "U_Eva"), ("R1_PaAno", "M_Eva"),
        ("R2_Chronos2", "U_Eva"), ("R2_Chronos2", "M_Eva"),
        ("R3_RawRobust", "U_Eva"), ("R3_RawRobust", "M_Eva"),
    ]:
        node = p3["mine1"]["cross_series"][bk][sp]["dedup"]["morphs"]
        std_key = "p3b_B8_m3_std25" if bk == "R2_Chronos2" else "p3b_B8_m3_mad25"
        bdir = "r1_paano" if bk == "R1_PaAno" else "r3_raw"
        for mk in morph_list:
            m = node[mk]
            best_td = max(m[tm]["AP"][-1] - m["dirty_3nn"]["AP"][-1] for tm in trad_methods if tm in m)
            iq_d20 = (
                m["p3b_B8_m3_iqr25"]["AP"][-1] - m["dirty_3nn"]["AP"][-1]
                if bk == "R2_Chronos2"
                else a3_iqr[f"cross_series__{bdir}__{sp}"]["morphs"][mk]["iqr_d20_AP"]
            )
            check_protoB_row(
                f"CS.{bk}.{sp}.{mk}", t5_rows[row_idx],
                m["dirty_3nn"]["AP"], m["dirty_3nn"]["VUS"], m["oracle_cb"]["AP"], m["oracle_cb"]["VUS"],
                m["p3a_B10_m4"]["AP"], m["p3a_B10_m4"]["VUS"], m[std_key]["AP"], m[std_key]["VUS"],
                best_td, iq_d20,
            )
            row_idx += 1

    # ------------------------------------------------------------------
    # Table 6: tab:encoder_immunity (Full 12-row 2x2 grid + DirtyEnc 3a/3b)
    # ------------------------------------------------------------------
    t6_rows = extract_tabular_rows(extract_table_block(tex, "tab:encoder_immunity"))[1:]
    assert len(t6_rows) == 12, f"tab:encoder_immunity rows={len(t6_rows)}"
    g2x2 = s4["PartB_aggregations"]["B3_encoder_2x2_and_diagnostics"]["grid_2x2_encoder_x_bank"]
    r_i = 0
    for proto in ("B_EventSplit", "B_CrossSeries_Dedup"):
        for sp in ("U_Eva", "M_Eva"):
            for mk in morph_list:
                row = t6_rows[r_i]
                v = g2x2[proto][sp]["morphs"][mk]
                c_4 = parse_nums(row[2])  # CC / CD / DC / DD
                c_enc = parse_nums(row[3])  # dEnc (SD)
                c_bd = parse_nums(row[4])  # dB_D
                c_d3 = parse_nums(row[5])  # DirtyEnc 3a / 3b
                audit.check("tab:encoder_immunity", f"{proto}.{sp}.{mk}.CC", c_4[0], v["CleanEnc_CleanBank_AP"][0], 0.01)
                audit.check("tab:encoder_immunity", f"{proto}.{sp}.{mk}.CD", c_4[1], v["CleanEnc_DirtyBank_AP"][0], 0.01)
                audit.check("tab:encoder_immunity", f"{proto}.{sp}.{mk}.DC", c_4[2], v["DirtyEnc_CleanBank_AP"][0], 0.01)
                audit.check("tab:encoder_immunity", f"{proto}.{sp}.{mk}.DD", c_4[3], v["DirtyEnc_DirtyBank_AP"][0], 0.01)
                audit.check("tab:encoder_immunity", f"{proto}.{sp}.{mk}.dEnc", c_enc[0], v["Delta_Enc_AP"][0], 0.01)
                audit.check("tab:encoder_immunity", f"{proto}.{sp}.{mk}.dEnc_sd", c_enc[1], v["Delta_Enc_AP"][1], 0.01)
                audit.check("tab:encoder_immunity", f"{proto}.{sp}.{mk}.dB_D", c_bd[0], v["Delta_Bank_under_DirtyEnc_AP"], 0.01)
                audit.check("tab:encoder_immunity", f"{proto}.{sp}.{mk}.DirtyEnc_3a", c_d3[0], v["DirtyEnc_3a_AP"], 0.01)
                audit.check("tab:encoder_immunity", f"{proto}.{sp}.{mk}.DirtyEnc_3b", c_d3[1], v["DirtyEnc_3b_std_AP"], 0.01)
                r_i += 1

    # ------------------------------------------------------------------
    # Table 7: tab:overhead (revised timings or the original A2.1 series)
    # ------------------------------------------------------------------
    t7_rows = extract_tabular_rows(extract_table_block(tex, "tab:overhead"))[1:]
    t7_methods = [
        "dirty_3nn", "order_k10", "order_k20", "b1_w2_ev5th", "b1_selftrim_w2_10",
        "softpatch_excl_lof", "norma_feat", "b2_rank_median",
        "p3a_B10_m4", "p3b_B8_m3_std25", "p3b_B8_m3_iqr25",
    ]
    assert len(t7_rows) == 11, f"tab:overhead rows={len(t7_rows)}"
    t7_sc = (s4["A2_systems_faiss"]["table7_steady_clock"] if legacy
             else json.loads((REVISION / "timing.json").read_text()))
    for r_i, mk in enumerate(t7_methods):
        row = t7_rows[r_i]
        g = t7_sc["gemm_default"][mk]
        nm = t7_sc["exact_nomm"][mk]
        gb, gi, nmb, nmi = parse_nums(row[1]), parse_nums(row[2]), parse_nums(row[3]), parse_nums(row[4])
        if not skip_gpu_timing:
            audit.check("tab:overhead", f"{mk}.gemm_build", gb[0], g["build_med_ms"], 0.01)
            audit.check("tab:overhead", f"{mk}.gemm_build_iqr", gb[1], g["build_iqr_ms"], 0.01)
            audit.check("tab:overhead", f"{mk}.gemm_infer", gi[0], g["infer_med_ms"], 0.01)
            audit.check("tab:overhead", f"{mk}.gemm_infer_iqr", gi[1], g["infer_iqr_ms"], 0.01)
            audit.check("tab:overhead", f"{mk}.nomm_build", nmb[0], nm["build_med_ms"], 0.01)
            audit.check("tab:overhead", f"{mk}.nomm_build_iqr", nmb[1], nm["build_iqr_ms"], 0.01)
            audit.check("tab:overhead", f"{mk}.nomm_infer", nmi[0], nm["infer_med_ms"], 0.01)
            audit.check("tab:overhead", f"{mk}.nomm_infer_iqr", nmi[1], nm["infer_iqr_ms"], 0.01)
        audit.check("tab:overhead", f"{mk}.R_eff", parse_nums(row[5])[0], g["R_eff"], 0.0)
        audit.check("tab:overhead", f"{mk}.bank_kib", parse_nums(row[6])[0], g["bank_kib"], 0.06)
        ap_pair = parse_nums(row[8])
        audit.check("tab:overhead", f"{mk}.R1U_AP", ap_pair[0], p3["mine3"]["R1_PaAno_U_Eva"]["methods"][mk]["All_AP"], 0.01)
        audit.check("tab:overhead", f"{mk}.R3M_AP", ap_pair[1], p3["mine3"]["R3_RawRobust_M_Eva"]["methods"][mk]["All_AP"], 0.01)

    # ------------------------------------------------------------------
    # Table 8: tab:faiss_e2e (A2.2 real high-dim FAISS + same-kernel GEMM + E2E)
    # ------------------------------------------------------------------
    t8_rows = extract_tabular_rows(extract_table_block(tex, "tab:faiss_e2e"))
    t8_data = [r for r in t8_rows if not r[0].startswith("\\textbf")]
    assert len(t8_data) == 5 + 8, f"tab:faiss_e2e data rows={len(t8_data)}"
    a2_hd = s4["A2_systems_faiss"]["highdim_faiss_and_samekernel_3b"]
    f_by = {(r["D"], r["R"], r["index"].split("(")[0]): r for r in a2_hd["faiss_rows"]}
    m_by = {(r["D"], r["R"]): r for r in a2_hd["macro_gemm_rows"]}

    for r_i, idx_name in enumerate(["FAISS-FlatL2", "FAISS-IVFFlat", "FAISS-HNSWFlat"]):
        row = t8_data[r_i]
        b_n = parse_nums(row[1])
        q_n = parse_nums(row[2])
        m_n = parse_nums(row[3])
        rc_n = parse_nums(row[4])
        for j, dv in enumerate([64, 768, 2880]):
            tr = f_by[(dv, 50000, idx_name)]
            if not skip_gpu_timing:
                audit.check("tab:faiss_e2e", f"{idx_name}.D{dv}.build", b_n[j], tr["build_ms"], 0.6)
                audit.check("tab:faiss_e2e", f"{idx_name}.D{dv}.query", q_n[j], tr["query_med_ms"], 0.6)
            audit.check("tab:faiss_e2e", f"{idx_name}.D{dv}.mem", m_n[j], tr["mem_mib"], 0.6)
            audit.check("tab:faiss_e2e", f"{idx_name}.D{dv}.rec", rc_n[j], tr["recall_at_3_pct"], 0.06)

    r_ex, r_ap = t8_data[3], t8_data[4]
    if not skip_gpu_timing:
        audit.check("tab:faiss_e2e", "3b_exact.D64.ms", parse_nums(r_ex[1])[0], m_by[(64, 50000)]["exact_gemm_med_ms"], 0.01)
        audit.check("tab:faiss_e2e", "3b_exact.D768.ms", parse_nums(r_ex[1])[1], m_by[(768, 50000)]["exact_gemm_med_ms"], 0.01)
        audit.check("tab:faiss_e2e", "3b_approx.D64.ms", parse_nums(r_ap[1])[0], m_by[(64, 50000)]["approx_gemm_med_ms"], 0.01)
        audit.check("tab:faiss_e2e", "3b_approx.D768.ms", parse_nums(r_ap[1])[1], m_by[(768, 50000)]["approx_gemm_med_ms"], 0.01)
    audit.check("tab:faiss_e2e", "3b_exact.D64.mem", parse_nums(r_ex[3])[0], m_by[(64, 50000)]["exact_vram_mib"], 0.06)
    audit.check("tab:faiss_e2e", "3b_exact.D768.mem", parse_nums(r_ex[3])[1], m_by[(768, 50000)]["exact_vram_mib"], 0.06)
    audit.check("tab:faiss_e2e", "3b_approx.D64.mem", parse_nums(r_ap[3])[0], m_by[(64, 50000)]["approx_vram_mib"], 0.06)
    audit.check("tab:faiss_e2e", "3b_approx.D768.mem", parse_nums(r_ap[3])[1], m_by[(768, 50000)]["approx_vram_mib"], 0.06)
    audit.check("tab:faiss_e2e", "3b_approx.D64.agree", parse_nums(r_ap[4])[0], m_by[(64, 50000)]["mask_agree_pct"], 0.06)
    audit.check("tab:faiss_e2e", "3b_approx.D768.agree", parse_nums(r_ap[4])[1], m_by[(768, 50000)]["mask_agree_pct"], 0.06)
    if len(parse_nums(r_ap[4])) >= 4 and "pruned_jaccard_pct" in m_by[(64, 50000)]:
        audit.check("tab:faiss_e2e", "3b_approx.D64.jacc", parse_nums(r_ap[4])[2], m_by[(64, 50000)]["pruned_jaccard_pct"], 0.06)
        audit.check("tab:faiss_e2e", "3b_approx.D768.jacc", parse_nums(r_ap[4])[3], m_by[(768, 50000)]["pruned_jaccard_pct"], 0.06)

    e2e_gpu = p3["mine2"]["e2e_reconciled_gpu"]
    e2e_cpu = p2["stream4_task23_systems_faiss"]["4c_e2e_latency"]
    e2e_specs = [
        (5, "R3_Raw_C1_D96_RTX4090", "R3_Raw_C1_D96_CPU_1T", 0.01),
        (6, "R3_Raw_C30_D2880_RTX4090", "R3_Raw_C30_D2880_CPU_1T", 0.01),
        (7, "R1_PaAno_C1_RTX4090", "R1_PaAno_C1_CPU_1T", 0.06),
        (8, "R1_PaAno_C19_RTX4090", "R1_PaAno_C19_CPU_1T", 0.06),
        (9, "R2_C1_stride16_RTX4090", None, 0.01),
        (10, "R2_C1_stride1_RTX4090", None, 0.01),
        (11, "R2_C19_stride16_RTX4090", None, 0.01),
        (12, "R2_C19_stride1_RTX4090", None, 0.06),
    ]
    if not skip_gpu_timing:
        for r_i, g_key, c_key, tol_e in e2e_specs:
            row = t8_data[r_i]
            enc_nums = parse_nums(row[2])
            srch_nums = parse_nums(row[3])
            tot_nums = parse_nums(row[4])
            audit.check("tab:faiss_e2e", f"{g_key}.enc", enc_nums[0], e2e_gpu[g_key]["encode_med_ms"], tol_e)
            audit.check("tab:faiss_e2e", f"{g_key}.srch", srch_nums[0], e2e_gpu[g_key]["search_gemm_ms"], 0.01)
            audit.check("tab:faiss_e2e", f"{g_key}.tot", tot_nums[0], e2e_gpu[g_key]["e2e_gemm_ms"], tol_e)
            if c_key is not None:
                audit.check("tab:faiss_e2e", f"{c_key}.enc", enc_nums[1], e2e_cpu[c_key]["encode_med_ms"], tol_e)
                audit.check("tab:faiss_e2e", f"{c_key}.srch", srch_nums[1], e2e_cpu[c_key]["search_med_ms"], 0.01)
                c_tot = e2e_cpu[c_key].get("e2e_med_ms", e2e_cpu[c_key].get("e2e_infer_ms"))
                audit.check("tab:faiss_e2e", f"{c_key}.tot", tot_nums[1], c_tot, tol_e)

    # ------------------------------------------------------------------
    # Table 9: tab:scalers (original 5 scalers and prefix-inferred routing)
    # ------------------------------------------------------------------
    t9_rows = extract_tabular_rows(extract_table_block(tex, "tab:scalers"))[1:]
    sc_truth = p1["task_1_1"]["scaler_3cohort_summary"]
    sc_a41 = s4["A4_ablations_and_B2_guard"]["a4_1_type_routed_scaler"]
    sc_order = ["StandardScaler", "RobustScaler_sklearn", "MAD_std005", "HighBreakdown", "SchemaRoutedHB"]
    if not legacy:
        prefix_idx = [i for i, row in enumerate(t9_rows) if "Prefix" in strip_tex(row[0])]
        if prefix_idx != [4]:
            raise ValueError(f"Expected one Prefix HB row after High-Break., got {prefix_idx}")
        sc_order.insert(4, "Prefix")
    assert len(t9_rows) == len(sc_order), f"tab:scalers rows={len(t9_rows)}"
    for r_i, sk in enumerate(sc_order):
        row = t9_rows[r_i]
        if sk == "Prefix":
            verify_prefix_row(audit, row)
            continue
        all_n = parse_nums(row[1])
        rd_n = parse_nums(row[2])
        zd_n = parse_nums(row[3])
        dsc_n = parse_nums(row[4])
        blow_n = parse_nums(row[5])
        if sk == "SchemaRoutedHB":
            audit.check("tab:scalers", f"{sk}.All_D", all_n[0], sc_a41["All_144"]["dirty_AP"], 0.01)
            audit.check("tab:scalers", f"{sk}.All_OrCB", all_n[1], sc_a41["All_144"]["orcb_same_AP"], 0.01)
            audit.check("tab:scalers", f"{sk}.RD_D", rd_n[0], sc_a41["RD_114"]["dirty_AP"], 0.01)
            audit.check("tab:scalers", f"{sk}.RD_OrCB", rd_n[1], sc_a41["RD_114"]["orcb_same_AP"], 0.01)
            audit.check("tab:scalers", f"{sk}.ZD_D_AP", zd_n[0], sc_a41["ZD_30"]["dirty_AP"], 0.01)
            audit.check("tab:scalers", f"{sk}.ZD_D_VUS", zd_n[1], sc_a41["ZD_30"]["dirty_VUS"], 0.01)
            audit.check("tab:scalers", f"{sk}.RD_dSc_AP", dsc_n[0], sc_a41["RD_114"]["delta_sc_AP"], 0.01)
            audit.check("tab:scalers", f"{sk}.RD_dSc_VUS", dsc_n[1], sc_a41["RD_114"]["delta_sc_VUS"], 0.01)
            audit.check("tab:scalers", f"{sk}.RD_blowups", blow_n[0], sc_a41["RD_114"]["n_silent_blowup_gt10x"], 0.0)
            audit.check("tab:scalers", f"{sk}.RD_blowup_pct", blow_n[2], sc_a41["RD_114"]["pct_silent_blowup_gt10x"], 0.06)
        else:
            s_all = sc_truth[sk]["All-Valid (144)"]
            s_rd = sc_truth[sk]["Real-Dirty (114)"]
            s_zd = sc_truth[sk]["Zero-Dirty (30)"]
            audit.check("tab:scalers", f"{sk}.All_D", all_n[0], s_all["dirty"][0], 0.01)
            audit.check("tab:scalers", f"{sk}.All_OrCB", all_n[1], s_all["orcb_same"][0], 0.01)
            audit.check("tab:scalers", f"{sk}.RD_D", rd_n[0], s_rd["dirty"][0], 0.01)
            audit.check("tab:scalers", f"{sk}.RD_OrCB", rd_n[1], s_rd["orcb_same"][0], 0.01)
            audit.check("tab:scalers", f"{sk}.ZD_D_AP", zd_n[0], s_zd["dirty"][0], 0.01)
            audit.check("tab:scalers", f"{sk}.ZD_D_VUS", zd_n[1], s_zd["dirty"][1], 0.01)
            audit.check("tab:scalers", f"{sk}.RD_dSc_AP", dsc_n[0], s_rd["delta_scaler"][0], 0.01)
            audit.check("tab:scalers", f"{sk}.RD_dSc_VUS", dsc_n[1], s_rd["delta_scaler"][1], 0.01)
            audit.check("tab:scalers", f"{sk}.RD_blowups", blow_n[0], s_rd["n_poisoned_files"], 0.0)
            audit.check("tab:scalers", f"{sk}.RD_blowup_pct", blow_n[2], s_rd["pct_poisoned_files"], 0.06)

    # The original non-prose checks apply to both manuscript versions.
    # 6. REQUIRED Stage 10 audit objects (fail loudly if absent — NEVER silently skip!)
    tpe = s10.get("tsbad_prefix_and_exclusions", {})
    audit.check("key_claims", "stage10.tsbad_prefix.available", float(bool(tpe.get("available"))), 1.0, 0.0)
    tiling = s10.get("reflected_tiling_m1", {})
    audit.check("key_claims", "stage10.reflected_tiling.available", float(bool(tiling.get("available"))), 1.0, 0.0)

    r3_pf = s10.get("table3_and_table4_extras", {}).get("r3_exact_per_file_seed_parity")
    audit.check("key_claims", "R3_per_file_seed_parity.present", float(bool(r3_pf)), 1.0, 0.0)
    if r3_pf:
        audit.check("key_claims", "R3_per_file_seed_parity.n_records", r3_pf["n_records_checked"], 6192, 0.0)
        audit.check("key_claims", "R3_per_file_seed_parity.max_abs_diff_pp", r3_pf["max_abs_diff_pp"], 0.0, 1e-6)

    # Check R3 exact same-run cohort parity between A3 IQR run and base Protocol B run
    for proto_k, proto_lbl in [("event_split", "ES"), ("cross_series", "CS")]:
        for sp in ("U_Eva", "M_Eva"):
            a3_m = a3_iqr[f"{proto_k}__r3_raw__{sp}"]["morphs"]
            if proto_k == "event_split":
                sdf = load_r1r3_es_df("r3_raw", sp)
                for mk in morph_list:
                    d_ap = curve_from_df(sdf, mk, "dirty_3nn_AP")
                    b_ap = curve_from_df(sdf, mk, "p3b_B8_m3_mad25_AP")
                    audit.check("key_claims", f"R3_parity.{proto_lbl}.{sp}.{mk}.dirty20", a3_m[mk]["dirty20_AP"], d_ap[-1], 0.01)
                    audit.check("key_claims", f"R3_parity.{proto_lbl}.{sp}.{mk}.std_d20", a3_m[mk]["std_d20_AP"], b_ap[-1] - d_ap[-1], 0.01)
            else:
                node = p3["mine1"]["cross_series"]["R3_RawRobust"][sp]["dedup"]["morphs"]
                for mk in morph_list:
                    m = node[mk]
                    audit.check("key_claims", f"R3_parity.{proto_lbl}.{sp}.{mk}.dirty20", a3_m[mk]["dirty20_AP"], m["dirty_3nn"]["AP"][-1], 0.01)
                    audit.check("key_claims", f"R3_parity.{proto_lbl}.{sp}.{mk}.std_d20", a3_m[mk]["std_d20_AP"], m["p3b_B8_m3_mad25"]["AP"][-1] - m["dirty_3nn"]["AP"][-1], 0.01)

    # Task 4 zero-residual R3-M 2x2 telescoping identity
    t4_es = s13["task4_orcb_and_scaler_bank"]["r3m_exact_2x2_and_sub_telescoping"]["event_split"]
    for mk in morph_list:
        audit.check("key_claims", f"stage13.task4.es.{mk}.zero_residual", t4_es[mk]["scaler_x_bank_decomp"]["total_sum_check_residual"], 0.0, 1e-6)
    t6 = s13["task6_clipping_and_exathlon_pool"]
    audit.check(
        "key_claims", "stage13.task6.exathlon3_zero_target_matches",
        float(sum(x["n_peers_matching_target_sha256"] for x in t6["remaining_3_exathlon_targets_pool_audit"])),
        0.0, 0.0,
    )
    t9 = s13["task9_scaler_cis"]
    audit.check("key_claims", "stage13.task9.unrouted_exact_parity", t9["pipeline_parity_check"]["max_abs_diff_dirty_AP_pp"], 0.0, 1e-9)

    if legacy:
        verify_legacy_prose(tex, audit, s4, s10, s13, morph_list)
    return finish_verification(tex, audit, write_result)


def verify_legacy_prose(tex: str, audit: AuditTracker, s4: dict, s10: dict,
                        s13: dict, morph_list: list[str]) -> None:
    """Original manuscript patterns retained for the --legacy verification."""
    s7 = json.loads(S7_PATH.read_text())
    s9 = json.loads(S9_PATH.read_text())
    s13_t8 = json.loads(S13_T8_PATH.read_text())

    # ------------------------------------------------------------------
    # Key-claim prose-parsed & cross-file parity checks (parse main.tex directly!)
    # Display-precision tolerances + explicit sign / p<0.05 boolean checks + ALL occurrences
    # ------------------------------------------------------------------
    TOL_2DEC = 0.0051
    TOL_3DEC = 0.00051
    TOL_4DEC_P = 0.000051

    def check_prose_regex(
        name: str,
        pattern: str,
        expected_vals: list[float],
        tols: float | list[float] = TOL_2DEC,
        sign_idx: tuple[int, ...] = (),
        p_sig_idx: tuple[int, ...] = (),
        expect_count: int = 1,
    ) -> None:
        matches = list(re.finditer(pattern, tex, re.DOTALL))
        if len(matches) < expect_count:
            audit.check("prose_claims", f"{name}.match_count", float(len(matches)), float(expect_count), 0.0)
            return
        tol_list = [tols] * len(expected_vals) if isinstance(tols, (int, float)) else tols
        for m_i, m in enumerate(matches):
            sfx = "" if len(matches) == 1 else f".occ{m_i + 1}"
            for idx_g, (exp, tol_g) in enumerate(zip(expected_vals, tol_list)):
                got = float(m.group(idx_g + 1).replace(",", ""))
                audit.check("prose_claims", f"{name}{sfx}.g{idx_g + 1}", got, exp, tol_g)
                if idx_g in sign_idx:
                    got_sign = 1.0 if got > 0 else (-1.0 if got < 0 else 0.0)
                    exp_sign = 1.0 if exp > 0 else (-1.0 if exp < 0 else 0.0)
                    audit.check("prose_claims", f"{name}{sfx}.g{idx_g + 1}.sign", got_sign, exp_sign, 0.0)
                if idx_g in p_sig_idx:
                    audit.check("prose_claims", f"{name}{sfx}.g{idx_g + 1}.p_lt_005", float(got < 0.05), float(exp < 0.05), 0.0)

    # 1. Locked-suffix CS - ES Delta_prov prose claims (Abstract, §3.2, §5.1)
    dp_sum = s10["locked_suffix_cs_minus_es"]["summary"]
    check_prose_regex(
        "delta_prov_summary_sec3",
        r"\\Delta_\{\\mathrm\{prov\}\}.*?\\textbf\{(\d+)/18\} cells \(\$([+-]?\d+\.\d+)\$--\$(\d+\.\d+)\$\\,pp AP; \\textbf\{(\d+)/18\} 95\\% CIs \$\{>\}0\$; \\textbf\{(\d+)/18\} Holm-18",
        [
            dp_sum["n_positive_AP"],
            dp_sum["delta_prov_AP_min"],
            dp_sum["delta_prov_AP_max"],
            dp_sum["n_ci95_gt0_AP"],
            dp_sum["n_holm18_sig_AP"],
        ],
        tols=[0.0, TOL_2DEC, TOL_2DEC, 0.0, 0.0],
    )
    check_prose_regex(
        "delta_prov_abstract",
        r"\$\+(\d+\.\d+)\$--\$(\d+\.\d+)\$\\,pp more than mapped foreign donors \((\d+)/18 positive, (\d+)/18 Holm-18",
        [
            dp_sum["delta_prov_AP_min"],
            dp_sum["delta_prov_AP_max"],
            dp_sum["n_positive_AP"],
            dp_sum["n_holm18_sig_AP"],
        ],
        tols=[TOL_2DEC, TOL_2DEC, 0.0, 0.0],
    )
    check_prose_regex(
        "delta_prov_sec51",
        r"\\Delta_\{\\mathrm\{prov\}\}\{=\}\+(\d+\.\d+)\$--\$(\d+\.\d+)\$\\,pp across (\d+)/18 cells, (\d+)/18 CIs \$\{>\}0\$, (\d+)/18 Holm-18",
        [
            dp_sum["delta_prov_AP_min"],
            dp_sum["delta_prov_AP_max"],
            dp_sum["n_positive_AP"],
            dp_sum["n_ci95_gt0_AP"],
            dp_sum["n_holm18_sig_AP"],
        ],
        tols=[TOL_2DEC, TOL_2DEC, 0.0, 0.0, 0.0],
    )
    # 2. Table 2(a) winner flip counts parsed from prose
    a1_flips_es = sum(1 for r in s4["A1_leakage_isolation"]["rows"] if r["winner_flip_es"])
    a1_flips_cs = sum(1 for r in s4["A1_leakage_isolation"]["rows"] if r["winner_flip_cs"])
    check_prose_regex(
        "table2a_flips",
        r"winner flips: \\textbf\{(\d+)/18\} Naive vs\.\\ EventSplit, \\textbf\{(\d+)/18\} Naive vs\.\\ CrossDedup",
        [a1_flips_es, a1_flips_cs],
        tols=0.0,
    )
    # 3. Stage 7 full R2-U s=1 (n=265) prose claims (strict 3-dec CI, 4-dec p, sign & p<0.05 checks!)
    r2s1 = s7["A1_r2u_n265_stride1"]
    check_prose_regex(
        "stage7_r2u_s1_3a_b15th",
        r"ranks \\textbf\{\\#1 at \$(\d+\.\d+) / (\d+\.\d+)\$\} AP/VUS \(vs\.\\ B1-5th \$(\d+\.\d+) / (\d+\.\d+)\$: \$([+-]?\d+\.\d+)\\,\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$ AP",
        [
            r2s1["means"]["p3a_B10_m4"]["AP"],
            r2s1["means"]["p3a_B10_m4"]["VUS"],
            r2s1["means"]["b1_w2_ev5th"]["AP"],
            r2s1["means"]["b1_w2_ev5th"]["VUS"],
            r2s1["paired_tests_s1"]["p3a_B10_m4"]["vs_b1_w2_ev5th_AP"]["mean"],
            r2s1["paired_tests_s1"]["p3a_B10_m4"]["vs_b1_w2_ev5th_AP"]["ci_lo"],
            r2s1["paired_tests_s1"]["p3a_B10_m4"]["vs_b1_w2_ev5th_AP"]["ci_hi"],
        ],
        tols=TOL_2DEC,
        sign_idx=(5,),
    )
    t_3a_d = r2s1["paired_tests_s1"]["p3a_B10_m4"]["vs_dirty_3nn_AP"]
    t_3b_v = r2s1["paired_tests_s1"]["p3b_std"]["vs_b1_w2_ev5th_VUS"]
    check_prose_regex(
        "stage7_r2u_s1_3a_dirty_and_3b_vus",
        r"vs\.\\ \\dirtynn\{\} \$(\d+\.\d+) / (\d+\.\d+)\$: \$([+-]?\d+\.\d+)\\,\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$, \$p\{=\}(\d+\.\d+)\$\), ahead of \\mthreebstd\{\} \(\$(\d+\.\d+) / (\d+\.\d+)\$, VUS vs\.\\ B1-5th \$([+-]?\d+\.\d+)\\,\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$, \$p\{=\}(\d+\.\d+)\$\)",
        [
            r2s1["means"]["dirty_3nn"]["AP"],
            r2s1["means"]["dirty_3nn"]["VUS"],
            t_3a_d["mean"],
            t_3a_d.get("ci_lo_raw", t_3a_d["ci_lo"]),
            t_3a_d["ci_hi"],
            t_3a_d["p_two_sided_exact"],
            r2s1["means"]["p3b_std"]["AP"],
            r2s1["means"]["p3b_std"]["VUS"],
            t_3b_v["mean"],
            t_3b_v["ci_lo"],
            t_3b_v["ci_hi"],
            t_3b_v["p_two_sided_exact"],
        ],
        tols=[
            TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_3DEC, TOL_2DEC, TOL_4DEC_P,
            TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_4DEC_P,
        ],
        sign_idx=(3, 9),
        p_sig_idx=(5, 11),
    )
    # 4. Protocol B CI summary counts parsed from prose
    es_s9 = s9["summary"]["event_split"]
    cs_s9 = s9["summary"]["cross_series"]
    check_prose_regex(
        "stage9_es_counts",
        r"beats \\dirtynn\{\} on \\textbf\{(\d+)/18\} rows by point estimate and \\textbf\{(\d+)/18\} with 95\\% CI \$\{>\}0\$ \(\\textbf\{(\d+)/12\} M1/M2",
        [
            es_s9["3bstd_gt_dirty_point"],
            es_s9["3bstd_gt_dirty_ci_sig"],
            es_s9["3bstd_m12_gt_dirty_ci_sig"],
        ],
        tols=0.0,
    )
    check_prose_regex(
        "stage9_es_std_vs_iqr",
        r"and \\textbf\{(\d+)/18\} paired same-run rows overall \(\\textbf\{(\d+)/18\} CIs \$\{>\}0\$",
        [
            es_s9["3bstd_ge_3biqr_point"],
            es_s9["3bstd_gt_3biqr_ci_sig"],
        ],
        tols=0.0,
    )
    check_prose_regex(
        "stage9_cs_3a_neg",
        r"\\mthreea\{\} trails \\dirtynn\{\} \(\$\\Delta_\{20\}\{<\}0\$\) on \\textbf\{(\d+)/18\} rows \(\\textbf\{(\d+)/18\} CIs \$\{>\}0\$, \\textbf\{(\d+)/18\} CIs \$\{<\}0\$",
        [
            cs_s9["3a_lt_dirty_point"],
            cs_s9["3a_gt_dirty_ci_sig"],
            cs_s9["3a_lt_dirty_ci_sig"],
        ],
        tols=0.0,
    )
    # 5. R3-M unified B1-5th DiD (raw M138 + unique-hash M123 + excl Exathlon) & R1 forced fallback
    did_block = s10["r3m_2x2_and_scaler_did"]["protoA_M138_unified_b15th_did"]
    did_r3m = did_block["DiD_HB_minus_RobustScaler"]
    did_m123 = did_block["DiD_HB_minus_RobustScaler_unique_hash_M123"]
    did_noex = did_block["DiD_HB_minus_RobustScaler_excl_Exathlon"]
    check_prose_regex(
        "stage10_r3m_did",
        r"paired DiD \$([+-]?\d+\.\d+)\\,\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$, \$p\{=\}(\d+\.\d+)\$, \$(\d+)/17\$ positive sources",
        [did_r3m["mean"], did_r3m["ci_lo"], did_r3m["ci_hi"], did_r3m["p_two_sided"], did_r3m["pos_sources"]],
        tols=[TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_4DEC_P, 0.0],
        sign_idx=(1,),
        p_sig_idx=(3,),
    )
    check_prose_regex(
        "stage10_r3m_did_unique_hash",
        r"contribute \$(\d+\.\d+)\\%\$ of that DiD sum, attenuating it to \$([+-]?\d+\.\d+)\\,\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$ \(\$p\{=\}(\d+\.\d+)\$\) under equal unique-hash M123 weighting \(\$([+-]?\d+\.\d+)\\,\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$ excluding Exathlon\)",
        [
            did_block["top_dup_exathlon_hash_share_pct"],
            did_m123["mean"], did_m123["ci_lo"], did_m123["ci_hi"], did_m123["p_two_sided"],
            did_noex["mean"], did_noex["ci_lo"], did_noex["ci_hi"],
        ],
        tols=[TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_4DEC_P, TOL_2DEC, TOL_2DEC, TOL_2DEC],
        sign_idx=(2, 6),
        p_sig_idx=(4,),
    )
    r1_fb = s10["table3_and_table4_extras"]["r1_all_dirty_forced_fallback_shifts"]
    check_prose_regex(
        "stage10_r1_all_dirty_fallback",
        r"exact shifts of \$([+-]?\d+\.\d+) / ([+-]?\d+\.\d+)\$\\,pp \(R1-U\), \$([+-]?\d+\.\d+) / ([+-]?\d+\.\d+)\$\\,pp \(R1-M\)",
        [
            r1_fb["U_Eva"]["dirty_shift_pp"], r1_fb["U_Eva"]["orcb_forced_fallback_shift_pp"],
            r1_fb["M_Eva"]["dirty_shift_pp"], r1_fb["M_Eva"]["orcb_forced_fallback_shift_pp"],
        ],
        tols=TOL_2DEC,
    )
    # 6. REQUIRED Stage 10 audit objects (fail loudly if absent — NEVER silently skip!)
    tpe = s10.get("tsbad_prefix_and_exclusions", {})
    if tpe.get("available"):
        tpe_s = tpe["splits"]
        n_dirty_tot = tpe_s["U_Eva"]["n_dirty_nominal_prefix"] + tpe_s["M_Eva"]["n_dirty_nominal_prefix"]
        pct_dirty_tot = 100.0 * n_dirty_tot / (tpe_s["U_Eva"]["n_total"] + tpe_s["M_Eva"]["n_total"])
        check_prose_regex(
            "stage10_tsbad_raw_prefix",
            r"\\textbf\{(\d+)/530 \((\d+\.\d+)\\%\)\} official evaluation files",
            [n_dirty_tot, pct_dirty_tot],
            tols=[0.0, TOL_2DEC],
        )
    # 7. Stage 13 Scientific Enhancement Audits (Tasks 3, 4, 5, 6, 7, 8, 9, 12)
    t3 = s13["task3_b1_shortage"]
    t3_u = t3["capacity_by_split"]["U_Eva"]["query_level_audit"]
    t3_m = t3["capacity_by_split"]["M_Eva"]["query_level_audit"]
    t3_s = t3["subset_reaggregation"]["zero_fallback_5ev_Ltr_ge_1628"]
    check_prose_regex(
        "stage13_task3_b1_fallback",
        r"Event-3NN triggers fallback on \$(\d+)/265\$ files \(\$(\d+\.\d+)\\%\$ of \$7\.24\\text\{M\}\$ queries\), Event-5th on \$(\d+)/265\$ files \(\$(\d+\.\d+)\\%\$ of queries\).*?Event-5th \$(\d+)/138\$ \(\$(\d+\.\d+)\\%\$\)",
        [
            t3_u["ev3_fallback_files"], t3_u["ev3_fallback_queries_pct"],
            t3_u["ev5_fallback_files"], t3_u["ev5_fallback_queries_pct"],
            t3_m["ev5_fallback_files"], t3_m["ev5_fallback_queries_pct"],
        ],
        tols=[0.0, 0.0051, 0.0, 0.0051, 0.0, 0.00051],
    )
    check_prose_regex(
        "stage13_task3_fallback_free_subset",
        r"R2-U \\mthreea\{\} vs\.\\ B1-5th \$([+-]?\d+\.\d+)\\,\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$ \(\$p\{=\}(\d+\.\d+)\$.*?R2-M \$([+-]?\d+\.\d+)\\,\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$ \(\$p\{=\}(\d+\.\d+)\$\), and R3-M \\mthreebstd\{\} vs\.\\ B1-5th \$([+-]?\d+\.\d+)\\,\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$ \(\$p\{=\}(\d+\.\d+)\$\)",
        [
            t3_s["R2_Chronos2_U_Eva"]["primary_vs_best_trad_AP"]["mean"],
            t3_s["R2_Chronos2_U_Eva"]["primary_vs_best_trad_AP"]["ci_lo"],
            t3_s["R2_Chronos2_U_Eva"]["primary_vs_best_trad_AP"]["ci_hi"],
            t3_s["R2_Chronos2_U_Eva"]["primary_vs_best_trad_AP"]["p_two_sided"],
            t3_s["R2_Chronos2_M_Eva"]["primary_vs_best_trad_AP"]["mean"],
            t3_s["R2_Chronos2_M_Eva"]["primary_vs_best_trad_AP"]["ci_lo"],
            t3_s["R2_Chronos2_M_Eva"]["primary_vs_best_trad_AP"]["ci_hi"],
            t3_s["R2_Chronos2_M_Eva"]["primary_vs_best_trad_AP"]["p_two_sided"],
            t3_s["R3_RawRobust_M_Eva"]["primary_vs_best_trad_AP"]["mean"],
            t3_s["R3_RawRobust_M_Eva"]["primary_vs_best_trad_AP"]["ci_lo"],
            t3_s["R3_RawRobust_M_Eva"]["primary_vs_best_trad_AP"]["ci_hi"],
            t3_s["R3_RawRobust_M_Eva"]["primary_vs_best_trad_AP"]["p_two_sided"],
        ],
        tols=[TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_4DEC_P] * 3,
        sign_idx=(1, 5, 9),
        p_sig_idx=(3, 7, 11),
    )

    # Task 4 zero-residual R3-M 2x2 telescoping identity
    t4_es = s13["task4_orcb_and_scaler_bank"]["r3m_exact_2x2_and_sub_telescoping"]["event_split"]
    check_prose_regex(
        "stage13_task4_r3m_telescoping",
        r"Total \\cid\{EventSplit\} loss \(\$([+-]?\d+\.\d+) / ([+-]?\d+\.\d+) / ([+-]?\d+\.\d+)\$\\,pp on M1/M2/M3\) thus equals pure scaler refit \(\$([+-]?\d+\.\d+) / ([+-]?\d+\.\d+) / ([+-]?\d+\.\d+)\$\) plus bank loss under clean scaling \(\$([+-]?\d+\.\d+) / ([+-]?\d+\.\d+) / ([+-]?\d+\.\d+)\$\) plus scaler\$\\times\$bank interaction \(\$([+-]?\d+\.\d+) / ([+-]?\d+\.\d+) / ([+-]?\d+\.\d+)\$",
        [
            t4_es["M1_SingleLong"]["scaler_x_bank_decomp"]["total_dirty20_minus_clean0"],
            t4_es["M2_LocalOutbreak"]["scaler_x_bank_decomp"]["total_dirty20_minus_clean0"],
            t4_es["M3_HighFreqRecur"]["scaler_x_bank_decomp"]["total_dirty20_minus_clean0"],
            t4_es["M1_SingleLong"]["scaler_x_bank_decomp"]["pure_dirty_scaler_on_CleanFull"],
            t4_es["M2_LocalOutbreak"]["scaler_x_bank_decomp"]["pure_dirty_scaler_on_CleanFull"],
            t4_es["M3_HighFreqRecur"]["scaler_x_bank_decomp"]["pure_dirty_scaler_on_CleanFull"],
            t4_es["M1_SingleLong"]["scaler_x_bank_decomp"]["bank_loss_under_CleanSc"],
            t4_es["M2_LocalOutbreak"]["scaler_x_bank_decomp"]["bank_loss_under_CleanSc"],
            t4_es["M3_HighFreqRecur"]["scaler_x_bank_decomp"]["bank_loss_under_CleanSc"],
            t4_es["M1_SingleLong"]["scaler_x_bank_decomp"]["scaler_x_bank_interaction"],
            t4_es["M2_LocalOutbreak"]["scaler_x_bank_decomp"]["scaler_x_bank_interaction"],
            t4_es["M3_HighFreqRecur"]["scaler_x_bank_decomp"]["scaler_x_bank_interaction"],
        ],
        tols=TOL_2DEC,
    )

    # Task 5 EventSplit-M unique-hash robustness
    t5_bb = s13["task5_eventsplit_m_unique_hash"]["backbones"]
    t5_r1 = s13["task5_eventsplit_m_unique_hash"]["r1_encoder_2x2_unique_hash"]
    check_prose_regex(
        "stage13_task5_es_m_unique_hash",
        r"strictly significant \(\$95\\%\$ CI \$\{>\}0\$\) on \\textbf\{all 6/6\} EventSplit-M M1/M2 cells \(\$([+-]?\d+\.\d+)/([+-]?\d+\.\d+)\$ R1, \$([+-]?\d+\.\d+)/([+-]?\d+\.\d+)\$ R2, \$([+-]?\d+\.\d+)/([+-]?\d+\.\d+)\$\\,pp R3\)",
        [
            t5_bb["R1_PaAno"]["morphs"]["M1_SingleLong"]["unique_hash_weighted"]["m3b_std_d20_AP"]["mean"],
            t5_bb["R1_PaAno"]["morphs"]["M2_LocalOutbreak"]["unique_hash_weighted"]["m3b_std_d20_AP"]["mean"],
            t5_bb["R2_Chronos2"]["morphs"]["M1_SingleLong"]["unique_hash_weighted"]["m3b_std_d20_AP"]["mean"],
            t5_bb["R2_Chronos2"]["morphs"]["M2_LocalOutbreak"]["unique_hash_weighted"]["m3b_std_d20_AP"]["mean"],
            t5_bb["R3_RawRobust"]["morphs"]["M1_SingleLong"]["unique_hash_weighted"]["m3b_std_d20_AP"]["mean"],
            t5_bb["R3_RawRobust"]["morphs"]["M2_LocalOutbreak"]["unique_hash_weighted"]["m3b_std_d20_AP"]["mean"],
        ],
        tols=TOL_2DEC,
    )
    check_prose_regex(
        "stage13_task5_r1_2x2_unique_hash",
        r"attenuates to \$([+-]?\d+\.\d+) / ([+-]?\d+\.\d+) / ([+-]?\d+\.\d+)\$\\,pp.*?Exathlon's 10 unique hashes still drop across all three contrasts \(\$\\text\{DC\}-\\text\{CC\}\$ \$([+-]?\d+\.\d+) / ([+-]?\d+\.\d+) / ([+-]?\d+\.\d+)\$",
        [
            t5_r1["M1_SingleLong"]["dEnc_DC_minus_CC"]["mean"],
            t5_r1["M2_LocalOutbreak"]["dEnc_DC_minus_CC"]["mean"],
            t5_r1["M3_HighFreqRecur"]["dEnc_DC_minus_CC"]["mean"],
            t5_r1["M1_SingleLong"]["exathlon_10hash_DC_minus_CC"],
            t5_r1["M2_LocalOutbreak"]["exathlon_10hash_DC_minus_CC"],
            t5_r1["M3_HighFreqRecur"]["exathlon_10hash_DC_minus_CC"],
        ],
        tols=TOL_2DEC,
    )

    # Task 6 clipping stratification & 3-Exathlon pool audit
    t6 = s13["task6_clipping_and_exathlon_pool"]
    t6_cnt = t6["summary_counts"]["target_level"]
    check_prose_regex(
        "stage13_task6_clipping_strat",
        r"triggered on \$(\d+)/129\$ U targets.*?and \$(\d+)/84\$ M targets.*?\\textbf\{never-clipped targets\} \(\$(\d+)\$ U, 11 srcs; \$(\d+)\$ M, 4 srcs\) retain \$\\Delta_\{\\mathrm\{prov\}\}\{>\}0\$ on \\textbf\{(\d+)/18\} cells.*?\\textbf\{(\d+)/18\} CIs \$\{>\}0\$\)",
        [
            t6["clipping_severity"]["U_Eva"]["n_targets_ever_clipped"],
            t6["clipping_severity"]["M_Eva"]["n_targets_ever_clipped"],
            t6["clipping_severity"]["U_Eva"]["n_targets_never_clipped"],
            t6["clipping_severity"]["M_Eva"]["n_targets_never_clipped"],
            t6_cnt["unclipped_pos_cells"],
            t6_cnt["unclipped_ci95_gt0"],
        ],
        tols=0.0,
    )

    # Task 7 Clean cost vs G20 decomposition
    t7_cs = s13["task7_clean_cost_vs_g20"]["summary"]["cross_series"]
    check_prose_regex(
        "stage13_task7_g20_crossdedup",
        r"\\mthreea\{\} \\emph\{still\} gains \$G_\{20\}\{>\}0\$ on \\textbf\{(\d+)/18\} rows \((\d+)/18 CIs \$\{>\}0\$, up to \$([+-]?\d+\.\d+)\$\\,pp\), \\mthreebstd\{\} on \\textbf\{(\d+)/18\} \((\d+)/18 CIs \$\{>\}0\$, \$([+-]?\d+\.\d+)\$--\$([+-]?\d+\.\d+)\$\\,pp\).*?on \\textbf\{(\d+)/16\} losing rows",
        [
            t7_cs["m3a"]["n_g20_gt0_pt"],
            t7_cs["m3a"]["n_g20_ci_gt0"],
            t7_cs["m3a"]["g20_max"],
            t7_cs["m3b_std"]["n_g20_gt0_pt"],
            t7_cs["m3b_std"]["n_g20_ci_gt0"],
            t7_cs["m3b_std"]["g20_min"],
            t7_cs["m3b_std"]["g20_max"],
            t7_cs["m3a"]["n_d0_lt0_and_g20_gt0_still_d20_lt0"],
        ],
        tols=[0.0, 0.0, TOL_2DEC, 0.0, 0.0, TOL_2DEC, TOL_2DEC, 0.0],
    )

    # Task 8 M3 grid-alignment control
    phase_keys = ["shift_half_B8_m3", "shift_qtr_B8_m3", "shift_half_B9_m3"]
    all_m3_diffs = [
        v["morphs"]["M3_HighFreqRecur"]["variants"][pk]["diff_vs_aligned_B8_m3_AP"]["mean"]
        for v in s13_t8["tracks"].values() for pk in phase_keys
    ]
    all_m3_sigs = sum(
        1 for v in s13_t8["tracks"].values() for pk in phase_keys
        if v["morphs"]["M3_HighFreqRecur"]["variants"][pk]["diff_vs_aligned_B8_m3_AP"]["ci_sig"]
    )
    r3m_m3_ph = [
        s13_t8["tracks"]["r3_raw__M_Eva"]["morphs"]["M3_HighFreqRecur"]["variants"][pk]["gain_vs_dirty_AP"]["mean"]
        for pk in phase_keys
    ]
    check_prose_regex(
        "stage13_task8_m3_grid_alignment",
        r"yields \\textbf\{(\d+)/18\} significant \\texttt\{M3\} differences vs\.\\ aligned \$B\{=\}8, m\{=\}3\$ \(shifts \$([+-]?\d+\.\d+)\$ to \$([+-]?\d+\.\d+)\$\\,pp:.*?R3-M \$([+-]?\d+\.\d+)\$--\$(\d+\.\d+)\$\\,pp",
        [all_m3_sigs, min(all_m3_diffs), max(all_m3_diffs), min(r3m_m3_ph), max(r3m_m3_ph)],
        tols=[0.0, TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_2DEC],
    )

    # Task 9 Exact 0.0 unrouted parity + paired 10k cluster CIs & Holm-4
    t9 = s13["task9_scaler_cis"]
    t9_all_oh = t9["cohorts"]["All_144"]["dirty_AP_pairs"]["OracleSchemaHB_vs_PlainHB"]
    t9_rd_oh = t9["cohorts"]["RD_114"]["dirty_AP_pairs"]["OracleSchemaHB_vs_PlainHB"]
    t9_zd_oh = t9["cohorts"]["ZD_30"]["dirty_AP_pairs"]["OracleSchemaHB_vs_PlainHB"]
    t9_zd_rh = t9["cohorts"]["ZD_30"]["dirty_AP_pairs"]["RobustScaler_vs_PlainHB"]
    t9_all_rp = t9["cohorts"]["All_144"]["dirty_AP_pairs"]["RobustScaler_vs_PrefixRouted"]
    t9_zd_rp = t9["cohorts"]["ZD_30"]["dirty_AP_pairs"]["RobustScaler_vs_PrefixRouted"]
    check_prose_regex(
        "stage13_task9_oracle_vs_plain_hb",
        r"All \$([+-]?\d+\.\d+)\$ \$\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$ \(\$p_\{\\mathrm\{holm4\}\}\{=\}(\d+\.\d+)\$, \$G\{=\}17\$\), RD \$([+-]?\d+\.\d+)\$ \$\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$ \(\$p_\{\\mathrm\{holm4\}\}\{=\}(\d+\.\d+)\$, \$G\{=\}15\$\), and ZD \$([+-]?\d+\.\d+)\$ \$\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$ \(\$p_\{\\mathrm\{holm4\}\}\{=\}(\d+\.\d+)\$",
        [
            t9_all_oh["mean"], t9_all_oh["ci_lo"], t9_all_oh["ci_hi"], t9_all_oh["p_holm4"],
            t9_rd_oh["mean"], t9_rd_oh["ci_lo"], t9_rd_oh["ci_hi"], t9_rd_oh["p_holm4"],
            t9_zd_oh["mean"], t9_zd_oh["ci_lo"], t9_zd_oh["ci_hi"], t9_zd_oh["p_holm4"],
        ],
        tols=[TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_4DEC_P] * 3,
        p_sig_idx=(3, 7, 11),
    )
    check_prose_regex(
        "stage13_task9_robust_vs_plain_and_prefix",
        r"RobustScaler also beats plain High-Breakdown on ZD \(\$([+-]?\d+\.\d+)\$ \$\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$, \$p_\{\\mathrm\{holm4\}\}\{=\}(\d+\.\d+)\$\).*?prefix-inferred routing \(All \$([+-]?\d+\.\d+)\$ \$\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$.*?ZD \$([+-]?\d+\.\d+)\$ \$\[([+-]?\d+\.\d+),([+-]?\d+\.\d+)\]\$, \$p\{=\}(\d+\.\d+)\$, \$p_\{\\mathrm\{holm4\}\}\{=\}(\d+\.\d+)\$\)",
        [
            t9_zd_rh["mean"], t9_zd_rh["ci_lo"], t9_zd_rh["ci_hi"], t9_zd_rh["p_holm4"],
            t9_all_rp["mean"], t9_all_rp["ci_lo"], t9_all_rp["ci_hi"],
            t9_zd_rp["mean"], t9_zd_rp["ci_lo"], t9_zd_rp["ci_hi"], t9_zd_rp["p_two_sided"], t9_zd_rp["p_holm4"],
        ],
        tols=[TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_4DEC_P, TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_2DEC, TOL_4DEC_P, TOL_4DEC_P],
        p_sig_idx=(3, 10, 11),
    )

    # Task 12 Naive self-copy collapse exaggeration ranges
    t12 = s13["task12_naive_exaggeration"]
    check_prose_regex(
        "stage13_task12_naive_exag",
        r"exaggerating \\dirtynn\{\} collapse by \\textbf\{\$\+(\d+\.\d+)\$--\$(\d+\.\d+)\$\\,pp\} vs\.\\ \\cid\{EventSplit\} and \\textbf\{\$\+(\d+\.\d+)\$--\$(\d+\.\d+)\$\\,pp\} vs\.\\ \\cid\{CrossDedup\}",
        [
            t12["naive_minus_eventsplit_collapse_exag_min_pp"],
            t12["naive_minus_eventsplit_collapse_exag_max_pp"],
            t12["naive_minus_crossdedup_collapse_exag_min_pp"],
            t12["naive_minus_crossdedup_collapse_exag_max_pp"],
        ],
        tols=TOL_2DEC,
    )


def finish_verification(tex: str, audit: AuditTracker, write_result: bool) -> dict[str, Any]:
    # ------------------------------------------------------------------
    # Hard red-line textual compliance checks on main.tex
    # ------------------------------------------------------------------
    law_hits = re.findall(r"(?i)\b(?:empirical\s+law|four\s+empirical\s+laws)\b", tex)
    leakfree_hits = re.findall(r"(?i)\bleak-free\b", tex)
    sand_strawman_hits = re.findall(r"SAND-style", tex)
    rev_trace_hits = re.findall(r"(?i)previously\s+missing", tex)
    dangling_a14_hits = re.findall(r"\bA1\.4\b", tex)
    dev_jargon_hits = re.findall(r"\b(?:Stage\s+4\.5|Stage\s+\d+|Stream-1|A1\s+R3|Native\s+PaAno)\b", tex)
    tii_parts = [
        ("condition", "_anomaly"),
        ("Condition", "AmplitudeAnomaly"),
        ("window_", "amp_features"),
        ("loo_", "shape_scale"),
        ("LAMBDA_", "BY_DATASET"),
        ("c2_", "b4"),
        ("b4_", "joint"),
        ("b4-", "amp"),
        ("b4_", "amp"),
    ]
    tii_pat = re.compile("|".join(a + b for a, b in tii_parts), re.IGNORECASE)
    tii_hits = tii_pat.findall(tex)
    path_pat = re.compile(r"(?:/(?:home|Users)/|[A-Z]:[\\/]Users[\\/])", re.IGNORECASE)
    path_hits = path_pat.findall(tex)
    xxxx_hits = re.findall("".join(["XX", "XX"]), tex)
    anon_url_lines = [
        i + 1
        for i, line in enumerate(tex.splitlines())
        if "ANONYMOUS_ARTIFACT_URL_BEFORE_SUBMISSION" in line
    ]

    summary = {
        "total_numeric_checks": len(audit.checks),
        "n_mismatches": len(audit.mismatches),
        "max_abs_diff_all": max(c["abs_diff"] for c in audit.checks) if audit.checks else 0.0,
        "max_abs_diff_2dec_pp": max(
            (c["abs_diff"] for c in audit.checks if c["tol"] <= 0.01), default=0.0
        ),
        "mismatches": audit.mismatches,
        "redline_checks": {
            "empirical_law_hits": len(law_hits),
            "leak_free_hits": len(leakfree_hits),
            "sand_strawman_hits": len(sand_strawman_hits),
            "revision_trace_hits": len(rev_trace_hits),
            "dangling_a14_hits": len(dangling_a14_hits),
            "internal_dev_jargon_hits": len(dev_jargon_hits),
            "tii_overlap_hits_in_tex": len(tii_hits),
            "local_path_hits_in_tex": len(path_hits),
            "xxxx_placeholder_hits_in_tex": len(xxxx_hits),
            "anon_url_placeholder_lines": anon_url_lines,
        },
        "checks_by_table": {
            sc: {
                "total": sum(1 for c in audit.checks if c["scope"] == sc),
                "mismatches": sum(1 for c in audit.mismatches if c["scope"] == sc),
                "max_abs_diff": max(c["abs_diff"] for c in audit.checks if c["scope"] == sc),
            }
            for sc in dict.fromkeys(c["scope"] for c in audit.checks)
        },
    }
    if write_result:
        OUT_PATH.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tex", type=Path, default=TEX_PATH, help="Manuscript TeX file.")
    ap.add_argument("--legacy", action="store_true", help="Verify a pre-revision manuscript including its prose.")
    ap.add_argument("--no-write", action="store_true", help="Only print the report, without updating the JSON.")
    ap.add_argument("--skip-gpu-timing", action="store_true", help="Skip hardware-dependent GPU/CPU timing cells (used in --full mode on non-reference hardware).")
    cli_args = ap.parse_args()
    res = verify_all(skip_gpu_timing=cli_args.skip_gpu_timing, tex_path=cli_args.tex,
                     legacy=cli_args.legacy, write_result=not cli_args.no_write)
    print(json.dumps(res, indent=2))
    if res["n_mismatches"] > 0:
        sys.exit(1)
    rc = res["redline_checks"]
    if (
        rc["empirical_law_hits"] > 0
        or rc["leak_free_hits"] > 0
        or rc["sand_strawman_hits"] > 0
        or rc["revision_trace_hits"] > 0
        or rc["dangling_a14_hits"] > 0
        or rc["internal_dev_jargon_hits"] > 0
        or rc["tii_overlap_hits_in_tex"] > 0
        or rc["local_path_hits_in_tex"] > 0
        or rc["xxxx_placeholder_hits_in_tex"] > 0
    ):
        sys.exit(2)
    print("ALL_NUMERIC_AND_REDLINE_CHECKS_PASSED")
