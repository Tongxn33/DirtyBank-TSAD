#!/usr/bin/env bash
# See README.md for external paths, cache reuse and independent reruns.
# --quick (default) checks saved trials and recomputes summaries offline.
# --full launches the original pipeline and additional raw experiments first.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TSFM_PYTHON_BIN="${TSFM_PYTHON_BIN:-${PYTHON_BIN}}"
MODE="quick"
GPUS="0"
EVAL_PROCS=4

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick) MODE="quick"; shift ;;
    --full) MODE="full"; shift ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --eval-procs) EVAL_PROCS="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

PRIMARY_GPU="${GPUS%%,*}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONOPTIMIZE=0
VERIFY_ARGS=()
if [[ "${MODE}" == "quick" ]]; then
  if [[ ! -d "${SCRIPT_DIR}/results/stage4_closure/exp_A1_leakage/runs" ]]; then
    echo "This entry point belongs to the bundled historical input. For the paper run bash run.sh verify in DirtyBank-TSAD-V1.tar.gz from https://github.com/Tongxn33/DirtyBank-TSAD/releases/tag/V1 (see README.md)." >&2
    exit 2
  fi
  export CUDA_VISIBLE_DEVICES=""
  unset TSBAD_UPSTREAM_DIR TSBAD_DATA_DIR CHRONOS2_DIR PAANO_SRC_DIR RAW_STAGING_DIR
else
  TSFM_PYTHON_BIN="$(command -v "${TSFM_PYTHON_BIN}")"
  export TSFM_PYTHON_BIN
  # Older workers take logical GPU numbers. New workers see only cuda:0.
  if [[ ! "${GPUS}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "Expected --gpus to be a comma-separated list of logical device numbers." >&2
    exit 2
  fi
  REVISION_GPU="${PRIMARY_GPU}"
  if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    IFS=, read -r -a VISIBLE <<< "${CUDA_VISIBLE_DEVICES}"
    REVISION_GPU="${VISIBLE[10#${PRIMARY_GPU}]:-}"
    if [[ -z "${REVISION_GPU}" || "${REVISION_GPU}" == "-1" ]]; then
      echo "Primary GPU is outside CUDA_VISIBLE_DEVICES." >&2
      exit 2
    fi
  fi
  VERIFY_ARGS=(--skip-gpu-timing)
fi
echo "=== Dirty-Bank TSAD Benchmark Reproduction (mode=${MODE}, python=${PYTHON_BIN}) ==="

# Compile in memory so syntax checks do not leave machine-specific .pyc files.
"${PYTHON_BIN}" - "${SCRIPT_DIR}/src" <<'PY_CHECK'
from pathlib import Path
import sys
for source in sorted(Path(sys.argv[1]).glob("*.py")):
    compile(source.read_bytes(), str(source), "exec")
PY_CHECK

"${PYTHON_BIN}" "${SCRIPT_DIR}/src/test_revision_controls.py"

if [[ "${MODE}" == "full" ]]; then
  for VAR in TSBAD_UPSTREAM_DIR TSBAD_DATA_DIR PAANO_SRC_DIR CHRONOS2_DIR; do
    if [[ -z "${!VAR:-}" ]]; then
      echo "ERROR: --full mode requires ${VAR} to be set (see README.md)."
      exit 1
    fi
    if [[ ! -e "${!VAR}" ]]; then
      echo "ERROR: ${VAR}='${!VAR}' does not exist."
      exit 1
    fi
  done
  "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/check_compiler.py"
  if [[ -z "${RAW_STAGING_DIR:-}" ]]; then
    echo "NOTE: RAW_STAGING_DIR not set; generating R1/R2 Protocol A base tables from scratch via src/run_protoA_r1_r2_base.py."
  fi

  mkdir -p "${SCRIPT_DIR}/results"
  echo "[1/8] Checking CLEAN_MANIFEST.json (src/build_clean_manifest.py) and running 10-series VUS-PR equivalence unit test (< 1e-12)..."
  if [[ ! -f "${SCRIPT_DIR}/data/CLEAN_MANIFEST.json" ]]; then
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/build_clean_manifest.py"
  fi
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/test_vus_fast_equivalence.py"

  echo "[2/8] Running Protocol A (R1/R2 base + R3 + 4-Scaler Study + Classic DB Anchors + Missing Cells & IQR)..."
  if [[ -n "${RAW_STAGING_DIR:-}" ]]; then
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/task1_clean_r1_r2.py"
  else
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/run_protoA_r1_r2_base.py" --backbone r1 --gpu "${PRIMARY_GPU}" --eval-procs "${EVAL_PROCS}"
    "${TSFM_PYTHON_BIN}" "${SCRIPT_DIR}/src/run_protoA_r1_r2_base.py" --backbone r2 --gpu "${PRIMARY_GPU}" --eval-procs "${EVAL_PROCS}"
  fi
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/task3_r3_protoA_and_scalers.py" --mode launch --gpus "${GPUS}" --eval-procs "${EVAL_PROCS}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/rebuild_calibrated_protoA_and_scalers.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/vldb_task2_db_anchors.py" --mode launch --gpus "${GPUS}" --eval-procs "${EVAL_PROCS}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/rebuild_phase1_clean_summary.py"
  for S1_TASK in r1 r3; do
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/phase2_stream1_protoA_gaps_and_iqr.py" --mode launch --task "${S1_TASK}" --gpus "${GPUS}" --eval-procs "${EVAL_PROCS}"
  done
  "${TSFM_PYTHON_BIN}" "${SCRIPT_DIR}/src/phase2_stream1_protoA_gaps_and_iqr.py" --mode launch --task r2 --gpus "${GPUS}" --eval-procs "${EVAL_PROCS}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/phase2_stream1_protoA_gaps_and_iqr.py" --mode summarize

  echo "[3/8] Running 3-seed Disjoint-Donor Protocol B (R1/R3 + R2 Chronos-2 + SHA-256 Dedup)..."
  for PROTO in cross_series event_split; do
    for BB in r1_paano r3_raw; do
      "${PYTHON_BIN}" "${SCRIPT_DIR}/src/run_leakfree_protoB.py" \
        --mode launch --protocol "${PROTO}" --backbone "${BB}" \
        --splits U_Eva,M_Eva --seeds 2027,2028,2029 \
        --gpus "${GPUS}" --eval-procs "${EVAL_PROCS}"
    done
  done
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/summarize_leakfree_protoB.py"
  "${TSFM_PYTHON_BIN}" "${SCRIPT_DIR}/src/phase2_stream2_r2_chronos2_protoB.py" --mode launch --gpus "${GPUS}" --eval-procs "${EVAL_PROCS}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/phase2_stream2_r2_chronos2_protoB.py" --mode summarize

  echo "[4/8] Running Same-Feature DB Anchors, 1000x Stress Tests, Phase 2 Consolidation, and Pre-Stage 3 Closure..."
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/phase2_stream3_task22_audits.py" --subtask all --gpu "${PRIMARY_GPU}" --eval-procs "${EVAL_PROCS}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/phase2_stream4_task23_systems_faiss.py" --gpu "${PRIMARY_GPU}" --tsfm-py "${TSFM_PYTHON_BIN}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/phase2_consolidate_summary.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/phase2_pre_stage3_closure.py" --gpu "${PRIMARY_GPU}" --tsfm-py "${TSFM_PYTHON_BIN}"

  echo "[5/8] Running Stage 4 Experiment A1 (Locked Suffix and Partial Subsequence Similarity)..."
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_exp_A1_leakage_isolation.py" --mode near_dup --gpu "${PRIMARY_GPU}"
  for BB in r1_paano r3_raw; do
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_exp_A1_leakage_isolation.py" --mode worker --backbone "${BB}" --split all --gpu "${PRIMARY_GPU}" --eval-procs "${EVAL_PROCS}"
  done
  "${TSFM_PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_exp_A1_leakage_isolation.py" --mode worker --backbone r2_chronos2 --split all --gpu "${PRIMARY_GPU}" --eval-procs "${EVAL_PROCS}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_exp_A1_leakage_isolation.py" --mode summarize

  echo "[6/8] Running Stage 4 Experiments A2 (Steady-Clock GPU + Real High-Dim FAISS + GEMM 3b-Approx) & A3 (Clean Anchors + R1/R3 IQR)..."
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_exp_A2_systems_faiss.py" --gpu "${PRIMARY_GPU}" --tsfm-py "${TSFM_PYTHON_BIN}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_exp_A3_anchors_and_iqr.py" --mode same_feature --gpu "${PRIMARY_GPU}" --eval-procs "${EVAL_PROCS}"
  for PROTO in event_split cross_series; do
    for BB in r1_paano r3_raw; do
      "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_exp_A3_anchors_and_iqr.py" --mode protoB_iqr --protocol "${PROTO}" --backbone "${BB}" --split all --gpu "${PRIMARY_GPU}" --eval-procs "${EVAL_PROCS}"
    done
  done
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_exp_A3_anchors_and_iqr.py" --mode summarize

  echo "[7/8] Running Stage 4 Experiment A4, Part B + Stage 4.5 Closure Patch (Table 9/Fig. 5/R3-M 2x2), Stage 7 Full R2-U s=1 & 3b-std Grid, and Stage 8-10 Audits..."
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_exp_A4_ablation_suite.py" --task all --gpu "${PRIMARY_GPU}" --tsfm-py "${TSFM_PYTHON_BIN}" --eval-procs "${EVAL_PROCS}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_partB_aggregations.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_consolidate_report.py"
  for S45_TASK in a1_es a1_cs a2 merge; do
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage45_closure_patch.py" --task "${S45_TASK}" --gpu "${PRIMARY_GPU}" --eval-procs "${EVAL_PROCS}"
  done
  "${TSFM_PYTHON_BIN}" "${SCRIPT_DIR}/src/stage7_r2u_s1_and_3bstd_grid.py" --task a1_shard --gpu "${PRIMARY_GPU}" --shard-id 0 --n-shards 1 --eval-procs "${EVAL_PROCS}"
  for P7 in R1_PaAno R3_RawRobust; do
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage7_r2u_s1_and_3bstd_grid.py" --task a2_sens --paradigm "${P7}" --gpu "${PRIMARY_GPU}"
  done
  "${TSFM_PYTHON_BIN}" "${SCRIPT_DIR}/src/stage7_r2u_s1_and_3bstd_grid.py" --task a2_sens --paradigm R2_Chronos2 --gpu "${PRIMARY_GPU}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage7_r2u_s1_and_3bstd_grid.py" --task summarize
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage8_final_stats.py" --gpu "${PRIMARY_GPU}" --eval-procs "${EVAL_PROCS}"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage9_table5_cis.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage10_codex_closure_audits.py"
  # This audit uses cuda:0 internally. Keep the original mask for the Task 8 workers.
  CUDA_VISIBLE_DEVICES="${REVISION_GPU}" \
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage13_scientific_enhancements.py"
  for T8_BB in r1_paano r3_raw; do
    for T8_SP in U_Eva M_Eva; do
      "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage13_task8_m3_grid_alignment.py" --mode worker --backbone "${T8_BB}" --split "${T8_SP}" --gpu "${PRIMARY_GPU}" --shard-id 0 --n-shards 1 --eval-procs "${EVAL_PROCS}"
    done
  done
  for T8_SP in U_Eva M_Eva; do
    "${TSFM_PYTHON_BIN}" "${SCRIPT_DIR}/src/stage13_task8_m3_grid_alignment.py" --mode worker --backbone r2_chronos2 --split "${T8_SP}" --gpu "${PRIMARY_GPU}" --shard-id 0 --n-shards 1 --eval-procs "${EVAL_PROCS}"
  done
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage13_task8_m3_grid_alignment.py" --mode summarize
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_consolidate_report.py"

  echo "[8/8] Running additional paired controls, indexing and build-time measurements..."
  (
    export CUDA_VISIBLE_DEVICES="${REVISION_GPU}"
    CPU_ARGS=()
    if [[ -n "${TIMING_CPU:-}" ]]; then
      CPU_ARGS=(--cpu "${TIMING_CPU}")
    fi
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/revision_locked_clipping.py"
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/revision_scaler_joint.py" --prepare --score --device cuda:0
    for TASK in placement queries spikes; do
      "${PYTHON_BIN}" "${SCRIPT_DIR}/src/revision_mechanisms.py" --run "${TASK}" --device cuda:0
    done
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/revision_spike_exposure.py"
    "${TSFM_PYTHON_BIN}" "${SCRIPT_DIR}/src/revision_stride.py" --mode raw
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/revision_dirty.py" --build-cohort
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/revision_dirty.py"
    # Run serially. The ANN driver also invokes revision_cpu on its own temporary bank.
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/revision_ann.py" --run --tsfm-py "${TSFM_PYTHON_BIN}" "${CPU_ARGS[@]}"
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/revision_timing.py" --run "${CPU_ARGS[@]}"
    "${PYTHON_BIN}" "${SCRIPT_DIR}/src/revision_lof.py" --run "${CPU_ARGS[@]}"
  )
else
  echo "[quick] Rebuilding unified 10,000-resample aggregations, Protocol B CIs, scientific audits, M3 grid summary, & consolidated reports from bundled per-file CSV/JSONs (updates results/ in place)..."
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_partB_aggregations.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage7_r2u_s1_and_3bstd_grid.py" --task summarize
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage8_final_stats.py" --skip-gpu
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage9_table5_cis.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage10_codex_closure_audits.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage13_scientific_enhancements.py" --skip-raw
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage13_task8_m3_grid_alignment.py" --mode summarize
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/stage4_consolidate_report.py"
fi

echo "Rebuilding source, donor, encoder, scaler and stride comparisons..."
for MODULE in revision_a revision_b revision_locked revision_scaler revision_scaler_joint \
              revision_dirty_stats revision_mech_stats revision_stride; do
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/${MODULE}.py"
done
echo "Checking saved index and timing trials..."
for MODULE in revision_ann revision_cpu revision_timing revision_lof; do
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/${MODULE}.py"
done

echo "Auditing the common-suffix assignments and exposures..."
if [[ "${MODE}" == "full" ]]; then
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/evidence_injections.py" --rebuild
else
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/evidence_injections.py" --check
fi
echo "Rebuilding paired inference, query and placement panels, and cohort sensitivities..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/src/evidence_contrasts.py"
"${PYTHON_BIN}" "${SCRIPT_DIR}/src/evidence_cohorts.py"

echo "Checking score batches, bank exposure, paired margins and point AP..."
for MODULE in final_batch final_exposure final_paired final_diagnostics; do
  "${PYTHON_BIN}" "${SCRIPT_DIR}/src/${MODULE}.py"
done

echo "Recomputing within-export comparisons and V6 workload diagnostics..."
if [[ "$MODE" == "full" ]]; then
  "$PYTHON_BIN" "$SCRIPT_DIR/src/v6_controls.py" --raw
  "$PYTHON_BIN" "$SCRIPT_DIR/src/v6_neighbors.py" --raw
  "$PYTHON_BIN" "$SCRIPT_DIR/src/v6_extra_prefix.py" --score
  "$PYTHON_BIN" "$SCRIPT_DIR/src/v6_reuse.py" --run --workers 8 --force
  "$PYTHON_BIN" "$SCRIPT_DIR/src/v6_reuse_summary.py"
else
  "$PYTHON_BIN" "$SCRIPT_DIR/src/v6_controls.py"
  "$PYTHON_BIN" "$SCRIPT_DIR/src/v6_neighbors.py"
  "$PYTHON_BIN" "$SCRIPT_DIR/src/v6_extra_prefix.py"
  "$PYTHON_BIN" "$SCRIPT_DIR/src/v6_reuse_summary.py" --check
fi
"$PYTHON_BIN" "$SCRIPT_DIR/src/v6_extra_event.py"
"$PYTHON_BIN" "$SCRIPT_DIR/src/v6_batch.py"

echo "Checking the paired example and all 18 AP contrasts in Figure 1..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/src/paired_figure/check_inputs.py" --check

echo "Rendering comparison plots in the earlier style and checking the manuscript..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/src/phase3_regenerate_paper_figures.py"
"${PYTHON_BIN}" "${SCRIPT_DIR}/src/phase3_verify_manuscript.py" "${VERIFY_ARGS[@]}"
"${PYTHON_BIN}" "${SCRIPT_DIR}/src/revision_verify.py" "${VERIFY_ARGS[@]}"

"$PYTHON_BIN" "$SCRIPT_DIR/src/v6_verify.py"
echo "=== REPRODUCTION COMPLETE ==="
echo "Base report     ${SCRIPT_DIR}/results/stage4_closure/STAGE4_EXPERIMENTS_REPORT.md"
echo "Paired analyses ${SCRIPT_DIR}/results/revision/"
echo "Evidence tables ${SCRIPT_DIR}/results/evidence/"
echo "Sensitivity tables ${SCRIPT_DIR}/results/final/"
echo "Comparison plots ${SCRIPT_DIR}/paper_vldb2027/VLDB-Template-main/figures/"
echo "Paper assets     ${SCRIPT_DIR}/paper_vldb2027/VLDB-Template-main/figures/approved_v1/ (preserved)"
