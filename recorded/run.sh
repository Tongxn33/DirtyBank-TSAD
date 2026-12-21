#!/usr/bin/env bash
# Run with Bash on Linux. Writes only into WORK. No network or installation commands.
set -euo pipefail
cd "$(dirname "$0")"
top="$PWD"
mode=${1:-verify}
case "$mode" in verify|raw) ;; *) echo 'Usage: bash run.sh verify|raw' >&2;exit 2 ;; esac
if [[ -z "${WORK:-}" ]];then WORK=$(mktemp -d "${TMPDIR:-/tmp}/dirtybank.XXXXXXXX");fi
mkdir -p "$WORK"
WORK=$(realpath "$WORK")
echo "Working directory $WORK"
test "$WORK" != "$top"
export DIRTYBANK_BASE="$WORK/DirtyBank-TSAD"
export EXP_ROOT="$WORK/recomputed"
export EXP_SCRATCH="$WORK/scratch"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$top/src:$DIRTYBANK_BASE/src"
export PY2=${PY2:-python3}
export PY1=${PY1:-python3}
if [[ -n "${PYTHONOPTIMIZE:-}" ]];then echo 'Turn off PYTHONOPTIMIZE. Checks require Python assertions.' >&2;exit 2;fi
sha256sum --quiet -c SHA256SUMS
if [[ ! -e "$WORK/.inputs" ]];then
  tar -xzf inputs/DirtyBank-TSAD-V1.tar.gz -C "$WORK"
  touch "$WORK/.inputs"
fi
mkdir -p "$EXP_SCRATCH" "$EXP_ROOT"
if [[ -e "$WORK/.mode" && "$(cat "$WORK/.mode")" != "$mode" ]];then echo 'Use separate WORK directories for raw and verify.' >&2;exit 2;fi
echo "$mode" > "$WORK/.mode"
if [[ "$mode" == verify ]];then
  "$PY2" -B src/review_verify.py
  exit 0
fi
: "${TSBAD_DATA_DIR:?point to the original TSB-AD series}"
: "${TSBAD_UPSTREAM_DIR:?point to the upstream TSB-AD checkout}"
: "${PAANO_SRC_DIR:?point to the upstream PaAno source}"
: "${CHRONOS2_DIR:?point to the local Chronos-2 snapshot}"
export TSBAD_DATA_DIR TSBAD_UPSTREAM_DIR PAANO_SRC_DIR CHRONOS2_DIR
log="$WORK/raw.log"
exec > >(tee -a "$log") 2>&1
trap 'echo "Failed at line $LINENO. Completed run records are preserved." >&2' ERR
echo "Starting or resuming $(date -u)"
g++ -O3 -std=c++17 -fPIC -shared src/review_vus.cpp -o "$EXP_SCRATCH/libreview_vus.so"
"$PY2" -B src/review_data.py
"$PY2" -B src/review_boundaries.py
"$PY2" -B src/review_manifest.py
"$PY2" -B src/review_extra.py init
if [[ -n "${FIT_DIR:-}" ]];then
  # Use an empty staging area or resume an existing checkpoint replay.
  (cd "$FIT_DIR" && sha256sum -c SHA256SUMS)
  for sd in 2027 2028 2029;do tar -xf "$FIT_DIR/R1-$sd.tar" -C "$EXP_SCRATCH";done
  "$PY2" -B src/review_verify.py fits
else
  "$PY1" -B src/review_stage.py R1
fi
"$PY2" -B src/review_graph.py R2
"$PY2" -B src/review_A.py R1,R2,R3
"$PY2" -B src/review_metrics.py "${METRIC_JOBS:-3}" once
"$PY2" -B src/review_metrics.py test
"$PY2" -B src/review_stats_A.py
"$PY2" -B src/review_agreement.py
"$PY2" -B src/review_B.py R1,R2,R3
"$PY2" -B src/review_stats_B.py exposure
"$PY2" -B src/review_stats_B.py
for t in R1 R2 R3;do "$PY2" -B src/review_extra.py "$t";done
"$PY2" -B src/review_integrity.py
"$PY2" -B src/review_pool_stats.py
"$PY2" -B src/review_trace.py
"$PY2" -B src/review_pairs.py
"$PY2" -B src/review_factor.py
"$PY2" -B src/review_factor_stats.py
"$PY2" -B src/review_overview.py
"$PY2" -B src/review_v1_sensitivity.py
"$PY2" -B src/review_validate_gpu.py
"$PY2" -B src/review_pool_audit.py
"$PY2" -B src/review_r3_audit.py
"$PY1" -B src/review_r3_audit.py
"$PY2" -B src/review_outlier.py
"$PY2" -B src/review_r1_audit.py
"$PY1" -B src/review_r1_audit.py
echo "Completed at $(date -u). Measurements in $EXP_ROOT/results/revision2."
