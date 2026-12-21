#!/usr/bin/env bash
# Recreate the paired summaries in a separate workspace. No downloads.
set -euo pipefail
cd "$(dirname "$0")"
top="$PWD"
if [[ ! -f recorded/inputs/DirtyBank-TSAD-V1.tar.gz || ! -f SHA256SUMS ]]; then
    echo 'Full replay requires DirtyBank-TSAD-V1.tar.gz from https://github.com/Tongxn33/DirtyBank-TSAD/releases/tag/V1' >&2
    echo 'For the checkout or analysis ZIP, run python3 scripts/check_paired.py' >&2
    exit 2
fi
mode=${1:-verify}
case "$mode" in verify|raw|figure) ;; *) echo 'Usage: bash run.sh verify|raw|figure' >&2; exit 2 ;; esac
if [[ -n "${PYTHONOPTIMIZE:-}" ]]; then echo "Turn off PYTHONOPTIMIZE for verification" >&2; exit 2; fi
if [[ -z "${WORK:-}" ]]; then WORK=$(mktemp -d "${TMPDIR:-/tmp}/dirtybank-check.XXXXXXXX");fi
mkdir -p "$WORK"
WORK=$(realpath "$WORK")
case "$WORK/" in "$top/"*) echo 'Select a work directory outside the package' >&2;exit 2;; esac
echo "Workspace $WORK"
export PY2=${PY2:-python3}
export PY1=${PY1:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export MPLBACKEND=Agg MPLCONFIGDIR="$WORK/mpl"
sha256sum --quiet -c SHA256SUMS
export DIRTYBANK_BASE="$WORK/core/DirtyBank-TSAD"
export PRIOR_ROOT="$top/recorded"
export PYTHONPATH="$top/src:$top/recorded/src:$DIRTYBANK_BASE/src"
export OUT_TABLES="$WORK/tables"
export EXP_ROOT="$WORK/core/recomputed" EXP_SCRATCH="$WORK/core/scratch" WORK_M1="$WORK"
if [[ "$mode" == figure ]];then
    : "${PVLDB_FONT_DIR:?Provide a local directory with Times New Roman, Arial and Cambria Math}"
    mkdir -p "$WORK/figure-inputs"
    tar -xzf recorded/inputs/DirtyBank-TSAD-V1.tar.gz -C "$WORK/figure-inputs"
    export PYTHONPATH="$top/src:$WORK/figure-inputs/DirtyBank-TSAD/src"
    "$PY2" -B src/draw_primary.py "$WORK/figure"
    exit 0
fi
WORK="$WORK/core" bash recorded/run.sh "$mode"
if [[ "$mode" == raw ]];then
    export PRIOR_ROOT="$EXP_ROOT"
    export DIRECTORY_PAIR="$WORK/paired" DIRECTORY_M1="$WORK/m1"
    mkdir -p "$DIRECTORY_PAIR" "$DIRECTORY_M1"
    "$PY2" -B src/complete_pair.py R1,R2,R3
    "$PY2" -B src/m1_score.py
else
    export DIRECTORY_PAIR="$top/results/paired" DIRECTORY_M1="$top/results/m1"
fi
"$PY2" -B src/primary.py
"$PY2" -B src/analyze_m1.py
"$PY2" -B src/analyze_paired.py
if [[ "$mode" == verify ]];then
    "$PY2" -B src/check_results.py
fi
echo "Completed $mode. Outputs in $OUT_TABLES"
