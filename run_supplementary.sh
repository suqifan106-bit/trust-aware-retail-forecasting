#!/usr/bin/env bash
# Supplementary experiments (E14-E18). Run after run_all.sh. Usage: bash run_supplementary.sh [RUN_ID]
# Needs the reference run under results/$REF_RUN (tables + decision_review_rows + calibration predictions).
set -euo pipefail
cd "$(dirname "$0")"
export RUN_ID="${1:-${RUN_ID:-supplementary}}"
export REF_RUN="${REF_RUN:-main}"
export N_JOBS="${N_JOBS:-24}"
# keep BLAS / OpenMP threads inside the CPU budget (<= 80 % of 32 threads)
export OMP_NUM_THREADS=$N_JOBS MKL_NUM_THREADS=$N_JOBS OPENBLAS_NUM_THREADS=$N_JOBS
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
mkdir -p "results/$RUN_ID/logs"
LOG="results/$RUN_ID/logs/run_supplementary.log"
for s in e14_weekly_review e15_review_sensitivity e16_availability e17_encoding e18_fixed_hparam_ablation; do
  echo "=== $(date '+%F %T') START $s" | tee -a "$LOG"
  python "$s.py" 2>&1 | tee -a "$LOG"
  echo "=== $(date '+%F %T') END $s" | tee -a "$LOG"
done
python check_supplementary.py 2>&1 | tee -a "$LOG"
echo "ALL DONE -> results/$RUN_ID"
