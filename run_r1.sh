#!/usr/bin/env bash
# Master reproduction pipeline (inputs known at forecast issuance + full-input upper-bound reference).
# Usage:
#   Full reproduction (~6 hours on 16-core server, N_JOBS=12):   bash run_r1.sh run04
#   Quick end-to-end smoke test (5 stores, a few minutes):       SMOKE=1 N_JOBS=8 bash run_r1.sh smoke
#
# Primary results use exclusively inputs known at forecast issuance (INPUT_VARIANT=known, 23 Set-B inputs).
# Steps e19 and e21 compare against the target-week external upper-bound pipeline (INPUT_VARIANT=full, 37 inputs)
# stored under results/$ALT_REF_RUN. If results/$ALT_REF_RUN is not yet present, this script automatically builds
# the minimal full-input reference artefacts (e00, e01, e02, e03, e06, e11 with INPUT_VARIANT=full) first.
# Set RESUME=1 to skip steps whose manifest already records status="ok".
set -euo pipefail
cd "$(dirname "$0")"
export RUN_ID="${1:-${RUN_ID:-run04}}"
if [ -z "${ALT_REF_RUN:-}" ]; then
  if [ "${SMOKE:-0}" = "1" ]; then
    export ALT_REF_RUN="${RUN_ID}_full_ref"
  else
    export ALT_REF_RUN="run02"
  fi
fi
export INPUT_VARIANT=known
export REF_RUN="$RUN_ID"
export N_JOBS="${N_JOBS:-12}"
export OMP_NUM_THREADS=$N_JOBS MKL_NUM_THREADS=$N_JOBS OPENBLAS_NUM_THREADS=$N_JOBS
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
PY="${PYTHON:-python}"
R="results/$RUN_ID"
mkdir -p "$R/logs" "$R/audit"
LOG="$R/logs/run_r1.log"
date '+%F %T' > "$R/logs/started.txt"
{ echo "host: $(hostname)"; echo "nproc: $(nproc)"; (lscpu 2>/dev/null | grep -E 'Model name|^CPU\(s\)' || true); echo "N_JOBS=$N_JOBS SMOKE=${SMOKE:-0} INPUT_VARIANT=$INPUT_VARIANT RUN_ID=$RUN_ID ALT_REF_RUN=$ALT_REF_RUN"; $PY --version; } > "$R/audit/local_run.txt" 2>&1
$PY -m pip freeze > "$R/audit/pip-freeze.txt" 2>/dev/null || true

# Bootstrap the INPUT_VARIANT=full reference run if not already present (required by e19 and e21)
if [ ! -f "results/$ALT_REF_RUN/predictions/decision_review_rows.parquet" ] || [ ! -f "results/$ALT_REF_RUN/tables/rolling_origin_metrics.csv" ]; then
  echo "=== $(date '+%F %T') Bootstrapping full-input reference ($ALT_REF_RUN, INPUT_VARIANT=full) for e19/e21 ===" | tee -a "$LOG"
  for rs in e00_build_data e01_baselines e02_benchmark_tuning e03_rolling_origin e06_shap_global e11_decision_review; do
    if [ "${RESUME:-0}" = "1" ] && grep -q '"status": "ok"' "results/$ALT_REF_RUN/manifests/$rs.json" 2>/dev/null; then
      echo "=== $(date '+%F %T') SKIP full-ref $rs (manifest ok)" | tee -a "$LOG"; continue
    fi
    echo "=== $(date '+%F %T') START full-ref $rs" | tee -a "$LOG"
    RUN_ID="$ALT_REF_RUN" INPUT_VARIANT=full $PY "$rs.py" 2>&1 | tee -a "$LOG"
    echo "=== $(date '+%F %T') END full-ref $rs" | tee -a "$LOG"
  done
fi

for s in e00_build_data e01_baselines e02_benchmark_tuning e03_rolling_origin e04_stats_bootstrap e05_segment_errors \
         e06_shap_global e07_shap_local e08_fidelity e09_stability e10_plausibility e11_decision_review e12_ablation \
         e14_weekly_review e15_review_sensitivity e17_encoding e18_fixed_hparam_ablation \
         e19_input_variants e20_review_consequence e21_queue_overlap e22_shap_variants e23_protocol_facts; do
  if [ "${RESUME:-0}" = "1" ] && grep -q '"status": "ok"' "$R/manifests/$s.json" 2>/dev/null; then
    echo "=== $(date '+%F %T') SKIP $s (manifest ok)" | tee -a "$LOG"; continue
  fi
  echo "=== $(date '+%F %T') START $s" | tee -a "$LOG"
  $PY "$s.py" 2>&1 | tee -a "$LOG"
  echo "=== $(date '+%F %T') END $s" | tee -a "$LOG"
done

echo "=== $(date '+%F %T') START make_paper_figures_r1 & make_paper_figures_r1_extra" | tee -a "$LOG"
$PY make_paper_figures_r1.py 2>&1 | tee -a "$LOG" || echo "WARNING: make_paper_figures_r1 failed" | tee -a "$LOG"
$PY make_paper_figures_r1_extra.py 2>&1 | tee -a "$LOG" || echo "WARNING: make_paper_figures_r1_extra failed" | tee -a "$LOG"
if [ "${SMOKE:-0}" != "1" ]; then
  echo "=== $(date '+%F %T') START make_tables_paper_r1" | tee -a "$LOG"
  $PY make_tables_paper_r1.py 2>&1 | tee -a "$LOG" || echo "WARNING: make_tables_paper_r1 failed" | tee -a "$LOG"
fi
echo "=== $(date '+%F %T') START check_r1" | tee -a "$LOG"
$PY check_r1.py 2>&1 | tee -a "$LOG"
date '+%F %T' > "$R/logs/finished.txt"
echo "ALL DONE -> $R"
