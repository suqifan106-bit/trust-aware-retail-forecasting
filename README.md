# Trust-Aware Explainable Retail Sales Forecasting

Reproducibility code and pre-computed summary tables for the paper:

> **Auditing Explanations and Review Signals in Retail Sales Forecasting: A Rolling-Origin Empirical Evaluation**  
> Qifan Su, Siti Nurulain Mohd Rum. *Applied Sciences* (MDPI), 2026 (Round-1 revision).

## Primary Configuration (`INPUT_VARIANT=known`) and Upper-Bound Variant

By default (`INPUT_VARIANT=known`), **all primary experiments in this repository use exclusively inputs known when a forecast is issued**:
- **Set A (8 raw variables; 10 model inputs after one-hot encoding store type):** `Store`, `Dept`, `Type`, `Size`, `IsHoliday`, `Year`, `Month`, and `Week`.
- **Set B (21 raw variables; 23 model inputs; primary configuration):** Set A plus nine strictly causal sales-history features (`lag_1`, `lag_2`, `lag_4`, `lag_8`, `lag_52`, `roll_mean_4`, `roll_std_4`, `roll_mean_12`, `lag_1_available`) and four named holiday indicators (`is_superbowl`, `is_laborday`, `is_thanksgiving`, `is_christmas`).
- **Ex-ante input-anomaly trigger (`T4`):** fires when `lag_1` is missing or when any previous-week (`t - 1`) promotional markdown (`MarkDown1`-`MarkDown5`) exceeds its 99th training percentile.

All 26 manuscript tables and 12 empirical data figures are reproduced end-to-end by **`bash run_r1.sh`**.

Setting **`INPUT_VARIANT=full`** switches Set A (19 inputs) and Set B (37 inputs) to the **informational upper-bound configuration ($\mathrm{B}_{\mathrm{tgt}}$)** that retains contemporaneous target-week macroeconomic/weather covariates (`Temperature`, `Fuel_Price`, `CPI`, `Unemployment`) and target-week promotional markdown fields (`MarkDown1`-`MarkDown5` plus five recorded indicators). Scripts `e19_input_variants.py` (Table 11) and `e21_queue_overlap.py` (Table 23) compare `INPUT_VARIANT=known` directly against an `INPUT_VARIANT=full` reference run stored under `results/$ALT_REF_RUN` (default `results/run02`, or `results/<RUN_ID>_full_ref` in smoke mode). If `results/$ALT_REF_RUN` has not yet been generated, `run_r1.sh` automatically runs the required `INPUT_VARIANT=full` prerequisite steps (`e00`, `e01`, `e02`, `e03`, `e06`, `e11`) before executing the `INPUT_VARIANT=known` pipeline.

Pre-computed, paper-rounded CSV files for every table in the revised manuscript are included in [`results/tables_paper/`](results/tables_paper/) (~300 KB; fitted `.joblib` models, `.parquet` predictions, and `.npz` SHAP matrices are omitted from version control).

---

## Repository Layout and Script Inventory

```
.
├── common/                          shared modules
│   ├── config.py                    experiment settings, INPUT_VARIANT switch ('known' default | 'full')
│   ├── data.py                      merge, calendar/holiday flags, leakage-safe lag features, splits, scaling
│   ├── metrics.py                   MAE, RMSE, R2, WMAE (holiday weight 5), SMAPE, per-series & pooled MASE
│   ├── models.py                    model factory and randomized search spaces
│   ├── shap_utils.py                row-chunked parallel path-dependent TreeSHAP and LinearExplainer helpers
│   ├── review.py                    out-of-sample tier calibration, triggers T1-T4, weekly/pooled selection
│   ├── supp.py                      reference-run loaders, 1-week-lagged external inputs, frozen-parameter helpers
│   └── plotting.py                  publication figure style (Times, 8 pt, 5.45 in text width, embedded fonts)
├── results/tables_paper/            pre-computed CSVs and key_numbers.json matching all manuscript tables
├── run_r1.sh                        master reproduction runner (INPUT_VARIANT=known + full-ref bootstrap + checks)
├── check_r1.py                      automated acceptance test suite (131 checks on full run, 121 on smoke run)
├── make_paper_figures_r1.py         generates 10 primary empirical data figures (Figures 3-12)
├── make_paper_figures_r1_extra.py   generates Figure 2 (protocol_timeline) and Figure 13 (review_tradeoff)
├── make_tables_paper_r1.py          formats raw tables/ CSVs into manuscript-rounded results/tables_paper/*.csv
├── requirements.txt                 pinned Python 3.12 package versions
└── data/raw/                        place Kaggle Walmart CSV files here (train.csv, features.csv, stores.csv)
```

| Script | Stage / Role | Refits Models |
|---|---|---|
| `e00_build_data.py` | Build merged dataset, feature dictionary, and descriptive statistics | no |
| `e01_baselines.py` | Naive-1 (last week), 52-week seasonal naive, and training series mean across 4 origins | no |
| `e02_benchmark_tuning.py` | Pre-origin expanding date-block CV (`< 2011-10-07`), engine selection, main-origin benchmark | yes |
| `e03_rolling_origin.py` | Four 13-week rolling-origin tests with frozen configurations + 13-week calibration fits | yes |
| `e04_stats_bootstrap.py` | Paired series-block and week-block bootstrap CIs, Cliff's delta, Holm-adjusted tests, quantiles | no |
| `e05_segment_errors.py` | Conditional WMAE/SMAPE across holiday weeks, store types/sizes, sales quintiles, departments | no |
| `e06_shap_global.py` | Exact path-dependent TreeSHAP for all 154324 test forecasts and 4 calibration windows | no |
| `e07_shap_local.py` | Local SHAP attribution decomposition for error-percentile and largest-error test cases | no |
| `e08_fidelity.py` | Top-$k$ vs. random-$k$ permutation reliance, deletion curves, and **2 x 2 grouped permutation** (global vs. within-series x independent columns vs. joint row permutation) | no |
| `e09_stability.py` | Top-10 Jaccard and Kendall's tau across 30 bootstrap resamples, 10 retraining seeds, 4 origins | yes |
| `e10_plausibility.py` | Domain plausibility against 7 literature demand-driver categories (5 representable in Set B) + sign checks | no |
| `e11_decision_review.py` | Out-of-sample tier calibration, ex-ante triggers T1-T4 (with T4a/T4b clauses), pooled recall curves | no |
| `e12_ablation.py` | Main-origin feature-set and trigger-routing summary tables | yes |
| `e13_thesis_replication.py` | Legacy 80000-row random-split diagnostic script (kept for archival transparency; not used in paper) | yes |
| `e14_weekly_review.py` | Week-by-week quota routing across 52 test weeks, historical-residual baseline, week-block CIs, T2 invariance | no |
| `e15_review_sensitivity.py` | Sensitivity across threshold multipliers $c \in \{2, 3, 4\}$ and 9 pre-specified score weight triples | no |
| `e16_availability.py` | Standalone input-availability variants under single frozen hyperparameters | yes |
| `e17_encoding.py` | Integer vs. one-hot encoding of `Store` and `Dept` identifiers (with retuned one-hot ridge CV) | yes |
| `e18_fixed_hparam_ablation.py` | Grouped feature ablation holding frozen Set-A and Set-B hyperparameters fixed across all 4 feature matrices | yes |
| `e19_input_variants.py` | Crossed input-availability (`Set B`, $\mathrm{B}_{\mathrm{lag}}$, $\mathrm{B}_{\mathrm{tgt}}$) x hyperparameter-provenance (`Set B`-tuned vs. $\mathrm{B}_{\mathrm{tgt}}$-tuned) benchmark across all 4 origins | yes |
| `e20_review_consequence.py` | Tier-relative large-error recall vs. sales-unit consequence metrics (`|e| > 3 * MAE_all`, total `|e|` share, weighted error share, tier mix) on 4-origin and 3-origin selection-independent pools | no |
| `e21_queue_overlap.py` | Row-by-row weekly review queue overlap, large-error label agreement, and trigger Jaccard between `Set B` (`INPUT_VARIANT=known`) and $\mathrm{B}_{\mathrm{tgt}}$ (`INPUT_VARIANT=full`) | no |
| `e22_shap_variants.py` | Path-dependent TreeSHAP vs. interventional TreeSHAP across two independent 100-row training background samples on 1000 main-origin forecasts (with exact subtree decomposition for trees > 30000 nodes) | no |
| `e23_protocol_facts.py` | Exact date boundaries and row counts for CV folds, calibration fits, calibration windows, test windows, and row-for-row verification of `IsHoliday = 1` against the 10 named holiday weeks | no |

---

## Installation and Data

Python 3.12 was used for all experiments (`requirements.txt` pins `numpy 2.5.1`, `pandas 3.0.5`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `lightgbm 4.7.0`, `shap 0.52.0`, `matplotlib 3.11.1`, `joblib 1.6.0`, `pyarrow 25.0.1`).

```bash
conda create -n tarf python=3.12 -y && conda activate tarf
python -m pip install -r requirements.txt
```

Download `train.csv` (421570 rows), `features.csv`, and `stores.csv` from the Kaggle **Walmart Recruiting - Store Sales Forecasting** competition and place them in `data/raw/` (see [`data/raw/README.md`](data/raw/README.md)).

---

## Reproduction Commands and Runtime

```bash
# 1. Quick end-to-end smoke test (5 stores, reduced search/tree budgets; ~5-8 minutes with N_JOBS=8)
#    Automatically bootstraps results/smoke_full_ref (INPUT_VARIANT=full) for e19/e21, runs all 22 steps
#    under INPUT_VARIANT=known, generates all 12 data figures, and runs check_r1.py (121 checks).
SMOKE=1 N_JOBS=8 bash run_r1.sh smoke

# 2. Full paper reproduction (INPUT_VARIANT=known primary pipeline -> results/run04/)
#    Option A (one command): automatically builds results/run02 (INPUT_VARIANT=full prerequisite for e19/e21)
#    if absent, then runs all 22 primary steps, 12 paper figures, paper-rounded tables, and 131 checks:
N_JOBS=12 bash run_r1.sh run04

#    Option B (explicit two-step): run the full-input upper-bound pipeline first, then run_r1.sh:
INPUT_VARIANT=full N_JOBS=12 bash run_all.sh run02
ALT_REF_RUN=run02 N_JOBS=12 bash run_r1.sh run04
```

### Hardware and Runtime

On a 16-core Linux server running **12 worker threads (`N_JOBS=12`)** under Python 3.12, the complete `INPUT_VARIANT=known` primary run (`run04`, all 22 steps `e00`-`e23` plus figure/table generation and `check_r1.py`) takes **approximately 6 hours** (359 minutes: `e06_shap_global` exact TreeSHAP across 154324 test rows and 4 calibration windows ~132 min; `e17_encoding` one-hot CV and fits ~79 min; `e19_input_variants` 108 four-origin model-variant fits ~44 min; `e02_benchmark_tuning` pre-origin date-block CV ~31 min; `e09_stability` 10-seed retraining ~23 min; `e22_shap_variants` interventional TreeSHAP ~21 min). If `results/run02` (`INPUT_VARIANT=full` prerequisite for `e19`/`e21`) is also built from scratch on the same machine, allow an additional ~2.5 hours.

---

## Technical Note on `shap 0.52.0` Interventional TreeSHAP for Deep Trees

In `shap 0.52.0`, the C++ interventional TreeSHAP extension (`shap._cext.dense_tree_shap` with `feature_perturbation="interventional"`) stores internal node indices in a signed 16-bit integer buffer (`int16_t`), which overflows and triggers a segmentation fault (`SIGSEGV`) whenever an individual decision tree exceeds **32767 total nodes** (unconstrained or `max_depth=25` random forest trees on 255000+ Walmart training rows reach ~46000 nodes).

Because interventional SHAP expectations are strictly linear across trees and across disjoint root-to-leaf branches, `e22_shap_variants.py` decomposes any estimator tree exceeding **30000 nodes** into exact additive subtrees by fixing the root split (recursively if needed, each subtree `< 30000` nodes), evaluates native `TreeExplainer(..., feature_perturbation="interventional")` on the subtrees, and sums their attributions. Efficiency verification (`max |sum_j phi_ij + phi_0 - f(x_i)|`) and exact equivalence tests on smaller trees confirm agreement with direct interventional TreeSHAP to floating-point precision (`relative difference ~ 8e-7`, recorded in `results/tables_paper/tab15_note_exactness_checks.csv`).

---

## Mapping Between Manuscript Tables and Result CSV Files

| Manuscript Table | Pre-rounded File (`results/tables_paper/`) | Raw Pipeline Table (`results/<RUN_ID>/tables/`) |
|---|---|---|
| Table 1 (Literature positioning) | Text synthesis table (no empirical CSV) | - |
| Table 2 (Dataset summary) | `tab03_note_holiday_check.csv` | `dataset_summary.csv`, `holiday_check.csv` |
| Table 3 (Ten holiday weeks; **new in R1**) | `tab03_holiday_weeks.csv` | `holiday_weeks.csv` |
| Table 4 (Input availability groups) | `tab04_note_feature_dictionary.csv` | `feature_dictionary.csv` |
| Table 5 (Search spaces & frozen configs) | `tab05_selected_hyperparameters.csv` | `best_hyperparameters.csv` |
| Table 6 (Four-origin protocol dates; **new in R1**) | `tab06_protocol_dates.csv`, `tab06_note_cv_folds.csv` | `protocol_dates.csv`, `protocol_cv_folds.csv` |
| Table 7 (Literature demand-driver reference set) | `tab18_plausibility.csv` | `plausibility_scores.csv` |
| Table 8 (Main-origin benchmark on Set B & Set A) | `tab08_main_benchmark.csv` | `model_metrics_main.csv`, `baseline_metrics_all_origins.csv` |
| Table 9 (Fixed-hyperparameter grouped ablation) | `tab09_fixed_hparam_ablation.csv` | `ablation_fixed_hparams_effects.csv` |
| Table 10 (Four-origin rolling WMAE on Set B) | `tab10_rolling_origin_wmae.csv` | `rolling_origin_metrics.csv`, `rolling_origin_summary.csv` |
| Table 11 (Input availability x tuning upper bound) | `tab11_input_variants.csv` | `variant_cross_summary.csv`, `variant_cross_vs_baselines.csv` |
| Table 12 (Paired block-bootstrap CIs & Cliff's $\delta$) | `tab12_paired_bootstrap.csv` | `bootstrap_paired_difference.csv`, `paired_tests.csv` |
| Table 13 (Conditional segment error breakdown) | `tab13_segment_errors.csv` | `error_by_segment.csv` |
| Table 14 (Global path-dependent TreeSHAP) | `tab14_shap_global.csv` | `shap_global_importance.csv`, `shap_importance_by_origin.csv` |
| Table 15 (Path-dependent vs. interventional TreeSHAP; **new in R1**) | `tab15_treeshap_variants.csv`, `tab15_note_group_shares_pct.csv` | `shap_variant_agreement.csv`, `shap_variant_group_share.csv` |
| Table 16 (Top-$k$ vs. random-$k$ permutation reliance) | `tab16_permutation_reliance.csv` | `fidelity_permutation.csv`, `fidelity_deletion_auc.csv` |
| Table 17 (2 x 2 grouped history permutation audit) | `tab17_grouped_permutation_2x2.csv` | `fidelity_grouped_permutation.csv` |
| Table 18 (Domain-plausibility audit on Set B) | `tab18_plausibility.csv`, `tab18_note_sign_exceptions.csv` | `plausibility_scores.csv`, `plausibility_sign_consistency.csv` |
| Table 19 (Binary review triggers T1-T4 on Set B) | `tab19_binary_triggers.csv` | `review_trigger_evaluation.csv`, `review_trigger_T3_increment.csv` |
| Table 20 (Week-by-week quota recall across 52 weeks) | `tab20_weekly_quota_recall.csv`, `tab20_note_paired_differences_pooled.csv` | `review_weekly_summary.csv`, `review_weekly_increment.csv` |
| Table 21 (Retrospective pooled-window recall) | `tab21_pooled_window_recall.csv`, `tab21_note_week_allocation_pooled.csv` | `review_window_vs_weekly.csv`, `review_week_allocation.csv` |
| Table 22 (Tier-relative vs. sales-unit consequences; **new in R1**) | `tab22_review_consequence.csv` | `review_consequence.csv`, `review_consequence_by_tier.csv` |
| Table 23 (Set-B vs. $\mathrm{B}_{\mathrm{tgt}}$ queue overlap; **new in R1**) | `tab23_queue_overlap_known_vs_full.csv`, `tab23_note_trigger_overlap.csv` | `queue_overlap.csv`, `queue_overlap_labels.csv`, `queue_overlap_triggers.csv` |
| Table A1 (Threshold multiplier $c \in \{2, 3, 4\}$ sensitivity) | `tabA1_threshold_sensitivity.csv` | `review_sensitivity.csv` |
| Table A2 (Score weight scheme sensitivity at $c = 3$) | `tabA2_weight_sensitivity_c3.csv` | `review_sensitivity_t3_increment.csv` |
| Table A3 (Appendix B: Integer vs. one-hot identifier encoding) | `tabB1_identifier_encoding_main_origin.csv`, `tabB1_note_linear_four_origins.csv` | `encoding_metrics.csv`, `encoding_cv.csv`, `encoding_summary.csv` |

---

## Citation and License

```bibtex
@article{su2026auditing,
  author  = {Su, Qifan and Mohd Rum, Siti Nurulain},
  title   = {Auditing Explanations and Review Signals in Retail Sales Forecasting: A Rolling-Origin Empirical Evaluation},
  journal = {Applied Sciences},
  year    = {2026}
}
```

Released under the MIT License (see `LICENSE`). The Walmart competition dataset is governed by its original Kaggle competition terms and is not redistributed in this repository.
