"""Acceptance check for run04 (first-round revision): files, manifests, invariants and reproduction checks.

Writes results/<RUN_ID>/audit/acceptance.json and SHA256SUMS.txt; exits with code 1 if a check fails.
"""
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from common import config as C
from common.supp import ALT_REF_DIR, ALT_REF_RUN, REF_RUN

SCRIPTS = ["e00_build_data", "e01_baselines", "e02_benchmark_tuning", "e03_rolling_origin", "e04_stats_bootstrap", "e05_segment_errors",
           "e06_shap_global", "e07_shap_local", "e08_fidelity", "e09_stability", "e10_plausibility", "e11_decision_review", "e12_ablation",
           "e14_weekly_review", "e15_review_sensitivity", "e17_encoding", "e18_fixed_hparam_ablation",
           "e19_input_variants", "e20_review_consequence", "e21_queue_overlap", "e22_shap_variants", "e23_protocol_facts"]
TABLES = ["feature_dictionary", "baseline_metrics_all_origins", "model_metrics_main", "best_hyperparameters", "tuning_history", "rolling_origin_metrics",
          "rolling_origin_summary", "calibration_window_metrics", "shap_global_importance", "shap_importance_by_origin", "shap_importance_calibration_by_origin",
          "local_shap_cases", "fidelity_permutation", "fidelity_grouped_permutation", "fidelity_deletion_auc", "stability_jaccard", "plausibility_scores",
          "plausibility_sign_consistency", "decision_tiers", "review_trigger_evaluation", "review_trigger_T3_increment", "review_recall_curves",
          "review_trigger_T1_sweep", "ablation_features_main_origin",
          "review_weekly_rows", "review_weekly_summary", "review_weekly_increment", "review_window_vs_weekly", "review_week_allocation", "review_t2_invariance",
          "review_sensitivity", "review_sensitivity_t3_increment", "review_score_ties", "encoding_cv", "encoding_metrics", "encoding_summary",
          "ablation_fixed_hparams", "ablation_fixed_hparams_effects",
          "variant_cross_metrics", "variant_cross_summary", "variant_cross_vs_baselines", "variant_cross_repro_check",
          "review_consequence", "review_consequence_by_tier", "queue_overlap", "queue_overlap_labels", "queue_overlap_triggers",
          "shap_variant_importance", "shap_variant_agreement", "shap_variant_group_share", "protocol_dates", "protocol_cv_folds", "holiday_weeks", "holiday_check"]
TOL = 5e-3  # relative WMAE tolerance for reproduction checks (threaded tree builders are not bit-identical across machines)


def main():
    R = C.RESULTS_DIR; checks = []
    add = lambda name, ok, detail="": checks.append({"check": name, "ok": bool(ok), "detail": str(detail)})
    T = lambda n: pd.read_csv(R / "tables" / f"{n}.csv")
    add("input variant is 'known'", C.INPUT_VARIANT == "known", C.INPUT_VARIANT)
    add("set B has 21 raw inputs and none that is unknown at issuance", len(C.FEATURES_B) == 21 and not set(C.FEATURES_B) & set(C.NOT_KNOWN_AT_ISSUANCE), len(C.FEATURES_B))
    for t in TABLES:
        p = R / "tables" / f"{t}.csv"
        add(f"table {t}", p.exists() and len(pd.read_csv(p)) > 0, p)
    for s in SCRIPTS:
        p = R / "manifests" / f"{s}.json"
        man = json.load(open(p)) if p.exists() else {}
        add(f"manifest {s}", man.get("status") == "ok", man.get("status", "missing"))
        if man:
            add(f"manifest {s} ran with INPUT_VARIANT=known", man.get("config", {}).get("INPUT_VARIANT") == "known", man.get("config", {}).get("INPUT_VARIANT"))
    try:
        engine = json.load(open(R / "tables" / "best_model.json"))["best_model"]
        add("engine selected", engine in C.MODELS, engine)
        fd = T("feature_dictionary")
        add("feature dictionary matches the known variant", set(fd["feature"]) == set(C.FEATURES_B), len(fd))
        bh = T("best_hyperparameters")
        add("frozen hyper-parameters for sets A and B, five models", len(bh) == 10 and (bh["tuning_cutoff"] == C.TUNING_CUTOFF).all(), len(bh))
        ro = T("rolling_origin_metrics")
        add("rolling-origin table: 4 origins x 8 models", len(ro) == 32, len(ro))
        for o in C.ORIGINS:
            for kind in ["", "_calibration"]:
                p = R / "shap" / f"shap_{engine}_B_{o}{kind}.npz"
                ok = p.exists()
                if ok:
                    cols = list(np.load(p, allow_pickle=True)["columns"]); ok = len(cols) == 23 and not set(cols) & set(C.NOT_KNOWN_AT_ISSUANCE)
                add(f"SHAP file {p.name} has the 23 known inputs", ok)
        d = pd.read_parquet(R / "predictions" / "decision_review_rows.parquet")
        add("review rows: T4 uses previous-week markdown records", (d["T4"] == ((d["T4_lag_missing"] == 1) | (d["T4_md_anom_prev"] == 1)).astype(int)).all()
            and (d["T4_md_anom"] == d["T4_md_anom_prev"]).all())
        g = T("fidelity_grouped_permutation")
        add("grouped permutation: joint schemes present, groups = history/calendar/store",
            {"delta_global_joint_perm_mean", "delta_within_series_joint_perm_mean"} <= set(g.columns) and set(g["group"]) == {"history", "calendar", "store"}, sorted(set(g["group"])))
        inv = T("review_t2_invariance")
        add("holiday term leaves weekly selections unchanged", inv["identical_selection"].all(), inv["rows_differing"].tolist())
        ref = T("review_recall_curves"); new = T("review_window_vs_weekly")
        names = {"tier_only (predicted sales)": "predicted_sales", "T1 only (instability ratio)": "T1_only", "T1+T2+T4 score": "T1+T2+T4", "T1+T2+T3+T4 score": "T1+T2+T3+T4"}
        worst = 0.0
        for rn, nn in names.items():
            for b in [0.10, 0.25]:
                a = ref[(ref["scope"] == "pooled_4_origins") & (ref["strategy"] == rn) & (ref["review_rate"].round(2) == b)]["large_error_recall"].iloc[0]
                c = new[(new["scope"] == "pooled_4_origins") & (new["strategy"] == nn) & (new["budget"].round(2) == b)]["recall_window"].iloc[0]
                worst = max(worst, abs(a - c))
        add("window ranking (E14) reproduces the recall curves of E11", worst < 0.005, f"max abs diff {worst:.4f}")
        cons = T("review_consequence"); wk = T("review_weekly_summary")
        m = cons[(cons["scope"] == "pooled_4_origins") & (cons["strategy"] != "random")].merge(
            wk[wk["scope"] == "pooled_4_origins"], on=["budget", "strategy"], suffixes=("", "_e14"))
        add("E20 tier-relative recall equals E14 weekly recall", len(m) > 0 and (m["recall_tier_relative"] - m["micro_recall"]).abs().max() < 1e-6,
            f"{len(m)} cells, max diff {(m['recall_tier_relative'] - m['micro_recall']).abs().max():.2e}")
        vc = T("variant_cross_metrics")
        ni = vc.groupby("variant")["n_inputs"].agg(["min", "max"])
        add("E19 input counts: known 23, lagged 37, full 37", ni.loc["B_known"].tolist() == [23, 23] and ni.loc["B_full"].tolist() == [37, 37] and ni.loc["B_lagged"].tolist() == [37, 37], ni.to_dict())
        sa = T("shap_variant_agreement")
        add("E22: three pairwise comparisons", len(sa) == 3, len(sa))
        hc = T("holiday_check")
        add("E23: IsHoliday equals the union of the four named holiday flags", bool(hc["identical"].iloc[0]), hc.iloc[0].to_dict())
        pd_ = T("protocol_dates")
        add("E23: calibration fit ends before every calibration window", len(pd_) == 4 and pd_["calibration_fit_ends_before_calibration_window"].all())
        if not C.SMOKE:
            add("review rows: 154324", len(d) == 154324, len(d))
            add("review rows: every test row has SHAP values", (d["T3_available"] == 1).all(), int((d["T3_available"] == 0).sum()))  # smoke runs explain a sample only
            add("E19: 4 origins x 3 variants x 9 fits", len(vc) == 4 * 3 * 9, len(vc))
            rc = T("variant_cross_repro_check")  # smoke runs shrink the tree models in E19, so the comparison is only meaningful for the full run
            add("E19 reproduces the rolling-origin WMAE of this run (B_known) and of the full-variant run (B_full)", len(rc) == 40 and rc["rel_diff"].max() < TOL,
                f"{len(rc)} cells, max rel diff {rc['rel_diff'].max():.2e}")
            add("E18: 36 fits", len(T("ablation_fixed_hparams")) == 36, len(T("ablation_fixed_hparams")))
            add("E23: ten holiday weeks", len(T("holiday_weeks")) == 10, len(T("holiday_weeks")))
            add("E21: both pipelines cover the same 154324 rows", json.load(open(R / "manifests" / "e21_queue_overlap.json")).get("rows_compared") == 154324)
            alt = pd.read_csv(ALT_REF_DIR / "tables" / "rolling_origin_metrics.csv")
            b = ro[ro["model"].isin(["naive1", "snaive", "series_mean"])].merge(alt, on=["origin", "model"], suffixes=("", "_ref"))
            add(f"naive baselines identical to {ALT_REF_RUN} (same data and test rows)", len(b) == 12 and ((b["WMAE"] / b["WMAE_ref"] - 1).abs().max() < 1e-6),
                f"max rel diff {(b['WMAE'] / b['WMAE_ref'] - 1).abs().max():.2e}")
            e18 = T("ablation_fixed_repro_check")
            add("E18 reproduces the main-origin cells of E2", e18["rel_diff"].max() < TOL, f"max rel diff {e18['rel_diff'].max():.2e}")
            p3 = ALT_REF_DIR.parent / "run03" / "tables" / "availability_metrics.csv"
            if p3.exists():  # B_known fitted with the run02 hyper-parameters was already computed in run03
                a3 = pd.read_csv(p3); a3 = a3[a3["variant"] == "B_known"][["origin", "model", "WMAE"]]
                c3 = vc[(vc["variant"] == "B_known") & (vc["params_from"].isin(["params_full", "none"]))].merge(a3, on=["origin", "model"], suffixes=("", "_ref"))
                add("E19 B_known with run02 hyper-parameters reproduces run03 (E16)", len(c3) == 20 and (c3["WMAE"] / c3["WMAE_ref"] - 1).abs().max() < TOL,
                    f"{len(c3)} cells, max rel diff {(c3['WMAE'] / c3['WMAE_ref'] - 1).abs().max():.2e}")
    except Exception as ex:  # a missing table is already reported above
        add("content checks", False, repr(ex))
    figs = sorted(p.name for p in (R / "figures_paper").glob("*.pdf")) if (R / "figures_paper").exists() else []
    (R / "audit").mkdir(parents=True, exist_ok=True)
    ok = all(c["ok"] for c in checks)
    json.dump({"run_id": C.RUN_ID, "ref_run": REF_RUN, "alt_ref_run": ALT_REF_RUN, "input_variant": C.INPUT_VARIANT, "smoke": C.SMOKE, "passed": ok,
               "paper_figures_written": figs, "checks": checks}, open(R / "audit" / "acceptance.json", "w"), indent=2)
    with open(R / "audit" / "SHA256SUMS.txt", "w") as f:
        for p in sorted(list((R / "tables").glob("*")) + list((R / "figures_paper").glob("*")) + list((R / "predictions").glob("decision_review_rows.parquet"))):
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(R)}\n")
    for c in checks:
        if not c["ok"]:
            print("FAIL " + c["check"] + f"  [{c['detail']}]")
    print(f"checks: {sum(c['ok'] for c in checks)} passed, {sum(not c['ok'] for c in checks)} failed | paper figures written: {len(figs)} of 10 (not part of acceptance)")
    print("ACCEPTANCE:", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
