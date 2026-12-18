"""Paper-ready tables for the first-round revision (run04, inputs known at forecast issuance).

Reads results/<RUN_ID>/tables (and results/<ALT_REF_RUN>/tables for the full-input reference) and writes
results/<RUN_ID>/tables_paper/*.csv with the rounding used in the manuscript. No model is fitted here.
Usage: RUN_ID=run04 INPUT_VARIANT=known python make_tables_paper_r1.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUN = os.getenv("RUN_ID", "run04"); ALT = os.getenv("ALT_REF_RUN", "run02")
R = Path(os.getenv("RESULTS_DIR", HERE / "results")) / RUN
A = Path(os.getenv("RESULTS_DIR", HERE / "results")) / ALT
OUT = R / "tables_paper"; OUT.mkdir(parents=True, exist_ok=True)
T = lambda n: pd.read_csv(R / "tables" / f"{n}.csv")
TA = lambda n: pd.read_csv(A / "tables" / f"{n}.csv")
ORIGINS = ["2011-10-07", "2012-01-06", "2012-04-13", "2012-07-13"]; MAIN = "2012-04-13"
OLAB = {"2011-10-07": "Oct-11", "2012-01-06": "Jan-12", "2012-04-13": "Apr-12", "2012-07-13": "Jul-12"}
MLAB = {"linear": "OLS", "ridge": "Ridge", "rf": "Random forest", "xgb": "XGBoost", "lgbm": "LightGBM",
        "naive1": "Naive-1 (last week)", "snaive": "Seasonal naive (lag-52)", "series_mean": "Series mean"}
SLAB = {"random": "Random (20-seed mean)", "predicted_sales": "Predicted sales", "T3_only": "T3 only (disagreement)", "T1_only": "T1 only (instability)",
        "hist_residual": "Past residual of series", "T1+T2+T4": "T1+T2+T4", "T1+T2+T3+T4": "T1+T2+T3+T4",
        "hist_residual_abs": "Past residual in sales units", "T1_abs": "Instability in sales units"}
SORDER = ["random", "predicted_sales", "T3_only", "T1_only", "hist_residual", "T1+T2+T4", "T1+T2+T3+T4"]
KEY = {}  # derived numbers quoted in the text


def save(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False); print(f"\n== {name} {df.shape}"); print(df.to_string(index=False))


def pct(a, b):
    return 100 * (a / b - 1)


def forecasting():
    engine = json.load(open(R / "tables" / "best_model.json"))
    KEY["engine"] = engine["best_model"]; KEY["engine_cv_wmae"] = round(engine["cv_wmae"], 1)
    # --- search table
    bh = T("best_hyperparameters"); bh["Model"] = bh["model"].map(MLAB); bh["cv_wmae"] = bh["cv_wmae"].round(1)
    save(bh[["feature_set", "Model", "params", "cv_wmae"]], "tab05_selected_hyperparameters")
    # --- main benchmark
    mm = T("model_metrics_main"); mm = mm[mm["feature_set"].isin(["A", "B"])]
    bl = T("baseline_metrics_all_origins"); bl = bl[bl["origin"] == MAIN].assign(feature_set="-", cv_wmae=np.nan)
    m = pd.concat([bl, mm], ignore_index=True)
    main = pd.DataFrame({"Set": m["feature_set"], "Model": m["model"].map(MLAB), "CV-WMAE": m["cv_wmae"].round(1), "MAE": m["MAE"].round(1), "RMSE": m["RMSE"].round(1),
                         "R2": m["R2"].round(3), "WMAE": m["WMAE"].round(1), "SMAPE": m["SMAPE"].round(1), "MASE_p": m["MASE_pooled"].round(2), "MASE": m["MASE"].round(2)})
    save(main, "tab08_main_benchmark")
    w = m.set_index(["feature_set", "model"])["WMAE"]
    for mdl in ["rf", "xgb", "lgbm"]:
        KEY[f"main_B_{mdl}_vs_naive1_pct"] = round(pct(w[("B", mdl)], w[("-", "naive1")]), 1); KEY[f"main_B_{mdl}_vs_snaive_pct"] = round(pct(w[("B", mdl)], w[("-", "snaive")]), 1)
        KEY[f"main_A_{mdl}_vs_naive1_pct"] = round(pct(w[("A", mdl)], w[("-", "naive1")]), 1)
    # --- ablation under frozen hyper-parameters
    ab = T("ablation_fixed_hparams_effects"); rows = []
    for _, r in ab.iterrows():
        if r["model"] == "linear":
            continue
        rows.append({"Model": MLAB[r["model"]],
                     **{f"WMAE {s} (set-A params)": round(r[f"WMAE_{k}_paramsA"], 1) for s, k in [("A", "A"), ("B-h", "B_nolag"), ("A+h", "A_lag"), ("B", "B")]},
                     **{f"WMAE {s} (set-B params)": round(r[f"WMAE_{k}_paramsB"], 1) for s, k in [("A", "A"), ("B-h", "B_nolag"), ("A+h", "A_lag"), ("B", "B")]},
                     "Joint: A (A params) -> A+h (B params) %": round(r["joint_pct_A_paramsA_to_A_lag_paramsB_paper"], 1),
                     "Joint: A (A params) -> B (B params) %": round(r["joint_pct_A_paramsA_to_B_paramsB_paper"], 1),
                     "History: A->A+h, A params %": round(r["history_only_pct_A_to_A_lag_paramsA"], 1), "History: A->A+h, B params %": round(r["history_only_pct_A_to_A_lag_paramsB"], 1),
                     "History: B-h->B, A params %": round(r["history_only_pct_B_nolag_to_B_paramsA"], 1), "History: B-h->B, B params %": round(r["history_only_pct_B_nolag_to_B_paramsB"], 1),
                     "Flags: A->B-h, A params %": round(r["indicator_only_pct_A_to_B_nolag_paramsA"], 2), "Flags: A->B-h, B params %": round(r["indicator_only_pct_A_to_B_nolag_paramsB"], 2),
                     "Flags: A+h->B, A params %": round(r["indicator_only_pct_A_lag_to_B_paramsA"], 2), "Flags: A+h->B, B params %": round(r["indicator_only_pct_A_lag_to_B_paramsB"], 2)})
    abl = pd.DataFrame(rows); abl["o"] = abl["Model"].map({"Random forest": 0, "XGBoost": 1, "LightGBM": 2, "Ridge": 3}); abl = abl.sort_values("o").drop(columns="o")
    save(abl.T.reset_index().rename(columns={"index": "column"}), "tab09_fixed_hparam_ablation")
    tr = ab[ab["model"].isin(["rf", "xgb", "lgbm"])]
    hA = tr[["history_only_pct_A_to_A_lag_paramsA", "history_only_pct_B_nolag_to_B_paramsA"]].values; hB = tr[["history_only_pct_A_to_A_lag_paramsB", "history_only_pct_B_nolag_to_B_paramsB"]].values
    KEY["history_only_trees_paramsA_range"] = [round(hA.max(), 1), round(hA.min(), 1)]; KEY["history_only_trees_paramsB_range"] = [round(hB.max(), 1), round(hB.min(), 1)]
    ic = [c for c in ab.columns if c.startswith("indicator_only")]; al = ab[ab["model"] != "linear"]
    KEY["flags_only_all_models_range"] = [round(al[ic].values.min(), 2), round(al[ic].values.max(), 2)]
    KEY["flags_only_rf_max_abs"] = round(np.abs(al.loc[al["model"] == "rf", ic].values).max(), 2)
    KEY["history_only_ridge_range"] = [round(v, 1) for v in sorted(al.loc[al["model"] == "ridge", [c for c in ab.columns if c.startswith("history_only")]].values.ravel())[::3]]
    # --- rolling origins
    ro = T("rolling_origin_metrics"); pv = ro.pivot(index="model", columns="origin", values="WMAE")[ORIGINS]
    rs = T("rolling_origin_summary").set_index("model")
    roll = pd.DataFrame({"Model": [MLAB[i] for i in rs.index], **{OLAB[o]: pv.loc[rs.index, o].round(0).astype(int).values for o in ORIGINS},
                         "Mean": rs["WMAE_mean"].round(0).astype(int).values, "s.d.": rs["WMAE_std"].round(0).astype(int).values, "Rank": rs["mean_rank_WMAE"].round(2).values})
    save(roll.sort_values("Mean"), "tab10_rolling_origin_wmae")
    tm = rs.loc[["rf", "xgb", "lgbm"], "WMAE_mean"]; KEY["tree_mean_wmae_spread_pct"] = round(pct(tm.max(), tm.min()), 1)
    KEY["oct11_learned_range"] = [int(round(pv.loc[["rf", "xgb", "lgbm"], ORIGINS[0]].min())), int(round(pv.loc[["rf", "xgb", "lgbm"], ORIGINS[0]].max()))]
    # --- input variants x hyper-parameter source
    vs = T("variant_cross_summary"); rows = []
    for mdl in ["rf", "xgb", "lgbm", "ridge", "linear"]:
        for pf in ["params_known", "params_full", "none"]:
            d = vs[(vs["model"] == mdl) & (vs["params_from"] == pf)].set_index("variant")
            if d.empty:
                continue
            for v, lab in [("B_known", "Known in advance (main)"), ("B_lagged", "External lagged 1 week"), ("B_full", "Target-week external (upper bound)")]:
                r = d.loc[v]
                rows.append({"Model": MLAB[mdl], "Hyperparameters tuned on": {"params_known": "known inputs", "params_full": "full inputs", "none": "-"}[pf], "Input variant": lab,
                             **{OLAB[o]: int(round(r[o])) for o in ORIGINS}, "Mean": int(round(r["mean_WMAE_4_origins"])),
                             "Mean change vs known %": round(r["pct_vs_B_known_mean_WMAE_4_origins"], 1), "Main change vs known %": round(r[f"pct_vs_B_known_{MAIN}"], 1)})
    save(pd.DataFrame(rows), "tab11_input_variants")
    vb = T("variant_cross_vs_baselines"); vb = vb[vb["model"].isin(["rf", "xgb", "lgbm"])]
    g = vb.groupby(["params_from", "variant"]).agg(combos=("WMAE", "size"), beat_naive1=("beats_naive1", "sum"), beat_snaive=("beats_snaive", "sum")).reset_index()
    save(g, "tab11_note_wins_vs_baselines")
    save(vb[(~vb["beats_naive1"]) | (~vb["beats_snaive"])][["model", "params_from", "variant", "origin", "WMAE", "naive1_WMAE", "snaive_WMAE", "beats_naive1", "beats_snaive"]].round(0), "tab11_note_losses_vs_baselines")
    # --- paired bootstrap
    pb = T("bootstrap_paired_difference"); pt = T("paired_tests").set_index("comparison"); rows = []
    for comp in ["xgb", "lgbm", "naive1", "snaive", "ridge", "linear", "series_mean"]:
        s = pb[(pb["comparison"] == f"rf - {comp}") & (pb["block"] == "series")].iloc[0]; d = pb[(pb["comparison"] == f"rf - {comp}") & (pb["block"] == "Date")].iloc[0]
        rows.append({"Competitor": MLAB[comp], "Difference": int(round(s["diff_WMAE_point"])), "Series blocks": f"[{s['ci_lower_2.5']:.0f}, {s['ci_upper_97.5']:.0f}]",
                     "Week blocks": f"[{d['ci_lower_2.5']:.0f}, {d['ci_upper_97.5']:.0f}]", "CI width ratio week/series": round((d["ci_upper_97.5"] - d["ci_lower_2.5"]) / (s["ci_upper_97.5"] - s["ci_lower_2.5"]), 1),
                     "Cliff delta": round(pt.loc[f"rf vs {comp}", "cliffs_delta"], 2), "p_holm": pt.loc[f"rf vs {comp}", "p_holm"]})
    save(pd.DataFrame(rows), "tab12_paired_bootstrap")
    q = T("abs_error_quantiles").set_index("model")
    KEY["abs_err_median_rf_vs_naive1"] = [round(q.loc["rf", "q50"]), round(q.loc["naive1", "q50"]), round(pct(q.loc["rf", "q50"], q.loc["naive1", "q50"]), 1)]
    KEY["abs_err_q99_rf_vs_naive1"] = [round(q.loc["rf", "q99"]), round(q.loc["naive1", "q99"]), round(pct(q.loc["rf", "q99"], q.loc["naive1", "q99"]), 1)]
    # --- segments
    sg = T("error_by_segment"); sg = sg[~sg["segment"].isin(["origin", "Dept_lowest_MAE"])]
    sg = sg.assign(n=sg["n"].astype(int), WMAE=sg["WMAE"].round(0).astype(int), SMAPE=sg["SMAPE"].round(1))[["segment", "level", "n", "WMAE", "SMAPE"]]
    save(sg, "tab13_segment_errors")
    hol = sg[sg["segment"] == "holiday_name"].set_index("level")["WMAE"]
    KEY["thanksgiving_over_nonholiday"] = round(hol["thanksgiving"] / hol["none"], 1); KEY["christmas_over_nonholiday"] = round(hol["christmas"] / hol["none"], 1)
    # --- encoding
    es = T("encoding_summary"); em = T("encoding_metrics"); ecv = T("encoding_cv")
    e = em[em["origin"] == MAIN].merge(ecv[["feature_set", "model", "encoding", "cv_wmae"]], on=["feature_set", "model", "encoding"], how="left")
    e = pd.DataFrame({"Set": e["feature_set"], "Model": e["model"].map(MLAB), "Encoding": e["encoding"], "Inputs": e["n_inputs"], "WMAE": e["WMAE"].round(1), "R2": e["R2"].round(3), "SMAPE": e["SMAPE"].round(1), "CV-WMAE": e["cv_wmae"].round(1)})
    save(e, "tabB1_identifier_encoding_main_origin")
    lin = es[(es["feature_set"] == "B") & es["model"].isin(["linear", "ridge"])].pivot(index="model", columns="origin", values=["WMAE_numeric", "WMAE_onehot"]).round(0)
    lin[("WMAE_numeric", "mean")] = lin["WMAE_numeric"].mean(axis=1).round(0); lin[("WMAE_onehot", "mean")] = lin["WMAE_onehot"].mean(axis=1).round(0)
    lin.columns = [f"{a}_{b}" for a, b in lin.columns]; save(lin.reset_index(), "tabB1_note_linear_four_origins")
    save(ecv.assign(cv_wmae=ecv["cv_wmae"].round(1)), "tabB1_note_encoding_cv")
    # --- protocol and holidays
    pdts = T("protocol_dates")
    save(pdts[["origin", "train_start", "train_end", "train_rows", "calibration_fit_end", "calibration_fit_rows", "calibration_window_start", "calibration_window_end", "calibration_window_rows",
               "test_start", "test_end", "test_rows", "calibration_weeks_inside_selection_period", "calibration_weeks_used_as_cv_validation", "test_holiday_weeks"]], "tab06_protocol_dates")
    save(T("protocol_cv_folds"), "tab06_note_cv_folds"); save(T("holiday_weeks"), "tab03_holiday_weeks"); save(T("holiday_check"), "tab03_note_holiday_check")
    fd = T("feature_dictionary"); save(fd, "tab04_note_feature_dictionary")


def explanations():
    g = T("shap_global_importance").sort_values("rank_main")
    sh = pd.DataFrame({"Rank": g["rank_main"], "Feature": g["feature"], "Main origin": g["mean_abs_shap_main"].round(0).astype(int),
                       "Four-origin mean": g["mean_abs_shap_mean"].round(0).astype(int), "Four-origin s.d.": g["mean_abs_shap_std"].round(0).astype(int)})
    save(sh, "tab14_shap_global")
    bo = T("shap_importance_by_origin"); cal = T("shap_importance_calibration_by_origin"); rows = []
    for o in ORIGINS:
        t = bo[bo["origin"] == o].sort_values(bo.columns[1], ascending=False) if "mean_abs_shap" not in bo.columns else bo[bo["origin"] == o].sort_values("mean_abs_shap", ascending=False)
        c = cal[cal["origin"] == o].sort_values("mean_abs_shap", ascending=False)
        t5, c5 = t["feature"].head(5).tolist(), c["feature"].head(5).tolist()
        rows.append({"origin": o, "test_top5": "|".join(t5), "calibration_top5": "|".join(c5), "calibration_rank6": c["feature"].iloc[5], "overlap": len(set(t5) & set(c5)),
                     "Week_test": round(float(t.loc[t["feature"] == "Week", "mean_abs_shap"].iloc[0])) if (t["feature"] == "Week").any() else None,
                     "is_thanksgiving_test": round(float(t.loc[t["feature"] == "is_thanksgiving", "mean_abs_shap"].iloc[0])) if (t["feature"] == "is_thanksgiving").any() else None})
    save(pd.DataFrame(rows), "tab14_note_top5_test_vs_calibration")
    # TreeSHAP variants
    va = T("shap_variant_agreement"); lab = {"path_dependent": "Path-dependent", "interventional_bg1": "Interventional, background 1", "interventional_bg2": "Interventional, background 2"}
    v = pd.DataFrame({"Variant A": va["variant_a"].map(lab), "Variant B": va["variant_b"].map(lab), "Rows": va["rows"], "Kendall tau (global ranking)": va["kendall_tau_global"].round(2),
                      "Spearman rho": va["spearman_global"].round(2), "Top-5 Jaccard": va["top5_jaccard"].round(2), "Top-10 Jaccard": va["top10_jaccard"].round(2),
                      "Same top-1 feature (% rows)": (100 * va["same_top1_feature_share"]).round(1), "Mean top-3 overlap (%)": (100 * va["mean_top3_overlap"]).round(1),
                      "T3 flag rate A (%)": (100 * va["t3_flag_rate_a"]).round(1), "T3 flag rate B (%)": (100 * va["t3_flag_rate_b"]).round(1), "T3 flag agreement (%)": (100 * va["t3_flag_agreement"]).round(1),
                      "Pearson r of all SHAP values": va["pearson_shap_values_all_cells"].round(3)})
    save(v, "tab15_treeshap_variants")
    gs = T("shap_variant_group_share"); gs[gs.columns[1:]] = (100 * gs[gs.columns[1:]]).round(1); save(gs, "tab15_note_group_shares_pct")
    vi = T("shap_variant_importance"); save(vi[["feature"] + [c for c in vi.columns if c.startswith("rank_") or c.startswith("mean_abs_")]].head(12).round(0), "tab15_note_top12_by_variant")
    save(T("shap_variant_exactness"), "tab15_note_exactness_checks")
    # permutation reliance (values are percentage increases of WMAE)
    f = T("fidelity_permutation"); rows = []
    for mdl in ["rf", "xgb", "lgbm", "ridge", "linear"]:
        d = f[f["model"] == mdl].set_index("k"); r = {"Model": MLAB[mdl]}
        for k in [1, 3, 5, 10]:
            r[f"Top-{k}"] = int(round(d.loc[k, "delta_top_mean"])); r[f"Rand-{k}"] = int(round(d.loc[k, "delta_random_mean"]))
        rows.append(r)
    save(pd.DataFrame(rows), "tab16_permutation_reliance")
    auc = T("fidelity_deletion_auc").pivot(index="model", columns="mode", values="auc").round(0); save(auc.reset_index(), "tab16_note_deletion_auc")
    gp = T("fidelity_grouped_permutation"); rows = []
    for mdl in ["rf", "xgb", "lgbm", "ridge", "linear"]:
        for grp in ["history", "calendar", "store"]:
            r = gp[(gp["model"] == mdl) & (gp["group"] == grp)].iloc[0]; nd = 1 if grp == "history" else 2
            rows.append({"Model": MLAB[mdl], "Group": grp, "Features": int(r["n_features"]),
                         "Global, columns shuffled independently (%)": round(r["delta_global_perm_mean"], nd), "Global, one row permutation for the group (%)": round(r["delta_global_joint_perm_mean"], nd),
                         "Within series, independent (%)": round(r["delta_within_series_perm_mean"], nd), "Within series, one row permutation (%)": round(r["delta_within_series_joint_perm_mean"], nd)})
    save(pd.DataFrame(rows), "tab17_grouped_permutation_2x2")
    r = gp[(gp["model"] == "rf") & (gp["group"] == "history")].iloc[0]
    KEY["rf_history_perm"] = {"global_indep": round(r["delta_global_perm_mean"]), "global_joint": round(r["delta_global_joint_perm_mean"]), "within_indep": round(r["delta_within_series_perm_mean"], 1),
                              "within_joint": round(r["delta_within_series_joint_perm_mean"], 1), "global_over_within_joint": round(r["delta_global_joint_perm_mean"] / r["delta_within_series_joint_perm_mean"], 1)}
    st = T("stability_jaccard"); save(st.round(2), "tab_note_rank_stability")
    pl = T("plausibility_scores"); sc = T("plausibility_sign_consistency")
    ag = sc.groupby("model")["agrees"].agg(["sum", "count"])
    pp = pd.DataFrame({"Model": pl["model"].map(MLAB), "Top-10": pl["top10"], "Categories covered": pl["categories_covered"], "Coverage of 7": pl["categories_covered"].str.count("R").astype(str) + "/7",
                       "Representable categories": pl["categories_representable"], "Coverage of representable": pl["categories_covered"].str.count("R").astype(str) + "/" + pl["categories_representable"].str.count("R").astype(str),
                       "Direction agrees": [f"{int(ag.loc[m, 'sum'])}/{int(ag.loc[m, 'count'])}" for m in pl["model"]]})
    save(pp, "tab18_plausibility")
    save(sc[sc["agrees"] == 0].round(2), "tab18_note_sign_exceptions")


def review():
    te = T("review_trigger_evaluation"); names = [("T1", "T1 series instability"), ("T2", "T2 holiday week"), ("T3", "T3 explanation disagreement"), ("T4", "T4 input anomaly (ex ante)"),
                                                  ("T4_lag_missing", "  T4a lag-1 missing"), ("T4_md_anom_prev", "  T4b previous-week markdown above p99"), ("T4_targetweek_def", "T4 with target-week markdowns (not ex ante)"),
                                                  ("any_no_T3", "T1+T2+T4"), ("any", "T1+T2+T3+T4"), ("tier_only_high", "High sales tier only")]
    rows = []
    for k, lab in names:
        p = te[(te["rule"] == k) & (te["scope"] == "pooled_4_origins")].iloc[0]; m = te[(te["rule"] == k) & (te["scope"] == "main_origin")].iloc[0]
        f = lambda x: "-" if pd.isna(x) else f"{100 * x:.1f}"
        rows.append({"Rule": lab, "Pooled flag rate %": f(p["flag_rate"]), "Pooled recall %": f(p["large_error_recall"]), "Pooled precision %": f(p["large_error_precision"]), "Pooled MAE ratio": "-" if pd.isna(p["MAE_ratio"]) else f"{p['MAE_ratio']:.2f}",
                     "Main flag rate %": f(m["flag_rate"]), "Main recall %": f(m["large_error_recall"]), "Main precision %": f(m["large_error_precision"]), "Main MAE ratio": "-" if pd.isna(m["MAE_ratio"]) else f"{m['MAE_ratio']:.2f}"})
    save(pd.DataFrame(rows), "tab19_binary_triggers")
    br = te[te["rule"] == "T1"].set_index("scope")["large_error_base_rate"]; KEY["base_rate_pct"] = {k: round(100 * v, 1) for k, v in br.items()}
    t4 = te[te["rule"].isin(["T4", "T3", "T1"])][["scope", "rule", "flag_rate", "large_error_precision", "large_error_base_rate", "MAE_ratio"]].copy()
    t4["precision_over_base"] = (t4["large_error_precision"] / t4["large_error_base_rate"]).round(2); t4[["flag_rate", "large_error_precision", "large_error_base_rate"]] = (100 * t4[["flag_rate", "large_error_precision", "large_error_base_rate"]]).round(1)
    save(t4.sort_values(["rule", "scope"]).round(2), "tab19_note_precision_vs_base_rate_by_origin")
    save(T("review_trigger_T3_increment").round(4), "tab19_note_T3_binary_increment")
    sw = T("review_trigger_T1_sweep"); sw = sw[(sw["scope"] == "pooled_4_origins") & (sw["rule"] == "any")][["t1_multiplier", "flag_rate", "large_error_recall", "large_error_precision"]]; sw.iloc[:, 1:] = (100 * sw.iloc[:, 1:]).round(1); save(sw, "tab19_note_T1_multiplier_sweep")
    dt = T("decision_tiers"); dt["large"] = dt["large_error_rate"] * dt["n"]; dt["sum_actual"] = dt["actual_mean"] * dt["n"]
    tg = dt.groupby("tier").agg(n=("n", "sum"), large=("large", "sum"), sum_actual=("sum_actual", "sum")); tg["mean_actual"] = (tg["sum_actual"] / tg["n"]).round(0); tg["large_error_rate_pct"] = (100 * tg["large"] / tg["n"]).round(1)
    save(tg[["n", "mean_actual", "large_error_rate_pct"]].reset_index(), "tab19_note_tiers_pooled")
    # weekly quotas
    ws = T("review_weekly_summary"); rows = []
    for s_ in SORDER:
        g = lambda sc, b: 100 * ws[(ws["scope"] == sc) & (ws["strategy"] == s_) & (np.isclose(ws["budget"], b))]["micro_recall"].iloc[0]
        r = {"Ranking strategy": SLAB[s_], "10% all four": round(g("pooled_4_origins", 0.10), 1), "25% all four": round(g("pooled_4_origins", 0.25), 1)}
        for o in ORIGINS:
            r[f"25% {OLAB[o]}"] = round(g(f"origin_{o}", 0.25), 1)
        w = ws[(ws["scope"] == "pooled_4_origins") & (ws["strategy"] == s_) & (np.isclose(ws["budget"], 0.25))].iloc[0]
        r["25% weekly mean"] = None if pd.isna(w["weekly_recall_mean"]) else round(100 * w["weekly_recall_mean"], 1); r["25% weekly s.d."] = None if pd.isna(w["weekly_recall_sd"]) else round(100 * w["weekly_recall_sd"], 1)
        rows.append(r)
    save(pd.DataFrame(rows), "tab20_weekly_quota_recall")
    wi = T("review_weekly_increment"); wi = wi[(wi["scope"] == "pooled_4_origins") & wi["budget"].round(2).isin([0.10, 0.15, 0.25])].copy()
    wi[["micro_recall_diff", "ci_low", "ci_high"]] = (100 * wi[["micro_recall_diff", "ci_low", "ci_high"]]).round(1); save(wi[["budget", "strategy_a", "strategy_b", "micro_recall_diff", "ci_low", "ci_high"]].sort_values(["strategy_a", "strategy_b", "budget"]), "tab20_note_paired_differences_pooled")
    wv = T("review_window_vs_weekly"); pw = wv[wv["scope"] == "pooled_4_origins"]
    tb = pw.pivot(index="strategy", columns="budget", values="recall_window").loc[SORDER]; tb = (100 * tb).round(1); tb.columns = [f"{int(round(100 * c))}%" for c in tb.columns]; tb.index = [SLAB[i] for i in tb.index]
    save(tb.reset_index().rename(columns={"index": "Ranking strategy"}), "tab21_pooled_window_recall")
    x = pw[np.isclose(pw["budget"], 0.25) | np.isclose(pw["budget"], 0.10)][["budget", "strategy", "recall_window", "recall_weekly", "weekly_minus_window"]].copy(); x.iloc[:, 2:] = (100 * x.iloc[:, 2:]).round(1); save(x, "tab21_note_window_vs_weekly_pooled")
    al = T("review_week_allocation"); al = al[al["scope"] == "pooled_4_origins"].copy(); c = ["weekly_review_rate_min", "weekly_review_rate_median", "weekly_review_rate_max", "share_of_reviews_in_holiday_weeks", "share_of_rows_in_holiday_weeks"]; al[c] = (100 * al[c]).round(1); save(al, "tab21_note_week_allocation_pooled")
    save(T("review_t2_invariance"), "tab20_note_T2_invariance")
    # consequence metrics: tier-relative versus sales-unit targets
    rc = T("review_consequence"); rows = []
    for sc in ["pooled_4_origins", "pooled_3_origins_without_earliest"] + [f"origin_{o}" for o in ORIGINS]:
        for b in [0.10, 0.25]:
            for s_ in ["random", "predicted_sales", "T1_only", "hist_residual", "T1_abs", "hist_residual_abs", "T1+T2+T4", "T1+T2+T3+T4", "T3_only"]:
                d = rc[(rc["scope"] == sc) & (rc["strategy"] == s_) & np.isclose(rc["budget"], b)]
                if d.empty:
                    continue
                r = d.iloc[0]
                rows.append({"scope": sc, "budget %": int(round(100 * b)), "Ranking strategy": SLAB[s_], "rows": int(r["rows"]), "tier-relative large errors: base rate %": round(100 * r["rate_tier_relative"], 1),
                             "sales-unit large errors: base rate %": round(100 * r["rate_abs_large"], 1), "Recall, tier-relative large errors %": round(100 * r["recall_tier_relative"], 1),
                             "Recall, sales-unit large errors %": round(100 * r["recall_abs_large"], 1), "Recall, top 10% abs. errors of each week %": round(100 * r["recall_top10pct_in_week"], 1),
                             "Share of total abs. error reviewed %": round(100 * r["share_abs_error_captured"], 1), "MAE reviewed / not reviewed": None if pd.isna(r["mae_ratio"]) else round(r["mae_ratio"], 2),
                             "Mean actual sales of reviewed": None if pd.isna(r["mean_actual_sales_reviewed"]) else int(round(r["mean_actual_sales_reviewed"])),
                             "Reviewed from low / normal / high tier %": None if pd.isna(r["share_reviewed_low"]) else f"{100 * r['share_reviewed_low']:.0f} / {100 * r['share_reviewed_normal']:.0f} / {100 * r['share_reviewed_high']:.0f}"})
    cq = pd.DataFrame(rows); save(cq[cq["scope"].str.startswith("pooled")], "tab22_review_consequence"); save(cq[~cq["scope"].str.startswith("pooled")], "tab22_note_consequence_by_origin")
    # queue overlap: known-input pipeline versus full-input pipeline
    qo = T("queue_overlap"); q = qo[qo["scope"].isin(["pooled_4_origins", "pooled_3_origins_without_earliest", f"origin_{MAIN}"]) & qo["budget"].round(2).isin([0.10, 0.25])].copy()
    c = ["overlap_share", "recall_known_queue_known_labels", "recall_full_queue_full_labels", "recall_known_queue_full_labels", "recall_full_queue_known_labels"]; q[c] = (100 * q[c]).round(1); q[["queue_jaccard", "spearman_score"]] = q[["queue_jaccard", "spearman_score"]].round(2)
    q["strategy"] = q["strategy"].map(SLAB); save(q[["scope", "budget", "strategy", "reviewed", "in_both_queues"] + c[:1] + ["queue_jaccard", "spearman_score"] + c[1:]], "tab23_queue_overlap_known_vs_full")
    ql = T("queue_overlap_labels"); save(ql.round(3).T.reset_index(), "tab23_note_label_agreement")
    qt = T("queue_overlap_triggers"); qt = qt[qt["scope"].isin(["pooled_4_origins", f"origin_{MAIN}"])].copy(); c = ["flag_rate_known", "flag_rate_full", "precision_known", "precision_full"]; qt[c] = (100 * qt[c]).round(1); qt["jaccard"] = qt["jaccard"].round(2); save(qt, "tab23_note_trigger_overlap")
    # appendix A
    rs = T("review_sensitivity"); d = rs[(rs["scope"] == "pooled_4_origins") & rs["budget"].round(2).isin([0.10, 0.25]) & rs["scheme"].isin(["-", "all_2 (paper)"])]
    a1 = d.pivot_table(index=["c", "base_rate", "ranking", "budget"], columns="strategy", values="recall").reset_index(); a1["base_rate"] = (100 * a1["base_rate"]).round(1)
    for c_ in ["predicted_sales", "T1_only", "hist_residual", "T1+T2+T4", "T1+T2+T3+T4", "random"]:
        a1[c_] = (100 * a1[c_]).round(1)
    a1["ranking"] = pd.Categorical(a1["ranking"], ["weekly", "window"]); save(a1.sort_values(["c", "ranking", "budget"])[["c", "base_rate", "ranking", "budget", "predicted_sales", "T1_only", "hist_residual", "T1+T2+T4", "T1+T2+T3+T4"]], "tabA1_threshold_sensitivity")
    ti = T("review_sensitivity_t3_increment"); d = ti[(ti["scope"] == "pooled_4_origins") & np.isclose(ti["c"], 3) & ti["budget"].round(2).isin([0.10, 0.25])]
    a2 = d.pivot_table(index=["scheme", "w2", "w3", "w4"], columns=["ranking", "budget"], values=["recall_with_T3", "recall_without_T3"]); a2 = (100 * a2).round(1); a2.columns = [f"{r}_{int(round(100 * b))}%_{'full' if v == 'recall_with_T3' else 'noT3'}" for v, r, b in a2.columns]
    save(a2.reset_index(), "tabA2_weight_sensitivity_c3")
    w = ti[(ti["scope"] == "pooled_4_origins") & (ti["ranking"] == "weekly")]
    KEY["t3_increment_weekly_all_27x4_range_pp"] = [round(100 * w["t3_increment"].min(), 1), round(100 * w["t3_increment"].max(), 1)]; KEY["t3_increment_weekly_n_settings"] = int(len(w))
    w3 = a2.filter(like="weekly_25%_full"); KEY["full_score_weekly25_range_over_weights"] = [float(w3.min().iloc[0]), float(w3.max().iloc[0])]


if __name__ == "__main__":
    forecasting(); explanations(); review()
    json.dump(KEY, open(OUT / "key_numbers.json", "w"), indent=1, default=str); print(json.dumps(KEY, indent=1, default=str))
