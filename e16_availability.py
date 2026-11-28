"""E16: are the forecasts still accurate when only information available at forecast time is used?

The paper feeds the external covariates (temperature, fuel price, CPI, unemployment, markdowns) at the values
recorded for the target week. Whether those values are known when the forecast is issued was not verified.
This experiment refits the frozen set-B configurations on five input variants at all four origins:

  B_full      : set B as in the paper (reproduction check against the reference run)
  B_lagged    : every external covariate and markdown field replaced by its value of the previous week
                (same store, exactly seven days earlier), i.e. the latest value observable at issuance
  B_known     : only inputs known in advance - sales history, store attributes, calendar, holiday flags
  B_nomd      : set B without the markdown amounts and their recorded flags
  B_mdperiod  : set B, training restricted to the period in which markdowns are recorded
                (April and July 2012 origins only; earlier origins have too little recorded history)

Hyper-parameters are the frozen set-B values of the reference run for every variant; nothing is tuned or
selected on a test window. Outputs: availability_metrics, availability_summary, availability_vs_baselines,
availability_feature_table, markdown_recorded_share, availability_repro_check, predictions of the engine.
"""
import time

import numpy as np
import pandas as pd

from common import config as C
from common.data import split_at_origin
from common.io import Manifest, get_logger, save_predictions, save_table
from common.metrics import all_metrics, series_scales, wmae
from common.supp import (EXT, MDA, MDR, fit_metrics, frozen_params, get_dataset, models_to_run, naive_baselines,
                         pct, ref_engine, ref_table)

MD_ORIGINS = ["2012-04-13", "2012-07-13"]
FEATURE_TABLE = [
    ("Lagged sales and rolling statistics", "lag_1, lag_2, lag_4, lag_8, lag_52, roll_mean_4, roll_std_4, roll_mean_12, lag_1_available", "yes, strictly earlier weeks", "kept in every variant"),
    ("Calendar", "Year, Month, Week", "yes", "kept in every variant"),
    ("Holiday calendar", "IsHoliday, is_superbowl, is_laborday, is_thanksgiving, is_christmas", "yes, fixed calendar", "kept in every variant"),
    ("Store attributes", "Store, Dept, Type, Size", "yes", "kept in every variant"),
    ("Markdowns", "MarkDown1-5 and their recorded flags", "not verified (planned promotion or realised record)", "lagged one week in B_lagged; removed in B_known and B_nomd"),
    ("Temperature", "Temperature", "not known if it is the realised value", "lagged one week in B_lagged; removed in B_known"),
    ("Fuel price, CPI, unemployment", "Fuel_Price, CPI, Unemployment", "may be published with a delay", "lagged one week in B_lagged; removed in B_known"),
]


def lag_external(df):
    """Replace external covariates and markdown fields by the value of the same store seven days earlier."""
    cols = EXT + MDA + MDR
    ext = df[["Store", "Date"] + cols].drop_duplicates(["Store", "Date"]).copy()
    ext["Date"] = ext["Date"] + pd.Timedelta(days=7)
    out = df.drop(columns=cols).merge(ext, on=["Store", "Date"], how="left")
    return out[df.columns]


def main():
    log = get_logger("e16_availability")
    with Manifest("e16_availability") as man:
        df = get_dataset(log)
        df_lag = lag_external(df)
        assert len(df_lag) == len(df) and (df_lag[C.KEYS].values == df[C.KEYS].values).all()
        params = frozen_params("B"); engine = ref_engine()["best_model"]
        models = models_to_run()
        md_start = df.loc[df[MDR].max(axis=1) == 1, "Date"].min()
        known = [f for f in C.FEATURES_B if f not in EXT + MDA + MDR]
        nomd = [f for f in C.FEATURES_B if f not in MDA + MDR]
        variants = {"B_full": (df, C.FEATURES_B, None), "B_lagged": (df_lag, C.FEATURES_B, None), "B_known": (df, known, None),
                    "B_nomd": (df, nomd, None), "B_mdperiod": (df, C.FEATURES_B, md_start)}
        man.add(models=models, md_start=str(md_start.date()), n_inputs_known=len(known), n_inputs_nomd=len(nomd), external_lag_days=7)
        log.info("first week with a recorded markdown: %s | models=%s", md_start.date(), models)
        save_table(pd.DataFrame(FEATURE_TABLE, columns=["feature_group", "inputs", "available_when_forecast_is_issued", "treatment"]), "availability_feature_table")

        rows, base_rows, md_rows = [], [], []
        for origin in C.ORIGINS:
            _, test0 = split_at_origin(df, origin)
            for vname, (data, feats, start) in variants.items():
                if vname == "B_mdperiod" and origin not in MD_ORIGINS:
                    continue
                train, test = split_at_origin(data, origin)
                if start is not None:
                    train = train[train["Date"] >= start].reset_index(drop=True)
                scales = series_scales(split_at_origin(df, origin)[0])  # same MASE scale for every variant
                for name in models:
                    t0 = time.time()
                    pred, met = fit_metrics(name, params.get(name, {}), feats, train, test, scales)
                    rows.append({"origin": origin, "variant": vname, "model": name, "n_train": len(train), "n_test": len(test),
                                 "train_weeks": int(train["Date"].nunique()), **met, "fit_seconds": time.time() - t0})
                    log.info("%s %-10s %-6s WMAE=%.1f (train=%d, %.0fs)", origin, vname, name, met["WMAE"], len(train), time.time() - t0)
                    if name == engine:
                        save_predictions(pd.concat([test[C.KEYS + ["IsHoliday", C.TARGET]].reset_index(drop=True), pd.Series(pred, name="pred")], axis=1), f"{name}_{vname}_{origin}")
            train, test = split_at_origin(df, origin)
            t = naive_baselines(train, test); scales = series_scales(train)
            for b in ["naive1", "snaive", "series_mean"]:
                base_rows.append({"origin": origin, "model": b, **all_metrics(t, t[b].values, scales)})
            md_rows.append({"origin": origin, "train_share_rows_with_recorded_markdown": float((train[MDR].max(axis=1) == 1).mean()),
                            "test_share_rows_with_recorded_markdown": float((test[MDR].max(axis=1) == 1).mean()),
                            "train_weeks_with_recorded_markdown": int(train.loc[train[MDR].max(axis=1) == 1, "Date"].nunique()),
                            "train_weeks": int(train["Date"].nunique())})
        res = pd.DataFrame(rows); base = pd.DataFrame(base_rows)
        save_table(res, "availability_metrics"); save_table(base, "availability_baselines"); save_table(pd.DataFrame(md_rows), "markdown_recorded_share")

        # ---- summary: WMAE per origin, four-origin mean, change against B_full ----------------
        wide = res.pivot_table(index=["model", "variant"], columns="origin", values="WMAE")
        full = wide.xs("B_full", level="variant")
        summ = wide.copy()
        summ["mean_WMAE_available_origins"] = wide.mean(axis=1)
        four = wide.dropna().mean(axis=1); summ["mean_WMAE_4_origins"] = four.reindex(summ.index)
        for o in C.ORIGINS:
            summ[f"pct_vs_B_full_{o}"] = [pct(wide.loc[(m, v), o], full.loc[m, o]) if pd.notna(wide.loc[(m, v), o]) else np.nan for m, v in wide.index]
        summ["pct_vs_B_full_mean_4_origins"] = [pct(four.get((m, v), np.nan), full.loc[m].mean()) for m, v in wide.index]
        summ = summ.reset_index(); save_table(summ, "availability_summary")
        log.info("WMAE by variant\n%s", summ[["model", "variant"] + C.ORIGINS + ["mean_WMAE_4_origins", "pct_vs_B_full_mean_4_origins"]].round(1).to_string())

        # ---- against the naive references on the same windows ------------------------------------
        bw = base.pivot_table(index="model", columns="origin", values="WMAE")
        vs = []
        for (m, v), r in wide.iterrows():
            for o in C.ORIGINS:
                if pd.notna(r[o]):
                    vs.append({"model": m, "variant": v, "origin": o, "WMAE": r[o], "naive1_WMAE": bw.loc["naive1", o], "snaive_WMAE": bw.loc["snaive", o],
                               "pct_vs_naive1": pct(r[o], bw.loc["naive1", o]), "pct_vs_snaive": pct(r[o], bw.loc["snaive", o]),
                               "beats_naive1": bool(r[o] < bw.loc["naive1", o]), "beats_snaive": bool(r[o] < bw.loc["snaive", o])})
        save_table(pd.DataFrame(vs), "availability_vs_baselines")

        # ---- reproduction of the reference run with B_full ---------------------------------------
        if not C.SMOKE:
            ref = ref_table("rolling_origin_metrics")
            chk = res[res["variant"] == "B_full"].merge(ref[["origin", "model", "WMAE"]], on=["origin", "model"], suffixes=("", "_ref"))
            chk["rel_diff"] = (chk["WMAE"] / chk["WMAE_ref"] - 1).abs()
            refb = ref[ref["model"].isin(["naive1", "snaive", "series_mean"])][["origin", "model", "WMAE"]].merge(base[["origin", "model", "WMAE"]], on=["origin", "model"], suffixes=("_ref", ""))
            refb["rel_diff"] = (refb["WMAE"] / refb["WMAE_ref"] - 1).abs()
            chk = pd.concat([chk[["origin", "model", "WMAE", "WMAE_ref", "rel_diff"]], refb[["origin", "model", "WMAE", "WMAE_ref", "rel_diff"]]], ignore_index=True)
            save_table(chk, "availability_repro_check")
            man.add(repro_max_rel_diff=float(chk["rel_diff"].max()))
            log.info("reproduction of reference run: max relative WMAE difference = %.2e\n%s", chk["rel_diff"].max(), chk.round(6).to_string())
        log.info("E16 done")


if __name__ == "__main__":
    main()
