"""E19: forecasting accuracy across input variants and hyper-parameter sets, all origins, all five models.

The primary configuration restricts inputs to information available at forecast release and reports target-week
external variables as an informational upper bound / sensitivity check. The main pipeline therefore tunes and selects
the engine on the KNOWN inputs only. This script puts the three input variants side by side:

  B_known  : sales history, store attributes, calendar, holiday calendar (primary in run04)
  B_lagged : set B with every external covariate and markdown field replaced by the value recorded for the same
             store seven days earlier (latest record observable at issuance)
  B_full   : set B with the target-week records of the external covariates and markdowns (upper bound)

and fits each variant with BOTH frozen hyper-parameter sets, so that differences between variants can be read at
identical hyper-parameters:

  params_known : frozen set-B values of the reference run of this run (REF_RUN, tuned on B_known before the earliest origin)
  params_full  : frozen set-B values of the full-variant run (ALT_REF_RUN = run02, tuned on B_full before the earliest origin)

Nothing is tuned or selected here. Outputs: variant_cross_metrics (long), variant_cross_summary (wide),
variant_cross_vs_baselines, variant_cross_repro_check.
"""
import time

import numpy as np
import pandas as pd

from common import config as C
from common.data import split_at_origin
from common.io import Manifest, get_logger, load_table, save_table
from common.metrics import series_scales
from common.supp import (ALT_REF_RUN, REF_RUN, alt_table, fit_metrics, frozen_params, get_dataset, lag_external,
                         models_to_run, pct)


def main():
    log = get_logger("e19_input_variants")
    with Manifest("e19_input_variants", {"ref_run": REF_RUN, "alt_ref_run": ALT_REF_RUN}) as man:
        df = get_dataset(log)
        df_lag = lag_external(df)
        assert len(df_lag) == len(df) and (df_lag[C.KEYS].values == df[C.KEYS].values).all()
        variants = {"B_known": (df, C.KNOWN_FEATURES_B), "B_lagged": (df_lag, C.FULL_FEATURES_B), "B_full": (df, C.FULL_FEATURES_B)}
        psets = {"params_known": frozen_params("B"), "params_full": frozen_params("B", alt_table("best_hyperparameters"))}
        models = models_to_run()
        man.add(models=models, n_inputs_raw={k: len(v[1]) for k, v in variants.items()}, external_lag_days=7,
                params={k: {m: v.get(m, {}) for m in models} for k, v in psets.items()})
        rows = []
        for origin in C.ORIGINS:
            scales = series_scales(split_at_origin(df, origin)[0])
            for vname, (data, feats) in variants.items():
                train, test = split_at_origin(data, origin)
                for name in models:
                    for pname, params in psets.items():
                        if name == "linear" and pname == "params_full":
                            continue  # OLS has no hyper-parameters
                        t0 = time.time()
                        _, met = fit_metrics(name, params.get(name, {}), feats, train, test, scales)
                        rows.append({"origin": origin, "variant": vname, "model": name, "params_from": "none" if name == "linear" else pname,
                                     "n_train": len(train), "n_test": len(test), **met, "fit_seconds": time.time() - t0})
                        log.info("%s %-8s %-6s %-12s WMAE=%.1f (%.0fs)", origin, vname, name, pname, met["WMAE"], time.time() - t0)
        res = pd.DataFrame(rows); save_table(res, "variant_cross_metrics")

        wide = res.pivot_table(index=["model", "params_from", "variant"], columns="origin", values="WMAE")[C.ORIGINS]
        summ = wide.copy(); summ["mean_WMAE_4_origins"] = wide.mean(axis=1)
        ref = summ.xs("B_known", level="variant")
        for o in C.ORIGINS + ["mean_WMAE_4_origins"]:
            summ[f"pct_vs_B_known_{o}"] = [float(pct(summ.loc[(m, p, v), o], ref.loc[(m, p), o])) for m, p, v in summ.index]
        summ = summ.reset_index(); save_table(summ, "variant_cross_summary")
        log.info("WMAE by variant and hyper-parameter set\n%s",
                 summ[["model", "params_from", "variant"] + C.ORIGINS + ["mean_WMAE_4_origins", "pct_vs_B_known_mean_WMAE_4_origins"]].round(1).to_string())

        # ---- against the naive references of this run on the same windows -----------------------
        base = load_table("baseline_metrics_all_origins")
        bw = base.pivot_table(index="model", columns="origin", values="WMAE")
        vs = []
        for (m, p, v), r in wide.iterrows():
            for o in C.ORIGINS:
                vs.append({"model": m, "params_from": p, "variant": v, "origin": o, "WMAE": r[o], "naive1_WMAE": bw.loc["naive1", o], "snaive_WMAE": bw.loc["snaive", o],
                           "beats_naive1": bool(r[o] < bw.loc["naive1", o]), "beats_snaive": bool(r[o] < bw.loc["snaive", o])})
        save_table(pd.DataFrame(vs), "variant_cross_vs_baselines")

        # ---- reproduction: B_known/params_known = rolling-origin table of this run; B_full/params_full = run02 ----
        chk = []
        own = load_table("rolling_origin_metrics")[["origin", "model", "WMAE"]]
        a = res[(res["variant"] == "B_known") & (res["params_from"].isin(["params_known", "none"]))].merge(own, on=["origin", "model"], suffixes=("", "_ref"))
        chk.append(a.assign(reference=f"{REF_RUN} rolling_origin_metrics"))
        if not C.SMOKE:
            alt = alt_table("rolling_origin_metrics")[["origin", "model", "WMAE"]]
            b = res[(res["variant"] == "B_full") & (res["params_from"].isin(["params_full", "none"]))].merge(alt, on=["origin", "model"], suffixes=("", "_ref"))
            chk.append(b.assign(reference=f"{ALT_REF_RUN} rolling_origin_metrics"))
        chk = pd.concat(chk, ignore_index=True)
        chk["rel_diff"] = (chk["WMAE"] / chk["WMAE_ref"] - 1).abs()
        save_table(chk[["reference", "origin", "variant", "model", "params_from", "WMAE", "WMAE_ref", "rel_diff"]], "variant_cross_repro_check")
        man.add(repro_max_rel_diff=float(chk["rel_diff"].max()))
        log.info("reproduction checks: max relative WMAE difference = %.2e", chk["rel_diff"].max())
        log.info("E19 done")


if __name__ == "__main__":
    main()
