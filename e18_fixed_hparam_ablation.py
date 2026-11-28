"""E18: feature ablation at fixed hyper-parameters (main origin).

In the paper the four feature sets do not share hyper-parameters: A and B_nolag use the frozen set-A values,
A_lag and B use the frozen set-B values. The step A -> A_lag therefore mixes the effect of the history
features with a change of hyper-parameters. Here every feature set is fitted with BOTH frozen parameter sets,
which gives history-only and indicator-only comparisons at fixed hyper-parameters:

  history-only   : A -> A_lag   and  B_nolag -> B     (same parameters on both sides)
  indicator-only : A -> B_nolag and  A_lag  -> B      (same parameters on both sides)
  joint (paper)  : A with set-A parameters -> A_lag with set-B parameters

Nothing is tuned here. Outputs: ablation_fixed_hparams (long), ablation_fixed_hparams_effects (wide),
ablation_fixed_repro_check (the four cells that already exist in the reference run).
"""
import time

import pandas as pd

from common import config as C
from common.data import split_at_origin
from common.io import Manifest, get_logger, save_table
from common.metrics import series_scales
from common.supp import fit_metrics, frozen_params, get_dataset, models_to_run, pct, ref_table

SETS = {"A": C.FEATURES_A, "A_lag": C.FEATURES_A_LAG, "B_nolag": C.FEATURES_B_NOLAG, "B": C.FEATURES_B}
PAPER_PARAMS = {"A": "A", "B_nolag": "A", "A_lag": "B", "B": "B"}


def main():
    log = get_logger("e18_fixed_hparam_ablation")
    with Manifest("e18_fixed_hparam_ablation") as man:
        df = get_dataset(log)
        train, test = split_at_origin(df, C.MAIN_ORIGIN); scales = series_scales(train)
        frozen = {p: frozen_params(p) for p in ["A", "B"]}
        models = models_to_run()
        rows = []
        for name in models:
            for pset in ["A", "B"]:
                if name == "linear" and pset == "B":
                    continue  # OLS has no hyper-parameters; one fit per feature set is enough
                for fs, feats in SETS.items():
                    t0 = time.time()
                    _, met = fit_metrics(name, frozen[pset].get(name, {}), feats, train, test, scales)
                    rows.append({"model": name, "feature_set": fs, "params_from_set": pset, "used_in_paper": PAPER_PARAMS[fs] == pset or name == "linear",
                                 **met, "fit_seconds": time.time() - t0})
                    log.info("%-6s %-7s params=%s WMAE=%.1f", name, fs, pset, met["WMAE"])
        res = pd.DataFrame(rows); save_table(res, "ablation_fixed_hparams")

        eff = []
        for name in models:
            g = res[res["model"] == name]
            cell = lambda fs, p: float(g[(g["feature_set"] == fs) & (g["params_from_set"] == ("A" if name == "linear" else p))]["WMAE"].iloc[0])
            row = {"model": name}
            for p in ["A", "B"]:
                row[f"WMAE_A_params{p}"] = cell("A", p); row[f"WMAE_A_lag_params{p}"] = cell("A_lag", p)
                row[f"WMAE_B_nolag_params{p}"] = cell("B_nolag", p); row[f"WMAE_B_params{p}"] = cell("B", p)
                row[f"history_only_pct_A_to_A_lag_params{p}"] = float(pct(cell("A_lag", p), cell("A", p)))
                row[f"history_only_pct_B_nolag_to_B_params{p}"] = float(pct(cell("B", p), cell("B_nolag", p)))
                row[f"indicator_only_pct_A_to_B_nolag_params{p}"] = float(pct(cell("B_nolag", p), cell("A", p)))
                row[f"indicator_only_pct_A_lag_to_B_params{p}"] = float(pct(cell("B", p), cell("A_lag", p)))
            row["joint_pct_A_paramsA_to_A_lag_paramsB_paper"] = float(pct(cell("A_lag", "B"), cell("A", "A")))
            row["joint_pct_A_paramsA_to_B_paramsB_paper"] = float(pct(cell("B", "B"), cell("A", "A")))
            eff.append(row)
        eff = pd.DataFrame(eff); save_table(eff, "ablation_fixed_hparams_effects")
        cols = ["model", "joint_pct_A_paramsA_to_A_lag_paramsB_paper", "history_only_pct_A_to_A_lag_paramsA", "history_only_pct_A_to_A_lag_paramsB",
                "history_only_pct_B_nolag_to_B_paramsA", "history_only_pct_B_nolag_to_B_paramsB", "indicator_only_pct_A_lag_to_B_paramsB", "indicator_only_pct_A_to_B_nolag_paramsA"]
        log.info("effects on main-origin WMAE (%%)\n%s", eff[cols].round(2).to_string())

        if not C.SMOKE:
            ref = ref_table("model_metrics_main")[["feature_set", "model", "WMAE"]]
            chk = res[res["used_in_paper"]].merge(ref, on=["feature_set", "model"], suffixes=("", "_ref"))
            chk["rel_diff"] = (chk["WMAE"] / chk["WMAE_ref"] - 1).abs()
            save_table(chk[["model", "feature_set", "params_from_set", "WMAE", "WMAE_ref", "rel_diff"]], "ablation_fixed_repro_check")
            man.add(repro_max_rel_diff=float(chk["rel_diff"].max()))
            log.info("reproduction of the paper cells: max relative WMAE difference = %.2e", chk["rel_diff"].max())
        log.info("E18 done")


if __name__ == "__main__":
    main()
