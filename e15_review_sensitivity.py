"""E15: sensitivity of the review results to the large-error threshold and to the score weights.

No model is refitted. On the decision-review rows of the reference run:
  * large-error multiplier c in {2, 3, 4}: a forecast is a large error when |error| > c x calibration MAE of its tier
    (the paper uses c = 3);
  * score weights for T2, T3 and T4 in  score = r1 + w2*T2 + w4*T4 + w3*d3  (the paper uses 2, 2, 2).
    The schemes are fixed in advance; none is selected on the test rows.
Every combination is evaluated under window ranking (paper) and weekly ranking, for the pooled four origins and
for the main origin. Random ranking is averaged over several seeds.
Outputs: review_sensitivity (long), review_sensitivity_t3_increment (T3 increment by c and scheme),
         review_score_ties (distinct values of the scores and ties at the cut-off).
"""
import numpy as np
import pandas as pd

from common import config as C
from common.io import Manifest, get_logger, save_table
from common.review import combined_score, load_review_rows, random_recall, recall_precision, select, tie_share_at_cutoff
from common.supp import REF_RUN, ref_engine, ref_pred

C_VALUES = [2.0, 3.0, 4.0]
SCHEMES = {  # name: (w2, w3, w4)
    "all_2 (paper)": (2, 2, 2), "all_1": (1, 1, 1), "all_4": (4, 4, 4),
    "T2=1": (1, 2, 2), "T2=4": (4, 2, 2), "T3=1": (2, 1, 2), "T3=4": (2, 4, 2), "T4=1": (2, 2, 1), "T4=4": (2, 2, 4),
}
BUDGETS = [0.10, 0.15, 0.20, 0.25]
N_SEEDS = 5 if C.SMOKE else 20


def main():
    log = get_logger("e15_review_sensitivity")
    with Manifest("e15_review_sensitivity", {"c_values": C_VALUES, "schemes": {k: list(v) for k, v in SCHEMES.items()}, "n_seeds_random": N_SEEDS, "ref_run": REF_RUN}):
        d = load_review_rows(ref_pred, ref_engine()["best_model"])
        rows, inc = [], []
        for scope, sub in [("pooled_4_origins", d.reset_index(drop=True)), ("main_origin", d[d["origin"] == C.MAIN_ORIGIN].reset_index(drop=True))]:
            for c in C_VALUES:
                large = (sub["ae"].values > c * sub["tier_mae_cal"].values).astype(int)
                for mode in ["window", "weekly"]:
                    for b in BUDGETS:
                        common = {"scope": scope, "c": c, "ranking": mode, "budget": b, "base_rate": float(large.mean()), "n_large": int(large.sum())}
                        for name, sc in [("predicted_sales", sub["pred"].values), ("T1_only", sub["T1_ratio"].values), ("hist_residual", sub["hist_ratio"].values)]:
                            rows.append({**common, "scheme": "-", "strategy": name, **recall_precision(large, select(sub, sc, b, mode))})
                        r_mean, r_sd = random_recall(sub, large, b, mode, N_SEEDS)
                        rows.append({**common, "scheme": "-", "strategy": "random", "recall": r_mean, "random_sd_over_seeds": r_sd})
                        for sname, (w2, w3, w4) in SCHEMES.items():
                            full = recall_precision(large, select(sub, combined_score(sub, w2, w3, w4), b, mode))
                            no3 = recall_precision(large, select(sub, combined_score(sub, w2, 0.0, w4), b, mode))
                            rows.append({**common, "scheme": sname, "strategy": "T1+T2+T3+T4", **full})
                            rows.append({**common, "scheme": sname, "strategy": "T1+T2+T4", **no3})
                            inc.append({**common, "scheme": sname, "w2": w2, "w3": w3, "w4": w4, "recall_with_T3": full["recall"], "recall_without_T3": no3["recall"],
                                        "t3_increment": full["recall"] - no3["recall"]})
        res = pd.DataFrame(rows); inc = pd.DataFrame(inc)
        save_table(res, "review_sensitivity"); save_table(inc, "review_sensitivity_t3_increment")

        key = res[(res["scope"] == "pooled_4_origins") & (res["budget"] == 0.25) & (res["scheme"].isin(["-", "all_2 (paper)"]))]
        log.info("recall at 25%% (pooled), paper weights\n%s", key.pivot_table(index=["ranking", "strategy"], columns="c", values="recall").round(4).to_string())
        log.info("base rate by c\n%s", res.groupby(["scope", "c"])["base_rate"].first().round(4).to_string())
        rng_tab = inc[inc["scope"] == "pooled_4_origins"].groupby(["ranking", "budget"])["t3_increment"].agg(["min", "median", "max"])
        log.info("T3 increment over all c and weight schemes (pooled)\n%s", rng_tab.round(4).to_string())
        log.info("full-score recall over weight schemes at c=3 (pooled)\n%s",
                 res[(res["scope"] == "pooled_4_origins") & (res["c"] == 3.0) & (res["strategy"] == "T1+T2+T3+T4")].pivot_table(index=["ranking", "scheme"], columns="budget", values="recall").round(4).to_string())

        # ties: the continuous T3 score takes only a few values
        ties = [{"score": "T3_score", "distinct_values": int(d["T3_score"].nunique()), "value_counts": d["T3_score"].round(4).value_counts().sort_index().to_dict()}]
        for name, sc in [("T1_ratio", d["T1_ratio"].values), ("T1+T2+T4", combined_score(d, w3=0.0)), ("T1+T2+T3+T4", combined_score(d))]:
            row = {"score": name, "distinct_values": int(pd.Series(sc).nunique()), "share_of_rows_with_zero_score": float((sc == 0).mean())}
            for b in BUDGETS:
                row[f"tie_share_window_{int(b * 100)}"] = tie_share_at_cutoff(d, sc, b, "window"); row[f"tie_share_weekly_{int(b * 100)}"] = tie_share_at_cutoff(d, sc, b, "weekly")
            ties.append(row)
        save_table(pd.DataFrame(ties), "review_score_ties")
        log.info("E15 done")


if __name__ == "__main__":
    main()
