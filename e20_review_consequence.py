"""E20: what do the weekly review queues capture in ABSOLUTE terms, and how are review places spread over sales tiers?

Because a tier-relative large error is defined relative to the calibration MAE of the forecast's sales tier, a
"hit" is not necessarily one of the errors that matter most in absolute units. In addition, at the earliest
origin the calibration weeks lie inside the period used for hyper-parameter selection. No model is refitted here.
On the decision-review rows of the reference run, every ranking strategy is evaluated under week-by-week budgets with

  recall_tier_relative     : recall of large errors as defined in the paper (|e| > 3 x calibration MAE of the tier)
  recall_abs_large         : recall of errors with |e| > 3 x the UNTIERED calibration MAE of the same origin
  recall_top10pct_in_week  : recall of the 10 % largest absolute errors of each week (descriptive, known only ex post)
  share_abs_error_captured : absolute error of the reviewed forecasts / absolute error of all forecasts
  mae_ratio                : MAE of reviewed forecasts / MAE of forecasts not reviewed
  share_reviewed_<tier>    : how the review places are distributed over the low / normal / high sales tiers

Besides the six strategies of the paper, two rankings in sales units are evaluated (hist_residual_abs, T1_abs).
Results are given for every origin, the four origins pooled, and the three later origins pooled (the earliest origin, whose calibration
window overlaps the hyper-parameter selection period, left out).
Outputs: review_consequence, review_consequence_by_tier.
"""
import numpy as np
import pandas as pd

from common import config as C
from common.io import Manifest, get_logger, save_table
from common.review import BUDGETS, base_scores, load_review_rows, select
from common.supp import REF_RUN, ref_engine, ref_pred

N_SEEDS = 5 if C.SMOKE else 20
TIERS = ["low", "normal", "high"]


def measures(sub, mask):
    ae = sub["ae"].values
    out = {"reviewed": int(mask.sum())}
    for lab, col in [("tier_relative", "large_error"), ("abs_large", "abs_large"), ("top10pct_in_week", "top10_week")]:
        y = sub[col].values
        out[f"n_{lab}"] = int(y.sum()); out[f"recall_{lab}"] = float(y[mask].sum() / y.sum()) if y.sum() else np.nan
    out["share_abs_error_captured"] = float(ae[mask].sum() / ae.sum())
    out["mae_reviewed"] = float(ae[mask].mean()) if mask.any() else np.nan
    out["mae_not_reviewed"] = float(ae[~mask].mean()) if (~mask).any() else np.nan
    out["mae_ratio"] = out["mae_reviewed"] / out["mae_not_reviewed"] if out["mae_not_reviewed"] else np.nan
    out["mean_actual_sales_reviewed"] = float(sub[C.TARGET].values[mask].mean()) if mask.any() else np.nan
    for t in TIERS:
        out[f"share_reviewed_{t}"] = float((sub["tier"].values[mask] == t).mean()) if mask.any() else np.nan
    return out


def main():
    log = get_logger("e20_review_consequence")
    with Manifest("e20_review_consequence", {"ref_run": REF_RUN, "n_seeds_random": N_SEEDS}) as man:
        engine = ref_engine()["best_model"]
        d = load_review_rows(ref_pred, engine)
        cal_all = {}
        for o in d["origin"].unique():
            cal = ref_pred(f"{engine}_B_{o}_calibration")
            cal_all[o] = float((cal[C.TARGET] - cal["pred"]).abs().mean())
        d["cal_mae_all"] = d["origin"].map(cal_all)
        d["abs_large"] = (d["ae"] > 3 * d["cal_mae_all"]).astype(int)
        d["top10_week"] = (d["ae"] >= d.groupby("week")["ae"].transform(lambda s: s.quantile(0.9))).astype(int)
        man.add(untiered_calibration_mae=cal_all, rate_tier_relative=float(d["large_error"].mean()), rate_abs_large=float(d["abs_large"].mean()),
                share_of_abs_large_in_high_tier=float((d.loc[d["abs_large"] == 1, "tier"] == "high").mean()),
                share_of_tier_relative_in_high_tier=float((d.loc[d["large_error"] == 1, "tier"] == "high").mean()))
        log.info("rows=%d tier-relative rate=%.4f absolute-large rate=%.4f untiered calibration MAE=%s", len(d), d["large_error"].mean(), d["abs_large"].mean(),
                 {k: round(v) for k, v in cal_all.items()})

        scopes = [(f"origin_{o}", d[d["origin"] == o]) for o in C.ORIGINS]
        scopes += [("pooled_4_origins", d), ("pooled_3_origins_without_earliest", d[d["origin"] != C.ORIGINS[0]])]
        rows, tier_rows = [], []
        for scope, sub in scopes:
            sub = sub.reset_index(drop=True)
            # two extra rankings in SALES UNITS (not divided by the tier's calibration MAE): the series's mean absolute
            # calibration error and its recent week-to-week change. They show what the same signals select when the
            # aim is absolute error rather than tier-relative error.
            scores = {**base_scores(sub), "hist_residual_abs": (sub["hist_ratio"] * sub["tier_mae_cal"]).values.astype(float),
                      "T1_abs": sub["recent_naive_mae"].fillna(0).values.astype(float)}
            base = {"scope": scope, "rows": len(sub), "weeks": int(sub["week"].nunique()), "rate_tier_relative": float(sub["large_error"].mean()),
                    "rate_abs_large": float(sub["abs_large"].mean())}
            for b in BUDGETS:
                for name, sc in scores.items():
                    mask = select(sub, sc, b, "weekly")
                    rows.append({**base, "budget": b, "strategy": name, **measures(sub, mask)})
                    if b in (0.10, 0.25):
                        for t in TIERS:
                            g = sub["tier"].values == t
                            tier_rows.append({"scope": scope, "budget": b, "strategy": name, "tier": t, "rows": int(g.sum()),
                                              "mean_actual_sales": float(sub.loc[g, C.TARGET].mean()), "mae": float(sub.loc[g, "ae"].mean()),
                                              "n_tier_relative": int(sub.loc[g, "large_error"].sum()), "n_abs_large": int(sub.loc[g, "abs_large"].sum()),
                                              "reviewed": int((mask & g).sum()), "review_rate_in_tier": float((mask & g).sum() / g.sum()),
                                              "recall_tier_relative_in_tier": float(sub.loc[mask & g, "large_error"].sum() / max(sub.loc[g, "large_error"].sum(), 1)),
                                              "recall_abs_large_in_tier": float(sub.loc[mask & g, "abs_large"].sum() / sub.loc[g, "abs_large"].sum()) if sub.loc[g, "abs_large"].sum() else np.nan,
                                              "share_abs_error_of_scope_captured": float(sub.loc[mask & g, "ae"].sum() / sub["ae"].sum())})
                rnd = []
                for s in range(N_SEEDS):
                    key = np.random.default_rng(C.SEED + 1000 + s).random(len(sub))
                    rnd.append(measures(sub, select(sub, key, b, "weekly", tiebreak=key)))
                rows.append({**base, "budget": b, "strategy": "random", **pd.DataFrame(rnd).mean().to_dict()})
        res = pd.DataFrame(rows); save_table(res, "review_consequence"); save_table(pd.DataFrame(tier_rows), "review_consequence_by_tier")
        cols = ["scope", "strategy", "recall_tier_relative", "recall_abs_large", "recall_top10pct_in_week", "share_abs_error_captured", "mae_ratio", "share_reviewed_high"]
        show = res[(res["budget"] == 0.25) & res["scope"].isin(["pooled_4_origins", "pooled_3_origins_without_earliest"])]
        log.info("25%% weekly budget\n%s", show[cols].round(4).to_string())
        log.info("E20 done")


if __name__ == "__main__":
    main()
