"""E14: review routing under strict week-by-week budgets.

The paper ranks forecasts retrospectively over a whole 13-week window or over the four windows pooled.
Here every target week is ranked on its own: only the forecasts of that week compete for that week's
review places. No model is refitted; the rows come from the reference run (decision_review_rows).

Strategies (identical rows, identical budgets, identical tie rule):
  random (mean over seeds) | predicted_sales | T1_only | hist_residual | T1+T2+T4 | T1+T2+T3+T4 | T3_only
Outputs (tables):
  review_weekly_rows        one row per origin x week x budget x strategy
  review_weekly_summary     micro recall / precision and weekly mean, s.d., min, max per scope
  review_weekly_increment   paired differences between strategies with week-block bootstrap intervals
  review_window_vs_weekly   the same strategies under window ranking (paper) and weekly ranking
  review_week_allocation    how window ranking distributes review places across weeks
  review_t2_invariance      check: dropping the holiday term leaves every weekly selection unchanged
Figure: review_recall_weekly (two panels, same style as the paper's recall curves).
"""
import numpy as np
import pandas as pd

from common import config as C
from common.io import Manifest, get_logger, save_fig, save_table
from common.plotting import new_fig, panel_label
from common.review import (BUDGETS, base_scores, combined_score, load_review_rows, random_recall,
                           recall_precision, select, tie_share_at_cutoff)
from common.supp import REF_RUN, ref_engine, ref_pred

N_SEEDS = 5 if C.SMOKE else 20
N_BOOT = 200 if C.SMOKE else 2000
PAIRS = [("T1+T2+T3+T4", "T1+T2+T4"), ("T1+T2+T4", "T1_only"), ("T1+T2+T3+T4", "T1_only"),
         ("T1+T2+T3+T4", "predicted_sales"), ("T1_only", "predicted_sales"),
         ("T1+T2+T3+T4", "hist_residual"), ("T1_only", "hist_residual"), ("hist_residual", "predicted_sales")]


def scopes(d):
    out = [(f"origin_{o}", d[d["origin"] == o].reset_index(drop=True)) for o in C.ORIGINS]
    return out + [("pooled_4_origins", d.reset_index(drop=True))]


def boot_ci(week_tab, a, b, rng, n_boot):
    """Week-block bootstrap of the micro-recall difference a - b; weeks are resampled within each origin."""
    w = week_tab.pivot_table(index=["origin", "week"], columns="strategy", values="hits")
    nl = week_tab.drop_duplicates(["origin", "week"]).set_index(["origin", "week"])["n_large"].reindex(w.index)
    diff = (w[a] - w[b]).values.astype(float); n_large = nl.values.astype(float)
    codes = pd.factorize(w.index.get_level_values("origin"))[0]
    num = np.zeros(n_boot); den = np.zeros(n_boot)
    for c in np.unique(codes):
        idx = np.where(codes == c)[0]
        draw = idx[rng.integers(0, len(idx), size=(n_boot, len(idx)))]
        num += diff[draw].sum(axis=1); den += n_large[draw].sum(axis=1)
    lo, hi = np.nanpercentile(num / np.where(den > 0, den, np.nan), [2.5, 97.5])
    return diff.sum() / n_large.sum(), lo, hi


def main():
    log = get_logger("e14_weekly_review")
    with Manifest("e14_weekly_review", {"ref_run": REF_RUN}) as man:
        engine = ref_engine()["best_model"]
        d = load_review_rows(ref_pred, engine)
        man.add(rows=len(d), weeks=int(d["week"].nunique()), hist_fallback_share=float(d["hist_fallback"].mean()),
                n_seeds_random=N_SEEDS, n_boot=N_BOOT, tie_rule="fixed random key (seed 42)")
        log.info("rows=%d weeks=%d large-error rate=%.4f hist fallback share=%.4f", len(d), d["week"].nunique(),
                 d["large_error"].mean(), d["hist_fallback"].mean())
        scores = base_scores(d)
        large = d["large_error"].values

        # ---- weekly rows ---------------------------------------------------------------
        rows = []
        wk = d.groupby("week", sort=False)
        info = wk.agg(origin=("origin", "first"), Date=("Date", "first"), holiday_week=("T2", "max"), n=("large_error", "size"),
                      n_large=("large_error", "sum"))
        for b in BUDGETS:
            masks = {k: select(d, v, b, "weekly") for k, v in scores.items()}
            for name, m in masks.items():
                hit = pd.Series(large * m).groupby(d["week"].values, sort=False).sum()
                rev = pd.Series(m.astype(int)).groupby(d["week"].values, sort=False).sum()
                for w in info.index:
                    rows.append({"origin": info.at[w, "origin"], "week": w, "Date": info.at[w, "Date"], "holiday_week": int(info.at[w, "holiday_week"]),
                                 "n": int(info.at[w, "n"]), "n_large": int(info.at[w, "n_large"]), "budget": b, "strategy": name,
                                 "reviewed": int(rev[w]), "hits": int(hit[w])})
        wt = pd.DataFrame(rows)
        wt["recall"] = np.where(wt["n_large"] > 0, wt["hits"] / wt["n_large"].replace(0, np.nan), np.nan)
        wt["precision"] = wt["hits"] / wt["reviewed"].replace(0, np.nan)
        save_table(wt, "review_weekly_rows")

        # ---- summary per scope ---------------------------------------------------------
        summ, inc, cmp_rows = [], [], []
        rng = np.random.default_rng(C.SEED)
        for scope, sub in scopes(d):
            w_sub = wt[wt["origin"].isin(sub["origin"].unique())]
            sub_scores = base_scores(sub); sub_large = sub["large_error"].values
            for b in BUDGETS:
                wb = w_sub[w_sub["budget"] == b]
                for name, g in wb.groupby("strategy", sort=False):
                    summ.append({"scope": scope, "budget": b, "strategy": name, "weeks": len(g), "reviewed": int(g["reviewed"].sum()),
                                 "n_large": int(g["n_large"].sum()), "hits": int(g["hits"].sum()),
                                 "micro_recall": g["hits"].sum() / g["n_large"].sum(), "micro_precision": g["hits"].sum() / g["reviewed"].sum(),
                                 "weekly_recall_mean": g["recall"].mean(), "weekly_recall_sd": g["recall"].std(ddof=1),
                                 "weekly_recall_min": g["recall"].min(), "weekly_recall_max": g["recall"].max(),
                                 "tie_share_at_cutoff": tie_share_at_cutoff(sub, sub_scores[name], b, "weekly")})
                r_mean, r_sd = random_recall(sub, sub_large, b, "weekly", N_SEEDS)
                summ.append({"scope": scope, "budget": b, "strategy": "random", "weeks": wb["week"].nunique(), "micro_recall": r_mean, "random_sd_over_seeds": r_sd})
                for a, c in PAIRS:
                    point, lo, hi = boot_ci(wb, a, c, rng, N_BOOT)
                    inc.append({"scope": scope, "budget": b, "strategy_a": a, "strategy_b": c, "micro_recall_diff": point, "ci_low": lo, "ci_high": hi,
                                "weeks": wb["week"].nunique(), "n_boot": N_BOOT})
                # window ranking (paper) versus weekly ranking on the same rows
                for name, sc in sub_scores.items():
                    win = recall_precision(sub_large, select(sub, sc, b, "window")); wkly = recall_precision(sub_large, select(sub, sc, b, "weekly"))
                    cmp_rows.append({"scope": scope, "budget": b, "strategy": name, "recall_window": win["recall"], "recall_weekly": wkly["recall"],
                                     "precision_window": win["precision"], "precision_weekly": wkly["precision"],
                                     "weekly_minus_window": wkly["recall"] - win["recall"]})
                rw, _ = random_recall(sub, sub_large, b, "window", N_SEEDS)
                cmp_rows.append({"scope": scope, "budget": b, "strategy": "random", "recall_window": rw, "recall_weekly": r_mean, "weekly_minus_window": r_mean - rw})
        summ = pd.DataFrame(summ); inc = pd.DataFrame(inc); cmp = pd.DataFrame(cmp_rows)
        save_table(summ, "review_weekly_summary"); save_table(inc, "review_weekly_increment"); save_table(cmp, "review_window_vs_weekly")
        show = summ[(summ["scope"].isin(["pooled_4_origins", f"origin_{C.MAIN_ORIGIN}"])) & (summ["budget"].isin([0.10, 0.25]))]
        log.info("weekly budgets\n%s", show[["scope", "budget", "strategy", "micro_recall", "weekly_recall_mean", "weekly_recall_sd"]].round(4).to_string())
        log.info("window vs weekly (pooled)\n%s", cmp[(cmp["scope"] == "pooled_4_origins") & (cmp["budget"].isin([0.10, 0.25]))].round(4).to_string())
        log.info("increments (pooled)\n%s", inc[(inc["scope"] == "pooled_4_origins") & (inc["budget"].isin([0.10, 0.25]))].round(4).to_string())

        # ---- how window ranking distributes review places across weeks -------------------
        alloc = []
        for scope, sub in scopes(d):
            for b in [0.10, 0.25]:
                for name in ["T1_only", "T1+T2+T4", "T1+T2+T3+T4", "predicted_sales"]:
                    m = select(sub, base_scores(sub)[name], b, "window")
                    g = pd.DataFrame({"week": sub["week"].values, "m": m, "hol": sub["T2"].values}).groupby("week").agg(rate=("m", "mean"), hol=("hol", "max"), n=("m", "size"), k=("m", "sum"))
                    alloc.append({"scope": scope, "budget": b, "strategy": name, "weeks": len(g), "weekly_review_rate_min": g["rate"].min(),
                                  "weekly_review_rate_median": g["rate"].median(), "weekly_review_rate_max": g["rate"].max(),
                                  "holiday_weeks": int(g["hol"].sum()), "share_of_reviews_in_holiday_weeks": g.loc[g["hol"] == 1, "k"].sum() / max(g["k"].sum(), 1),
                                  "share_of_rows_in_holiday_weeks": g.loc[g["hol"] == 1, "n"].sum() / g["n"].sum()})
        save_table(pd.DataFrame(alloc), "review_week_allocation")

        # ---- implementation check: the holiday term cannot change a within-week ordering ----
        inv = []
        for b in BUDGETS:
            with_t2 = select(d, combined_score(d), b, "weekly"); without = select(d, combined_score(d, w2=0.0), b, "weekly")
            inv.append({"budget": b, "identical_selection": bool((with_t2 == without).all()), "rows_differing": int((with_t2 != without).sum())})
        inv = pd.DataFrame(inv); save_table(inv, "review_t2_invariance")
        log.info("T2 invariance under weekly ranking\n%s", inv.to_string())
        man.add(t2_invariant=bool(inv["identical_selection"].all()))

        # ---- figure ------------------------------------------------------------------------
        names = [("random", "Random", "#aaaaaa", "-"), ("predicted_sales", "Predicted sales", "#e08a1e", "-"), ("hist_residual", "Historical residual", "#8c564b", "-."),
                 ("T3_only", "T3 only", "#7f5fa0", ":"), ("T1_only", "T1 only", "#4f9d69", "--"), ("T1+T2+T4", "T1+T2+T4", "#1f4e79", "-"), ("T1+T2+T3+T4", "T1+T2+T3+T4", "#c0504d", "-")]
        fig, axes = new_fig(5.45, 2.6, nrows=1, ncols=2, sharey=True)
        for ax, sc, letter in [(axes[0], "pooled_4_origins", "a"), (axes[1], f"origin_{C.MAIN_ORIGIN}", "b")]:
            for k, lab, col, ls in names:
                g = summ[(summ["scope"] == sc) & (summ["strategy"] == k)].sort_values("budget")
                ax.plot(g["budget"] * 100, g["micro_recall"] * 100, marker="o", color=col, ls=ls, label=lab)
            ax.set_xlabel("Weekly review budget (% of forecasts)"); panel_label(ax, letter)
        axes[0].set_ylabel("Recall of large-error forecasts (%)"); axes[0].legend(loc="upper left")
        save_fig(fig, "review_recall_weekly")
        log.info("E14 done")


if __name__ == "__main__":
    main()
