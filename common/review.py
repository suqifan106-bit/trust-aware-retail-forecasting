"""Ranking utilities shared by E14 (weekly review budgets) and E15 (sensitivity).

Two ranking modes are supported on the same rows:
  * window : rank all rows of a scope together (the retrospective ranking used in the paper);
  * weekly : rank the forecasts of each target week separately and review the top b share of that week.
Ties are broken by a fixed random key (seeded), not by row order.
"""
import numpy as np
import pandas as pd

from . import config as C

BUDGETS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


def load_review_rows(ref_pred, engine, min_cal_obs=4):
    """Decision-review rows of the reference run plus a historical-residual risk score.

    hist_ratio = mean absolute calibration error of the SAME series (out-of-sample, before the origin)
    divided by the calibration MAE of the forecast's tier. Series with fewer than `min_cal_obs`
    calibration observations fall back to 1.0 (the tier average).
    """
    d = ref_pred("decision_review_rows")
    parts = []
    for o, g in d.groupby("origin", sort=False):
        cal = ref_pred(f"{engine}_B_{o}_calibration")
        cal["ae"] = (cal[C.TARGET] - cal["pred"]).abs()
        s = cal.groupby(["Store", "Dept"])["ae"].agg(cal_series_mae="mean", cal_obs="count").reset_index()
        g = g.merge(s, on=["Store", "Dept"], how="left")
        ok = g["cal_obs"].fillna(0) >= min_cal_obs
        g["hist_ratio"] = np.where(ok, g["cal_series_mae"] / g["tier_mae_cal"], 1.0)
        g["hist_fallback"] = (~ok).astype(int)
        parts.append(g)
    d = pd.concat(parts, ignore_index=True)
    d["week"] = d["origin"].astype(str) + "|" + d["Date"].dt.strftime("%Y-%m-%d")
    d["tiebreak"] = np.random.default_rng(C.SEED).random(len(d))
    return d


def combined_score(d, w2=2.0, w3=2.0, w4=2.0):
    return d["T1_ratio"].values + w2 * d["T2"].values + w4 * d["T4"].values + w3 * d["T3_score"].values


def base_scores(d):
    return {
        "predicted_sales": d["pred"].values.astype(float),
        "T1_only": d["T1_ratio"].values.astype(float),
        "hist_residual": d["hist_ratio"].values.astype(float),
        "T1+T2+T4": combined_score(d, w3=0.0),
        "T1+T2+T3+T4": combined_score(d),
        "T3_only": d["T3_score"].values.astype(float),
    }


def select_top(score, tiebreak, k):
    """Boolean mask of the k highest scores; ties resolved by the tiebreak key."""
    mask = np.zeros(len(score), bool)
    if k > 0:
        order = np.lexsort((tiebreak, -np.asarray(score, float)))
        mask[order[:k]] = True
    return mask


def select(d, score, budget, mode, tiebreak=None):
    """Selection mask for one budget. mode='window' ranks all rows of d together; mode='weekly' ranks per week."""
    tb = d["tiebreak"].values if tiebreak is None else tiebreak
    score = np.asarray(score, float)
    if mode == "window":
        return select_top(score, tb, int(round(budget * len(d))))
    mask = np.zeros(len(d), bool)
    for _, idx in d.groupby("week", sort=False).indices.items():
        mask[idx] = select_top(score[idx], tb[idx], int(round(budget * len(idx))))
    return mask


def recall_precision(large, mask):
    hits = int(large[mask].sum()); n_large = int(large.sum()); k = int(mask.sum())
    return {"reviewed": k, "n_large": n_large, "hits": hits,
            "recall": hits / n_large if n_large else np.nan, "precision": hits / k if k else np.nan}


def random_recall(d, large, budget, mode, n_seeds):
    """Mean and s.d. of recall for a random ranking over n_seeds seeds."""
    rs = []
    for s in range(n_seeds):
        key = np.random.default_rng(C.SEED + 1000 + s).random(len(d))
        rs.append(recall_precision(large, select(d, key, budget, mode, tiebreak=key))["recall"])
    return float(np.mean(rs)), float(np.std(rs, ddof=1)) if n_seeds > 1 else 0.0


def tie_share_at_cutoff(d, score, budget, mode):
    """Share of ranking units (window or weeks) whose cut-off falls inside a group of tied scores."""
    score = np.asarray(score, float)
    groups = [np.arange(len(d))] if mode == "window" else list(d.groupby("week", sort=False).indices.values())
    tied = 0
    for idx in groups:
        k = int(round(budget * len(idx)))
        if 0 < k < len(idx):
            s = np.sort(score[idx])[::-1]
            tied += int(s[k - 1] == s[k])
    return tied / len(groups)
