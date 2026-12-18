"""Regenerate every data figure used in the paper from saved results (no model is refitted).

Style: common.plotting (Times face, 8 pt, final printed size, no in-figure titles).
Run after E0-E13:  RUN_ID=main python make_paper_figures.py
Output: results/<RUN_ID>/figures_paper/<name>.pdf / .png
"""
import json

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter

from common import config as C
from common.io import get_logger, save_fig
from common.metrics import wmae
from common.plotting import COL_WIDTH, PAGE_WIDTH, beeswarm, new_fig, panel_label, thousands

T = C.RESULTS_DIR / "tables"
P = C.RESULTS_DIR / "predictions"
S = C.RESULTS_DIR / "shap"
OUT = "figures_paper"
SHORT = {"linear": "OLS", "ridge": "Ridge", "rf": "RF", "xgb": "XGBoost", "lgbm": "LightGBM"}
LAB = {"linear": "OLS", "ridge": "Ridge", "rf": "Random forest", "xgb": "XGBoost", "lgbm": "LightGBM",
       "naive1": "Naive-1 (last week)", "snaive": "Seasonal naive", "series_mean": "Series mean"}
STY = {"linear": ("#9db5cc", "-"), "ridge": ("#5a5a5a", ":"), "rf": ("#4f9d69", "-"), "xgb": ("#c0504d", "-"),
       "lgbm": ("#7f5fa0", "-"), "naive1": ("#e08a1e", "--"), "snaive": ("#8c564b", "--")}
ORIGIN_LAB = {"2011-10-07": "Oct 2011", "2012-01-06": "Jan 2012", "2012-04-13": "Apr 2012", "2012-07-13": "Jul 2012"}


def engine():
    return json.load(open(T / "best_model.json"))["best_model"]


def fig_wmae_featureset():
    m = pd.read_csv(T / "model_metrics_main.csv")
    order = [s for s in ["A", "B_nolag", "A_lag", "B"] if s in set(m["feature_set"])]
    labels = {"A": "Set A (no sales history)", "B_nolag": "Set B without history", "A_lag": "Set A with history", "B": "Set B"}
    cols = {"A": "#9db5cc", "B_nolag": "#c9b3d6", "A_lag": "#7fb59a", "B": "#1f4e79"}
    piv = m.pivot(index="model", columns="feature_set", values="WMAE").reindex(C.MODELS)[order]
    fig, ax = new_fig(COL_WIDTH, 2.6)
    xs = np.arange(len(piv)); w = 0.8 / len(order)
    for j, c in enumerate(order):
        ax.bar(xs + (j - (len(order) - 1) / 2) * w, piv[c], w, label=labels[c], color=cols[c])
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[k] for k in piv.index])
    ax.set_yscale("log"); ax.set_ylabel("WMAE (log scale)"); ax.grid(axis="x", visible=False)
    ax.set_yticks([1000, 2000, 5000, 10000, 20000]); ax.yaxis.set_minor_formatter(NullFormatter()); thousands(ax)
    ax.set_ylim(800, 25000)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save_fig(fig, "wmae_by_model_featureset", subdir=OUT)


def fig_rolling():
    d = pd.read_csv(T / "rolling_origin_metrics.csv")
    fig, ax = new_fig(COL_WIDTH, 3.1)
    for m in ["linear", "ridge", "rf", "xgb", "lgbm", "naive1", "snaive"]:
        x = d[d["model"] == m].sort_values("origin")
        lab = LAB[m] + (" (engine)" if m == engine() else "")
        ax.plot([ORIGIN_LAB[o] for o in x["origin"]], x["WMAE"], marker="o", color=STY[m][0], ls=STY[m][1], label=lab)
    ax.set_ylabel("WMAE (13-week test window)"); ax.set_xlabel("Forecast origin")
    thousands(ax); ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save_fig(fig, "rolling_origin_wmae", subdir=OUT)


def fig_error_heatmap():
    eng = engine()
    df = pd.read_parquet(P / "full_features.parquet", columns=C.KEYS + list(C.HOLIDAY_WEEKS)); df["Date"] = pd.to_datetime(df["Date"])
    meta = df[C.KEYS + list(C.HOLIDAY_WEEKS)]
    d = pd.concat([pd.read_parquet(P / f"{eng}_B_{o}.parquet").assign(origin=o) for o in C.ORIGINS], ignore_index=True)
    d["Date"] = pd.to_datetime(d["Date"])
    d = d.merge(meta, on=C.KEYS, how="left")
    d["Sales quintile"] = pd.qcut(d[C.TARGET].rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    d["Holiday"] = "None"
    for h, lab in [("is_superbowl", "Super Bowl"), ("is_laborday", "Labor Day"), ("is_thanksgiving", "Thanksgiving"), ("is_christmas", "Christmas")]:
        d.loc[d[h] == 1, "Holiday"] = lab
    fig, axes = new_fig(COL_WIDTH, 4.5, nrows=2, ncols=1)
    for ax, col, letter, levels in [(axes[0], "Sales quintile", "a", ["Q1", "Q2", "Q3", "Q4", "Q5"]),
                                    (axes[1], "Holiday", "b", ["None", "Super Bowl", "Labor Day", "Thanksgiving", "Christmas"])]:
        piv = pd.Series({k: wmae(g[C.TARGET], g["pred"], g["IsHoliday"]) for k, g in d.groupby(["origin", col], observed=True)}).unstack(level=1)
        piv = piv.reindex(index=C.ORIGINS, columns=levels)
        im = ax.imshow(piv.values, cmap="Reds", aspect="auto")
        ax.set_xticks(range(len(levels))); ax.set_xticklabels(levels, rotation=25 if col == "Holiday" else 0, ha="right" if col == "Holiday" else "center")
        ax.set_yticks(range(len(C.ORIGINS))); ax.set_yticklabels([ORIGIN_LAB[o] for o in C.ORIGINS])
        ax.set_xlabel(col); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        vmax = np.nanmax(piv.values)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", color="white" if v > 0.6 * vmax else "black")
                else:
                    ax.text(j, i, "-", ha="center", va="center")
        cb = fig.colorbar(im, ax=ax, aspect=15, pad=0.02); cb.set_label("WMAE"); cb.outline.set_linewidth(0.4)
        cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        panel_label(ax, letter)
    save_fig(fig, "error_heatmap_segment", subdir=OUT)


def fig_shap_bar():
    g = pd.read_csv(T / "shap_global_importance.csv").head(15)
    fig, ax = new_fig(COL_WIDTH, 3.0)
    ax.barh(g["feature"][::-1], g["mean_abs_shap_mean"][::-1], xerr=g["mean_abs_shap_std"][::-1], color="#1f4e79",
            error_kw={"lw": 0.6, "capsize": 1.5})
    ax.set_xscale("log"); ax.set_xlabel("Mean |SHAP value| (log scale)"); ax.grid(axis="y", visible=False)
    save_fig(fig, "shap_bar", subdir=OUT)


def fig_shap_summary():
    z = np.load(S / f"shap_{engine()}_B_{C.MAIN_ORIGIN}.npz", allow_pickle=True)
    fig, ax = new_fig(COL_WIDTH, 3.4)
    beeswarm(ax, z["shap_values"], z["x"], list(z["columns"]), max_display=15)
    ax.set_xlabel("SHAP value (contribution to the forecast)"); thousands(ax, "x")
    save_fig(fig, "shap_summary", subdir=OUT)


def fig_waterfall(case=4, k=8):
    lc = pd.read_csv(T / "local_shap_cases.csv"); x = lc[lc["case"] == case]
    base = float(x["base_value"].iloc[0]); pred = float(x["predicted"].iloc[0]); actual = float(x["actual"].iloc[0])
    x = x.reindex(x["shap_value"].abs().sort_values(ascending=False).index)
    top = x.head(k); rest = x.iloc[k:]["shap_value"].sum()
    labels = [f"{r.feature} = {r.feature_value:.0f}" for r in top.itertuples()] + [f"{len(x) - k} other features"]
    vals = list(top["shap_value"]) + [rest]
    fig, ax = new_fig(COL_WIDTH, 3.0)
    cum = base
    for i, v in enumerate(vals):
        ax.barh(i, v, left=cum, color="#1f4e79" if v >= 0 else "#c0504d", height=0.6)
        ax.text(max(cum, cum + v, pred if abs(v) < 0.05 * pred else 0) + 0.015 * pred, i, f"{v:+.0f}", va="center", ha="left")
        cum += v
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.axvline(base, color="#888888", ls="--", lw=0.8, label=f"Base value ({base:.0f})")
    ax.axvline(pred, color="black", lw=0.8, label=f"Forecast ({pred:.0f})")
    ax.axvline(actual, color="#e08a1e", ls=":", lw=1.0, label=f"Actual ({actual:.0f})")
    ax.set_xlabel("Weekly sales"); thousands(ax, "x"); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, pred * 1.22)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    save_fig(fig, "shap_waterfall_case4", subdir=OUT)


def fig_fidelity():
    r = pd.read_csv(T / "fidelity_permutation.csv")
    fig, ax = new_fig(COL_WIDTH, 2.9)
    for m in C.MODELS:
        g = r[r["model"] == m]
        lab = LAB[m] + (" (engine)" if m == engine() else "")
        ax.errorbar(g["k"], g["delta_top_mean"], yerr=g["delta_top_std"], marker="o", color=STY[m][0], ls=STY[m][1], capsize=1.5, label=lab)
    ctrl = r.groupby("k")["delta_random_mean"].mean()
    ax.plot(ctrl.index, ctrl.values, color="black", ls="--", label="Random-$k$ control (mean)")
    ax.set_xlabel("Number of top-ranked SHAP features permuted ($k$)"); ax.set_ylabel("Increase in WMAE (%)")
    ax.set_xticks(sorted(r["k"].unique())); thousands(ax)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save_fig(fig, "fidelity_permutation", subdir=OUT)


def fig_stability():
    bo = pd.read_csv(T / "shap_importance_by_origin.csv")
    seeds = pd.read_csv(T / "stability_rankings_by_seed.csv")
    main = bo[bo["origin"] == C.MAIN_ORIGIN].sort_values("mean_abs_shap", ascending=False)
    feats = list(main["feature"].head(15))
    cols, labels = [], []
    for o in C.ORIGINS:
        r = bo[bo["origin"] == o].sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        cols.append(pd.Series(np.arange(1, len(r) + 1), index=r["feature"]).reindex(feats)); labels.append(ORIGIN_LAB[o])
    for sid, g in seeds.groupby("id"):
        r = g.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        cols.append(pd.Series(np.arange(1, len(r) + 1), index=r["feature"]).reindex(feats)); labels.append(f"Seed {C.SEED + int(sid)}")
    mat = pd.concat(cols, axis=1).values
    fig, ax = new_fig(PAGE_WIDTH, 2.9)
    im = ax.imshow(mat, cmap="viridis_r", aspect="auto", vmin=1, vmax=max(20, np.nanmax(mat)))
    ax.set_yticks(range(len(feats))); ax.set_yticklabels(feats)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.axvline(len(C.ORIGINS) - 0.5, color="white", lw=2)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", color="white" if mat[i, j] > 12 else "black")
    ax.set_xlabel("Forecast origin (left) and retraining seed at the main origin (right)")
    cb = fig.colorbar(im, ax=ax, aspect=25, pad=0.01); cb.set_label("Rank"); cb.outline.set_linewidth(0.4)
    save_fig(fig, "stability_rank_heatmap", subdir=OUT)


def fig_recall():
    c = pd.read_csv(T / "review_recall_curves.csv")
    names = [("random", "Random", "#aaaaaa", "-"), ("tier_only (predicted sales)", "Predicted sales", "#e08a1e", "-"),
             ("T3 only (disagreement score)", "T3 only", "#7f5fa0", ":"), ("T1 only (instability ratio)", "T1 only", "#4f9d69", "--"),
             ("T1+T2+T4 score", "T1+T2+T4", "#1f4e79", "-"), ("T1+T2+T3+T4 score", "T1+T2+T3+T4", "#c0504d", "-")]
    fig, axes = new_fig(PAGE_WIDTH, 2.6, nrows=1, ncols=2, sharey=True)
    for ax, sc, letter in [(axes[0], "pooled_4_origins", "a"), (axes[1], "main_origin", "b")]:
        for k, lab, col, ls in names:
            g = c[(c["scope"] == sc) & (c["strategy"] == k)]
            ax.plot(g["review_rate"] * 100, g["large_error_recall"] * 100, marker="o", color=col, ls=ls, label=lab)
        ax.set_xlabel("Review budget (% of forecasts)"); panel_label(ax, letter)
    axes[0].set_ylabel("Recall of large-error forecasts (%)"); axes[0].legend(loc="upper left")
    save_fig(fig, "review_recall_curves", subdir=OUT)


def main():
    log = get_logger("make_paper_figures")
    for f in [fig_wmae_featureset, fig_rolling, fig_error_heatmap, fig_shap_bar, fig_shap_summary, fig_waterfall,
              fig_fidelity, fig_stability, fig_recall]:
        f(); log.info("%s done", f.__name__)
    log.info("paper figures written to %s", C.RESULTS_DIR / OUT)


if __name__ == "__main__":
    main()
