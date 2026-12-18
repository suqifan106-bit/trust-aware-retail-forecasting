"""Paper figures for the first-round revision (run04), drawn from saved results only (no model is refitted).

Same style as the submitted manuscript: Times face, 8 pt, final printed size, no in-figure titles, no thousands
separators; full-width figures are 5.45 in wide (MDPI text width). Figures 6, 9, 10 and 11 use the redrawn versions
of the submitted manuscript (symmetric-log SHAP axis, two-line seed labels, legend above the panels).
Run after run_r1.sh:  RUN_ID=run04 INPUT_VARIANT=known python make_paper_figures_r1.py
Output: results/<RUN_ID>/figures_paper/<name>.pdf / .png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import common.plotting as P
P.PAGE_WIDTH = 5.45
import make_paper_figures as M  # noqa: E402  (must be imported after the width is set)
from common import config as C  # noqa: E402
from common.io import get_logger, save_fig  # noqa: E402
from common.plotting import COL_WIDTH, new_fig, panel_label  # noqa: E402

LIN = 100.0
NAMES = [("random", "Random", "#aaaaaa", "-"), ("predicted_sales", "Predicted sales", "#e08a1e", "-"), ("hist_residual", "Historical residual", "#8c564b", "-."),
         ("T3_only", "T3 only", "#7f5fa0", ":"), ("T1_only", "T1 only", "#4f9d69", "--"), ("T1+T2+T4", "T1+T2+T4", "#1f4e79", "-"), ("T1+T2+T3+T4", "T1+T2+T3+T4", "#c0504d", "-")]


def fwd(v):
    return np.sign(v) * np.log10(1.0 + np.abs(v) / LIN)


def fig_shap_summary_symlog():
    z = np.load(M.S / f"shap_{M.engine()}_B_{C.MAIN_ORIGIN}.npz", allow_pickle=True)
    sv, X, names = z["shap_values"], z["x"], list(z["columns"])
    fig, ax = new_fig(COL_WIDTH, 3.4)
    rng = np.random.default_rng(0)
    order = np.argsort(np.abs(sv).mean(axis=0))[::-1][:15]
    tall = fwd(sv[:, order]); lo_all, hi_all = tall.min(), tall.max()
    for pos, j in enumerate(order[::-1]):
        s = sv[:, j]; t = fwd(s); x = X[:, j].astype(float)
        lo, hi = np.nanpercentile(x, [5, 95])
        if hi <= lo:
            lo, hi = np.nanmin(x), np.nanmax(x)
        c = np.clip((x - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
        quant = np.round(100 * (t - lo_all) / (hi_all - lo_all))
        inds = np.argsort(quant + rng.standard_normal(len(s)) * 1e-6)
        ys = np.zeros(len(s)); layer = 0; last = None
        for ind in inds:
            if quant[ind] != last:
                layer = 0
            ys[ind] = np.ceil(layer / 2) * ((layer % 2) * 2 - 1); layer += 1; last = quant[ind]
        ys *= 0.9 * (0.4 / (np.max(np.abs(ys)) + 1))
        ax.scatter(s, pos + ys, c=c, cmap="coolwarm", vmin=0, vmax=1, s=1.5, linewidths=0, rasterized=True)
    ax.set_xscale("symlog", linthresh=LIN, linscale=1.0)
    ticks = [-10000, -1000, -100, 0, 100, 1000, 10000, 100000]
    ax.set_xticks(ticks); ax.set_xticklabels(["$-10^4$", "", "$-10^2$", "0", "$10^2$", "", "$10^4$", "$10^5$"]); ax.minorticks_off()
    ax.set_yticks(range(len(order))); ax.set_yticklabels([names[j] for j in order[::-1]])
    ax.axvline(0, color="#888888", lw=0.6, zorder=0); ax.set_ylim(-0.6, len(order) - 0.4); ax.grid(axis="y", visible=False)
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    cb = plt.colorbar(sm, ax=ax, ticks=[0, 1], aspect=40, pad=0.02); cb.ax.set_yticklabels(["Low", "High"]); cb.set_label("Feature value", labelpad=-6); cb.outline.set_linewidth(0.4)
    ax.set_xlabel("SHAP value (symmetric log scale)")
    save_fig(fig, "shap_summary", subdir=M.OUT)


def fig_stability_two_line_labels():
    orig = plt.Axes.set_xticklabels

    def patched(self, labels, **kw):
        if any(str(l).startswith("Seed") for l in labels):
            labels = [str(l).replace(" ", "\n") for l in labels]; kw.pop("rotation", None); kw["ha"] = "center"
        return orig(self, labels, **kw)
    plt.Axes.set_xticklabels = patched
    try:
        M.fig_stability()
    finally:
        plt.Axes.set_xticklabels = orig


def _recall_panels(tab, value, xlabel, name):
    fig, axes = new_fig(5.45, 2.85, nrows=1, ncols=2, sharey=True)
    for ax, sc, letter in [(axes[0], "pooled_4_origins", "a"), (axes[1], f"origin_{C.MAIN_ORIGIN}", "b")]:
        for k, lab, col, ls in NAMES:
            g = tab[(tab["scope"] == sc) & (tab["strategy"] == k)].sort_values("budget")
            ax.plot(g["budget"] * 100, g[value] * 100, marker="o", color=col, ls=ls, label=lab)
        ax.set_xlabel(xlabel); panel_label(ax, letter, y=1.06)
    axes[0].set_ylabel("Recall of large-error forecasts (%)")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncol=4)
    save_fig(fig, name, subdir=M.OUT)


def fig_recall_pooled():
    _recall_panels(pd.read_csv(M.T / "review_window_vs_weekly.csv"), "recall_window", "Review budget (% of forecasts)", "review_recall_curves")


def fig_recall_weekly():
    _recall_panels(pd.read_csv(M.T / "review_weekly_summary.csv"), "micro_recall", "Weekly review budget (% of forecasts)", "review_recall_weekly")


def main():
    log = get_logger("make_paper_figures_r1")
    failed = []
    for f in [M.fig_wmae_featureset, M.fig_rolling, M.fig_error_heatmap, M.fig_shap_bar, fig_shap_summary_symlog, M.fig_waterfall,
              M.fig_fidelity, fig_stability_two_line_labels, fig_recall_pooled, fig_recall_weekly]:
        try:
            f(); log.info("%s done", f.__name__)
        except Exception as ex:  # a figure must never stop the run; the tables are the deliverable
            failed.append(f.__name__); log.exception("%s FAILED: %r", f.__name__, ex)
    log.info("paper figures written to %s | failed: %s", C.RESULTS_DIR / M.OUT, failed or "none")


if __name__ == "__main__":
    main()
