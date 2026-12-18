"""Two additional paper figures drawn from saved tables only.

  protocol_timeline   selection period with its three CV validation blocks, and for every origin the calibration fit,
                      the calibration window and the test window
  review_tradeoff     under 25 % weekly quotas: recall of tier-relative large errors against the share of total
                      absolute error that falls in the review queue, for every ranking strategy

Same style as the other paper figures (Times face, 8 pt, final printed size, no titles, 5.45 in text width).
Run:  RUN_ID=run04 INPUT_VARIANT=known python make_paper_figures_r1_extra.py
"""
import matplotlib.dates as mdates
import pandas as pd

import common.plotting as P
P.PAGE_WIDTH = 5.45
from common import config as C  # noqa: E402
from common.io import get_logger, save_fig  # noqa: E402
from common.plotting import new_fig, panel_label  # noqa: E402

T = C.RESULTS_DIR / "tables"; OUT = "figures_paper"
COL = {"select": "#b8b8b8", "cv": "#7f5fa0", "fit": "#9fb6cd", "cal": "#e08a1e", "test": "#1f4e79", "hol": "#c0504d"}
OLAB = {"2011-10-07": "Origin Oct 2011", "2012-01-06": "Origin Jan 2012", "2012-04-13": "Origin Apr 2012 (main)", "2012-07-13": "Origin Jul 2012"}
WEEK = pd.Timedelta(days=7)


def fig_protocol_timeline():
    pr = pd.read_csv(T / "protocol_dates.csv"); cv = pd.read_csv(T / "protocol_cv_folds.csv"); hw = pd.read_csv(T / "holiday_weeks.csv")
    d = lambda s: pd.Timestamp(s)
    fig, ax = new_fig(5.45, 2.6)
    bar = lambda y, a, b, c, h=0.56, **kw: ax.barh(y, (d(b) + WEEK - d(a)).days, left=mdates.date2num(d(a)), height=h, color=c, edgecolor="white", linewidth=0.4, **kw)
    y0 = len(pr)
    bar(y0, pr["selection_start"].iloc[0], pr["selection_end"].iloc[0], COL["select"], label="Selection period, training only")
    for i, r in cv.iterrows():
        bar(y0, r["validation_start"], r["validation_end"], COL["cv"], label="CV validation block" if i == 0 else None)
        mid = d(r["validation_start"]) + (d(r["validation_end"]) - d(r["validation_start"])) / 2
        ax.text(mdates.date2num(mid), y0, f"fold {int(r['fold'])}", ha="center", va="center", color="white", fontsize=P.FONT_SIZE)
    for k, (_, r) in enumerate(pr.iterrows()):
        y = y0 - 1 - k
        bar(y, r["calibration_fit_start"], r["calibration_fit_end"], COL["fit"], label="Calibration fit" if k == 0 else None)
        bar(y, r["calibration_window_start"], r["calibration_window_end"], COL["cal"], label="Calibration window (13 weeks)" if k == 0 else None)
        bar(y, r["test_start"], r["test_end"], COL["test"], label="Test window (13 weeks)" if k == 0 else None)
    for i, r in hw.iterrows():
        ax.axvline(mdates.date2num(d(r["Date"]) + WEEK / 2), color=COL["hol"], lw=0.6, ls=":", zorder=0, label="Holiday week (weight 5)" if i == 0 else None)
    ax.set_yticks(range(y0, -1, -1)); ax.set_yticklabels(["Tuning and selection"] + [OLAB[o] for o in pr["origin"]])
    ax.xaxis_date(); ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.set_xlim(mdates.date2num(d("2010-01-25")), mdates.date2num(d("2012-10-20"))); ax.set_ylim(-0.6, y0 + 0.6); ax.grid(False)
    h, l = ax.get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncol=3, columnspacing=1.2)
    save_fig(fig, "protocol_timeline", subdir=OUT)


NAMES = [("random", "Random", "#aaaaaa", "o"), ("predicted_sales", "Predicted sales", "#e08a1e", "s"), ("T3_only", "T3 only", "#7f5fa0", "v"), ("T1_only", "T1 only", "#4f9d69", "^"),
         ("hist_residual", "Historical residual", "#8c564b", "D"), ("T1+T2+T4", "T1+T2+T4", "#1f4e79", "<"), ("T1+T2+T3+T4", "T1+T2+T3+T4", "#c0504d", ">"),
         ("T1_abs", "Instability, sales units", "#4f9d69", "P"), ("hist_residual_abs", "Historical residual, sales units", "#8c564b", "X")]


def fig_review_tradeoff(budget=0.25):
    rc = pd.read_csv(T / "review_consequence.csv"); rc = rc[(rc["budget"] - budget).abs() < 1e-9]
    fig, axes = new_fig(5.45, 3.0, nrows=1, ncols=2, sharey=True, sharex=True)
    for ax, sc, letter in [(axes[0], "pooled_4_origins", "a"), (axes[1], "pooled_3_origins_without_earliest", "b")]:
        g = rc[rc["scope"] == sc].set_index("strategy")
        for k, lab, col, mk in NAMES:
            hollow = k in ("T1_abs", "hist_residual_abs")
            ax.plot(100 * g.loc[k, "recall_tier_relative"], 100 * g.loc[k, "share_abs_error_captured"], marker=mk, ls="none", ms=5, color=col,
                    markerfacecolor="white" if hollow else col, markeredgewidth=1.0, label=lab)
        ax.axvline(100 * budget, color="#aaaaaa", lw=0.5, ls="--", zorder=0); ax.axhline(100 * budget, color="#aaaaaa", lw=0.5, ls="--", zorder=0)
        ax.set_xlabel("Recall of tier-relative large errors (%)"); panel_label(ax, letter)
        ax.set_xlim(15, 80); ax.set_ylim(15, 80)
    axes[0].set_ylabel("Share of absolute error reviewed (%)")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncol=3)
    save_fig(fig, "review_tradeoff", subdir=OUT)


if __name__ == "__main__":
    log = get_logger("make_paper_figures_r1_extra")
    fig_protocol_timeline(); fig_review_tradeoff()
    log.info("extra paper figures written to %s", C.RESULTS_DIR / OUT)
