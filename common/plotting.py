"""Shared figure style.

IEEE graphics guidance (IEEE Access LaTeX template, "Accepted Fonts Within Figures" and
"Using Labels Within Figures"): use Times New Roman, Helvetica, Arial, Cambria or Symbol,
embed all fonts, keep labels legible at about 8-10 pt, and size figures to one column
(about 3.5 in) or the full page width (about 7.16 in). The same font and size are used in
every figure here: a Times face (matching the body text of the paper) at 8 pt, drawn at the
final printed size so that no scaling is applied when the figure is included.

Figures carry no titles; captions are written in LaTeX. Multi-panel figures use (a), (b) labels.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FONT_SIZE = 8
COL_WIDTH = 3.36     # in; IEEE Access \columnwidth = 242.7 pt
PAGE_WIDTH = 6.90    # in; IEEE Access \textwidth = 505.1 pt
SERIF = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"]

PALETTE = ["#1f4e79", "#c0504d", "#4f9d69", "#e08a1e", "#7f5fa0", "#5a5a5a", "#2aa1b3", "#8c564b"]


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": SERIF,
        "font.size": FONT_SIZE, "axes.labelsize": FONT_SIZE, "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE, "ytick.labelsize": FONT_SIZE, "legend.fontsize": FONT_SIZE,
        "legend.title_fontsize": FONT_SIZE, "figure.titlesize": FONT_SIZE,
        "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif", "mathtext.it": "Liberation Serif:italic", "mathtext.bf": "Liberation Serif:bold",
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "lines.linewidth": 1.0, "lines.markersize": 3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.3, "grid.linewidth": 0.5,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.3,
        "figure.dpi": 150, "savefig.dpi": 600,
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return plt


def new_fig(w=COL_WIDTH, h=2.4, nrows=1, ncols=1, **kw):
    setup()
    return plt.subplots(nrows, ncols, figsize=(w, h), **kw)


def panel_label(ax, letter, x=-0.02, y=1.02):
    """(a), (b) labels in the upper-left corner, outside the axes."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontsize=FONT_SIZE)


def thousands(ax, axis="y"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def beeswarm(ax, shap_values, X, names, max_display=15, row_height=0.4, cmap="coolwarm", seed=0):
    """SHAP summary (beeswarm) drawn with the shared style.

    Points are binned along the SHAP axis and stacked symmetrically within each bin, as in the
    shap library; colour shows the feature value scaled to its 5th-95th percentile range.
    """
    rng = np.random.default_rng(seed)
    order = np.argsort(np.abs(shap_values).mean(axis=0))[::-1][:max_display]
    for pos, j in enumerate(order[::-1]):
        s = shap_values[:, j]; x = X[:, j].astype(float)
        lo, hi = np.nanpercentile(x, [5, 95])
        if hi <= lo:
            lo, hi = np.nanmin(x), np.nanmax(x)
        c = np.clip((x - lo) / (hi - lo if hi > lo else 1.0), 0, 1)
        nbins = 100
        span = s.max() - s.min()
        quant = np.round(nbins * (s - s.min()) / (span if span > 0 else 1.0))
        inds = np.argsort(quant + rng.standard_normal(len(s)) * 1e-6)
        ys = np.zeros(len(s)); layer = 0; last = None
        for ind in inds:
            if quant[ind] != last:
                layer = 0
            ys[ind] = np.ceil(layer / 2) * ((layer % 2) * 2 - 1)
            layer += 1; last = quant[ind]
        ys *= 0.9 * (row_height / (np.max(np.abs(ys)) + 1))
        ax.scatter(s, pos + ys, c=c, cmap=cmap, vmin=0, vmax=1, s=1.5, linewidths=0, rasterized=True)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([names[j] for j in order[::-1]])
    ax.axvline(0, color="#888888", lw=0.6, zorder=0)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="y", visible=False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = plt.colorbar(sm, ax=ax, ticks=[0, 1], aspect=40, pad=0.02)
    cb.ax.set_yticklabels(["Low", "High"]); cb.set_label("Feature value", labelpad=-6)
    cb.outline.set_linewidth(0.4)
    return order
