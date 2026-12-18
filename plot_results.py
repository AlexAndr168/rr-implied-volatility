"""Draw the two-panel research figure from experiment.py."""

from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

# Line style and marker carry the same information as colour.
SERIES = (
    ("forward", "RR2", "Forward centre, RR2", "#BA4B29", "-", "o"),
    ("forward", "matched", "Forward centre, single tree", "#4D668C", "--", "s"),
    ("strike", "RR2", "Strike centre, RR2", "#00756D", "-", "D"),
)


def plot(sample, summary, path):
    fig, (strike_ax, depth_ax) = plt.subplots(1, 2, figsize=(13.5, 6.9))
    fig.subplots_adjust(left=0.075, right=0.97, bottom=0.21, top=0.69, wspace=0.29)
    ink = "#182D43"
    muted = "#4C6175"
    fig.text(0.047, 0.919, "How the grid affects implied volatility",
             fontsize=22, weight="bold", color=ink)
    fig.text(0.048, 0.86,
             "Synthetic European calls  /  Equal terminal-state counts per contract  /  1 bp = 0.01 percentage point",
             fontsize=11, color=muted)
    for ax in (strike_ax, depth_ax):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#ADBDCB")
        ax.tick_params(axis="both", labelsize=10, colors=muted, length=0, pad=7)
        ax.grid(axis="y", color="#DDE5EC", linewidth=0.8)
        ax.set_axisbelow(True)

    strike_ax.set_title("Error across strikes at 20% volatility", loc="left",
                        fontsize=13, pad=16, color=ink, weight="bold")
    depth_ax.set_title("Error across all 549 contracts", loc="left",
                       fontsize=13, pad=16, color=ink, weight="bold")
    handles = []
    for centre, method, label, colour, style, marker in SERIES:
        cross = [r for r in sample if (r["centre"], r["method"]) == (centre, method)]
        aggregate = [r for r in summary if (r["centre"], r["method"]) == (centre, method)]
        strike_ax.plot([r["strike"] for r in cross], [r["iv_error_bp"] for r in cross],
                       color=colour, ls=style, lw=2, marker=marker, ms=3, markevery=5)
        line, = depth_ax.plot([r["n"] for r in aggregate], [r["iv_rmse_bp"] for r in aggregate],
                              color=colour, ls=style, marker=marker, lw=2.3, ms=5.5, label=label)
        handles.append(line)
    strike_ax.set_xlabel("Strike  ·  one year to expiry", labelpad=12, color=ink, fontsize=11)
    strike_ax.set_ylabel("Signed volatility error (bp)", labelpad=9, color=ink, fontsize=11)
    strike_ax.set_ylim(-33, 33)
    strike_ax.set_xlim(74, 139)
    depth_ax.set_xscale("log", base=2)
    depth_ax.set_yscale("log")
    depth_ax.xaxis.set_major_locator(FixedLocator(sorted({row["n"] for row in summary})))
    depth_ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    depth_ax.yaxis.set_major_locator(FixedLocator([1e-6, 1e-4, 1e-2, 1, 100]))
    depth_ax.set_ylim(1e-6, 150)
    depth_ax.set_xlabel("Finest RR2 depth", labelpad=12, color=ink, fontsize=11)
    depth_ax.set_ylabel("Volatility RMSE (bp, log scale)", labelpad=9, color=ink, fontsize=11)
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.041, 0.805),
               ncol=3, fontsize=10.5, labelcolor=ink, frameon=False, handlelength=3.0)
    fig.text(0.048, 0.043,
             "At depth 64, the three RR2 grids and the 113-step single tree each use 227 terminal states. "
             "The single tree is resized at each depth.",
             fontsize=10, color=muted)
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)
