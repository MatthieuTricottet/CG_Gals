"""Plot the two low-mass comparisons from audit/bgg_isolation.py."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "output" / "bgg_isolation"
INK, BLUE, RUST, TEAL = "#192f44", "#215b97", "#a23f14", "#007968"


def distributions(ax):
    hosts = pd.read_csv(ROOT / "hosts.csv")
    samples = [
        (hosts[hosts.cg], "Compact groups", BLUE, "-"),
        (hosts[~hosts.cg], "Ordinary groups", TEAL, "--"),
        (hosts[hosts.isolated.eq(True)], "Ordinary, Hickson cut", RUST, "-."),
    ]
    ax.set_title("A    Distance to the nearest bright neighbour", loc="left", pad=15)
    for group, name, color, line in samples:
        x = np.sort(group.d)
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(
            np.r_[0, x, 2500],
            np.r_[0, y, 1],
            where="post",
            label=f"{name}  ({len(x)})",
            color=color,
            lw=1.75,
            ls=line,
        )
        ax.plot(np.median(x), 0.5, "o", ms=6, color=color, mec="white", mew=0.7)
    ax.axhline(0.5, color=INK, lw=0.5, ls=":", zorder=0)
    ax.set(
        xlim=(0, 2000),
        ylim=(0, 1.02),
        ylabel="Cumulative fraction of hosts",
        xlabel=r"Projected distance from the BGG, $D_\perp$  (proper kpc)",
    )
    ax.set_xticks(np.arange(0, 2001, 400))
    ax.legend(loc="lower right", frameon=False, handlelength=2.8)
    ax.grid(axis="y", alpha=0.13)
    ax.text(
        0.98,
        0.37,
        "Host medians (kpc)",
        transform=ax.transAxes,
        ha="right",
        fontsize=9,
        color=INK,
    )
    for x, (group, _, color, _) in zip([0.66, 0.82, 0.98], samples):
        ax.text(
            x,
            0.305,
            str(round(group.d.median())),
            transform=ax.transAxes,
            ha="right",
            fontsize=11,
            weight="bold",
            color=color,
        )


def contrasts(ax):
    model = (
        pd.read_csv(ROOT / "fits.csv")
        .query("metric=='d' and mass=='low'")
        .set_index("sample")
    )
    matched = (
        pd.read_csv(ROOT / "direct.csv")
        .query("metric=='d' and mass=='low' and caliper==0.20")
        .set_index("sample")
    )
    ax.set_title("B    Low-mass satellites", loc="left", pad=15)
    ax.axvline(0, color=INK, lw=0.9, zorder=-1)
    ax.axhline(1.5, color=INK, lw=0.55, alpha=0.3)
    labels = []
    for i, (name, sample) in enumerate(
        [("All 160 CGs", "pooled"), ("110 catalogue CGs", "catalogue")]
    ):
        m = model.loc[sample]
        d = matched.loc[sample]
        labels.extend(
            [
                f"{name}\nModel,  n = {int(m.n)}",
                f"Same targets\nMatched,  n = {int(d.n)}",
            ]
        )
        for j, (col, key, color, mark) in enumerate(
            [
                ("baseline", "matched_before", INK, "o"),
                ("adjusted", "matched_after", RUST, "s"),
            ]
        ):
            top = 3 - 2 * i + 0.13 - j * 0.26
            for y, est, lo, hi in [
                (top, m[col], m[col] - m[col + "_95"], m[col] + m[col + "_95"]),
                (top - 1, d[key], d[key + "_lo"], d[key + "_hi"]),
            ]:
                ax.errorbar(
                    est,
                    y,
                    xerr=[[est - lo], [hi - est]],
                    fmt=mark,
                    color=color,
                    ms=6,
                    lw=1.5,
                    capsize=3,
                )
                ax.text(
                    8.7,
                    y,
                    f"{est:+.1f}".replace("-", "−"),
                    ha="right",
                    va="center",
                    color=color,
                    fontsize=9.5,
                )
    ax.set_yticks([3, 2, 1, 0], labels)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set(
        xlim=(-26, 9),
        ylim=(-0.53, 3.55),
        xticks=[-25, -20, -15, -10, -5, 0, 5],
        xlabel=r"$f_{\rm Q,CG} - f_{\rm Q,ordinary}$  (percentage points)",
    )
    ax.grid(axis="x", alpha=0.12)
    ax.legend(
        [Line2D([0], [0], color=c, marker=m) for c, m in [(INK, "o"), (RUST, "s")]],
        [r"Without $D_\perp$", r"With $D_\perp$"],
        frameon=False,
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1.03, 1.02),
        borderaxespad=0,
        handlelength=1.4,
        columnspacing=1.1,
    )


def main():
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": INK,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.7, 5.9))
    fig.subplots_adjust(left=0.069, right=0.985, bottom=0.252, top=0.797, wspace=0.48)
    fig.text(
        0.069,
        0.932,
        "Projected isolation and satellite quenching",
        size=17,
        weight="bold",
    )
    distributions(left)
    contrasts(right)
    fig.text(
        0.069,
        0.095,
        r"A    Each measured host counts once. The Hickson subset is part of the ordinary sample. Neighbours may belong to the same halo.",
        size=9.5,
    )
    fig.text(
        0.069,
        0.048,
        r"B    Each row keeps the same CG satellites ($M_\star < 10^{10}\,M_\odot$). Direct matching requires at least three ordinary hosts. Bars show nominal 95% intervals.",
        size=9.5,
    )
    fig.savefig(ROOT / "bgg_isolation.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
