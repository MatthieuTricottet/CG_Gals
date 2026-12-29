"""Quenching and morphology in the same catalogue split in two ways."""

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np


ROWS = (
    ("selected", "Primary sample"),
    ("left_out", "Other CGs"),
    ("all", "All CGs"),
    ("complete", "No missing member"),
    ("incomplete", "Missing members"),
)
# What the comparison holds fixed: marker, colour, fill and label. Figure 1 uses the same ones.
MARKERS = dict(
    without=("^", ".62", "white", r"Neither $R$ nor $D_\perp$"),
    radial=("s", ".36", "white", r"$R$ only"),
    distance=("o", "#222222", "#222222", r"$R$ and $D_\perp$"),
)


def _figure(parent):
    """Keep the parent population between its two partitions, on common axes."""
    fig = Figure(figsize=(7.08, 2.70))
    y = np.arange(len(ROWS))[::-1]
    samples = [parent[key] for key, _ in ROWS]
    panels = [
        ("low", .306, r"(a) Quenched, $M_\star < 10^{10}\,\mathrm{M}_\odot$"),
        ("high", .690, r"(b) Quenched early types, $M_\star \geq 10^{10}\,\mathrm{M}_\odot$"),
    ]
    for side, left, title in panels:
        ax = fig.add_axes([left, .17, .297, .655])
        ax.set_title(title, fontsize=8.6, pad=5, x=.39)
        ax.set(xlim=(-24, 33), xticks=[-20, -10, 0, 10, 20, 30], ylim=(-.5, 4.5), yticks=[])
        ax.tick_params(axis="x", top=True, direction="in", length=2.6, pad=3, labelsize=8)
        ax.grid(axis="x", color=".88", lw=.45)
        ax.axvline(0, color=".32", lw=.85, zorder=2)
        rows = [sample[side] for sample in samples]
        for offset, (key, (marker, colour, fill, label)) in zip((.25, 0, -.25), MARKERS.items()):
            lo, values, hi = np.array([[row[key][k] for k in ("low", "estimate", "high")] for row in rows]).T
            ax.errorbar(values, y + offset, xerr=[values - lo, hi - values], label=label,
                        color=colour, mfc=fill, fmt=marker, ms=4, mew=.9, capsize=1.6, lw=1, zorder=3)
        # Observed counts share the vertical positions of their adjusted differences.
        for yi, row in zip(y, rows):
            ax.text(-.13, yi, f"{row['events']}/{row['n']}", transform=ax.get_yaxis_transform(),
                    ha="center", va="center")
        if side == "low":
            fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.50, 1.02),
                       ncol=3, frameon=False, handlelength=2.2, fontsize=8.5)
            for yi, (_, name), row in zip(y, ROWS, samples):
                ax.text(-1.01, yi, name, transform=ax.get_yaxis_transform(), va="center")
                ax.text(-.35, yi, str(row["cgs"]), transform=ax.get_yaxis_transform(), va="center", ha="center")
            ax.text(-1.01, 1.05, "Sample", transform=ax.transAxes)
            ax.text(-.35, 1.05, "CGs", transform=ax.transAxes, ha="center")
        # Divide the two partitions from the pooled sample, including the counts.
        for level in (1.5, 2.5):
            ax.axhline(level, xmin=-1.02 if side == "low" else -.25, color=".73", lw=.55, clip_on=False)
    fig.text(.63, .024, "CG minus ordinary fraction (percentage points)", ha="center", fontsize=8.8)
    return fig


def render(parent, path):
    """Write the two-column A&A figure directly from completed.parent_sample."""
    with mpl.rc_context({"savefig.bbox": "standard", "font.family": "serif", "font.size": 8,
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.linewidth": .6}):
        _figure(parent).savefig(path, metadata={"CreationDate": None})
