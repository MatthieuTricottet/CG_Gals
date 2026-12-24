"""Figures of the Paper II cores revision, drawn from output/cores/*.

``python -m src.cores.figures`` redraws every figure from the stored JSON and
CSV files without recomputing the analysis.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .common import FIGURES, OUT, SEED, SIZE_BINS  # noqa: E402

# The paper draws the CG sample with the restored groups. An empty prefix selects the CGs matched in full.
SAMPLE = "completed_"

STYLE = {
    "CG": dict(colour="#B2182B", marker="o", label="Compact groups"),
    "core": dict(colour="#C88A00", marker="^", label="Cores"),
    "broad4": dict(colour="#0072B2", marker="s", label="Broad cores"),
    "whole_ordinary": dict(colour="#009E73", marker="D", label="Whole ordinary groups"),
}
EDGE = "#222222"
RICHNESS = "#6A3D9A"
SINGLE, DOUBLE = 3.46, 7.08

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    }
)


def _load():
    res = json.loads((OUT / "results.json").read_text())
    gal = pd.read_csv(OUT / "galaxies.csv", dtype={"objid": "int64"})
    cg = pd.read_csv(OUT / "cg_configurations.csv")
    cores = pd.read_csv(OUT / "core_configurations.csv")
    return res, gal, cg, cores


def _ecdf(ax, x, **kw):
    x = np.sort(np.asarray(x))
    ax.step(np.r_[x[0], x], np.r_[0, np.arange(1, len(x) + 1) / len(x)], where="post", **kw)


def fig_selection(res, gal, cg, cores):
    """Mean pair separation, multiplicity by size bin and host richness."""

    broad = gal[gal.population == "broad4"].groupby("unit").agg(dm=("dm", "first"), Nelig=("Nelig", "first"))
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.15), gridspec_kw=dict(wspace=0.32))
    ax = axes[0]
    for key, d, ls in [("broad4", broad.dm, "--"), ("core", cores.dm, "-"), ("CG", cg.dm, "-")]:
        st = STYLE[key]
        short = {"broad4": "broad cores", "core": "cores", "CG": "CGs"}[key]
        _ecdf(ax, d, color=st["colour"], lw=1.2 if key != "broad4" else 1.0, ls=ls, label=f"{short} ({len(d)})")
    for b in SIZE_BINS:
        ax.axvline(b, color="0.75", lw=0.5, zorder=0)
    cap = res["selection"]["caps"]["dm"]
    ax.axvline(cap, color="0.35", lw=0.6, ls=":", zorder=0)
    ax.text(cap * 1.04, 0.62, "cap", fontsize=6.5, color="0.35", rotation=90, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(25, 1500)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"mean projected pair separation $\bar d$ (kpc)")
    ax.set_ylabel("cumulative fraction")
    samples, sample_labels = ax.get_legend_handles_labels()
    ax.text(0.03, 0.95, "(a)", transform=ax.transAxes, va="top")

    ax = axes[1]
    cells_cg = np.array(res["selection"]["cg"]["cells"], float)
    cells_co = np.array(res["selection"]["cores"]["cells"], float)
    labels = ["<100", "100–\n150", "150–\n200", r"$\geq$200"]
    x = np.arange(4)
    width = 0.36
    hatches = ["", "////", "xxxx"]
    for side, cells, off, key in [("CG", cells_cg, -width / 2 - 0.01, "CG"), ("cores", cells_co, width / 2 + 0.01, "core")]:
        share = cells / cells.sum()
        bottom = np.zeros(4)
        for k, n in enumerate((4, 5, 6)):
            ax.bar(x + off, share[:, k], width, bottom=bottom, color=STYLE[key]["colour"], alpha=[0.9, 0.55, 0.3][k], edgecolor=EDGE, lw=0.4, hatch=hatches[k], label=f"N = {n}" if side == "cores" else None)
            bottom += share[:, k]
    ax.set_xticks(x, labels)
    ax.set_xlabel(r"$\bar d$ bin (kpc)")
    ax.set_ylabel("fraction of configurations")
    ax.set_ylim(0, 0.52)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=EDGE, lw=0.4, hatch=h) for h in hatches]
    ax.legend(samples + handles, sample_labels + ["N = 4", "N = 5", "N = 6"],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=6,
              frameon=False, fontsize=6.8, handlelength=1.6,
              handletextpad=0.45, columnspacing=1.5)
    ax.text(0.03, 0.95, "(b)", transform=ax.transAxes, va="top")

    ax = axes[2]
    for key, d in [("broad4", broad.Nelig), ("core", cores.Nelig), ("CG", cg.Nelig)]:
        st = STYLE[key]
        _ecdf(ax, d, color=st["colour"], lw=1.2 if key != "broad4" else 1.0, ls="--" if key == "broad4" else "-")
    ax.set_xscale("log")
    ax.set_xlim(3.5, 200)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"eligible host members $N_{\rm elig}$")
    ax.set_ylabel("cumulative fraction")
    ax.text(0.97, 0.05, "(c)", transform=ax.transAxes, ha="right")
    fig.savefig(FIGURES / "fig_cores_selection.pdf")
    plt.close(fig)


def fig_ladder(res):
    """E-class contrasts, including the smaller richness-matched comparison.

    Drawn at the final column width with fixed margins, so that the fonts are
    printed at their nominal size.
    """

    L = res["ladder"]
    m = L["models"]
    hist = L.get("historical", {})
    paired = res["sensitivity"]["richness_pairs"]["0"]
    ncg = res["selection"]["cg"]["n_groups"]
    n4 = res["selection"]["cg"]["by_n"]["4"]
    nbr = res["selection"]["broad"]["hosts"]
    nco = res["selection"]["cores"]["hosts"]
    grey, blue, amber = "0.5", STYLE["broad4"]["colour"], STYLE["core"]["colour"]
    rows = []
    if hist.get("full"):
        rows.append(("Paper I: 62 CG$_4$ vs 703 quartets", hist["full"], None, grey))
        rows.append((r"  same, common $\langle R_{ij}\rangle$ range", hist["window_no_separation"], None, grey))
        rows.append((r"  same, at $\langle R_{ij}\rangle$ = 150 kpc", hist["separate_slopes"], None, grey))
    rows.append((f"{n4} CG$_4$ vs {nbr} broad cores", m["cg54_broad"], None, blue))
    rows.append((f"{ncg} CGs vs {nbr} broad cores", m["cg75_broad"], m["cg75_broad_context"], blue))
    rows.append((f"{ncg} CGs vs quartets of {nco} hosts", m["cg75_same_hosts_4"], m["cg75_same_hosts_4_context"], "#8C6D00"))
    rows.append((f"{ncg} CGs vs {nco} matched cores", m["cg75_cores"], m["cg75_cores_context"], amber))
    rows.append((f"{paired['pairs']} pairs, equal host richness", paired["E"], paired["E_context"], RICHNESS))
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig = plt.figure(figsize=(SINGLE, 2.75))
        ax = fig.add_axes([0.5, 0.155, 0.47, 0.74])
        y = np.arange(len(rows))[::-1].astype(float)
        for yi, (lab, a, b, col) in zip(y, rows):
            ax.errorbar(a["estimate"], yi, xerr=[[a["estimate"] - a["low"]], [a["high"] - a["estimate"]]], fmt="o", ms=4, color=col, mec=EDGE, mew=0.5, elinewidth=1.0, capsize=1.6)
            if b is not None:
                ax.plot(b["estimate"], yi - 0.3, marker="o", ms=3.8, mfc="white", mec=col, mew=1.0, ls="none")
        ax.axvline(0, color="0.4", lw=0.6)
        ax.set_yticks(y, [r[0] for r in rows], fontsize=7)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.set_ylim(-0.7, len(rows) - 0.4)
        ax.set_xlabel("E-class difference (points)")
        ax.plot([], [], "o", ms=4, color="0.3", mec=EDGE, mew=0.5, label="base model, 95% CI")
        ax.plot([], [], "o", ms=3.8, mfc="white", mec="0.3", mew=1.0, label="with host richness and halo mass")
        fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=1.2)
        fig.savefig(FIGURES / "fig_cores_ladder.pdf")
    plt.close(fig)


def _bin_stats(df, y, edges, rng, B=500, kind="mean"):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = df[(df.mass >= lo) & (df.mass < hi)].dropna(subset=[y])
        if s.host.nunique() < 3:
            out.append((np.nan,) * 4)
            continue
        hosts = s.host.unique()
        groups = [s[s.host == h][y].to_numpy() for h in hosts]
        f = np.mean if kind == "mean" else np.median
        est = f(s[y])
        bs = []
        for _ in range(B):
            pick = rng.integers(0, len(hosts), len(hosts))
            bs.append(f(np.concatenate([groups[i] for i in pick])))
        lower, upper = np.quantile(bs, [0.16, 0.84])
        if kind == "mean" and est in (0, 1):
            # With no events (or no failures), resampling hosts is degenerate.
            # Approximate score bound with perfectly correlated outcomes per host.
            from scipy.stats import norm

            counts = s.groupby("host").size().to_numpy(float)
            n_eff = counts.sum() ** 2 / (counts @ counts)
            bound = norm.ppf(.84) ** 2 / (n_eff + norm.ppf(.84) ** 2)
            lower, upper = (0, bound) if est == 0 else (1 - bound, 1)
        out.append((s.mass.median(), est, lower, upper))
    return np.array(out, float)


def fig_mass_trends(gal):
    """Satellite and BGG properties against stellar mass, compact groups and cores."""

    rng = np.random.default_rng(SEED)
    edges = np.array([9.0, 10.0, 10.5, 11.0, 12.5])
    panels = [("E", "GZ1 E fraction", "mean", 100), ("Q", "quenched fraction", "mean", 100), ("sim", r"median $\log_{10}(R_{e,r}/{\rm kpc})$", "median", 1)]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.2), gridspec_kw=dict(wspace=0.3))
    for ax, (y, lab, kind, mult) in zip(axes, panels):
        for k, (key, off) in enumerate([("CG", -0.025), ("core", 0.025)]):
            st = STYLE[key]
            d = gal[(gal.population == key) & gal.mass.notna()]
            sat = d[d.sat == 1]
            if y == "E":
                sat = sat[sat.E.notna()]
            s = _bin_stats(sat, y, edges, rng, kind=kind)
            ax.errorbar(s[:, 0] + off, mult * s[:, 1], yerr=[mult * (s[:, 1] - s[:, 2]), mult * (s[:, 3] - s[:, 1])], fmt=st["marker"] + "-", color=st["colour"], mec=EDGE, mew=0.5, ms=4, lw=0.9, elinewidth=0.8, capsize=1.2, label=f"{st['label']}, satellites")
            # All BGGs with a stellar mass in one bin, plotted at their median mass.
            b = d[d.sat == 0]
            sb = _bin_stats(b, y, np.array([-np.inf, np.inf]), rng, kind=kind)
            ax.errorbar(sb[:, 0] + off, mult * sb[:, 1], yerr=[mult * (sb[:, 1] - sb[:, 2]), mult * (sb[:, 3] - sb[:, 1])], fmt=st["marker"], mfc="white", color=st["colour"], mec=st["colour"], mew=0.9, ms=4.5, elinewidth=0.8, capsize=1.2, label=f"{st['label']}, BGGs")
        ax.set_xlabel(r"$\log_{10}(M_\star/{\rm M}_\odot)$")
        ax.set_ylabel(lab if mult == 1 else lab + " (%)")
        ax.set_xlim(9.3, 11.75)
    # No panel has a free corner: one row of legend above the three panels.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.9), ncol=4, frameon=False, fontsize=6.6, handletextpad=0.3, columnspacing=1.6)
    for ax, t in zip(axes, "abc"):
        ax.text(0.97, 0.05, f"({t})", transform=ax.transAxes, ha="right")
    fig.savefig(FIGURES / "fig_cores_mass_trends.pdf")
    plt.close(fig)


def fig_mass_interactions(res):
    """Continuous mass contrasts and separate fits on each side of 10^10 Msun."""
    split = res["mass_split"]
    panels = [
        ("ha_E_ap", r"Strong H$\alpha$", "points"),
        ("lssfr", r"$\log_{10}$ sSFR", "dex"),
        ("dn4000", r"$D_n4000$", ""),
        ("E", "GZ1 E", "points"),
    ]
    colour = "#11577E"
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.13))
    fig.subplots_adjust(left=.063, right=.985, bottom=.22, top=.80, wspace=.37)
    for ax, tag, (key, title, unit) in zip(axes, "abcd", panels):
        curve = pd.DataFrame(split["interactions"][key]["curve"])
        ax.axhline(0, color="0.35", lw=.65, ls="--")
        ax.axvline(split["low"]["limit"], color="0.6", lw=.65, ls=":")
        ax.fill_between(curve.mass, curve.low, curve.high, color="#C6E2F0", zorder=0)
        ax.plot(curve.mass, curve.estimate, color=colour, lw=1.35)
        for label in ("low", "high"):
            r = split[label][key]
            err = [[r["estimate"] - r["low"]], [r["high"] - r["estimate"]]]
            ax.errorbar(r["median_mass"], r["estimate"], yerr=err, fmt="o", ms=4.4,
                        color="#902F13", mfc="white", mew=.95, capsize=2, lw=.9)
        ax.set_title(f"({tag}) {title}" + (f" ({unit})" if unit else ""), fontsize=8)
        ax.set_xlim(curve.mass.min(), curve.mass.max())
        ax.set_xticks([9.5, 10, 10.5, 11], ["9.5", "10", "10.5", "11"])
        ax.locator_params(axis="y", nbins=5, symmetric=True)
    fig.text(.52, .013, r"$\log_{10}(M_\star/{\rm M}_\odot)$", ha="center", fontsize=9)
    fig.text(.002, .51, "CGs minus cores", rotation=90, va="center")
    fig.savefig(FIGURES / "fig_cores_mass_interactions.pdf")
    plt.close(fig)


def fig_properties(res):
    """Adjusted contrasts of galaxy properties, compact groups minus cores."""

    t = pd.DataFrame(res["properties"]["rows"])
    t = t[t.status == "ok"]
    binary = [("E", "GZ1 E class"), ("DS", r"DS18 $T\leq0$"), ("ell", "DS18 elliptical"), ("s0", "DS18 lenticular"), ("sersic", r"Sérsic $n_g>2.5$"), ("Q", "quenched"), ("Q_E", "quenched | E/S"), ("ha_E_ap", r"strong H$\alpha$ | E/S, ap."), ("agn", "BPT AGN-like")]
    cont = [("sim", r"$\log R_{e,r}$ (dex)"), ("petro", r"$\log R_{50,r}$ (dex)"), ("lssfr", r"$\log$ sSFR (dex)"), ("dn4000", r"$D_n4000$")]
    series = [("cores", "sat", STYLE["core"]["colour"], "o", "full", "satellites vs matched cores", 0.22), ("cores", "BGG", STYLE["core"]["colour"], "s", "none", "BGGs vs matched cores", 0.0), ("broad", "sat", STYLE["broad4"]["colour"], "o", "full", "satellites vs broad cores", -0.22)]
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig = plt.figure(figsize=(SINGLE, 4.0))
        top = fig.add_axes([0.37, 0.405, 0.6, 0.49])
        bottom = fig.add_axes([0.37, 0.08, 0.6, 0.21])
        for ax, items, unit in [(top, binary, "points"), (bottom, cont, "")]:
            y = np.arange(len(items))[::-1]
            for comp, pop, col, mk, fill, lab, off in series:
                for yi, (key, _) in zip(y, items):
                    r = t[(t.comparison == comp) & (t["pop"] == pop) & (t.key == key)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    ax.errorbar(r.estimate, yi + off, xerr=[[r.estimate - r.low], [r.high - r.estimate]], fmt=mk, ms=3.6, color=col, mfc=col if fill == "full" else "white", mec=col if fill != "full" else EDGE, mew=0.7, elinewidth=0.9, capsize=1.3, alpha=0.95 if comp == "cores" else 0.6, label=lab if yi == y[0] else None)
            ax.axvline(0, color="0.4", lw=0.6)
            ax.set_yticks(y, [lab for _, lab in items], fontsize=7)
            ax.tick_params(axis="y", length=0, pad=3)
            ax.set_ylim(-0.6, len(items) - 0.4)
            ax.set_xlabel("difference" + (f" ({unit})" if unit else ""))
        fig.legend(*top.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7, handletextpad=0.25, columnspacing=1.0)
        fig.savefig(FIGURES / "fig_cores_properties.pdf")
    plt.close(fig)


def fig_isolation(res, gal):
    """E fractions and sizes of the four populations of the isolation study."""

    I = res["isolation"]
    raw = I["raw"]["satellites"]
    adj = I["adjusted"]["mass_z"]["fractions"]
    arms = [("cg_whole", "whole\nCGs", "CG", True), ("cg_other", "embedded\nCGs", "CG", False), ("rg_whole", "whole\nordinary", "whole_ordinary", True), ("cores", "disjoint\ncores", "core", False)]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.0), gridspec_kw=dict(wspace=0.28, width_ratios=[1, 1.25]))
    ax = axes[0]
    for i, (key, lab, sty, whole) in enumerate(arms):
        st = STYLE[sty]
        f = raw["fractions"][key]
        lo, hi = raw["fraction_ci"][key]
        ax.errorbar(i, f, yerr=[[f - lo], [hi - f]], fmt=st["marker"], ms=5, color=st["colour"], mfc=st["colour"] if not whole else "white", mec=st["colour"] if whole else EDGE, mew=0.9, capsize=2, elinewidth=0.9)
        ax.plot(i + 0.22, adj[key], marker="x", color=st["colour"], ms=4.5, mew=1.0, ls="none")
        n = I["table"][key]
        ax.text(i, 3, f"{n['n_E']}/{n['n_es']}\n{n['hosts']} hosts", ha="center", va="bottom", fontsize=6.2)
    ax.set_xticks(range(4), [a[1] for a in arms], fontsize=6.8)
    ax.set_xlim(-0.5, 3.6)
    ax.set_ylim(0, 75)
    ax.set_ylabel("satellite GZ1 E fraction (%)")
    ax.plot([], [], "o", color="0.3", mfc="0.3", mec=EDGE, ms=4, label="observed, host bootstrap 95% CI")
    ax.plot([], [], "x", color="0.3", ms=4.5, label="adjusted for mass and redshift")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
              fontsize=6.4, handletextpad=0.3)
    ax.text(0.02, 0.95, "(a)", transform=ax.transAxes, va="top")

    ax = axes[1]
    g = gal.groupby(["population", "unit"]).agg(dm=("dm", "first"), iso=("iso", "first"), n=("n", "first"), host=("host", "first")).reset_index()
    cg = g[g.population == "CG"]
    rg = g[g.population == "whole_ordinary"]
    co = g[(g.population == "core") & ~g.host.isin(rg.host)]
    sets = [(cg[cg.iso], "CG", True, "whole CGs"), (cg[~cg.iso], "CG", False, "embedded CGs"), (rg, "whole_ordinary", True, "whole ordinary groups"), (co, "core", False, "disjoint cores")]
    for i, (d, sty, whole, lab) in enumerate(sets):
        st = STYLE[sty]
        _ecdf(ax, d.dm, color=st["colour"], lw=1.2, ls="--" if whole else "-", label=f"{lab} ({len(d)})")
    for b in SIZE_BINS:
        ax.axvline(b, color="0.8", lw=0.5, zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(25, 1500)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"mean projected pair separation $\bar d$ (kpc)")
    ax.set_ylabel("cumulative fraction")
    ax.legend(loc="lower center", frameon=False, fontsize=6.4, ncol=2, columnspacing=1.0, bbox_to_anchor=(0.5, 1.0))
    ax.text(0.02, 0.95, "(b)", transform=ax.transAxes, va="top")
    fig.savefig(FIGURES / "fig_cores_isolation.pdf")
    plt.close(fig)


ENV_ROWS = [
    ("cg", "Compact groups (CGs)", None),
    ("core", "Non-isolated compact cores", "cg_core"),
    ("extended_iso", "Isolated extended groups", "cg_extended_iso"),
    ("extended_other", "Non-isolated extended groups", "cg_extended_other"),
]
MASS_LABELS = [("low", r"$M_\star < 10^{10}\,M_\odot$"), ("high", r"$M_\star \geq 10^{10}\,M_\odot$")]
# Red and blue stand for CGs and ordinary groups in the neighbouring figures,
# so the two outcomes share one ink and differ by shape and fill.
ENDPOINTS = [("Q", "Quenched", EDGE, "s"), ("E", "Early type", "white", "o")]


def _difference(ax, row, pos, fill, marker, horizontal=False, label=None):
    value = row["estimate"]
    err = [[value - row["low"]], [row["high"] - value]]
    kwargs = dict(fmt=marker, color=EDGE, mfc=fill, ms=4.2, mew=.9, lw=.9, capsize=1.8, label=label)
    if horizontal:
        ax.errorbar(value, pos, xerr=err, **kwargs)
    else:
        ax.errorbar(pos, value, yerr=err, **kwargs)


def fig_environment(res):
    """Both properties on the same galaxies, separately by stellar mass."""
    env = res["environment"]
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig = plt.figure(figsize=(DOUBLE, 2.8))
        for x, label in [(.008, "Population"), (.313, "Hosts"), (.394, "E"), (.475, "Q"),
                         (.641, r"(a) $\Delta$E (points)"), (.877, r"(b) $\Delta$Q (points)")]:
            fig.text(x, .954, label, fontsize=7.6, va="center", ha="left" if x < .1 else "center")
        for i, (mass, label) in enumerate(MASS_LABELS):
            block = env["paired"][mass]
            top = .913 - i * .42
            fig.add_artist(plt.Line2D([.007, .986], [top, top], color=".50", lw=.5))
            fig.text(.008, top - .041, label, fontsize=8.6, va="center")
            for j, (key, name, _) in enumerate(ENV_ROWS):
                y = top - .119 - .083 * j
                row = block["observed"][key]
                fig.text(.008, y, name, fontsize=7, va="center")
                fig.text(.313, y, str(env["groups"][key]["hosts"]), ha="center", va="center", fontsize=7)
                for x, outcome in [(.394, "E"), (.475, "Q")]:
                    fig.text(x, y, f"{row[outcome]}/{row['n']}", va="center", ha="center", fontsize=7)
            for x, (key, _, fill, marker) in zip([.538, .774], reversed(ENDPOINTS)):
                fig.text(x + .103, top - .119, "CGs minus each row", ha="center", fontsize=6.9,
                         va="center", color=".30")
                ax = fig.add_axes([x, top - .4095, .206, .249])
                ax.axvline(0, color=".45", lw=.65, ls="--")
                for j, (_, _, pair) in enumerate(ENV_ROWS[1:]):
                    _difference(ax, block[key]["contrasts"][pair], 2 - j, fill, marker, horizontal=True)
                ax.set(ylim=(-.5, 2.5), xlim=(-45, 46), xticks=[-40, -20, 0, 20, 40], yticks=[])
                ax.tick_params(pad=1.4, top=False, bottom=bool(i), labelbottom=bool(i))
        fig.savefig(FIGURES / "fig_cores_environment.pdf")
        plt.close(fig)


def fig_halo():
    """Compare one fixed CG target per row to each of the 12 ordinary cells."""
    cells = pd.read_csv(OUT / f"{SAMPLE}halo_cells.csv")
    cells = cells[cells.radius == "scaled"]
    fig, axes = plt.subplots(2, 3, figsize=(DOUBLE, 3.55), sharey=True,
                             gridspec_kw={"hspace": .46, "wspace": .08})
    headers = [r"$\log M_{200{\rm c}} < 13$", r"$13 \leq \log M_{200{\rm c}} < 13.4$",
               r"$\log M_{200{\rm c}} \geq 13.4$"]
    for i, (mass, label) in enumerate(MASS_LABELS):
        for j, ax in enumerate(axes[i]):
            t = cells[(cells.mass_bin == mass) & (cells.halo_bin == j)].sort_values("radius_bin")
            ax.axhline(0, color=".4", ls="--", lw=.7, zorder=0)
            for k, row in enumerate(t.itertuples()):
                for off, (y, name, fill, marker) in zip([-.104, .104], ENDPOINTS):
                    r = {key: getattr(row, y + "_" + key) for key in ["estimate", "low", "high"]}
                    _difference(ax, r, k + off, fill, marker, label=name if k == 0 else None)
            if i == 0:
                ax.set_title(headers[j], fontsize=8.4)
            ax.set(xticks=range(4), xlim=(-.48, 3.48), yticks=[-40, -20, 0, 20], ylim=(-56, 38))
            labels = ["<0.2", "0.2–0.4", "0.4–0.8", r"$\geq$0.8"]
            ax.set_xticklabels([f"{s}\n({int(n)})" for s, n in zip(labels, t.n)], fontsize=6.3)
            ax.tick_params(axis="x", length=0, pad=3)
            if j == 0:
                ax.set_ylabel(label + "\n" + r"$\Delta$ (points)", fontsize=7.8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.512, .948), ncol=2, frameon=False, handletextpad=.4)
    fig.text(.512, -.022, r"Projected BGG distance $R/r_{200{\rm c}}$  (ordinary satellite counts in parentheses)",
             ha="center", fontsize=7.7)
    fig.savefig(FIGURES / "fig_cores_halo.pdf")
    plt.close(fig)


def fig_mass_field(res=None):
    """Fractions in CGs, at the same positions in ordinary groups, and in the field,
    with a compact residual sub-panel (CG minus ordinary)."""
    data = pd.read_csv(OUT / f"{SAMPLE}mass_field.csv")
    data = data[(data["sample"] == "both") & ~data.bin.isin(["low", "high"])]
    if res is None:
        res = json.loads((OUT / "results.json").read_text())
    m_vis = (4.68 - res["meta"]["m_lim"] - 3.0) / 2.5 + res["stellar_mass"]["log_ml"]
    red, blue, grey = STYLE["CG"]["colour"], STYLE["broad4"]["colour"], "0.33"
    with plt.rc_context({"savefig.bbox": "standard", "axes.labelsize": 9.2,
                         "xtick.labelsize": 8.2, "ytick.labelsize": 8.2}):
        fig, axes = plt.subplots(
            2, 2, figsize=(DOUBLE, 3.65), sharex="col", sharey="row",
            gridspec_kw=dict(height_ratios=[2.35, 1.0], hspace=0.06, wspace=0.05),
        )
        fig.subplots_adjust(left=.080, right=.992, bottom=.125, top=.925)
        for j, (y, title) in enumerate(zip("QE", ["(a) Quenched", "(b) Early type"])):
            ax, rx = axes[0, j], axes[1, j]
            t = data[data.outcome == y].sort_values("med_mass")
            x = t.med_mass.to_numpy()
            ax.axvline(10, color="0.55", lw=.7, ls=":", zorder=0)
            rx.axvline(10, color="0.55", lw=.7, ls=":", zorder=0)
            if y == "Q":
                ax.axvline(m_vis, color="0.62", lw=.75, ls="--", zorder=0)
                rx.axvline(m_vis, color="0.62", lw=.75, ls="--", zorder=0)
                ax.text(m_vis + 0.018, 2.5, "Main\nvis.", ha="left", va="bottom",
                        fontsize=7.0, color="0.42", linespacing=0.95)
            ax.fill_between(x, t.ordinary_fit_lo, t.ordinary_fit_hi, color=blue, alpha=.2, lw=0, zorder=1)
            ax.plot(x, t.ordinary, color=blue, lw=1.8, zorder=2)
            ax.plot(x, t.field, color=grey, lw=1.5, ls=(0, (4, 2)), zorder=2)
            ax.errorbar(x, t.cg, yerr=[t.cg - t.cg_lo, t.cg_hi - t.cg], fmt="o", ms=5.6, color=red, mec="white",
                        mew=.7, elinewidth=1.15, capsize=2.1, zorder=3)
            for xi, n in zip(x, t.n):
                ax.text(xi, 105.5, str(n), ha="center", va="center", fontsize=7.8, color="0.3")
            ax.set_title(title, fontsize=9.8, pad=5)
            ax.tick_params(labelbottom=False)
            # Bottom residual panel: CG minus ordinary (percentage points) with 95% CI.
            rx.axhline(0, color="0.4", lw=.7, ls="--", zorder=0)
            rx.errorbar(x, t.ordinary_d, yerr=[t.ordinary_d - t.ordinary_lo, t.ordinary_hi - t.ordinary_d],
                        fmt="o", ms=5.0, color=red, mec="white", mew=.6, elinewidth=1.1, capsize=2.0, zorder=3)
            rx.set(xlim=(9.27, 10.91), xticks=[9.5, 10.0, 10.5])
            rx.set_xlabel(r"$\log(M_\star/{\rm M}_\odot)$", labelpad=3)
        axes[0, 0].set(ylim=(0, 112), yticks=range(0, 101, 20), ylabel="Fraction of galaxies (%)")
        axes[1, 0].set(ylim=(-34, 28), yticks=[-20, 0, 20], ylabel=r"$\Delta$ (pts)")
        axes[0, 0].text(9.32, 87, "Compact groups", color=red, fontsize=8.6)
        axes[0, 0].text(9.32, 65, "Ordinary groups\n(matched model)", color=blue, fontsize=8.4)
        axes[0, 0].text(10.58, 43, "Field", color=grey, fontsize=8.6)
        fig.savefig(FIGURES / "fig_cores_mass_field.pdf")
        plt.close(fig)


def fig_recovered():
    """Quenched fractions in the CGs matched in full and in those recovered, on the ordinary curve of Fig. 1."""
    data = pd.read_csv(OUT / "completed_mass_field.csv")
    data = data[(data.outcome == "Q") & ~data.bin.isin(["low", "high"])]
    red, blue = STYLE["CG"]["colour"], STYLE["broad4"]["colour"]
    panels = [("matched", "(a) CGs matched in full"), ("recovered", "(b) Recovered CGs")]
    with plt.rc_context({"savefig.bbox": "standard", "axes.labelsize": 8.6,
                         "xtick.labelsize": 7.8, "ytick.labelsize": 7.8}):
        fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 2.25), sharex=True, sharey=True,
                                 gridspec_kw=dict(wspace=0.06))
        fig.subplots_adjust(left=.135, right=.985, bottom=.175, top=.905)
        for ax, (tag, title) in zip(axes, panels):
            t = data[data["sample"] == tag].sort_values("med_mass")
            x = t.med_mass.to_numpy()
            ax.axvline(10, color="0.55", lw=.7, ls=":", zorder=0)
            ax.fill_between(x, t.ordinary_fit_lo, t.ordinary_fit_hi, color=blue, alpha=.2, lw=0, zorder=1)
            ax.plot(x, t.ordinary, color=blue, lw=1.6, zorder=2)
            ax.errorbar(x, t.cg, yerr=[t.cg - t.cg_lo, t.cg_hi - t.cg], fmt="o", ms=4.8, color=red, mec="white",
                        mew=.6, elinewidth=1.05, capsize=1.8, zorder=3)
            for xi, n in zip(x, t.n):
                ax.text(xi, 105.5, str(n), ha="center", va="center", fontsize=6.9, color="0.3")
            ax.set_title(title, fontsize=8.6, pad=4)
            ax.set(xlim=(9.2, 10.98), xticks=[9.5, 10.0, 10.5], ylim=(0, 112), yticks=range(0, 101, 20))
        axes[0].set_ylabel("Quenched fraction (%)")
        axes[0].text(9.26, 86, "Compact\ngroups", color=red, fontsize=7.6, linespacing=1.0)
        axes[0].text(9.26, 62, "Ordinary\ngroups", color=blue, fontsize=7.6, linespacing=1.0)
        fig.supxlabel(r"$\log(M_\star/{\rm M}_\odot)$", fontsize=8.6, x=.56, y=.01)
        fig.savefig(FIGURES / "fig_cores_recovered.pdf")
        plt.close(fig)


def fig_radial():
    """Direct radial quenching profiles f_Q(x) for CGs and ordinary satellites,
    with marginal radial distributions along the bottom strip."""
    prof = pd.read_csv(OUT / f"{SAMPLE}radial_profile.csv")
    dist = pd.read_csv(OUT / f"{SAMPLE}radial_distribution.csv")
    red, blue = STYLE["CG"]["colour"], STYLE["broad4"]["colour"]
    with plt.rc_context({"savefig.bbox": "standard", "axes.labelsize": 9.2,
                         "xtick.labelsize": 8.2, "ytick.labelsize": 8.2}):
        fig, axes = plt.subplots(
            2, 2, figsize=(DOUBLE, 3.45), sharex="col", sharey="row",
            gridspec_kw=dict(height_ratios=[2.7, 0.85], hspace=0.06, wspace=0.06),
        )
        fig.subplots_adjust(left=.080, right=.992, bottom=.135, top=.915)
        bins_log = np.linspace(np.log10(0.045), np.log10(2.2), 19)
        for j, (side, title) in enumerate([
            ("low", r"(a) $M_\star < 10^{10}\,\mathrm{M}_\odot$"),
            ("high", r"(b) $M_\star \geq 10^{10}\,\mathrm{M}_\odot$"),
        ]):
            ax, hx = axes[0, j], axes[1, j]
            p = prof[prof.mass_bin == side]
            curve = p[p.kind == "ord_curve"].sort_values("x")
            ob = p[p.kind == "ord_bin"].sort_values("x")
            cb = p[p.kind == "cg_bin"].sort_values("x")
            ax.fill_between(curve.x, curve.lo, curve.hi, color=blue, alpha=.20, lw=0, zorder=1)
            ax.plot(curve.x, curve.frac, color=blue, lw=1.7, zorder=2, label="Ordinary model")
            ax.errorbar(ob.x, ob.frac, yerr=[ob.frac - ob.lo, ob.hi - ob.frac],
                        fmt="s", ms=4.8, color=blue, mfc="white", mec=blue, mew=1.0,
                        elinewidth=1.0, capsize=1.9, zorder=3, label="Ordinary bins (standardised)")
            ax.errorbar(cb.x, cb.frac, yerr=[cb.frac - cb.lo, cb.hi - cb.frac],
                        fmt="o", ms=5.8, color=red, mec="white", mew=.7,
                        elinewidth=1.2, capsize=2.2, zorder=4, label="Compact groups")
            for row in cb.itertuples():
                ax.text(row.x, 105.0, str(int(row.n)), ha="center", va="center", fontsize=7.6, color=red)
            ax.set_xscale("log")
            ax.set_title(title, fontsize=9.8, pad=5)
            ax.tick_params(labelbottom=False)
            # Bottom radial distribution strip (normalised density in log10 x).
            d = dist[dist.mass_bin == side]
            for pop_val, col, alpha_f, lw_s in [(0, blue, 0.22, 1.1), (1, red, 0.25, 1.3)]:
                lx = np.log10(d.loc[d.cg == pop_val, "x"].to_numpy())
                hist_y, edges = np.histogram(lx, bins=bins_log, density=True)
                xs = 10.0 ** edges
                hx.stairs(hist_y, xs, fill=True, color=col, alpha=alpha_f, lw=0)
                hx.stairs(hist_y, xs, color=col, lw=lw_s)
                med_x = float(np.median(d.loc[d.cg == pop_val, "x"]))
                hx.axvline(med_x, color=col, lw=0.9, ls="--", zorder=3)
            hx.set_xscale("log")
            hx.set_xlim(0.045, 2.2)
            hx.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
            hx.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
            hx.set_xlabel(r"Projected BGG distance $x = R/r_{200{\rm c}}$", labelpad=3)
            hx.tick_params(axis="x", which="minor", length=0)
        axes[0, 0].set(ylim=(0, 112), yticks=range(0, 101, 20), ylabel="Quenched fraction (%)")
        axes[1, 0].set(ylim=(0, 1.98), yticks=[0, 1.0], ylabel="Density")
        axes[0, 0].legend(loc="upper right", bbox_to_anchor=(0.99, 0.90), frameon=False,
                          fontsize=7.6, handlelength=1.5, handletextpad=0.45)
        fig.savefig(FIGURES / "fig_cores_radial.pdf")
        plt.close(fig)


def fig_references(res):
    """Hold the CG targets fixed and vary the reference for Q and E."""
    from matplotlib.lines import Line2D

    data = res["completed"]
    samples = [
        "Field",
        "All ordinary hosts",
        "Same distance to the\nnearest bright neighbour",
        "Hosts with an isolated\nquartet ($3\\theta_G$)",
    ]
    # Red and blue mean CGs and ordinary groups in Figs. 1-2, so the two
    # outcomes share one ink and differ by shape and fill.
    styles = [
        ("Q", 0.135, "s", EDGE, EDGE, "Quenched"),
        ("E", -0.135, "o", EDGE, "white", "Early type"),
    ]
    with plt.rc_context(
        {
            "savefig.bbox": "standard",
            "font.size": 8.4,
            "axes.titlesize": 9.4,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.1,
        }
    ):
        fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(DOUBLE, 2.95))
        fig.subplots_adjust(left=0.245, right=0.985, top=0.78, bottom=0.175, wspace=0.095)
        for ax, side, sign in zip(axes, ("low", "high"), ("<", r"\geq")):
            n = data["combined"][side]["n"]
            ax.set_title(rf"$M_\star {sign} 10^{{10}}\,\mathrm{{M}}_\odot$   ({n})", pad=4)
            ax.axvline(0, color=".32", lw=0.8, zorder=1)
            ax.grid(axis="x", lw=0.42, color=".84")
            ax.tick_params(axis="x", length=2.6)
            ax.tick_params(axis="y", length=0, pad=5)
            ax.set_yticks([3, 2, 1, 0], samples)
            ax.set_ylim(-0.55, 3.52)
            for y, dy, marker, colour, fill, _ in styles:
                field = data["field"][y][side]
                fixed = data["neighbours"]["fixed"][side]
                isolated = data["isolation"]["isolated_hosts"][side]
                assert field["n"] == n == fixed["n"] == isolated["n"]
                rows = (
                    dict(estimate=field["field_d"], low=field["field_lo"], high=field["field_hi"]),
                    data["combined"][side][y],
                    fixed[y],
                    isolated[y],
                )
                for i, row in enumerate(rows):
                    m = row["estimate"]
                    ax.errorbar(
                        m,
                        3 - i + dy,
                        xerr=[[m - row["low"]], [row["high"] - m]],
                        color=colour,
                        marker=marker,
                        mfc=fill,
                        ms=4.1,
                        mew=0.85,
                        capsize=1.8,
                        lw=1.10,
                        zorder=3,
                    )
        handles = [
            Line2D([], [], marker=marker, color=c, mfc=fill, label=label, lw=1, ms=4.1)
            for _, _, marker, c, fill, label in styles
        ]
        fig.legend(
            handles=handles,
            frameon=False,
            loc="upper center",
            ncol=2,
            bbox_to_anchor=(0.61, 1.00),
            handlelength=1.8,
        )
        fig.text(0.615, 0.025, "CG minus reference fraction (percentage points)", ha="center", fontsize=8.8)
        fig.savefig(FIGURES / "fig_cores_references.pdf")
        plt.close(fig)


PAPER_FIGURES = (
    "fig_cores_mass_field.pdf",
    "fig_cores_radial.pdf",
    "fig_cores_recovered.pdf",
    "fig_cores_references.pdf",
    "fig_cores_halo.pdf",
)


def main(all_figures: bool = False):
    FIGURES.mkdir(parents=True, exist_ok=True)
    res = json.loads((OUT / "results.json").read_text())
    fig_halo()
    fig_mass_field(res)
    fig_radial()
    fig_recovered()
    fig_references(res)
    if all_figures:
        res, gal, cg, cores = _load()
        fig_selection(res, gal, cg, cores)
        fig_ladder(res)
        fig_mass_trends(gal)
        fig_mass_interactions(res)
        fig_properties(res)
        fig_isolation(res, gal)
        fig_environment(res)
    print("figures written to", FIGURES)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate Paper II figures.")
    parser.add_argument("--all", action="store_true", help="also generate diagnostic figures not in the paper")
    main(all_figures=parser.parse_args().all)
