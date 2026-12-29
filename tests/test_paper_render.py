"""Render smoke test for the Paper II manuscript (cores revision).

The LaTeX build itself is exercised by the pipeline; here we only check that
the Jinja template renders with the committed JSON outputs and that its
headline numbers come from output/cores/results.json.
"""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from src import config as co
from src import generate_report as gr


def render(override=None):
    build_data = gr._load_json(co.RESULTS_BUILD)
    results_data = gr._load_json(co.RESULTS)
    if not build_data or not results_data:
        pytest.skip("results JSON files are unavailable")
    ctx, _ = gr._build_render_context(build_data, results_data)
    if not ctx.get("K"):
        pytest.skip("cores analysis not run (python -m src.cores.run)")
    if override is not None:
        override(ctx["K"])
    env = Environment(
        loader=FileSystemLoader(co.TEMPLATE_PATH),
        undefined=StrictUndefined,
        block_start_string="<%",
        block_end_string="%>",
        variable_start_string="<<",
        variable_end_string=">>",
        comment_start_string="<#",
        comment_end_string="#>",
    )
    env.filters["fmt"] = gr._format_number
    env.filters["pct"] = gr._format_percent
    env.filters["fmth"] = gr._format_half_up
    return env.get_template(co.TEMPLATE_FILE).render(ctx), ctx["K"]


def interval(x, low, high, digits=1):
    r"""95% confidence interval: \pm when symmetric at displayed precision, else ^{+\Delta_+}_{-\Delta_-}."""
    x, low, high = map(Decimal, map(str, (x, low, high)))
    quantum = Decimal(1).scaleb(-digits)
    # The manuscript keeps up to two extra digits for non-zero estimates near zero.
    shown = quantum
    for _ in range(2):
        if not x or x.quantize(shown, rounding=ROUND_HALF_UP):
            break
        shown /= 10
    centre = format(x.quantize(shown, rounding=ROUND_HALF_UP), "+f" if x > 0 else "f")
    up = format((high - x).quantize(quantum, rounding=ROUND_HALF_UP), "f")
    dn = format((x - low).quantize(quantum, rounding=ROUND_HALF_UP), "f")
    return rf"\({centre}\pm{up}\)" if up == dn else rf"\({centre}^{{+{up}}}_{{-{dn}}}\)"


def result(row, digits=1):
    return interval(row["estimate"], row["low"], row["high"], digits)


def test_template_renders_the_short_revision():
    tex, K = render()
    assert "<<" not in tex and "<%" not in tex and "n/a" not in tex
    main, appendix = tex.split(r"\begin{appendix}")
    assert r"\patchcmd{\appendix}" not in tex
    assert appendix.count(r"\section{") == 3
    assert r"\label{app:selection}" in appendix and r"\label{app:models}" in appendix
    main_figures = re.findall(r"\\includegraphics(?:\[.*?\])?\{(.*?)\}", main)
    app_figures = re.findall(r"\\includegraphics(?:\[.*?\])?\{(.*?)\}", appendix)
    assert main_figures == [f"fig_cores_{name}.pdf" for name in ("references", "parent", "mass_field", "radial", "missing")]
    assert not app_figures
    all_figures = main_figures
    # The text cites the figures in the order in which they appear.
    labels = re.findall(r"\\label\{(fig:\w+)\}", main)
    cited = re.findall(r"\\ref\{(fig:\w+)\}", re.sub(r"\\caption\{.*", "", main))
    assert list(dict.fromkeys(cited)) == labels
    for name in all_figures:
        assert (Path(co.FIGURES_PATH) / name).read_bytes() == (
            Path(co.OUTPUT_PATH) / "cores" / "figures" / name
        ).read_bytes()
    for directory in (Path(co.FIGURES_PATH), Path(co.OUTPUT_PATH) / "cores" / "figures"):
        present = sorted(p.name for p in directory.iterdir() if p.is_file() and not p.name.startswith("."))
        assert present == sorted(all_figures)
    assert r"\label{tab:q}" in main
    assert r"\label{tab:covbins}" in appendix and r"\label{eq:halo}" in appendix
    assert main.index("fig_cores_mass_field.pdf") < main.index(r"\section{Discussion}")
    assert main.index("fig_cores_radial.pdf") < main.index(r"\section{Discussion}")
    assert "Control4B" not in tex and "Control4C" not in tex
    assert f"{K['selection']['cores']['hosts']} cores" in appendix.split(r"\label{app:open}")[1]
    X = K["completed"]  # every halo result of the paper comes from the CG sample with the recovered groups
    assert f"{X['selection']['hosts']} additional CGs" in main
    abstract = tex.split(r"\abstract", 1)[1].split(r"\keywords", 1)[0]
    assert abstract.count("\n  {") == 5
    physical = X["physical"]
    cat, pooled = physical["catalogue"], physical["pooled"]
    for phrase in ("exploratory", "projected distance from the BGG", "outside the core", "early type"):
        assert phrase in abstract
    assert f"{X['continuous']['n_cg']} satellites in {X['membership']['measured']} of these CGs" in abstract
    assert f"{X['combined']['hosts']} ordinary groups" in abstract
    assert result(X["combined"]["low"]["Q"]) in main
    assert f"{pooled['high']['joint_count']} of {pooled['high']['n']} satellites are quenched early types" in abstract
    assert f"{pooled['low']['n'] - pooled['low']['events']} of {pooled['low']['n']} CG satellites form stars" in main.split(r"\label{sec:profile}")[1]
    selection = X["selection"]
    assert abstract.index(f"{selection['total']} nearby CGs") < abstract.index(f"{selection['published']} matched in full")
    assert f"{selection['recovered']} with reconstructed membership" in abstract
    headline = main.split(r"\label{tab:q}")[1].split(r"\end{table*}")[0]
    for y, side in (("Q", "low"), ("joint", "high")):
        assert result(pooled[side][y]) in headline
        assert result(pooled[side]["direct"][y]["after"]) in headline and "directly matched" not in abstract
        assert headline.index(result(pooled[side][y])) < headline.index(result(cat[side][y]))
    # The abstract gives the high-mass result for both samples. Low masses follow in the conclusions.
    parent = X["parent_sample"]
    order = [pooled["high"]["joint"], parent["all"]["high"]["distance"]]
    conclusions = main.split(r"\label{sec:conclusion}")[1].split(r"\section*")[0]
    for text, rows in ((abstract, order), (conclusions, order + [pooled["low"]["Q"], parent["all"]["low"]["distance"]])):
        positions = [text.index(result(row)) for row in rows]
        assert positions == sorted(positions)
    # The low-mass values in the conclusions include the neighbour distance, unlike the main comparison.
    assert (f"with both distances held fixed, the difference in quenched fraction is {result(pooled['low']['Q'])} points in the primary "
            f"sample and {result(parent['all']['low']['distance'])} in the parent sample") in conclusions
    scope = main.split(r"\label{sec:visibility}")[1].split(r"\subsection")[0]
    for key in ("complete", "incomplete"):
        sample = parent[key]
        assert str(sample["cgs"]) in scope and result(sample["high"]["distance"]) in scope
    high = parent["all"]["high"]
    assert (f"Among {high['n']} massive companions in {high['hosts']} of the {parent['all']['cgs']} CGs, "
            f"{high['events']} are quenched early types") in abstract
    assert "CGs with a member missing from the group catalogue" not in tex
    assert f"all {parent['all']['cgs']} CGs" in abstract
    assert "possible members lacking redshifts" in abstract and "unflagged" not in tex
    assert "account for about a quarter" not in tex
    assert "disappears only with the angular rule" not in tex
    # The class counts a formula as one word. The limit of the journal is 300.
    words = re.sub(r"[{}~]", " ", re.sub(r"\\\(.*?\\\)", "X", abstract))
    assert len(re.sub(r"\\[a-zA-Z,%]+", "", words).split()) <= 300
    assert result(X["active_low"], 3) in main
    assert "log odds" not in abstract
    assert r"\subtitle{Projected radius and the excess of massive quenched early types}" in main
    assert "Projected radius and the excess of massive quenched early types" in tex.split(r"\begin{document}")[0]
    cont = X["continuous"]
    assert interval(cont["beta"], cont["beta_low"], cont["beta_high"], 2) in tex
    assert "nominal 95\\% confidence intervals" in abstract
    assert result(X["inner_low"]) in main
    assert not re.search(r"\\subsection\{[^}]+\}\s*\\subsection\{", tex)
    assert not re.search(r"\[\s*[+-]?\d+\.\d+\s*,\s*[+-]?\d+\.\d+\s*\]", tex)
    assert not re.search(r"\^\{\+(\d+(?:\.\d+)?)\}_\{-\1\}", tex)
    assert result(X["classes"]["Q_at_E"]) in main
    assert result(X["surface_brightness"]["all"]["individual"]) in appendix
    assert result(X["surface_brightness"]["all"]["collective"]) in appendix
    conformity = X["referee_checks"]["bgg_conformity"]["change"]
    assert f"For the {conformity['n']} low-mass CG satellites whose BGG" in appendix and result(conformity, 2) in appendix
    assert f"exclude {X['selection']['excluded_hmcg_hosts']} extension hosts" in appendix
    assert r"\section*{Data availability}" in main
    assert "CDS/Zenodo" in main
    assert "http://www.sdss.org/" in main and "https://www.sdss4.org/" in main
    for n in (X["field"]["n_field"], X["field"]["distinct"]):
        assert f"{n // 1000}\\,{n % 1000:03d}" in tex and str(n) not in tex
    gzc = K["gz1_composition"]
    assert f"{gzc['n_matched']} matched galaxies" in appendix
    assert f"{gzc['s0_n']} lenticulars" in appendix
    assert "standard error" not in tex
    # Table titles are short and have no final period. The details go to the notes.
    titles = re.findall(r"\\caption\{([^\n]*)\}\\label\{tab:", tex)
    assert len(titles) == tex.count(r"\label{tab:") == 14
    assert all(len(title) <= 60 and not title.endswith(".") for title in titles)


def test_membership_appendix_uses_computed_counts_and_intervals():
    def change(k):
        g = k["completed"]["membership"]
        g["rows"]["fainter_only"]["low"].update(Q=4, E=6, n=27)
        g["high"]["any"]["E"].update(estimate=39.1, low=37.7, high=40.5)

    tex, K = render(change)
    section = tex.split(r"\begin{appendix}")[1].split(r"\label{app:open}")[1]
    assert r"\label{tab:membership}" in section
    assert "4/27 & 6/27" in section and r"\(+39.1\pm1.4\)" in section
    g = K["completed"]["membership"]
    for row in (g["low"]["none"], g["low"]["eligible"], g["low"]["difference"], g["high"]["any"]["Q"]):
        assert result(row) in section
    # The text says that no dependence appears, so every difference must include zero.
    x = render()[1]["completed"]["membership"]
    for row in (x["low"]["difference"], x["high"]["any"]["Q"], x["high"]["any"]["E"]):
        assert row["low"] < 0 < row["high"]


def test_samples_and_sensitivity_rows():
    tex, K = render()
    x = K["completed"]
    main = tex.split(r"\begin{appendix}")[0]
    table = tex.split(r"\label{tab:radial}")[1].split(r"\end{table*}")[0]
    headline = main.split(r"\label{tab:q}")[1].split(r"\end{table*}")[0]
    for origin in ("combined", "main", "extension", "matched", "recovered"):
        for side in ("low", "high", "change"):
            assert result(x["joint"]["radial_joint"][origin][side]) in table
    for key in ("main", "extension", "combined"):
        for mass in ("low", "high"):
            row = x[key][mass]
            assert f"{row['events']}/{row['n']} & {row['observed']:.1f} & {row['expected']:.1f}" in table
            assert result(row["Q"]) in table
            assert result(row["E"]) in table
    assert table.index("Primary sample (") < table.index("Main (") < table.index("Matched in full (")
    for origin in ("published_clean", "recovered"):
        z = x["samples"][origin]
        for mass in ("low", "high"):
            assert f"{z[mass]['events']}/{z[mass]['n']} & {z[mass]['observed']:.1f} & {z[mass]['expected']:.1f}" in table
        for mass in ("low", "high", "change"):
            assert result(z[mass]["Q"]) in table and result(z[mass]["E"]) in table
    for side in ("low", "high", "change"):
        for y in ("Q", "E"):
            assert result(x["isolation"]["isolated_hosts"][side][y]) in table
            if side != "change":
                assert result(x["physical"]["pooled"][side][y]) in headline
        if side != "change":
            rows = [line for line in table.splitlines() if "Matched field" in line and line.startswith(side.capitalize())]
            field = [x["field"][y][side] for y in ("Q", "E", "joint")]
            assert len(rows) == 1 and all(interval(f["field_d"], f["field_lo"], f["field_hi"]) in rows[0] for f in field)
    for side in ("low", "high"):
        for sample in ("pooled", "catalogue", "recovered"):
            row = x["physical"][sample][side]
            values = " & ".join(result(row[y]) for y in ("Q", "E", "joint"))
            assert f"{row['n']} & {row['events']} & {row['joint_count']} & {values}" in headline
        d = x["physical"]["pooled"][side]["direct"]
        for y in ("Q", "E", "joint"):
            assert result(d[y]["after"]) in headline
    for mass in ("low", "high"):
        row = x["field"]["Q"][mass]
        assert f"{row['events']}/{row['n']}" in table
        assert interval(row["field_d"], row["field_lo"], row["field_hi"]) in table


def test_surroundings_lead_with_the_physical_distance():
    tex, K = render()
    x = K["completed"]
    section = tex.split(r"\label{sec:isolation}")[1].split(r"\subsection{")[0]
    env, pooled = x["physical"], x["physical"]["pooled"]
    for value in (pooled["low"]["shift"], x["joint"]["high"]["shift"], pooled["low"]["direct"]["Q"]["after"]):
        assert result(value) in section
    selection = tex.split(r"\paragraph{Local isolation.}")[1].split(r"\paragraph{")[0]
    assert result(x["isolation"]["isolated_hosts"]["low"]["Q"]) in selection
    assert f"at 2.7~mag while retaining all {pooled['low']['n']} low-mass CG satellites" in selection
    for key in ("cg", "ordinary"):
        assert rf"\({env['groups'][key]['median']:.0f}\)~kpc" in section
    assert f"for {pooled['low']['direct']['n']} of the {pooled['low']['n']} satellites" in section
    assert section.index(result(pooled["low"]["direct"]["Q"]["after"])) < section.index("The isolation aperture")
    joint = tex.split(r"\label{sec:joint}")[1].split(r"\subsection{")[0]
    assert all(result(term) in joint for term in (pooled["high"]["joint"], pooled["high"]["direct"]["joint"]["after"]))
    # The BGG test stays with the CGs matched in full, because few recovered BGGs have a class.
    roles = tex.split(r"\label{app:open}")[1].split(r"\paragraph{Brightest galaxies.}")[1].split(r"\paragraph{")[0]
    satellites = env["roles"]["catalogue"]["all"]
    shared = env["roles"]["catalogue"]["shared"]
    assert result(shared["difference"]) in roles and shared["difference"]["low"] < 0 < shared["difference"]["high"]
    assert f"{shared['cg']['common_hosts']} CGs matched in full" in roles
    assert f"{shared['ordinary']['common_hosts']} ordinary groups" in roles
    closing = tex.split(r"\label{app:open}")[1]
    extra = env["roles"]["pooled"]["all"]["cg"]["bggs"] - satellites["cg"]["bggs"]
    assert f"Only {extra} of the {x['selection']['recovered']} recovered CGs have a classified BGG" in closing
    assert f"the {satellites['cg']['bggs']} usable BGGs" in closing
    assert result(shared["difference"]) not in tex.split(r"\begin{appendix}")[0]
    conclusions = tex.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    formed = pooled["low"]["n"] - pooled["low"]["events"]
    profile = tex.split(r"\label{sec:profile}")[1].split(r"\subsection{")[0]
    assert f"{formed} of {pooled['low']['n']} CG satellites form stars" in profile
    assert result(pooled["low"]["Q"]) in conclusions
    # The CGs left out of the sample.
    scope = tex.split(r"\label{sec:visibility}")[1].split(r"\subsection{")[0]
    parent, u = x["parent_sample"], x["unselected_hmcg"]
    row = parent["left_out"]["low"]
    assert f"In the {u['n_left_out']} other CGs, {row['events']} of {row['n']} low-mass companions are quenched" in profile
    assert result(row["distance"]) in profile
    for value in (parent["direct"], parent["incomplete_minus_complete"]["high"]):
        assert result(value) in scope
    assert "denser environments" in tex.split(r"\label{sec:deficit}")[1].split(r"\section{Conclusions}")[0]
    selection = tex.split(r"\label{app:selection}")[1].split(r"\label{app:models}")[0]
    for value in u["same_dispersion"].values():
        assert result(value) in selection
    assert "(primary minus other CGs)" in selection
    for key in ("only_multi", "not_multi"):
        assert f"{u[key]['low']['events']} of {u[key]['low']['n']}" in selection and result(u[key]["low"]["Q"]) in selection
    # CGs dropped whole at the magnitude limit.
    limit = x["magnitude_limit"]
    paragraph = tex.split(r"\paragraph{Magnitude limit.}")[1].split(r"\paragraph{")[0]
    row = limit["completed"]["3.0"]["low"]
    assert result(row["radial"]) in paragraph and result(row["distance"]) in paragraph
    deficit = tex.split(r"\label{sec:deficit}")[1].split(r"\section{Conclusions}")[0]
    assert result(row["distance"]) in deficit and f"Restoring the {limit['cgs']} CGs" in deficit
    for side in ("low", "high"):
        values = [r[side]["estimate"] for r in limit["scan"]]
        assert all(rf"\({value:+.1f}\)" in paragraph for value in (min(values), max(values)))
    for share in ("cg", "ordinary"):
        assert rf"\({limit['edge'][share]:.1f}\%\)" in paragraph
    assert re.findall(r"\d+", paragraph.split("HMCG~")[1].split(")")[0]) == [str(n) for n in limit["units"]]


def test_physical_discussion_and_projected_velocity_limits():
    tex, K = render()
    x = K["completed"]
    discussion = tex.split(r"\section{Discussion}")[1].split(r"\section{Conclusions}")[0]
    checks = tex.split(r"\label{app:open}")[1]
    for study in ("Mamon+10", "Peng+12", "Kauffmann+13"):
        assert study in checks
    for study in (
        "Coenda+15", "Zandivarez+24", "Callen+26", "Zheng+22", "Montaguth2026NonIsolated",
        "DiazGimenez+21", "Wetzel+13", "George+13", "Carollo+16",
    ):
        assert study in discussion
    intro = tex.split(r"\section{Introduction}")[1].split(r"\section{Samples")[0]
    # The question by stellar mass and the closest earlier studies appear before the samples.
    assert "stellar mass" in intro and "low and high masses separately" in intro
    for study in ("Coenda+12", "Taverna+23", "Montaguth2023", "Montaguth2025", "Sohn+15"):
        assert study in intro
    assert "Sohn+16" in tex.split(r"\label{app:selection}")[1].split(r"\label{app:models}")[0]
    # Earlier excesses of early types come first in the comparison, with what they leave free.
    previous = discussion.split(r"\label{sec:previous}")[1].split(r"\subsection{")[0]
    first = previous.strip().split("\n\n")[0]
    assert all(study in first for study in ("Coenda+12", "Taverna+23", "Callen+26")) and "Zheng+22" not in first
    assert "did not fix the projected distance from the group centre" in first
    assert "leave the projected radius free" in intro and "Zheng+22" in intro
    for sample in ("primary", "parent"):
        row, fixed = x["radial_effect"][sample]["without"], x["joint"]["high"]["radial"] if sample == "primary" else x["parent_sample"]["all"]["high"]["radial"]
        assert 0.3 < fixed["estimate"] / row["estimate"] < 0.5
    assert "In our samples, doing so more than halves the estimated excess" in first
    # Their low-mass result has the opposite sign to ours, which depends on the choice of CGs.
    assert x["combined"]["low"]["Q"]["high"] < 0 < x["parent_sample"]["left_out"]["low"]["distance"]["low"]
    assert "has the opposite sign" in discussion.split("Zandivarez+24")[1].split(r"\subsection{")[0]
    assert "Borthakur+10" in intro and "Cluver+13" in intro and "green valley" not in discussion
    measurements = tex.split(r"\paragraph{Galaxy properties.}")[1].split(r"\label{app:models}")[0]
    for arm in ("low", "high"):
        assert result(x["weak_halpha"][arm]["Q"]) in measurements
    low_mass = tex.split(r"\label{sec:profile}")[1].split(r"\subsection{")[0]
    assert all(result(x["radius"]["below_10"][key]) in low_mass for key in ("without", "shift"))
    assert all(result(x["radius"]["below_10.5"][key]) in discussion for key in ("without", "with"))
    selection = tex.split(r"\label{app:selection}")[1].split(r"\label{app:models}")[0]
    assert result(x["combined"]["visible"]) in selection and result(x["combined"]["visible_p84"]) in selection
    # The deficit persists above both visibility limits and without the light of the satellites, as the text says.
    light = x["surface_brightness"]["all"]
    for row in (x["combined"]["visible"], x["combined"]["visible_p84"], light["individual"], light["collective"],
                x["classes"]["Q_at_E"], x["referee_checks"]["bgg_conformity"]["with_both_bgg"], x["no_halo_kpc"]["low"]):
        assert row["high"] < 0
    assert result(x["no_halo_kpc"]["low"]) in checks
    assert f"close to the {result(x['combined']['low']['Q'])} of our radial fit" in checks
    assert result(x["velocity"]["speed"], 2) in checks
    share = 100 * x["velocity"]["interlopers"]["field"]
    assert rf"replacing \({share:.0f}\%\) of ordinary low-mass satellites with field galaxies" in checks
    assert r"Appendix~\ref{app:open}" in discussion.split(r"\label{sec:deficit}")[1]
    assert "need not imply long residence times" in discussion


def test_counts_positions_and_effects_are_inserted_from_the_analysis():
    def change(k):
        x = k["completed"]
        x["within_cg"]["paired"].update(hosts=997)
        x["within_cg"]["paired"]["joint"].update(coexist=891, expected=862.1)
        x["parent_sample"]["incomplete"]["high"]["distance"].update(estimate=-46.7, low=-61.8, high=-31.6)
        x["parent_sample"]["trend"]["contrasts"]["difference"]["change"].update(estimate=-45.6, low=-60.7, high=-30.5)
        x["parent_sample"]["trend"]["slopes"]["all"].update(estimate=-7.31, low=-9.42, high=-5.13)
        x["isolation"]["isolated_hosts"]["low"]["Q"].update(estimate=-88.3, low=-95.0, high=-76.1)
        x["combined"]["visible"]["n_cg"] = 911

    tex, _ = render(change)
    assert "Of the 997 CGs" in tex and "891 contain both" in tex and "the 862.1 expected" in tex
    assert tex.count(r"\(-46.7\pm15.1\)") == 3  # results and both parent tables
    assert tex.count(r"\(-45.6\pm15.1\)") == 1  # the rise with stellar mass
    assert tex.count(r"\(-7.31^{+2.18}_{-2.11}\)") == 2  # CG fit and comparison with ordinary groups
    assert tex.count(r"\(-88.3^{+12.2}_{-6.7}\)") == 2  # isolation check and contrast table
    assert "Above this mass 911 low-mass CG satellites remain" in tex


def test_offsets_are_computed_before_rounding():
    def change(k):
        k["completed"]["velocity"]["speed"].update(estimate=-0.074, low=-0.162, high=0.033)
        k["completed"]["main"]["low"]["Q"].update(estimate=-14.2, low=-24.1, high=-4.3)

    tex, _ = render(change)
    assert r"\(-0.07^{+0.11}_{-0.09}\)" in tex
    assert r"\(-14.2\pm9.9\)" in tex


def test_accounting_statements_follow_from_the_results():
    tex, K = render()
    x = K["completed"]
    outside, s = x["unselected_hmcg"], x["selection"]
    assert outside["n_dropped"] == s["lost"] - s["recovered"]
    assert outside["n_total_clean"] == s["total"] + sum(outside[k] for k in ("n_dropped", "n_multi", "n_diff_bgg"))
    parent = x["parent_sample"]
    assert parent["complete"]["cgs"] + parent["incomplete"]["cgs"] == outside["n_total_clean"]
    assert (parent["complete"]["cgs"], parent["incomplete"]["cgs"]) == (s["published"] + parent["left_out_complete"]["cgs"], s["lost"])


def test_rise_with_stellar_mass_depends_on_missing_members():
    tex, K = render()
    x = K["completed"]
    main = tex.split(r"\begin{appendix}")[0]
    section = main.split(r"\label{sec:missing}")[1].split(r"\subsection{")[0]
    trend = x["parent_sample"]["trend"]
    whole, lost, gap = (trend["contrasts"][key] for key in ("complete", "incomplete", "difference"))
    for row in (whole["low"], whole["high"], lost["low"], lost["high"], gap["change"],
                x["physical"]["pooled"]["change"]["Q"]):
        assert result(row) in section
    models = tex.split(r"\label{app:models}")[1].split(r"\label{app:open}")[0]
    assert result(whole["change"]) in models
    assert result(trend["slopes"]["all"], 2) in section
    for key in ("selected", "left_out", "measured"):
        assert result(trend["slopes"][key], 2) in models
    # Compare mass ranges without assuming that every individual CG has a rising relation.
    assert whole["change"]["low"] > 0 > lost["change"]["estimate"] and gap["change"]["high"] < 0
    assert all(row["high"] < 0 for row in trend["slopes"].values())
    assert "exploratory" in main.split(r"\label{sec:stats}")[1].split(r"\section{Results}")[0]
    assert "within individual CGs" not in section and "Conditioning on the number of quenched companions" in section
    assert f"in the {trend['slopes']['measured']['cgs']} CGs where every companion" in models
    # With weak Halpha the slopes still differ, in the parent sample and in the other CGs alone.
    weak = trend["halpha"]
    assert models.index("GZ1 class") < models.index("Weak H")  # the fully measured CGs use the sSFR
    assert all(result(weak[key], 2) in models for key in ("all", "left_out")) and r"above \(-3\)~\AA{}" in models
    assert all(weak[key]["high"] < 0 for key in ("all", "left_out")) and "where the interval includes zero" not in models
    low, high = trend["without_one"]
    assert rf"between \({low:.2f}\) and \({high:.2f}\) per dex when we omit any one CG" in models
    # The stricter recovery rule stays in the appendix, with both results.
    selection = tex.split(r"\label{app:selection}")[1].split(r"\label{app:models}")[0]
    assert all(result(x["joint"][side]["strict"]) in selection for side in ("low", "high"))
    conclusions = main.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    parent = x["parent_sample"]
    for value in (parent["all"]["low"]["distance"], parent["all"]["high"]["distance"]):
        assert result(value) in conclusions
    assert "remains uncertain" in conclusions
    # The catalogue of Lim et al. uses DR13 redshifts. The archive of DR7 only supplies votes for the galaxies of Paper I.
    assert tex.count("DR7") == 1 and "missing GZ1 votes through unique DR7 positional matches" in selection and "DR13" in tex


def test_joint_inference_and_completeness_are_traceable():
    tex, k = render()
    x = k["completed"]
    joint, selection = x["joint"], x["selection"]
    methods = tex.split(r"\label{app:selection}")[1]
    result_text = tex.split(r"\label{sec:joint}")[1].split(r"\subsection{")[0]
    massive = x["physical"]["pooled"]["high"]
    assert f"{massive['n']} classified satellites" in result_text
    assert f"from {massive['hosts']} of the {selection['total']} CGs" in result_text
    for side in ("low", "high"):
        for key in ("strict", "uniform"):
            assert result(joint[side][key]) in methods
        assert result(x["distance_checks"]["linear_radius"][side]) in methods
    assert result(joint["high"]["radial"]) in result_text and joint["high"]["radial"]["low"] < 0
    assert result(joint["missing"]["adverse"]) in result_text
    assert f"Another {joint['missing']['cg']['n']} massive CG satellites and {joint['missing']['ordinary']['n']} ordinary satellites" in result_text
    assert joint["missing"]["adverse"]["low"] < 0 and "reduces the excess to" in result_text
    assert result(joint["multinomial"]["joint"]) in methods
    for name in ("matched", "excluded"):
        row = selection["audit"][name]
        assert f"{row['accepted']} of the {row['n']} CGs" in methods
    balance = methods.split(r"\label{tab:balance}")[1].split(r"\end{table}")[0]
    for side in ("low", "high"):
        data = x["physical"]["pooled"][side]["direct"]["support"]
        for key in ("mass", "zbg", "halo", "log_x", "ld", "r"):
            assert f"{data['balance'][key]['standardized']:+.2f}" in balance


def test_parent_catalogue_table():
    tex, k = render()
    x = k["completed"]["parent_sample"]
    table = tex.split(r"\label{tab:parent}")[1].split(r"\end{table*}")[0]
    rows = [line for line in table.splitlines() if re.search(r"& (Primary|Other|All) &", line)]
    names = [prefix + end for end in ("", "_complete", "_incomplete") for prefix in ("selected", "left_out", "")]
    assert len(rows) == len(names) == 9
    for line, name in zip(rows, names):
        r = x[name.strip("_") or "all"]
        cells = [cell.strip() for cell in line.rstrip("\\").split("&")][2:]
        assert cells == [str(r["cgs"])] + [value for side in ("low", "high") for value in (
            str(r[side]["n"]), result(r[side]["radial"]), result(r[side]["distance"]))]


def test_direct_matching_table_agrees_with_the_adopted_match():
    tex, k = render()
    physical = k["completed"]["physical"]["pooled"]
    table = tex.split(r"\label{tab:tolerance}")[1].split(r"\end{table}")[0]
    low, high = (physical[side]["direct"] for side in ("low", "high"))
    for a, b in zip(low["tolerances"], high["tolerances"]):
        assert f"{a['width']:.2f} & {a['n']} & {result(a['Q'])} & {b['n']} & {result(b['joint'])}" in table
    adopted = f"0.20 & {low['n']} & {result(low['Q']['after'])} & {high['n']} & {result(high['joint']['after'])}"
    assert adopted in table
    text = tex.split(r"\paragraph{Direct matching.}")[1].split(r"\begin{table}")[0]
    lost = low["support"]["unmatched_by_radius"]
    assert f"Of the {lost['inner']['n'] + lost['outer']['n']} low-mass satellites without enough matches, {lost['inner']['n']} lie" in text
    # The low-mass contrast follows the tolerance, the high-mass excess does not.
    values = [row["Q"]["estimate"] for row in low["tolerances"]]
    assert values == sorted(values, reverse=True) and all(row["joint"]["low"] > 0 for row in high["tolerances"])


def test_table_cells_never_print_a_hyphen_for_a_minus_sign():
    tex, _ = render()
    assert not re.findall(r"&\s*-\d[^&\n]*", tex)


def test_missing_satellites_needed_to_erase_the_deficit():
    tex, k = render()
    x = k["completed"]["unmeasured"]
    appendix = tex.split(r"\label{app:selection}")[1].split(r"\label{app:models}")[0]
    assert f"places {x['low_mass']} of the missing cases" in appendix
    assert x["low_mass"] < x["to_close_distance"] < x["to_close"]
    assert f"It would take {x['to_close']} additional low-mass galaxies" in appendix
    assert f"or {x['to_close_distance']} after adjustment" in appendix


def test_parent_scope_and_catalogue_completeness():
    tex, k = render()
    x = k["completed"]["parent_sample"]
    main, appendix = tex.split(r"\begin{appendix}")
    order = [main.index(rf"\label{{sec:{name}}}") for name in
             ("joint", "visibility", "profile", "missing", "isolation", "origin", "coverage", "previous", "deficit")]
    assert order == sorted(order)
    scope = main.split(r"\label{sec:visibility}")[1].split(r"\subsection{")[0]
    assert r"\emph{companions}" in scope and "DR16" in scope
    assert result(x["checks"]["exclude_central"]["all"]) in scope
    # The other CGs repeat the pattern. The intervals of their excess include zero, just so with the neighbour distance.
    whole, lost = x["left_out_complete"], x["left_out_incomplete"]
    assert whole["cgs"] + lost["cgs"] == x["left_out"]["cgs"]
    table = appendix.split(r"\label{tab:parent}")[1].split(r"\end{table*}")[0]
    other = [line for line in table.splitlines() if "& Other &" in line]
    assert f"Other & {whole['cgs']} &" in other[1]
    assert f"{result(whole['high']['radial'])} & {result(whole['high']['distance'])}" in other[1]
    # The two disjoint sets of CGs differ in the same way with missing members.
    gaps = [x[key + "_incomplete_minus_complete"]["high"] for key in ("selected", "left_out")]
    assert all(gap["high"] < 0 for gap in gaps) and result(gaps[1]) in scope
    assert whole["high"]["radial"]["low"] < 0 < whole["high"]["radial"]["estimate"] and -1 < whole["high"]["distance"]["low"] < 0
    assert lost["high"]["distance"]["estimate"] < 0
    discussion = main.split(r"\label{sec:coverage}")[1].split(r"\subsection{")[0]
    check, photo = x["checks"], x["missing"]["photo"]
    # Keep the colour adjustment separate from the fit accounting for both divisions.
    estimates = appendix.split(r"\paragraph{Missing measurements")[1].split(r"\paragraph{")[0]
    assert result(x["same_composition"]["free"]) in estimates and result(check["measurement"]["colour"]) in estimates
    assert check["measurement"]["colour"]["high"] < 0 and r"at fixed \(g-r\)" in estimates
    assert result(check["centre_only"]["difference"]) in discussion and result(photo["difference"]) in discussion
    for key in ("complete", "incomplete"):
        c = x["missing"]["census"][key]
        assert f"{c['missing_q']} of the {c['n']}" in discussion
    assert "remains uncertain" in main.split(r"\label{sec:conclusion}")[1]
    # Quenching rises with stellar mass in both sets of CGs, more slowly in those with missing members.
    bins = pd.DataFrame(x["trend"]["bins"]).assign(low=lambda b: b.bin.isin(["<9.7", "9.7–10.0"]))
    share = bins.groupby(["sample", "low"])[["events", "n"]].sum().eval("events / n").unstack()
    assert (share[False] > share[True]).all()
    trend = main.split(r"\label{sec:missing}")[1].split(r"\subsection{")[0]
    assert "is shallower in CGs with missing members" in trend
    # The photometric calibration underestimates the class only in the CGs with no missing member.
    sets = photo["check"]
    assert sets["complete"]["observed"] - sets["complete"]["predicted"] > 5 > abs(sets["incomplete"]["observed"] - sets["incomplete"]["predicted"])
    assert "calibration underpredicts the observed fraction in CGs with all members identified" in discussion
    for row in sets.values():
        assert all(rf"\({row[key]:.1f}\%\)" in appendix for key in ("predicted", "observed"))
    assert "intervals omit uncertainty in the calibration" in appendix
    assert r"0.5~mag in the absolute magnitude" in appendix
    assert r"0.20~dex in \(\log R\)" in appendix
    assert "classification flags" in main.split(r"\section*{Data availability}")[1]


def test_interpretation_follows_the_four_classes():
    """The reading of the high-mass excess rests on the classes that do and do not change."""
    tex, k = render()
    x = k["completed"]
    primary, parent = x["joint"]["multinomial"], x["parent_sample"]["classes"]
    table = tex.split(r"\label{tab:classes}")[1].split(r"\end{table}")[0]
    for key in ("active_spiral", "active_early", "quenched_spiral", "joint"):
        cells = " & ".join(f"{row['observed']:.1f} & {row['expected']:.1f} & {result(row)}" for row in (primary[key], parent[key]))
        assert cells in table
    origin = tex.split(r"\label{sec:origin}")[1].split(r"\subsection{")[0]
    assert r"Table~\ref{tab:classes}" in origin
    assert result(x["parent_sample"]["spiral_difference"]) in origin
    assert all(block["quenched_spiral"]["estimate"] < 0 < block["joint"]["low"] for block in (primary, parent))
    assert parent["active_spiral"]["high"] < 0
    # The caveat in the same section: no significant change of morphology at fixed quenching class.
    high = x["physical"]["pooled"]["high"]
    assert result(high["e_given_q"]) in origin and high["e_given_q"]["low"] < 0 < high["E"]["low"]
    assert "At fixed quenching status" in origin
    # With equal satellite weights the intervals include zero at fixed radius alone.
    abstract = tex.split(r"\abstract", 1)[1].split(r"\keywords", 1)[0]
    for row, label in ((x["joint"]["high"]["radial"], "joint"), (x["parent_sample"]["all"]["high"]["radial"], "visibility")):
        section = tex.split(rf"\label{{sec:{label}}}")[1].split(r"\subsection{")[0]
        assert row["low"] < 0 and result(row) in abstract and result(row) in section
    conclusions = tex.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    assert "both intervals include zero" in abstract
    assert "Giving each group equal weight" in conclusions and "with equal weight per group" in abstract
    weighted = x["physical"]["weights"]["groups"]["radial"]["joint"]
    assert weighted["low"] > 0 and result(weighted) in abstract and result(weighted) in conclusions
    # Both ends of the paper answer the question of the title, with the excess that the interval still allows.
    allowed = x["joint"]["high"]["radial"]["high"]
    assert allowed > x["parent_sample"]["all"]["high"]["radial"]["high"]
    for text in (abstract, conclusions):
        assert "Relative to all ordinary satellites at the same" in text and "no firm evidence that satellites in CGs are special" in text
        assert r"In the primary sample, the 95\% interval" in text
        assert f"allows an excess of up to {allowed:.0f} " in text
    assert "whose members are all in the group catalogue" in abstract and "which CGs we select" in abstract


def test_three_adjustments_follow_the_same_massive_satellites():
    tex, k = render()
    x = k["completed"]
    a = x["radial_effect"]
    abstract = tex.split(r"\abstract")[1].split(r"\keywords")[0]
    headline = tex.split(r"\label{tab:q}")[1].split(r"\end{table*}")[0]
    scope = tex.split(r"\label{sec:visibility}")[1].split(r"\subsection")[0]
    conclusions = tex.split(r"\label{sec:conclusion}")[1].split(r"\section*")[0]
    primary = a["primary"]
    stages = ("without", "radial", "distance")
    for text in (abstract, headline, conclusions):
        pos = [text.index(result(primary[model])) for model in stages]
        assert pos == sorted(pos)
    for text in (abstract, scope):
        pos = [text.index(result(a["parent"][model])) for model in stages]
        assert pos == sorted(pos)
    rows = [re.split(r"\s*&\s*", line) for line in headline.splitlines() if " & " in line][1:4]
    assert [row[1] for row in rows] == ["Without radius", "Radius only", "Radius and neighbour distance"]
    assert all(row[2:5] == rows[0][2:5] for row in rows) and int(rows[0][2]) == primary["n"]
    assert [cell.rstrip("\\") for cell in rows[0][-3:]] == [
        result(primary[key]) for key in ("without_Q", "without_E", "without")]
    for key in ("primary", "parent"):
        assert 0.3 < a[key]["radial"]["estimate"] / a[key]["without"]["estimate"] < 0.5
        assert a[key]["radius_shift"]["high"] < 0
    assert "the estimated excess is more than halved and both intervals include zero" in abstract
    assert "accounting for projected radius more than halves the excess" in conclusions
    # The same row at low mass, where radius and neighbour distance do not explain any excess.
    low = a["primary_low"]
    rows = [re.split(r"\s*&\s*", line) for line in headline.splitlines() if "& Without radius &" in line]
    assert [row[0] for row in rows] == ["High", "Low"] and int(rows[1][2]) == low["n"]
    assert [cell.rstrip("\\") for cell in rows[1][-3:]] == [result(low[key]) for key in ("without_Q", "without_E", "without")]
    assert low["without_Q"]["estimate"] == pytest.approx(x["radius"]["below_10"]["without"]["estimate"])
    # About two thirds with both distances. The coverage gap already exists before either adjustment.
    assert all(0.6 < a[key]["distance"]["estimate"] / a[key]["without"]["estimate"] < 0.72 for key in ("primary", "parent"))
    assert all(a[key]["radial"]["low"] < 0 < a[key]["distance"]["low"] for key in ("primary", "parent"))
    whole, lost = a["complete"]["radial"], a["incomplete"]["radial"]
    assert whole["low"] > 0 > lost["estimate"] and lost["high"] > 0
    assert a["incomplete_minus_complete"]["radial"]["high"] < 0
    assert scope.index(result(whole)) < scope.index(result(lost)) < scope.index(result(a["complete"]["distance"]))
    assert "more than halved" in abstract and "more than halves" in conclusions
    assert "The rest is detected only" not in tex
    complete = x["parent_sample"]["complete"]
    assert f"concentrated in the {complete['cgs']} CGs with all members identified" in conclusions
    gap = a["incomplete_minus_complete"]
    assert gap["without"]["high"] < 0 and f"{result(gap['without'])} before either distance enters the fit" in scope
    assert all(gap[key]["low"] < 0 < gap[key]["high"] for key in ("radius_shift", "distance_shift"))
    assert all(result(gap[key]) not in scope for key in ("radius_shift", "distance_shift"))
    assert all(result(a[key]["radius_after_neighbour"]) in tex for key in ("primary", "parent"))


def test_new_comparisons_are_inserted_from_the_pipeline():
    def change(k):
        x = k["completed"]
        x["radial_effect"]["primary"]["without"].update(estimate=37.8, low=21.5, high=54.1)
        x["radial_effect"]["parent"]["radius_shift"].update(estimate=-24.7, low=-40.2, high=-9.2)
        x["parent_sample"]["trend"]["ordinary"].update(estimate=2.79, low=2.08, high=3.50)
        x["common_quartets"]["strict"]["angular"]["low"]["Q"].update(estimate=21.6, low=12.4, high=30.8)

    text, _ = render(change)
    assert text.count(r"\(+37.8\pm16.3\)") == 4  # Abstract, Sect. 3.1, Table 2 and conclusions
    assert r"\(-24.7\pm15.5\)" in text.split(r"\label{sec:visibility}")[1].split(r"\subsection")[0]
    assert r"\(+2.79\pm0.71\)" in text.split(r"\label{sec:coverage}")[1].split(r"\subsection")[0]
    assert text.count(r"\(+21.6\pm9.2\)") == 3  # Sect. 3.5, conclusions and Table B.8


def test_weight_of_rich_groups_is_reported_in_both_directions():
    """Equal weight per group helps the high-mass excess and weakens the low-mass deficit. The text gives both."""
    tex, k = render()
    x = k["completed"]
    main, appendix = tex.split(r"\begin{appendix}")
    env, parent = x["physical"], x["parent_sample"]
    surroundings = main.split(r"\label{sec:isolation}")[1].split(r"\subsection{")[0]
    origin = main.split(r"\label{sec:origin}")[1].split(r"\subsection{")[0]
    for sample in (env, parent):
        for model in ("radial", "distance"):
            row = sample["weights"]["groups"][model]["joint"]
            assert row["low"] > 0 and result(row) in surroundings
    groups = env["weights"]["groups"]["distance"]
    assert groups["low_Q"]["low"] < 0 < groups["low_Q"]["high"] and result(groups["low_Q"]) in surroundings
    # At fixed radius in the parent sample, weighting the ordinary groups alone gives most of the increase.
    start, both = parent["all"]["high"]["radial"]["estimate"], parent["weights"]["groups"]["radial"]["joint"]["estimate"]
    parts = {arm: parent["weight_checks"][arm]["radial"]["estimate"] - start for arm in ("ordinary_only", "cg_only")}
    assert parts["ordinary_only"] > 0.8 * (both - start) > 2 > parts["cg_only"]
    assert "most of the increase at fixed radius relative to equal weight per satellite comes from the lower weight of rich" in surroundings
    # Satellites, unlike hosts, have closer neighbours in ordinary groups.
    medians, hosts = env["medians"]["high"], env["groups"]
    assert f"Per massive satellite the medians are {medians['cg']:.0f} and {medians['ordinary']:.0f}~kpc" in surroundings
    assert medians["cg"] - medians["ordinary"] > 3 * abs(hosts["cg"]["median"] - hosts["ordinary"]["median"])
    # The discussion draws on both adjustments and on the two kinds of ordinary hosts.
    choice = main.split(r"\label{sec:reference}")[1].split(r"\subsection{")[0]
    assert "The excess is larger when we give each group equal weight or also fix" in choice
    for sample, radial, distance in ((env, x["joint"]["high"]["radial"], env["pooled"]["high"]["joint"]),
                                     (parent, parent["all"]["high"]["radial"], parent["all"]["high"]["distance"])):
        assert min(sample["weights"]["groups"]["radial"]["joint"]["estimate"], distance["estimate"]) > radial["estimate"] + 2
    assert env["weights"]["hosts"]["rich"]["joint"] > env["weights"]["hosts"]["single"]["joint"] + 10
    # Few CGs carry the group-weighted change in morphology, and the text says which.
    companions, hosts = env["weights"]["companions"], env["weights"]["hosts"]
    single, rest = companions["single"], companions["without_single"]["E_at_fixed_Q"]
    assert groups["E_at_fixed_Q"]["low"] > 0 and rest["low"] < 0 < rest["high"]
    satellites = env["pooled"]["high"]["e_given_q"]["estimate"]
    assert abs(rest["estimate"] - satellites) < 1 < groups["E_at_fixed_Q"]["estimate"] - rest["estimate"]
    assert f"Giving each group equal weight raises it to {result(groups['E_at_fixed_Q'])} points" in origin
    assert single["quenched_spirals"] == 2 and single["cgs"] == single["satellites"]
    assert f"returns to {result(rest)} without the {single['cgs']} CGs" in origin
    assert (f"Only two of these {single['satellites']} satellites are quenched spirals, compared with {hosts['single']['quenched_spirals']} of "
            f"{hosts['single']['satellites']} in ordinary groups with one such satellite") in origin
    cuts = [pair["high"]["joint"]["radial"] for cut in ("strict", "relaxed") for pair in x["common_quartets"][cut].values()]
    smallest = min(cuts, key=lambda row: row["estimate"])
    assert smallest["low"] < 0 and [row["low"] < 0 for row in cuts].count(True) == 1
    assert "interval of the smallest includes zero" in surroundings
    table = appendix.split(r"\label{tab:weights}")[1].split(r"\end{table}")[0]
    rows = [("radial", "joint"), ("radial", "E"), ("distance", "joint"), ("distance", "Q"), ("distance", "E"), ("distance", "E_at_fixed_Q"),
            ("distance", "quenched_spiral"), ("radial", "low_Q"), ("distance", "low_Q"), ("distance", "Q_change")]
    for model, key in rows:
        cells = " & ".join(result(s["weights"][w][model][key]) for s in (env, parent) for w in ("satellites", "groups"))
        assert cells in table, key
    assert result(env["weights_kpc"]) in table
    hosts = env["weights"]["hosts"]["rich"]
    assert f"The {hosts['hosts']} ordinary hosts with at least eight" in appendix
    assert f"provide {hosts['satellites']} of the {hosts['controls']} controls" in appendix


def test_parent_selection_checks_are_in_the_relevant_sections():
    tex, k = render()
    x = k["completed"]
    parent = x["parent_sample"]
    main, appendix = tex.split(r"\begin{appendix}")
    conclusions = main.split(r"\label{sec:conclusion}")[1].split(r"\section*")[0]
    assert result(x["physical"]["weights"]["groups"]["radial"]["joint"]) in conclusions
    models = appendix.split(r"\label{app:models}")[1].split(r"\label{app:open}")[0]
    weights = parent["weight_checks"]
    for arm in ("ordinary_only", "cg_only"):
        assert result(weights[arm]["radial"]) in models
        assert result(weights[arm]["distance"]) in models
    origin = main.split(r"\label{sec:origin}")[1].split(r"\subsection{")[0]
    # Few of the CGs with one massive companion have direct matches, so the text leaves this restriction out.
    assert weights["single_all_classified"]["matched"] == 9 and "Restricting the parent comparison" not in origin
    coverage = main.split(r"\label{sec:coverage}")[1].split(r"\subsection{")[0]
    bright = parent["trend"]["brightness"]
    # Sect. 4.2 states the outcome without bright companions. The numbers are in the appendix.
    missing = models.split(r"\paragraph{Missing measurements")[1].split(r"\paragraph{")[0]
    assert f"r< {bright['limit']:.1f}" in coverage and f"r={bright['limit']:.1f}" in missing
    assert "little effect on the quenching slopes" in coverage
    centre = parent["checks"]["centre_only"]["incomplete"]["groups"]
    assert f"In {centre} of the {parent['incomplete']['cgs']} CGs with missing members, only the brightest galaxy" in coverage
    assert "the BGG of an ordinary group is always in Lim" in coverage
    assert result(bright["slope"], 2) in missing and result(bright["slope"], 2) not in coverage
    assert all(result(bright[key]) in missing for key in ("joint", "joint_change"))
    assert bright["slope"]["high"] < 0 and bright["slope_change"]["low"] < 0 < bright["slope_change"]["high"]
    assert "the direct difference in massive quenched early types weakens and its interval then includes zero" in coverage
    assert bright["joint"]["estimate"] < 0 < min(bright["joint"]["high"], bright["joint_change"]["estimate"])
    # The low-mass contrast between the two selections belongs with the low-mass deficit.
    selected = parent["factorial"]["low_Q"]["distance"]["contrasts"]["selection"]
    deficit = main.split(r"\label{sec:deficit}")[1].split(r"\section{Conclusions}")[0]
    assert selected["low"] > 0 and result(selected) in deficit and result(selected) not in coverage
    den = parent["density"]
    selection = appendix.split(r"\label{app:models}")[0]
    assert all(result(den["low"][key]) in selection for key in ("base", "adjusted", "change"))
    assert result(den["le20"]["change"], 2) in selection
    assert den["gt40"]["n_selected"] == 0 and den["low"]["change"]["low"] < 0 < den["low"]["change"]["high"]
    overlap = parent["primary_overlap"]
    note = models.split(r"\label{tab:parent}")[1].split(r"\end{table*}")[0]
    assert (overlap["became_centre"], overlap["became_companion"]) == (2, 2)
    assert f"makes two of the {x['continuous']['n_cg']} classified satellites" in note and "adds two former BGGs as companions" in note


def test_paired_estimates_and_new_counts_follow_changes_in_the_results():
    def change(k):
        x = k["completed"]
        x["physical"]["roles"]["catalogue"]["shared"]["difference"].update(estimate=36.7, low=23., high=50.4)
        p = x["parent_sample"]
        p["primary_overlap"]["became_companion"] = 1
        x["physical"]["weights"]["companions"]["single"]["quenched_spirals"] = 1
        p["trend"]["brightness"]["slope"].update(estimate=-9.04, low=-10.26, high=-7.82)
        p["density"]["low"]["change"].update(estimate=-41.3, low=-56.4, high=-26.2)
        p["weight_checks"]["ordinary_only"]["radial"].update(estimate=26.2, low=21.1, high=31.3)

    tex, _ = render(change)
    assert tex.count(r"\(+36.7\pm13.7\)") == 1  # Appendix C
    assert "adds one former BGG as a companion, leaving" in tex and "satellites is a quenched spiral, compared with" in tex
    assert all(value in tex for value in (r"\(-9.04\pm1.22\)", r"\(-41.3\pm15.1\)", r"\(+26.2\pm5.1\)"))


def test_methods_present_both_comparisons():
    tex, _ = render()
    methods = tex.split(r"\label{sec:stats}")[1].split(r"\section{Results}")[0]
    assert r"\emph{Direct matching}" in methods and "three to ten distinct ordinary hosts" in methods
    assert r"added \(D_\perp\) after extending the sample" in methods and "exploratory" in methods
    assert "Only CGs are selected for local isolation" in methods
    assert "Mamon92" not in tex.split(r"\section{Introduction}")[1].split(r"\section{Samples")[0]
    assert r"\titlerunning{Quenched early types in compact groups}" in tex


def test_each_sample_keeps_one_name():
    """The 160 CGs are the primary sample, all 257 the parent sample, and only 110 are matched in full."""
    tex, _ = render()
    text = tex.split(r"\begin{document}")[1]
    for old in ("combined sample", "Combined", "our CGs", "selected CGs", "parent catalogue",
                "complete match", "incomplete match", "completeness of the catalogue", "main sample", "main-sample"):
        assert old not in text, old


def test_catalogue_sensitivity_table_keeps_correlated_differences():
    tex, k = render()
    p = k["completed"]["parent_sample"]
    table = tex.split(r"\label{tab:parent_checks}")[1].split(r"\end{table*}")[0]
    rows = [line.split(" & ")[1:] for line in table.splitlines() if re.search(r" & \d+ & \\\(", line)]
    check, d = p["checks"], p["direct"]
    expected = [(p["complete"]["high"], p["incomplete"]["high"], p["incomplete_minus_complete"]["high"])]
    for name in ("single", "split", "centre_only", "all_q", "all_classes", "noncentral"):
        r = check[name]
        expected.append((r["complete"], r["incomplete"], r["difference"]))
    for name in ("main_query", "predicted"):
        r = k["completed"]["other_spectra"]["parent"][name]
        expected.append((r["complete"], r["incomplete"], r["difference"]["distance"]))
    photo = p["missing"]["photo"]
    expected.append((photo["complete"], photo["incomplete"], photo["difference"]))
    for direct in (d["radial"], d):
        expected.append((direct["complete"], direct["incomplete"], direct["incomplete_minus_complete"]))
    assert len(rows) == len(expected)
    for cells, (a, b, delta) in zip(rows, expected):
        assert cells == [str(a["n"]), result(a.get("distance", a)), str(b["n"]), result(b.get("distance", b)),
                         result(delta) + r"\\"]
    # The text says that the difference keeps its sign in every test and that some intervals include zero.
    assert all(delta["estimate"] < 0 for _, _, delta in expected) and any(delta["high"] > 0 for _, _, delta in expected)


def test_catalogue_checks_are_rendered_from_results():
    def change(k):
        p = k["completed"]["parent_sample"]
        p["checks"]["centre_only"]["difference"].update(estimate=43.7, low=41.2, high=51.0)
        p["missing"]["photo"]["all_joint"].update(estimate=-3.4, low=-9.1, high=2.3)
        p["calipers"]["M_BGG"] = 0.7

    tex, _ = render(change)
    assert tex.count(r"\(+43.7^{+7.3}_{-2.5}\)") == 2  # discussion and table
    assert r"vanishes (\(-3.4\pm5.7\) points) only if all" in tex
    assert "0.7~mag in the absolute magnitude" in tex


def test_cg_only_contrasts_and_conditional_slope_follow_the_fit():
    def change(k):
        x = k["completed"]["parent_sample"]
        x["factorial"]["high_joint"]["distance"]["contrasts"]["coverage"].update(
            estimate=-33.3, low=-40.4, high=-26.2)
        x["trend"]["slopes"]["conditional"].update(estimate=-1.42, low=-2.51, high=-.33)

    tex, k = render(change)
    parent = k["completed"]["parent_sample"]
    table = tex.split(r"\label{tab:coverage}")[1].split(r"\end{table}")[0]
    for label in ("selection", "coverage", "interaction"):
        estimates = [parent["factorial"][key]["distance"]["contrasts"][label]
                     for key in ("low_Q", "high_Q", "high_joint")]
        assert label.capitalize() + " & " + " & ".join(map(result, estimates)) in table
    assert result(parent["factorial"]["high_joint"]["colour"]["contrasts"]["coverage"]) in table
    assert tex.count(r"\(-33.3\pm7.1\)") == 2  # discussion and table
    section = tex.split(r"\label{sec:missing}")[1].split(r"\subsection")[0]
    row = parent["trend"]["slopes"]["conditional"]
    assert result(row, 2) in section and f"{row['n']} companions in the {row['cgs']} CGs" in section
    assert "conditional logistic regression" in tex
    assert "Open triangles" in tex and "open squares" in tex and "filled circles" in tex


def test_morphological_association_and_disc_fading_are_distinguished():
    tex, k = render()
    x = k["completed"]
    parent = x["parent_sample"]
    main = tex.split(r"\begin{appendix}")[0]
    abstract = main.split(r"\abstract")[1].split(r"\keywords")[0]
    origin = main.split(r"\label{sec:origin}")[1].split(r"\subsection{")[0]
    conclusions = main.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    # The marginal early-type fraction is sensitive to adjustment and weighting.
    early = parent["early_types"]
    weights = tex.split(r"\label{tab:weights}")[1].split(r"\end{table}")[0]
    early_rows = [line for line in weights.splitlines() if line.startswith("E & ")]
    assert len(early_rows) == 2
    for line, model in zip(early_rows, ("radial", "distance")):
        assert line.split(" & ")[-2] == result(early[model])
    assert early["distance"]["low"] > 0 > early["radial"]["low"]
    # With equal weight per group it rises without that distance too, so the argument rests on the role of rich groups.
    group = parent["weights"]["groups"]["radial"]["E"]
    assert group["low"] > 0 and early_rows[0].rstrip("\\").endswith(result(group))
    pooled = x["physical"]["pooled"]["high"]["E"]
    fixed = x["combined"]["high"]["E"]
    assert pooled["low"] > 0 > fixed["low"] and x["physical"]["weights"]["groups"]["radial"]["E"]["low"] > 0
    assert "Gas stripping" not in abstract and "mistaken for early types" not in tex
    assert "disc fading" in origin and "already present at infall" in origin
    assert "disc fading" not in conclusions
    assert "closer link between quenching and morphology" in origin and "little evidence" in origin
    for block in (x["joint"], parent):
        interaction = block["early_types"]["association"]
        assert interaction["low"] < 1 < interaction["high"]
        appendix = tex.split(r"\label{app:models}")[1]
        assert rf"\({interaction['ratio']:.2f}\)" in appendix
        assert rf"\({interaction['low']:.2f}\)--\({interaction['high']:.2f}\)" in appendix
    delta = parent["spiral_difference"]
    assert delta["low"] < 0 < delta["high"] and result(delta) in origin
    # No sign of a younger age, in the 4000 A break or in the colour.
    assert result(x["physical"]["dn4000"], 3) in origin and result(parent["colour"], 3) in origin
    assert all(row["low"] < 0 < row["high"] for row in (x["physical"]["dn4000"], parent["colour"]))
    # The compactness of the group makes no visible difference.
    gap = parent["surface_brightness"]["difference"]
    assert result(gap) in tex.split(r"\label{app:models}")[1] and gap["low"] < 0 < gap["high"]


def test_massive_excess_with_other_morphologies_and_a_common_isolation_cut():
    tex, k = render()
    x = k["completed"]
    main, appendix = tex.split(r"\begin{appendix}")
    measurements = appendix.split(r"\paragraph{Galaxy properties.}")[1].split(r"\label{app:models}")[0]
    auto = x["physical"]["auto"]
    assert f"For the {auto['n']} massive satellites with GZ1" in measurements
    assert all(result(auto[key]) in measurements for key in ("E", "DS", "sersic"))
    surroundings = main.split(r"\label{sec:isolation}")[1].split(r"\subsection{")[0]
    table = appendix.split(r"\label{tab:veto}")[1].split(r"\end{table}")[0]
    rows = [row["high"]["joint"]["radial"] for cut in ("strict", "relaxed") for row in x["common_quartets"][cut].values()]
    assert len(rows) == 6 and all(result(row) in table for row in rows) and "The models omit" in table
    free = [row["estimate"] for row in rows]
    assert rf"excesses of \({min(free):+.1f}\) to \({max(free):+.1f}\) points" in surroundings
    # Regression and matching have different samples and intervals on the very same six rows.
    conclusions = main.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    assert sum(row["low"] < 0 for row in rows) == 1
    matched = [x["common_quartets"][cut][key]["high"] for cut in ("strict", "relaxed")
               for key in ("angular", "r072", "r100")]
    direct = [row["joint"]["direct"] for row in matched]
    assert [i for i, row in enumerate(direct) if row["low"] < 0 < row["high"]] == [0, 2, 5]
    assert all(result(row) in table for row in direct)
    assert "keeps the two BGG luminosity ranges separate" in table
    match_panel = table.split("Direct matching of massive satellites")[1]
    for row in matched:
        assert str(row["direct_targets"]) in match_panel
    low = {key: [x["common_quartets"][cut][key]["low"]["Q"] for cut in ("strict", "relaxed")] for key in ("angular", "r072", "r100")}
    fixed = low["r072"] + low["r100"]
    assert all(row["low"] < 0 < row["high"] for row in low["angular"])
    assert max(row["estimate"] for row in fixed) < -5 < min(row["estimate"] for row in low["angular"])
    # Apertures proportional to the halo radius leave a deficit. Only its largest value has an interval that excludes zero.
    ranked = sorted(fixed, key=lambda row: row["estimate"])
    assert ranked[0]["high"] < 0 < min(row["high"] for row in ranked[1:])
    assert rf"the deficit is \({-ranked[-1]['estimate']:.1f}\) to \({-ranked[0]['estimate']:.1f}\) points" in surroundings
    assert all(result(row) in table for row in fixed)
    assert "only the interval of the largest value excludes zero" in surroundings and result(low["angular"][0]) in conclusions
    angular = x["common_quartets"]["strict"]["angular"]
    assert all(result(v) in surroundings for v in (angular["before"]["low"]["Q"], angular["low"]["Q"], angular["low"]["shift"]))
    for key in ("cg", "ordinary"):
        assert rf"{angular[key + '_median_aperture']:.2f}\,r_" in surroundings
    for side in ("low", "high"):
        assert result(x["common_quartets"]["common_r100"][side]["shift"]) in appendix


def _wide_of_zero(row):
    return row["low"] > 0 or row["high"] < 0


def test_compactness_and_isolation_of_the_ordinary_cores():
    """Each reading of the first half of Sect. 3.6 and of Sect. 4.1 holds for the numbers that it quotes."""
    tex, k = render()
    x = k["completed"]
    main, appendix = tex.split(r"\begin{appendix}")
    abstract = main.split(r"\abstract")[1].split(r"\keywords")[0]
    section = main.split(r"\label{sec:criteria}")[1].split(r"\section{Discussion}")[0]
    choice = main.split(r"\label{sec:reference}")[1].split(r"\subsection{")[0]
    conclusions = main.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    one, parent = x["one_criterion"]["primary"], x["one_criterion"]["parent"]
    compact, isolated, neither, additive, effects = (one[key] for key in ("compact", "isolated", "neither", "additive", "effects"))
    for row in (compact["joint"], isolated["joint"], neither["joint"], one["difference"]["joint"], parent["difference"]["joint"],
                compact["low_Q"], isolated["low_Q"], additive, effects["isolated"], effects["compact"]):
        assert result(row) in section
    # The abstract and the conclusions give both references together, never one of them alone.
    for text in (abstract, conclusions):
        assert text.index(result(compact["joint"])) < text.index(result(isolated["joint"]))
    assert "similarly compact ordinary cores that are not isolated" in abstract and "isolated, less compact ones" in abstract
    for sample in (one, parent):
        assert not _wide_of_zero(sample["compact"]["joint"]) and sample["isolated"]["joint"]["low"] > 0
        gap = sample["difference"]["joint"]
        assert 0.8 < gap["estimate"] / (gap["high"] - gap["estimate"]) < 1.2
    assert all("about as large as its uncertainty" in text for text in (choice, conclusions))
    assert compact["low_Q"]["high"] < 0 and not _wide_of_zero(isolated["low_Q"])
    # No clear effect of either cut within ordinary groups, nor any clear excess over their sum.
    assert not any(_wide_of_zero(row) for row in (*effects.values(), *parent["effects"].values(), additive, parent["additive"]))
    assert "Both intervals include zero" in section and "add in the log odds" in section
    assert rf"\({additive['expected']:.1f}\%\) of massive CG satellites" in section
    assert rf"The observed fraction of \({additive['observed']:.1f}\%\) is compatible with this prediction" in section
    # The few quartets that pass both cuts serve nowhere, and the appendix says why.
    assert "We leave out the few quartets that meet both criteria" in section and result(one["both"]["joint"]) in appendix
    assert f"provide {one['both']['high']['n']} classified massive satellites in {one['both']['high']['hosts']} ordinary hosts" in appendix
    # How the two kinds of quartets differ from the CGs: radius, richness and neighbour distance.
    words = {4: "four", 6: "six", 9: "nine"}
    richness = {key: words[int(one[key]["high"]["median_richness"])] for key in ("compact", "isolated")}
    cg = words[int(x["referee_checks"]["covariates"]["high"]["cg"]["Nelig"][1])]
    assert f"with a median of {richness['compact']} eligible galaxies against {cg} (BGG included)" in section
    assert f"in poorer groups ({richness['isolated']})" in section
    assert "compact quartets lie in richer groups than CGs and isolated ones in poorer groups" in choice
    assert f"same median \\(x\\) as those of CGs ({compact['high']['median_x']:.2f})" in section
    assert f"farther out ({isolated['high']['median_x']:.2f})" in section
    assert f"{compact['high']['median_x']:.2f} and" in main.split("Dashed lines mark median")[1].split("at high mass")[0]
    assert abs(x["radial_profile"]["high"]["cg_med_x"] - compact["high"]["median_x"]) < 0.01
    assert (f"{compact['high']['median_kpc']:.0f}~kpc for compact and {isolated['high']['median_kpc']:.0f}~kpc for isolated quartets") in section
    # Fixing the neighbour distance would extrapolate for the compact quartets.
    assert compact["high"]["cg_beyond"] > 50 and rf"\({compact['high']['cg_beyond']:.0f}\%\) of the massive CG satellites have more distant" in appendix
    same = one["same_brightness"]["joint"]
    assert 0 < same["ordinary"] - same["cg"] < 0.3 and abs(same["estimate"] - compact["joint"]["estimate"]) < 1 and result(same) in appendix
    # The other forms of the comparison lead to the same reading.
    for block in (one["strict"], one["distance"]):
        assert not _wide_of_zero(block["compact"]["joint"]) and block["isolated"]["joint"]["low"] > 0
    for kind in ("groups", "direct"):
        assert not _wide_of_zero(one["checks"]["compact"]["joint"][kind]) and one["checks"]["isolated"]["joint"][kind]["low"] > 0
    trends = x["primary_checks"]["group_trends"]["joint"]
    names = ("surface_brightness", "size", "dispersion", "crossing_time")
    assert "no clear trend with surface brightness, size, velocity dispersion or crossing time" in section
    assert not any(_wide_of_zero(trends[key]) for key in names) and all(result(trends[key], 2) in appendix for key in names)


def test_position_in_the_host():
    """The main text compares both host samples on one reference. The appendix reports the separate fits."""
    tex, k = render()
    main, appendix = tex.split(r"\begin{appendix}")
    section = main.split(r"\label{sec:criteria}")[1].split(r"\section{Discussion}")[0]
    conclusions = main.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    details = appendix.split(r"\paragraph{Satellites outside the CG.}")[1].split(r"\label{app:open}")[0]
    hosts = k["completed"]["primary_checks"]["inside_outside"]
    row, low = hosts["joint"]["shared"], hosts["low_Q"]["shared"]
    assert f"{row['hosts']} have classified massive satellites both inside and outside the CG" in section
    for value in (row["inside"], row["outside"], row["difference"], row["equal_weights"]["difference"], low["difference"]):
        assert result(value) in section
    assert f"points in {low['hosts']} hosts" in section
    # Neither the radial ranges nor the weights of rich groups are interchangeable.
    assert row["inside"]["low"] > 0 > row["outside"]["estimate"] and row["difference"]["low"] > 0
    assert row["overlapping"] == 0 and "In each host the satellites outside the CG all lie farther from the BGG" in section
    assert f"In the {row['hosts']} fully matched hosts" in conclusions and "the estimated excess is larger inside" in conclusions
    assert "radial ranges do not overlap within any host" in conclusions
    assert row["without_one"]["excluding_zero"] == row["hosts"]
    low_end, high_end = row["without_one"]["estimates"]
    assert rf"between \({low_end:+.1f}\) and \({high_end:+.1f}\) points, and all these intervals exclude zero" in details
    # The outcome depends on the richness limit, so the text gives several.
    limits = row["without_rich"]
    assert "with at most 20, 15, 12 and 10 eligible galaxies in turn" in details and [r["limit"] for r in limits] == [20, 15, 12, 10]
    assert limits[0]["omitted_hosts"] == 4
    assert f"removes four hosts with {limits[0]['omitted_outside']} of the {row['outside']['n']} outer satellites" in details
    values = [result(r["difference"]) for r in limits]
    assert f"The difference is then {values[0]}, {values[1]}, {values[2]} and {values[3]} points, respectively" in details
    assert [_wide_of_zero(r["difference"]) for r in limits] == [False, False, False, True]
    assert "Only the last interval excludes zero" in details
    assert f"{row['largest']['n']} belong to only six hosts" in details and row["largest"]["hosts"] == 6
    for zone in ("inside", "outside"):
        whole = hosts["joint"]["all"][zone]
        assert result(whole) in details and f"the {whole['n']} " in details and f"({whole['hosts']} hosts)" in details
        assert str(row[zone]["n"]) in details and f"{row[zone]['median_x']:.2f}" in details
    # Hosts of ordinary compact cores show no clear difference, though not clearly less than those of the CGs.
    control = hosts["joint"]["compact_hosts"]
    assert not _wide_of_zero(control["difference"]) and not _wide_of_zero(control["change"])
    assert f"the {control['hosts']} ordinary hosts that have a compact quartet without local isolation" in details
    assert all(result(control[key]) in details for key in ("inside", "outside", "difference", "cg_difference"))
    assert f"{control['hosts']} ordinary hosts" in section and "common reference" in section
    assert f"{result(control['change'])} points larger in the {row['hosts']} CG hosts" in section
    assert (f"uncertain whether the contrast is larger than in ordinary hosts with compact cores "
            f"(difference {result(control['change'])} points)") in conclusions
    assert r"The 95\% interval includes zero" in section
    assert "A compact core need not produce such a difference" not in section
    # The abstract leaves this comparison out.
    assert "inside the CG" not in main.split(r"\abstract")[1].split(r"\keywords")[0]


def test_table_of_ordinary_cores():
    tex, k = render()
    x = k["completed"]["one_criterion"]
    one = x["primary"]
    table = tex.split(r"\label{tab:criteria}")[1].split(r"\bottomrule")[0].split(r"\midrule")[1]
    rows = [re.split(r"\s*&\s*", line.split(r"\\")[0]) for line in table.splitlines() if "&" in line]
    expected = []
    kinds = ("compact", "isolated")
    for block, names in ((one, ("all", *kinds)), (x["parent"], ("all", *kinds)), (one["distance"], kinds), (one["strict"], kinds)):
        expected += [[str(block[n]["high"]["n"]), result(block[n]["joint"]), str(block[n]["low"]["n"]), result(block[n]["low_Q"])] for n in names]
        expected.append(["", result(block["difference"]["joint"]), "", result(block["difference"]["low_Q"])])
        neither = block["neither"]
        expected.append([str(neither["high"]["n"]), result(neither["joint"]), str(neither["low"]["n"]), result(neither["low_Q"])])
        assert [row[0] for row in rows[len(expected)-4:len(expected)]] == [
            "Compact, not isolated", "Isolated, not compact", r"Isolated \(-\) compact", "Neither",
        ]
    for n in ("compact", "isolated"):
        check = one["checks"][n]
        expected.append([str(one[n]["high"]["n"]), result(check["joint"]["groups"]), str(one[n]["low"]["n"]), result(check["low_Q"]["groups"])])
    for n in ("compact", "isolated"):
        joint, low = (one["checks"][n][y]["direct"] for y in ("joint", "low_Q"))
        expected.append([str(joint["n"]), result(joint), str(low["n"]), result(low)])
    assert [row[1:] for row in rows] == expected
    note = tex.split(r"\label{tab:criteria}")[1].split(r"\end{table}")[0].split(r"\tablefoot{")[1]
    assert r"Direct matching omits \(D_\perp\), keeps the two BGG luminosity ranges separate" in note


def test_ordinary_satellites_that_reach_the_cg_fraction():
    tex, k = render()
    x = k["completed"]
    section = tex.split(r"\label{sec:joint}")[1].split(r"\subsection{")[0]
    rows = x["primary_checks"]["by_radius"]["joint"]
    assert [row["fraction"] >= rows["observed"] for row in rows["all"]] == [True, False, False, False]
    # In the most massive haloes the second bin comes close. Elsewhere at most the innermost reaches it.
    reach = {(row["halo_bin"], row["radius_bin"]) for row in rows["halo"] if row["fraction"] >= rows["observed"]}
    assert (2, 0) in reach and reach <= {(0, 0), (1, 0), (2, 0)}
    second = next(row for row in rows["halo"] if (row["halo_bin"], row["radius_bin"]) == (2, 1))
    assert 0 < rows["observed"] - second["fraction"] < 1
    assert rf"come close to it at \(0.2\le x< 0.4\) (\({second['fraction']:.1f}\%\))" in section
    inner = rows["all"][0]
    assert rf"reach the overall CG fraction only at \(x< 0.2\), where \({inner['fraction']:.1f}\%\) are quenched early types" in section
    # The CG fraction falls with radius as well, so the overall one is not a fair standard for each bin.
    whole = x["physical"]["pooled"]["high"]
    outer = dict(n=whole["n"] - inner["cg"], events=whole["joint_count"] - inner["cg_events"])
    assert sum(row["cg_events"] for row in rows["all"]) == whole["joint_count"] and sum(row["cg"] for row in rows["all"]) == whole["n"]
    fractions = [100 * inner["cg_events"] / inner["cg"], 100 * outer["events"] / outer["n"]]
    assert fractions[0] > rows["observed"] > fractions[1]
    assert (rf"from \({fractions[0]:.1f}\%\) of the {inner['cg']} satellites at \(x< 0.2\) to "
            rf"\({fractions[1]:.1f}\%\) of the {outer['n']} farther out") in section
    assert "includes zero, but only just" in section and -1 < x["joint"]["high"]["radial"]["low"] < 0


def test_trend_in_ordinary_groups_alone():
    tex, k = render()
    trend = k["completed"]["physical"]["ordinary_trend"]
    section = tex.split(r"\label{sec:isolation}")[1].split(r"\subsection{")[0]
    assert rf"from \({trend['fixed']['near']:.1f}\%\) to \({trend['fixed']['far']:.1f}\%\)" in section
    assert all(result(trend[key]) in section for key in ("fixed", "richness"))
    assert trend["fixed"]["high"] < 0 < trend["richness"]["high"] < 1
    assert abs(trend["richness"]["estimate"]) < abs(trend["fixed"]["estimate"])


def test_missing_measurements_reduce_the_coverage_difference():
    tex, k = render()
    x = k["completed"]
    main, appendix = tex.split(r"\begin{appendix}")
    coverage = main.split(r"\label{sec:coverage}")[1].split(r"\subsection{")[0]
    conclusions = main.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    before, new = x["parent_sample"]["incomplete_minus_complete"]["high"], x["other_spectra"]["parent"]
    after = new["predicted"]["difference"]["distance"]
    assert rf"from {result(before)} to {result(after)} points" in coverage
    # Two methods, given together. Neither share of the difference can be ascribed to the missing measurements.
    photo = x["parent_sample"]["missing"]["photo"]
    assert before["estimate"] < photo["difference"]["estimate"] < after["estimate"] < 0
    assert (rf"reduces this difference to \({after['estimate']:.1f}\) or \({photo['difference']['estimate']:.1f}\) points, depending on the method") in conclusions
    assert result(before) in conclusions and result(photo["difference"]) in coverage and "a third" not in main
    # Neither the predictions nor the least favourable case removes the rest.
    worst = new["all_quenched"]["distance"]
    assert after["high"] < 0 and worst["high"] < 0 and worst["estimate"] > after["estimate"] and result(worst) in appendix
    # The excess in the parent sample keeps its reading without the additions and with the predicted classes.
    for key in ("main_query", "predicted"):
        assert new[key]["all"]["radial"]["low"] < 0 < new[key]["all"]["distance"]["low"]
    rows = {key: new["census"][key] for key in ("incomplete", "complete")}
    assert "Most of these galaxies have only a BOSS spectrum or none at all" in coverage
    assert sum(row["boss"] + row["no_spectrum"] for row in rows.values()) > 0.9 * sum(row["lacking"] for row in rows.values())
    lost, whole = rows["incomplete"], rows["complete"]
    assert (f"Of the {lost['lacking']} companions without a usable sSFR in CGs with missing members, {lost['boss']} have only BOSS spectra "
            f"and {lost['no_spectrum']} have no SDSS spectrum. In the other CGs {whole['boss']} of {whole['lacking']} have only BOSS spectra.") in appendix
    # Whatever the class of the unmeasured companions, the difference vanishes only in the extreme case.
    assert photo["difference"]["high"] < 0 and abs(photo["all_joint"]["estimate"]) < 0.5 and "only if all" in appendix
    # That case makes quenched early types of galaxies that Galaxy Zoo calls spirals.
    spirals = photo["all_but_spirals"]
    others = x["parent_sample"]["missing"]["census"]["incomplete"]["added"] - spirals["spirals"]
    assert f"However, {spirals['spirals']} of them are GZ1 spirals" in appendix
    assert f"counting only the other {others} as quenched early types leaves a difference of {result(spirals)} points" in appendix
    assert photo["difference"]["estimate"] < spirals["estimate"] < photo["all_joint"]["estimate"]
    whole_census = new["census"]["all"]
    assert f"For {whole_census['predicted_from_raw_votes']} of these {whole_census['predicted']} galaxies the class rests on raw votes" in appendix
    assert "and their stellar mass where we lack it" in coverage
    calibration = new["calibration"]["cg"]
    assert abs(calibration["observed"] - calibration["predicted"]) < 5


def test_additions_to_the_main_query_are_stated_with_their_effect():
    tex, k = render()
    x = k["completed"]["other_spectra"]
    section = tex.split(r"\paragraph{Galaxy properties.}")[1].split(r"\label{app:models}")[0]
    primary, parent = (x[key]["census"]["all"] for key in ("primary", "parent"))
    assert primary["added"] == 9 and f"account for nine of the {primary['classified']} classified CG satellites" in section
    assert f"{parent['added']} of the {parent['classified']} classified companions" in section
    before = [x[key]["main_query"]["all"]["radial"] for key in ("primary", "parent")]
    assert f"at fixed radius would be {result(before[0])} and {result(before[1])} points, respectively" in section
    # Both intervals include zero with and without the additions, so the reading of the paper does not rest on them.
    after = (k["completed"]["joint"]["high"]["radial"], k["completed"]["parent_sample"]["all"]["high"]["radial"])
    assert all(row["low"] < 0 < row["estimate"] for row in (*before, *after))
    assert "Their measurements come from the main DR16 query alone" in tex.split(r"\paragraph{Field matching.}")[1]


def test_difference_between_cg_sets_is_negative_in_every_variant():
    """Section 4.2 gives the range of the last column of Table B.7. Read the column itself, not the results."""
    tex, _ = render()
    table = tex.split(r"\label{tab:parent_checks}")[1].split(r"\bottomrule")[0]
    column = [line.split("&")[-1] for line in table.splitlines() if line.count("&") == 5 and "Difference" not in line and "Selection" not in line]
    values = [re.search(r"\(([+-][\d.]+)(?:\\pm|\^\{\+)([\d.]+)", cell).groups() for cell in column]
    centre, up = (np.array(v, float) for v in zip(*values))
    assert len(centre) == 12 and centre.max() < 0
    section = tex.split(r"\label{sec:coverage}")[1].split(r"\subsection{")[0]
    assert rf"between \({centre.min():.1f}\) and \({centre.max():.1f}\) points, but six of the 12 intervals include zero" in section
    assert (centre + up > 0).sum() == 6
    # The main contrast between the two sets excludes zero.
    assert centre[0] + up[0] < 0


def test_cgs_beyond_the_magnitude_limit_weaken_the_deficit():
    tex, k = render()
    x = k["completed"]
    row = x["magnitude_limit"]["completed"]["3.0"]["low"]["distance"]
    deficit = tex.split(r"\label{sec:deficit}")[1].split(r"\section{Conclusions}")[0]
    assert f"weakens it to {result(row)} points with both distances included, and the interval then includes zero" in deficit
    assert x["physical"]["pooled"]["low"]["Q"]["estimate"] < row["estimate"] < 0 < row["high"]


def test_recent_quenching_and_other_checks_at_high_mass():
    tex, k = render()
    x = k["completed"]
    main, appendix = tex.split(r"\begin{appendix}")
    origin = main.split(r"\label{sec:origin}")[1].split(r"\subsection{")[0]
    young = x["physical"]["dn4000"]["young"]
    assert all(young[key]["events"] / young[key]["n"] < 0.02 for key in ("cg", "ordinary")) and "too few to account" in origin
    assert f"Only three of the {young['cg']['n']} in CGs" in origin and young["cg"]["events"] == 3
    # Far fewer than the excess at fixed radius, about 17 satellites. The index says nothing on when star formation ended.
    high = x["joint"]["high"]["radial"]["estimate"] * x["physical"]["pooled"]["high"]["n"] / 100
    assert young["cg"]["events"] < high / 4 and "Recently quenched" not in tex
    assert "young stellar populations" in origin and "This index does not date the end of star formation" in origin
    bright = x["surface_brightness"]["high"]
    assert f"Omitting the {bright['removed']} massive satellites" in appendix and result(bright) in appendix
    assert bright["n"] + bright["removed"] == x["physical"]["pooled"]["high"]["n"]
    change = x["referee_checks"]["bgg_conformity"]["change_high"]
    assert result(change, 2) in appendix and change["low"] < 0 < change["high"]
    crossing = x["primary_checks"]["group_trends"]["low_Q"]["crossing_time"]
    previous = main.split(r"\label{sec:previous}")[1].split(r"\subsection{")[0]
    assert result(crossing, 2) in previous and crossing["estimate"] < 0 < crossing["high"] and "although the interval includes zero" in previous


def test_next_neighbour_of_ordinary_satellites():
    tex, k = render()
    x = k["completed"]
    appendix = tex.split(r"\begin{appendix}")[1]
    env = x["physical"]
    assert f"{env['self_count']} of the {env['pooled']['low']['controls']} low-mass ordinary satellites" in appendix
    assert f"{env['self_count_high']} of the {env['pooled']['high']['controls']} massive ones" in appendix
    assert all(result(row) in appendix for row in (env["leave"], env["leave_high"], x["parent_sample"]["next_neighbour"]["high"]))


def test_first_figure_compares_the_ordinary_satellites():
    """The caption of Fig. 1 defines its rows, markers and counts. The text cites it for each part."""
    tex, k = render()
    x = k["completed"]
    main = tex.split(r"\begin{appendix}")[0]
    caption = main.split("fig_cores_references.pdf")[1].split(r"\end{figure*}")[0]
    pooled, parent = x["physical"]["pooled"]["high"], x["parent_sample"]["direct"]
    assert (rf"{pooled['direct']['n']} of the {pooled['n']} CG satellites in \textit{{(a)}} and {parent['n']} of the {parent['of']} in \textit{{(b)}}") in caption
    assert "The open square in the first row is our main comparison" in caption and "Numbers count ordinary satellites" in caption
    assert "counts refer to the filled circles" in caption
    assert rf"Without \(D_\perp\), {pooled['direct']['radial_controls']} and {parent['radial_controls']} distinct ordinary satellites" in caption
    assert "meet one or neither of the two HMCG criteria" in caption and "which includes the former" in caption
    assert main.index("fig_cores_references.pdf") < main.index("fig_cores_parent.pdf") < main.index("fig_cores_mass_field.pdf")
    for label in ("joint", "visibility", "criteria", "reference"):
        assert r"\ref{fig:ref}" in main.split(rf"\label{{sec:{label}}}")[1].split(r"\subsection{")[0], label
    # The main comparison counts each ordinary satellite once, whatever its host and core.
    methods = main.split(r"\label{sec:stats}")[1].split(r"\section{Results}")[0]
    assert r"Our main comparison is at fixed \(x\) and counts each ordinary satellite once, whatever its host and core" in methods


def test_radial_figure_shows_quenched_early_types_at_high_mass():
    """Fig. 4b holds the class of the subtitle, whose fraction exceeds the ordinary prediction in every bin."""
    tex, k = render()
    main = tex.split(r"\begin{appendix}")[0]
    profile = pd.read_csv(Path(co.OUTPUT_PATH) / "cores" / "completed_radial_profile.csv")
    bins = profile[profile.kind.eq("cg_bin") & profile.mass_bin.eq("high") & profile.outcome.eq("joint")]
    pooled = k["completed"]["physical"]["pooled"]["high"]
    assert len(bins) == 4 and (bins.n.sum(), bins.events.sum()) == (pooled["n"], pooled["joint_count"])
    assert (bins.frac > bins.local).all() and ((bins.lo < bins.local) & (bins.local < bins.hi)).all()
    section = main.split(r"\label{sec:missing}")[1].split(r"\subsection")[0]
    assert r"The fraction also exceeds the ordinary prediction in all four radial bins of Fig.~\ref{fig:radial}b" in section
    caption = main.split("fig_cores_radial.pdf")[1].split(r"\end{figure*}")[0]
    assert r"the fractions of quenched satellites \textit{(a)} and quenched early types \textit{(b)} in CGs" in caption


def test_mass_figure_shows_the_class_of_the_subtitle():
    """Fig. 3b holds the quenched early types, whose residuals the text describes at fixed radius."""
    tex, k = render()
    main = tex.split(r"\begin{appendix}")[0]
    bins = pd.read_csv(Path(co.OUTPUT_PATH) / "cores" / "completed_mass_field.csv")
    bins = bins[bins["sample"].eq("both")].set_index(["outcome", "bin"])
    joint = bins.loc["joint"]
    assert (joint.n == bins.loc["Q"].n).all() and (joint.events <= bins.loc["Q"].events).all()
    assert joint.loc["high", "events"] == k["completed"]["physical"]["pooled"]["high"]["joint_count"]
    massive = joint.loc[["10.0–10.3", "10.3–10.6", "≥10.6"]]
    assert (massive.ordinary_d > 0).all() and (massive.ordinary_lo < 0).all()
    section = main.split(r"\label{sec:missing}")[1].split(r"\subsection")[0]
    assert "in all three bins above" in section and "each interval includes zero (Fig.~\\ref{fig:mass_field}b)" in section
    assert r"quenched early types \textit{(b)} versus stellar mass" in main
    # Studies quoted with the sign and the range of masses that they report.
    previous = main.split(r"\label{sec:previous}")[1].split(r"\subsection")[0]
    assert "In non-isolated CGs" in previous and "found higher fractions of quenched galaxies and of early types" in previous
    inside = previous.split(r"Inside the host \(r_{200}\)")[1].split("their Fig.")[0]
    assert "more often quenched except in the lowest mass bin" in inside and "early types were generally less frequent" in inside
    assert "mainly for low-mass galaxies in CGs with short crossing times" in previous
