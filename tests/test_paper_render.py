"""Render smoke test for the Paper II manuscript (cores revision).

The LaTeX build itself is exercised by the pipeline; here we only check that
the Jinja template renders with the committed JSON outputs and that its
headline numbers come from output/cores/results.json.
"""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re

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
    assert f"{K['selection']['cores']['hosts']} cores" in main
    X = K["completed"]  # every halo result of the paper comes from the CG sample with the recovered groups
    assert f"{X['selection']['hosts']} additional CGs" in main
    abstract = tex.split(r"\abstract", 1)[1].split(r"\keywords", 1)[0]
    assert abstract.count("\n  {") == 5
    physical = X["physical"]
    cat, pooled = physical["catalogue"], physical["pooled"]
    for phrase in ("exploratory", "projected BGG distance", "outside the core", "early type"):
        assert phrase in abstract
    assert f"{X['continuous']['n_cg']} satellites in {X['membership']['measured']} of the {X['selection']['total']}" in abstract
    assert f"{X['combined']['hosts']} ordinary groups" in abstract
    assert result(X["combined"]["low"]["Q"]) in main
    assert f"{pooled['high']['joint_count']} of {pooled['high']['n']} satellites are both quenched and early type" in abstract
    assert f"{pooled['low']['n'] - pooled['low']['events']} of {pooled['low']['n']} satellites form stars" in abstract
    selection = X["selection"]
    assert abstract.index(f"{selection['total']} nearby CGs") < abstract.index(f"{selection['published']} matched in full")
    assert f"{selection['recovered']} with reconstructed membership" in abstract
    headline = main.split(r"\label{tab:q}")[1].split(r"\end{table*}")[0]
    for y, side in (("Q", "low"), ("joint", "high")):
        assert result(pooled[side][y]) in abstract
        assert result(pooled[side]["direct"][y]["after"]) in abstract
        assert headline.index(result(pooled[side][y])) < headline.index(result(cat[side][y]))
    # The high-mass excess comes first, then its scope, then the low-mass contrast and its scope.
    parent = X["parent_sample"]
    order = [pooled["high"]["joint"], parent["all"]["high"]["distance"], parent["incomplete"]["high"]["distance"],
             pooled["low"]["Q"], parent["all"]["low"]["distance"]]
    positions = [abstract.index(result(row)) for row in order]
    assert positions == sorted(positions)
    assert f"the {parent['incomplete']['cgs']} with a missing member" in abstract
    assert f"the {parent['complete']['cgs']} CGs whose members are all in the group catalogue" in abstract
    high = parent["all"]["high"]
    assert (f"Among {high['n']} massive companions in {high['hosts']} of the {parent['all']['cgs']} CGs, "
            f"{high['events']} meet both criteria") in abstract
    assert "CGs with a member missing from the group catalogue" not in tex
    assert f"all {parent['all']['cgs']} unflagged CGs" in abstract
    assert "account for about a quarter" not in tex
    assert "disappears only with the angular rule" not in tex
    # The class counts a formula as one word. The limit of the journal is 300.
    words = re.sub(r"[{}~]", " ", re.sub(r"\\\(.*?\\\)", "X", abstract))
    assert len(re.sub(r"\\[a-zA-Z,%]+", "", words).split()) <= 300
    assert result(X["active_low"], 3) in main
    assert "log odds" not in abstract
    assert r"\subtitle{An excess of quenched early types among massive satellites}" in main
    cont = X["continuous"]
    assert interval(cont["beta"], cont["beta_low"], cont["beta_high"], 2) in tex
    assert "95\\% confidence intervals throughout" in abstract
    assert result(X["inner_low"]) in main
    assert not re.search(r"\\subsection\{[^}]+\}\s*\\subsection\{", tex)
    assert not re.search(r"\[\s*[+-]?\d+\.\d+\s*,\s*[+-]?\d+\.\d+\s*\]", tex)
    assert not re.search(r"\^\{\+(\d+(?:\.\d+)?)\}_\{-\1\}", tex)
    assert result(X["classes"]["Q_at_E"]) in main
    assert result(X["surface_brightness"]["all"]["individual"]) in appendix
    assert result(X["surface_brightness"]["all"]["collective"]) in appendix
    conformity = X["referee_checks"]["bgg_conformity"]["change"]
    assert f"For the {conformity['n']} low-mass CG satellites whose BGG" in main and result(conformity, 2) in main
    assert f"excluding {X['selection']['excluded_hmcg_hosts']} hosts" in main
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
    assert len(titles) == tex.count(r"\label{tab:") == 12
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
    wh = K["within_host"]
    if wh["hosts_with_radial_overlap"] == 0:
        assert f"do not overlap in any of the {wh['hosts_with_both_memberships']}" in main
    else:
        assert f"only {wh['hosts_with_radial_overlap']} of the {wh['hosts_with_both_memberships']}" in main


def test_surroundings_lead_with_the_physical_distance():
    tex, K = render()
    x = K["completed"]
    section = tex.split(r"\label{sec:isolation}")[1].split(r"\subsection{")[0]
    env, pooled = x["physical"], x["physical"]["pooled"]
    for value in (pooled["low"]["shift"], x["joint"]["high"]["shift"], pooled["low"]["direct"]["Q"]["after"],
                  x["isolation"]["isolated_hosts"]["low"]["Q"]):
        assert result(value) in section
    assert "meets it with a neighbour limit of 2.7~mag" in section
    for key in ("cg", "ordinary"):
        assert rf"\({env['groups'][key]['median']:.0f}\)~kpc" in section
    assert f"for {pooled['low']['direct']['n']} of the {pooled['low']['n']} satellites" in section
    assert section.index("The low-mass deficit is less secure") < section.index("Hickson's isolation criterion is angular")
    joint = tex.split(r"\label{sec:joint}")[1].split(r"\subsection{")[0]
    assert all(result(term) in joint for term in (pooled["high"]["joint"], pooled["high"]["direct"]["joint"]["after"]))
    # The BGG test stays with the CGs matched in full, because few recovered BGGs have a class.
    roles = tex.split(r"\label{sec:mean}")[1].split(r"\section{Discussion}")[0]
    satellites = env["roles"]["catalogue"]["all"]
    assert result(satellites["difference"]) in roles and satellites["difference"]["low"] < 0 < satellites["difference"]["high"]
    closing = tex.split(r"\label{app:open}")[1]
    extra = env["roles"]["pooled"]["all"]["cg"]["bggs"] - satellites["cg"]["bggs"]
    assert f"Only {extra} of the {x['selection']['recovered']} recovered CGs have a classified BGG" in closing
    assert f"the {satellites['cg']['bggs']} usable BGGs" in closing
    shared = env["roles"]["catalogue"]["shared"]
    assert f"In the {shared['cg']['common_hosts']} CGs" in closing and result(shared["difference"]) in closing
    conclusions = tex.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    formed = pooled["low"]["n"] - pooled["low"]["events"]
    assert f"{formed} of {pooled['low']['n']} satellites in the primary sample are forming stars" in conclusions
    # The CGs left out of the sample.
    scope = tex.split(r"\label{sec:visibility}")[1].split(r"\subsection{")[0]
    parent, u = x["parent_sample"], x["unselected_hmcg"]
    row = parent["left_out"]["low"]
    assert f"Of the {row['n']} low-mass companions in the {u['n_left_out']} other CGs, {row['events']} are quenched" in scope
    for value in (row["distance"], parent["direct"], parent["incomplete_minus_complete"]["high"]):
        assert result(value) in scope
    assert "We have not established why the primary sample and the other CGs differ" in scope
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
    assert result(row["distance"]) in deficit and f"restore the {limit['cgs']} CGs" in deficit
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
    for study in (
        "Coenda+15", "Zandivarez+14", "Zandivarez+24", "Callen+26", "Zheng+22", "Montaguth2026NonIsolated",
        "DiazGimenez+21", "Wetzel+13", "Mamon+10", "George+13", "Barnes89", "Mamon92", "Carollo+16",
        "Borthakur+10", "Cluver+13", "Alatalo+15", "Zucker+16", "Lisenfeld+17",
        "vandenBosch+08", "Peng+12", "Kauffmann+13", "McGee+09", "DeLucia+12", "Donnari+21",
    ):
        assert study in discussion
    for arm in ("low", "high"):
        assert result(x["weak_halpha"][arm]["Q"]) in discussion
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
    assert result(x["no_halo_kpc"]["low"]) in discussion
    assert f"close to the {result(x['combined']['low']['Q'])} of our radial fit" in discussion
    assert result(x["velocity"]["speed"], 2) in discussion
    assert f"would have to make up a fraction {x['velocity']['interlopers']['field']:.2f} of the low-mass satellites" in discussion
    assert "does not tell us how long a satellite has been in its group" in discussion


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
    assert tex.count(r"\(-46.7\pm15.1\)") == 5  # abstract, results, conclusions and both parent tables
    assert tex.count(r"\(-45.6\pm15.1\)") == 1  # the rise with stellar mass
    assert tex.count(r"\(-7.31^{+2.18}_{-2.11}\)") == 1
    assert tex.count(r"\(-88.3^{+12.2}_{-6.7}\)") == 2  # surroundings and contrast table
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
    for row in (whole["low"], whole["high"], whole["change"], lost["low"], lost["high"], gap["change"],
                x["physical"]["pooled"]["change"]["Q"]):
        assert result(row) in section
    for key in ("all", "selected", "left_out", "measured"):
        assert result(trend["slopes"][key], 2) in section
    # The text says that the rise appears only without missing members, and that the slopes differ among fully measured CGs.
    assert whole["change"]["low"] > 0 > lost["change"]["estimate"] and gap["change"]["high"] < 0
    assert all(row["high"] < 0 for row in trend["slopes"].values())
    assert "We found this difference while exploring the data, and it needs confirmation on independent CGs" in section
    assert f"in the {trend['slopes']['measured']['cgs']} CGs where every companion" in section
    # With weak Halpha the slopes still differ in the parent sample, but no longer clearly in the other CGs.
    weak = trend["halpha"]
    assert section.index("GZ1 class") < section.index("If we use weak")  # the fully measured CGs use the sSFR
    assert all(result(weak[key], 2) in section for key in ("all", "left_out")) and r"above \(-3\)~\AA{}" in section
    assert weak["all"]["high"] < 0 < weak["left_out"]["high"] and "where the interval includes zero" in section
    models = tex.split(r"\label{app:models}")[1].split(r"\label{app:open}")[0]
    low, high = trend["without_one"]
    assert rf"between \({low:.2f}\) and \({high:.2f}\) per dex when we omit any one CG" in models
    # The stricter recovery rule stays in the appendix, with both results.
    selection = tex.split(r"\label{app:selection}")[1].split(r"\label{app:models}")[0]
    assert all(result(x["joint"][side]["strict"]) in selection for side in ("low", "high"))
    conclusions = main.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    parent = x["parent_sample"]
    for value in (parent["all"]["low"]["distance"], parent["all"]["high"]["distance"], parent["incomplete"]["high"]["distance"]):
        assert result(value) in conclusions
    assert "the origin of the difference remains uncertain" in conclusions
    # The catalogue of Lim et al. uses DR13 redshifts. DR7 remains only for the positional match of the votes.
    assert "SDSS DR7 group catalogue" not in tex and "DR13" in tex
    assert re.findall(r"DR7[^.]{0,25}", tex) == ["DR7 positional matches"]


def test_joint_inference_and_completeness_are_traceable():
    tex, k = render()
    x = k["completed"]
    joint, selection = x["joint"], x["selection"]
    methods = tex.split(r"\label{app:selection}")[1]
    result_text = tex.split(r"\label{sec:joint}")[1].split(r"\subsection{")[0]
    for side in ("low", "high"):
        for key in ("strict", "uniform"):
            assert result(joint[side][key]) in methods
        assert result(x["distance_checks"]["linear_radius"][side]) in methods
    assert result(joint["high"]["radial"]) in result_text and joint["high"]["radial"]["low"] < 0
    assert result(joint["missing"]["adverse"]) in result_text
    assert f"Another {joint['missing']['cg']['n']} massive CG satellites and {joint['missing']['ordinary']['n']} ordinary ones" in result_text
    assert joint["missing"]["adverse"]["low"] < 0 and "the regression gives an excess of" in result_text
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
    main, appendix = tex.split(r"\begin{appendix}")
    assert f"It would take {x['to_close_distance']} additional low-mass satellites" in main
    assert f"It would take {x['to_close']} additional low-mass galaxies" in appendix
    assert f"or {x['to_close_distance']} after adjustment" in appendix


def test_parent_scope_and_catalogue_completeness():
    tex, k = render()
    x = k["completed"]["parent_sample"]
    main, appendix = tex.split(r"\begin{appendix}")
    order = [main.index(rf"\label{{sec:{name}}}") for name in
             ("joint", "visibility", "profile", "missing", "isolation", "mean", "origin", "coverage", "previous", "deficit")]
    assert order == sorted(order)
    scope = main.split(r"\label{sec:visibility}")[1].split(r"\subsection{")[0]
    assert r"\emph{companions}" in scope and "DR16" in scope
    assert result(x["checks"]["exclude_central"]["all"]) in scope
    # The other CGs repeat the pattern. Their excess excludes zero only once the neighbour distance enters.
    whole, lost = x["left_out_complete"], x["left_out_incomplete"]
    assert whole["cgs"] + lost["cgs"] == x["left_out"]["cgs"]
    assert f"The {whole['cgs']} with no missing member give {result(whole['high']['distance'])} points by themselves" in scope
    assert f"or {result(whole['high']['radial'])} without" in scope
    # The two disjoint sets of CGs differ in the same way with missing members.
    gaps = [x[key + "_incomplete_minus_complete"]["high"] for key in ("selected", "left_out")]
    assert all(gap["high"] < 0 for gap in gaps) and result(gaps[1]) in scope
    assert whole["high"]["radial"]["low"] < 0 < whole["high"]["distance"]["low"] and lost["high"]["distance"]["estimate"] < 0
    discussion = main.split(r"\label{sec:coverage}")[1].split(r"\subsection{")[0]
    check, photo = x["checks"], x["missing"]["photo"]
    # A shortage of red galaxies does not account for the difference.
    assert result(x["same_composition"]["free"]) in discussion and result(check["measurement"]["colour"]) in discussion
    assert check["measurement"]["colour"]["high"] < 0 and "Nor do these CGs simply contain fewer red galaxies" in discussion
    assert result(check["centre_only"]["difference"]) in discussion and result(photo["difference"]) in discussion
    for key in ("complete", "incomplete"):
        c = x["missing"]["census"][key]
        assert f"{c['missing_q']} of {c['n']}" in discussion
    assert "We cannot yet separate the two explanations" in discussion
    # Quenching rises with stellar mass in both sets of CGs, more slowly in those with missing members.
    bins = pd.DataFrame(x["trend"]["bins"]).assign(low=lambda b: b.bin.isin(["<9.7", "9.7–10.0"]))
    share = bins.groupby(["sample", "low"])[["events", "n"]].sum().eval("events / n").unstack()
    assert (share[False] > share[True]).all()
    assert "the quenched fraction rises more slowly with stellar mass" in discussion
    # The photometric calibration underestimates the class only in the CGs with no missing member.
    sets = photo["check"]
    assert sets["complete"]["observed"] - sets["complete"]["predicted"] > 5 > abs(sets["incomplete"]["observed"] - sets["incomplete"]["predicted"])
    assert "the prediction underestimates the observed fraction in CGs with no missing member" in discussion
    for row in sets.values():
        assert all(rf"\({row[key]:.1f}\%\)" in appendix for key in ("predicted", "observed"))
    assert "intervals omit uncertainty in the calibration" in appendix
    assert r"0.5~mag in the absolute magnitude" in appendix
    assert r"0.20~dex in \(\log R\)" in appendix
    assert "classification flags for their companions" in main.split(r"\section*{Data availability}")[1]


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
    for key in ("active_spiral", "quenched_spiral"):
        assert result(parent[key]) in origin
    assert all(block["quenched_spiral"]["estimate"] < 0 < block["joint"]["low"] for block in (primary, parent))
    assert parent["active_spiral"]["high"] < 0
    # The caveat in the same section: no significant change of morphology at fixed quenching class.
    high = x["physical"]["pooled"]["high"]
    assert result(high["e_given_q"]) in origin and high["e_given_q"]["low"] < 0 < high["E"]["low"]
    assert "usual mix of morphologies" in origin
    # The excess needs the neighbour distance in the model, in the primary sample and in all CGs.
    abstract = tex.split(r"\abstract", 1)[1].split(r"\keywords", 1)[0]
    for row, label in ((x["joint"]["high"]["radial"], "joint"), (x["parent_sample"]["all"]["high"]["radial"], "visibility")):
        section = tex.split(rf"\label{{sec:{label}}}")[1].split(r"\subsection{")[0]
        assert row["low"] < 0 and result(row) in abstract and result(row) in section
    conclusions = tex.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    assert "Quenched spirals show no excess." in conclusions
    assert "hide part of it unless we account for the neighbour distance or give every group the same weight" in conclusions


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
    # Few CGs carry the group-weighted change in morphology, and the text says which.
    companions, hosts = env["weights"]["companions"], env["weights"]["hosts"]
    single, rest = companions["single"], companions["without_single"]["E_at_fixed_Q"]
    assert groups["E_at_fixed_Q"]["low"] > 0 and rest["low"] < 0 < rest["high"]
    assert rest["estimate"] < groups["E_at_fixed_Q"]["estimate"] / 2
    assert f"With equal weight per group it is {result(groups['E_at_fixed_Q'])}, mostly because of CGs with a single" in origin
    assert single["quenched_spirals"] == 1 and single["cgs"] == single["satellites"]
    assert (f"only one of {single['satellites']} is a quenched spiral, against {hosts['single']['quenched_spirals']} of "
            f"{hosts['single']['satellites']} in ordinary groups with a single one") in origin
    table = appendix.split(r"\label{tab:weights}")[1].split(r"\end{table}")[0]
    rows = [("radial", "joint"), ("distance", "joint"), ("distance", "Q"), ("distance", "E"), ("distance", "E_at_fixed_Q"),
            ("distance", "quenched_spiral"), ("radial", "low_Q"), ("distance", "low_Q"), ("distance", "Q_change")]
    for model, key in rows:
        cells = " & ".join(result(s["weights"][w][model][key]) for s in (env, parent) for w in ("satellites", "groups"))
        assert cells in table, key
    assert result(env["weights_kpc"]) in table
    hosts = env["weights"]["hosts"]["rich"]
    assert f"The {hosts['hosts']} ordinary hosts with at least eight" in appendix
    assert f"provide {hosts['satellites']} of the {hosts['controls']} controls" in appendix


def test_methods_present_both_comparisons():
    tex, _ = render()
    methods = tex.split(r"\label{sec:stats}")[1].split(r"\section{Results}")[0]
    assert r"\emph{Direct matching}" in methods and "three to ten different ordinary hosts" in methods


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
    for name in ("single", "split", "centre_only", "all_q", "all_classes", "noncentral", "photo"):
        r = p["missing"]["photo"] if name == "photo" else check[name]
        expected.append((r["complete"], r["incomplete"], r["difference"]))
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
        p["missing"]["photo"].update(threshold=67.8)
        p["calipers"]["M_BGG"] = 0.7

    tex, _ = render(change)
    assert tex.count(r"\(+43.7^{+7.3}_{-2.5}\)") == 2  # discussion and table
    assert r"to \(68\%\)" in tex
    assert "0.7~mag in the absolute magnitude" in tex


def test_gas_removal_is_excluded_only_under_its_conditions():
    tex, k = render()
    x = k["completed"]
    parent = x["parent_sample"]
    main = tex.split(r"\begin{appendix}")[0]
    abstract = main.split(r"\abstract")[1].split(r"\keywords")[0]
    origin = main.split(r"\label{sec:origin}")[1].split(r"\subsection{")[0]
    conclusions = main.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    # At fixed visual class the fraction of early types cannot rise. It does, but only with the neighbour distance.
    early = parent["early_types"]
    assert result(early["distance"]) in origin and result(early["radial"]) in origin
    assert early["distance"]["low"] > 0 > early["radial"]["low"]
    assert "This argument relies on the neighbour distance" in origin
    assert "every galaxy kept its visual class" in origin and "included more early types from the start" in origin
    assert "Gas removal" not in abstract and "unless faded spirals are mistaken for them" in conclusions
    # No sign of a younger age, in the 4000 A break or in the colour.
    assert result(x["physical"]["dn4000"], 3) in origin and result(parent["colour"], 3) in origin
    assert all(row["low"] < 0 < row["high"] for row in (x["physical"]["dn4000"], parent["colour"]))
    # The compactness of the group makes no visible difference.
    gap = parent["surface_brightness"]["difference"]
    assert result(gap) in origin and gap["low"] < 0 < gap["high"]


def test_massive_excess_with_other_morphologies_and_a_common_isolation_cut():
    tex, k = render()
    x = k["completed"]
    main, appendix = tex.split(r"\begin{appendix}")
    origin = main.split(r"\label{sec:origin}")[1].split(r"\subsection{")[0]
    auto = x["physical"]["auto"]
    assert f"For {auto['n']} massive satellites with automated classifications" in origin
    assert all(result(auto[key]) in origin for key in ("E", "DS", "sersic"))
    surroundings = main.split(r"\label{sec:isolation}")[1].split(r"\subsection{")[0]
    table = appendix.split(r"\label{tab:veto}")[1].split(r"\end{table}")[0]
    rows = [row["high"]["joint"]["radial"] for cut in ("strict", "relaxed") for row in x["common_quartets"][cut].values()]
    assert len(rows) == 6 and all(result(row) in table for row in rows) and "The models omit" in table
    free = [row["estimate"] for row in rows]
    assert rf"between \({min(free):+.1f}\) and \({max(free):+.1f}\) points" in surroundings


def test_next_neighbour_of_ordinary_satellites():
    tex, k = render()
    x = k["completed"]
    appendix = tex.split(r"\begin{appendix}")[1]
    env = x["physical"]
    assert f"{env['self_count']} of the {env['pooled']['low']['controls']} low-mass ordinary satellites" in appendix
    assert f"{env['self_count_high']} of the {env['pooled']['high']['controls']} massive ones" in appendix
    assert all(result(row) in appendix for row in (env["leave"], env["leave_high"], x["parent_sample"]["next_neighbour"]["high"]))
