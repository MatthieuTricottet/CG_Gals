"""Render smoke test for the Paper II manuscript (cores revision).

The LaTeX build itself is exercised by the pipeline; here we only check that
the Jinja template renders with the committed JSON outputs and that its
headline numbers come from output/cores/results.json.
"""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re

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
    assert main_figures == [f"fig_cores_{name}.pdf" for name in ("references", "parent", "mass_field", "radial", "recovered")]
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
    for key in ("main", "extension", "combined"):
        assert result(X[key]["low"]["Q"]) in main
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
    assert result(pooled["active"], 3) in main
    assert "log odds" not in abstract
    assert r"\subtitle{An excess of quenched early types among massive satellites}" in main
    cont = X["continuous"]
    assert interval(cont["beta"], cont["beta_low"], cont["beta_high"], 2) in tex
    assert "95\\% confidence intervals throughout" in abstract
    assert result(X["inner_low"]) in main and result(X["matched"]["low"]["Q"]) in main
    assert not re.search(r"\\subsection\{[^}]+\}\s*\\subsection\{", tex)
    assert not re.search(r"\[\s*[+-]?\d+\.\d+\s*,\s*[+-]?\d+\.\d+\s*\]", tex)
    assert not re.search(r"\^\{\+(\d+(?:\.\d+)?)\}_\{-\1\}", tex)
    assert result(X["continuous"]["change"]) in main
    assert result(X["continuous_no_radius"]["change"]) in appendix
    assert f"{X['continuous_curvature']['chi2_joint']:.2f}" in appendix
    assert result(X["low_subbins"]["mid"]["contrast"]) in main
    assert result(X["classes"]["Q_at_E"]) in main
    assert result(X["referee_checks"]["combined_M_BGG"]) in appendix
    for aperture in X["isolation"]["fixed_aperture"].values():
        assert result(aperture["low"]["Q"]) in appendix
    assert result(X["surface_brightness"]["all"]["individual"]) in appendix
    assert result(X["surface_brightness"]["all"]["collective"]) in appendix
    assert result(X["multiplicity"]["combined"]["low"]["quartets"]) in appendix
    assert result(X["referee_checks"]["bgg_conformity"]["with_both_bgg"]) in main
    assert f"excluding {X['selection']['excluded_hmcg_hosts']} hosts" in main
    assert r"\section*{Data availability}" in main
    assert "CDS/Zenodo" in main
    assert "http://www.sdss.org/" in main and "https://www.sdss4.org/" in main
    for n in (X["field"]["n_field"], X["field"]["distinct"]):
        assert f"{n // 1000}\\,{n % 1000:03d}" in tex and str(n) not in tex
    for y in ("DS", "sersic", "Q", "E"):
        assert result(X["morphology"]["shared_change"][y]) in appendix
    gzc = K["gz1_composition"]
    assert f"{gzc['n_matched']} matched galaxies" in appendix
    assert f"{gzc['s0_n']} lenticulars" in appendix
    dn = K["mass_split"]["interactions"]["dn4000"]
    assert interval(dn["beta"], dn["beta_low"], dn["beta_high"], 3) in main
    assert "standard error" not in tex


def test_membership_appendix_uses_computed_counts_and_intervals():
    def change(k):
        g = k["completed"]["membership"]
        g["rows"]["fainter_only"]["low"].update(Q=4, E=6, n=27)
        g["low"].update(expected=75.4)
        g["high"]["eligible"]["E"].update(estimate=39.1, low=37.7, high=40.5)
        g["different_bgg"].update(pairs=13, low_pairs=3, low_targets=4)

    tex, K = render(change)
    main, appendix = tex.split(r"\begin{appendix}")
    discussion = main.split(r"\section{Discussion}")[1].split(r"\section{Conclusions}")[0]
    assert discussion.count(r"\ref{app:open}") == 1
    section = appendix.split(r"\label{app:open}")[1]
    assert r"\label{tab:membership}" in section
    assert "4/27 & 6/27" in section and "75.4 expected" in section
    assert "star-forming spirals" not in section
    assert "13 pairs include three low-mass" in section
    g = K["completed"]["membership"]
    for key in ("combined", "none", "eligible", "difference"):
        assert result(g["low"][key]) in section
    for row in g["high"].values():
        for y in ("Q", "E"):
            assert result(row[y]) in section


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
            assert result(x["physical"]["pooled"][side][y]) in (main if side == "change" else headline)
    for side in ("low", "high"):
        for sample in ("pooled", "catalogue", "recovered"):
            row = x["physical"][sample][side]
            values = " & ".join(result(row[y]) for y in ("Q", "E", "joint"))
            assert f"{row['n']} & {row['events']} & {row['joint_count']} & {values}" in headline
        d = x["physical"]["pooled"][side]["direct"]
        for y in ("Q", "E", "joint"):
            assert result(d[y]["after"]) in headline
            for sample in ("matched", "restricted"):
                assert result(d["support"][sample][y]["distance"]) in headline
    for mass in ("low", "high"):
        row = x["field"]["Q"][mass]
        assert f"{row['events']}/{row['n']}" in table
        assert interval(row["field_d"], row["field_lo"], row["field_hi"]) in main
    checks = tex.split(r"\label{tab:checks}")[1].split(r"\end{table}")[0]
    for model in ("no_radius", "physical", "no_halo_kpc", "host_mass_kpc", "lim_centre", "rich", "quartets", "matched"):
        assert result(x["halo"]["low"][model]["Q"]) in checks
        assert f"{x['halo']['low'][model]['E']['estimate']:+.1f}" in checks
    assert result(x["halo"]["low"]["E"]) in checks
    overlap = tex.split(r"\label{tab:overlap}")[1].split(r"\end{table}")[0]
    for catalogue in x["isolation"]["direct"].values():
        for row in catalogue.values():
            for sample in ("same_targets", "isolated"):
                assert result(row[sample]["Q"]) in overlap
    wh = K["within_host"]
    if wh["hosts_with_radial_overlap"] == 0:
        assert f"do not overlap in any of the {wh['hosts_with_both_memberships']}" in main
    else:
        assert f"only {wh['hosts_with_radial_overlap']} of the {wh['hosts_with_both_memberships']}" in main


def test_surroundings_lead_with_the_physical_distance():
    tex, K = render()
    x = K["completed"]
    section = tex.split(r"\label{sec:isolation}")[1].split(r"\section{Discussion}")[0]
    n, u = x["neighbours"], x["unselected_hmcg"]
    env = x["physical"]
    cat, pooled = env["catalogue"], env["pooled"]
    for value in (pooled["low"]["Q"], pooled["low"]["shift"], n["beyond_r200"]["low"]["Q"],
                  pooled["high"]["Q"], pooled["high"]["E"], x["isolation"]["isolated_hosts"]["low"]["Q"],
                  pooled["low"]["inner"], pooled["low"]["direct"]["Q"]["before"], pooled["low"]["direct"]["Q"]["after"],
                  pooled["low"]["direct"]["model"], pooled["low"]["direct"]["model_unmatched"],
                  cat["low"]["Q"], cat["low"]["direct"]["Q"]["after"]):
        assert result(value) in section
    assert section.index(result(pooled["low"]["Q"])) < section.index(result(cat["low"]["Q"]))
    for key in ("cg", "ordinary", "isolated"):
        assert rf"\({env['groups'][key]['median']:.0f}\)~kpc" in section
    assert section.index(result(pooled["low"]["Q"])) < section.index("Hickson's isolation criterion is angular")
    joint = tex.split(r"\label{sec:joint}")[1].split(r"\subsection{")[0]
    roles = section.split(r"\label{sec:mean}")[1]
    for fit in ("all", "shared"):
        assert result(env["roles"]["catalogue"][fit]["difference"]) in roles
    for term in (pooled["high"]["joint"], pooled["high"]["direct"]["joint"]["after"], pooled["change"]["E"],
                 cat["high"]["joint"], cat["high"]["direct"]["joint"]["after"], env["recovered"]["high"]["joint"]):
        assert result(term) in joint
    assert joint.index(result(pooled["high"]["joint"])) < joint.index(result(cat["high"]["joint"]))
    # The BGG test stays with the CGs matched in full, because few recovered BGGs have a class.
    extra = env["roles"]["pooled"]["all"]["cg"]["bggs"] - env["roles"]["catalogue"]["all"]["cg"]["bggs"]
    assert f"Only {extra} recovered CGs have a classified BGG" in roles
    conclusions = tex.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    assert f"{pooled['high']['joint_count']} of {pooled['high']['n']} satellites are both quenched and early type" in conclusions
    formed = pooled["low"]["n"] - pooled["low"]["events"]
    assert f"{formed} of {pooled['low']['n']} satellites are forming stars" in conclusions
    assert "time" in conclusions or "how long" in conclusions
    assert result(n["fixed"]["low"]["Q"]) in tex.split(r"\label{app:models}")[1]
    # The CGs left out of the sample.
    scope = tex.split(r"\label{sec:visibility}")[1].split(r"\subsection{")[0]
    parent = x["parent_sample"]
    row = parent["left_out"]["low"]
    assert f"Of the {row['n']} low-mass companions in the {u['n_left_out']} other CGs, {row['events']} are quenched" in scope
    for value in (row["distance"], u["left_out"]["low"]["E"], parent["selected_minus_left_out"]["low"],
                  *u["same_dispersion"].values(), parent["direct"], parent["selected_minus_left_out"]["high"],
                  parent["incomplete_minus_complete"]["high"], parent["left_out_incomplete_minus_complete"]["high"]):
        assert result(value) in scope
    coverage = tex.split(r"\label{sec:coverage}")[1].split(r"\subsection{")[0]
    for value in parent["same_composition"].values():
        assert result(value) in coverage
    # Both differences give the primary CGs minus the others.
    assert "Subtracting it from the contrast of the primary CGs" in scope and "(primary minus other CGs)" in scope
    assert "We have not established why the two sets differ" in scope
    for key in ("only_multi", "not_multi"):
        assert f"{u[key]['low']['events']} of {u[key]['low']['n']}" in scope and result(u[key]["low"]["Q"]) in scope
    # CGs dropped whole at the magnitude limit.
    limit = x["magnitude_limit"]
    assert f"We drop {limit['cgs']} of these other CGs only because one member" in scope
    paragraph = tex.split(r"\paragraph{Magnitude limit.}")[1].split(r"\paragraph{")[0]
    row = limit["completed"]["3.0"]["low"]
    assert all(result(row[k]) in section for k in ("radial", "distance") for section in (paragraph, scope))
    for side in ("low", "high"):
        values = [r[side]["estimate"] for r in limit["scan"]]
        for value in (min(values), max(values)):
            assert rf"\({value:+.1f}\)" in paragraph and (side == "high" or rf"\({value:+.1f}\)" in scope)
    for share in ("cg", "own", "ordinary", "completed"):
        assert rf"\({limit['edge'][share]:.1f}\%\)" in paragraph
    # The rejection of whole CGs does not explain the shortage of satellites near the limit.
    assert "rises only to" in paragraph and "therefore lie close" not in paragraph
    assert re.findall(r"\d+", paragraph.split("HMCG~")[1].split(")")[0]) == [str(n) for n in limit["units"]]


def test_physical_discussion_and_projected_velocity_limits():
    tex, K = render()
    x = K["completed"]
    discussion = tex.split(r"\section{Discussion}")[1].split(r"\section{Conclusions}")[0]
    for study in (
        "Coenda+15", "Zandivarez+14", "Zandivarez+24", "Callen+26",
        "Zandivarez+26", "DiazGimenez+21", "Wetzel+13", "Mamon+10", "Mahajan+11",
        "Borthakur+10", "Cluver+13", "Alatalo+15", "Zucker+16", "Lisenfeld+17",
        "vandenBosch+08", "Peng+12", "Kauffmann+13", "McGee+09", "DeLucia+12", "Donnari+21", "Kewley+01",
    ):
        assert study in discussion
    halpha = {arm: K["mass_split"][arm] for arm in ("low", "high")}
    assert all(result(row[key]) in discussion for row in halpha.values() for key in ("ha_E_ap", "ha_no_agn_like"))
    # Without AGN-like spectra only the low-mass interval excludes zero.
    assert halpha["low"]["ha_no_agn_like"]["low"] > 0 and halpha["high"]["ha_E_ap"]["high"] < 0
    assert halpha["high"]["ha_no_agn_like"]["high"] > 0 and "the high-mass interval includes zero" in discussion
    low = x["physical"]["pooled"]["low"]["n"]
    assert f"{x['field']['below97']} of our {low} low-mass satellites are less massive" in discussion
    radius = tex.split(r"\label{sec:radius}")[1].split(r"\label{sec:profile}")[0]
    for key, row in x["radius"].items():
        assert result(row["without"]) in radius
        if key != "10_to_10.5":
            assert result(row["shift"]) in radius
    assert result(x["radius"]["below_10.5"]["with"]) in radius
    assert r"\ref{sec:radius}" in discussion
    selection = tex.split(r"\label{app:selection}")[1].split(r"\label{app:models}")[0]
    assert f"{x['morphology']['active']['estimate']:+.3f}" in discussion
    assert f"{x['main']['visible']['n_cg']} low-mass CG satellites" in selection
    assert result(x["combined"]["visible_p84"]) in selection
    assert result(x["no_halo_kpc"]["low"]) in discussion
    assert result(x["host_mass_kpc"]["low"]) in discussion
    v = x["velocity"]
    assert result(v["speed"], 2) in discussion
    for half in ("slow", "fast"):
        assert result(v[half]) in discussion
    # The deficit is the one at fixed neighbour distance, as in the paragraph before.
    share = v["interlopers"]
    assert f"would have to make up a fraction {share['field']:.2f} of the low-mass satellites, or {share['none_quenched']:.2f} if none" in discussion
    isolation = x["isolation"]["direct"]
    both = sum(isolation[part]["low"]["isolated"]["n"] for part in ("main", "extension"))
    assert f"the {both} low-mass CG satellites with direct matches both among all ordinary groups and among the isolated ones" in discussion
    assert "cannot determine orbital histories" in discussion
    assert "projected radius" in discussion


def test_counts_positions_and_effects_are_inserted_from_the_analysis():
    def change(k):
        x = k["completed"]
        x["within_cg"]["paired"].update(hosts=997, coexist=993, expected=975.4)
        x["within_cg"]["paired"]["joint"].update(coexist=891, expected=862.1)
        x["joint"]["high"]["difference"].update(estimate=-45.6, low=-60.7, high=-30.5)
        x["parent_sample"]["incomplete"]["high"]["distance"].update(estimate=-46.7, low=-61.8, high=-31.6)
        x["physical"]["pooled"]["low"]["direct"]["support"]["radial"][0].update(matched=77, n=81)
        x["isolation"]["direct"]["main"]["low"]["same_targets"]["Q"].update(
            estimate=-88.3, low=-95.0, high=-76.1)
        x["fixed_ssfr"]["change"]["Q"].update(estimate=91.2, low=85.0, high=97.3)
        x["combined"]["visible"]["n_cg"] = 911
        x["morphology"]["active"].update(estimate=0.123, low=0.102, high=0.173)

    tex, _ = render(change)
    assert "Of these 997, 891" in tex and "predicts 862.1 CGs" in tex
    assert "993 such CGs against 975.4 expected" in tex
    assert tex.count(r"\(-46.7\pm15.1\)") == 5  # abstract, results, conclusions and both parent tables
    assert tex.count(r"\(-45.6\pm15.1\)") == 1  # the two routes into the sample
    assert "77/81" in tex
    assert tex.count("-88.3") == 1  # common-target table
    assert r"\(-88.3^{+12.2}_{-6.7}\)" in tex
    assert "+91.2" in tex and "911 in the primary sample" in tex and "+0.123" in tex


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
    limit = float(re.search(r"omitting one CG at a time is \\\(p\\le ([0-9.]+)", tex).group(1))
    assert limit - 0.001 < x["heterogeneity"]["slope"]["without_one"]["p_max"] <= limit


def test_disagreement_of_the_recovered_groups_is_reported():
    tex, K = render()
    x = K["completed"]
    section = tex.split(r"\label{sec:recovered}")[1].split(r"\subsection{")[0]
    assert "They do not show the rise" in section and "tentative" in section
    assert "We have not identified the cause" in section
    for origin in ("published_clean", "recovered"):
        z = x["samples"][origin]
        assert result(z["low"]["Q"]) in section and result(z["high"]["Q"]) in section
        key = "matched" if origin == "published_clean" else "recovered"
        assert result(x["heterogeneity"]["slope"][key], 2) in section
    assert result(x["heterogeneity"]["slope"], 2) in section
    colour = x["colour"]
    for key in ("spectra", "slope"):
        assert result(colour[key], 2) in section
    for key in ("matched", "recovered"):
        assert f"{colour[key]['unmeasured']} of {colour[key]['n']}" in section
    models = tex.split(r"\label{app:models}")[1].split(r"\label{app:open}")[0]
    assert f"p={x['heterogeneity']['slope']['p_permutation']:.3f}" in models
    assert result(x["heterogeneity"]["incomplete_hosts"], 2) in models
    # The recovered CGs that lost no satellite disagree as well, and so do those of the stricter check.
    whole, strict = (x["heterogeneity"][k] for k in ("satellites_in_lim", "conservative"))
    assert f"the {whole['cgs']} recovered CGs with all their satellites in Lim" in section
    assert result(whole, 2) in section and result(whole, 2) in models and result(whole["recovered"], 2) in models
    selection = tex.split(r"\label{app:selection}")[1].split(r"\label{app:models}")[0]
    slope = x["conservative_recovery"]["continuous"]
    assert interval(slope["beta"], slope["beta_low"], slope["beta_high"], 2) in selection
    assert f"the {strict['cgs']} recovered CGs among them show no rise" in selection
    assert result(strict["recovered"], 2) in selection
    conclusions = tex.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    assert "show no such rise" in conclusions and "independent sample" in conclusions
    # Some of these satellites lack a measurement too, and the text says so next to the slopes.
    part = colour["satellites_in_lim"]
    assert f"{part['unmeasured']} of these {part['n']} satellites lack a usable sSFR" in section
    assert result(part["slope"], 2) in models
    # The conclusions also give both contrasts of the whole catalogue and the CGs without the high-mass excess.
    parent = x["parent_sample"]
    for value in (parent["all"]["low"]["distance"], parent["all"]["high"]["distance"], parent["incomplete"]["high"]["distance"]):
        assert result(value) in conclusions
    # The catalogue of Lim et al. uses DR13 redshifts. DR7 remains only for the positional match of the votes.
    assert "SDSS DR7 group catalogue" not in tex and "DR13" in tex
    assert re.findall(r"DR7[^.]{0,25}", tex) == ["DR7 positional matches"]


def test_joint_inference_and_completeness_are_traceable():
    tex, k = render()
    x = k["completed"]
    joint = x["joint"]
    selection = x["selection"]
    methods = tex.split(r"\label{app:selection}")[1]
    result_text = tex.split(r"\label{sec:joint}")[1].split(r"\subsection{")[0]
    for side in ("low", "high"):
        for key in ("difference", "uniform_difference"):
            assert result(joint[side][key]) in result_text
        assert result(joint[side]["strict"]) in methods
        for key in ("linear_radius", "quadratic_radius", "flux"):
            assert result(x["distance_checks"][key][side]) in methods
        assert result(x["distance_checks"]["quartets"][side]) in tex.split(r"\section{Discussion}")[0]
    for key in ("all_early", "all_spiral", "adverse"):
        assert result(joint["missing"][key]) in result_text
    assert result(joint["missing"]["favourable"]) in methods
    assert result(joint["multinomial"]["joint"]) in methods
    for name in ("matched", "excluded"):
        row = selection["audit"][name]
        assert f"{row['accepted']} of the {row['n']} CGs" in methods
    for name in ("matched", "recovered"):
        row = x["colour"][name]
        assert f"{row['added']} of {row['unmeasured']}" in methods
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
    text = tex.split("Which satellites lack counterparts?")[1].split("\n\n")[0]
    for row in (low["tolerances"][0], low["tolerances"][4]):
        assert result(row["Q"]) in text and f"({row['n']} targets)" in text
    lost = low["support"]["unmatched_by_radius"]
    assert f"Of the {lost['inner']['n'] + lost['outer']['n']} unmatched targets, {lost['inner']['n']} lie" in text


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


def test_quenched_spirals_stay_a_cautious_statement():
    tex, k = render()
    x = k["completed"]
    row = x["joint"]["quenched_by_class"]
    discussion = tex.split(r"\section{Discussion}")[1].split(r"\section{Conclusions}")[0]
    for value in (row["spiral"], row["early"], row["difference"]):
        assert result(value) in discussion
    assert "does not single out spirals" in discussion
    assert row["difference"]["low"] < 0 < row["difference"]["high"]


def test_parent_scope_and_catalogue_completeness():
    tex, k = render()
    x = k["completed"]["parent_sample"]
    main, appendix = tex.split(r"\begin{appendix}")
    assert main.index(r"\label{sec:joint}") < main.index(r"\label{sec:visibility}") < main.index(r"\label{sec:profile}")
    assert main.index(r"\label{sec:morphology}") < main.index(r"\label{sec:coverage}") < main.index(r"\label{sec:deficit}")
    scope = main.split(r"\label{sec:visibility}")[1].split(r"\subsection{")[0]
    assert r"\emph{companions}" in scope and "DR16" in scope
    assert "our reconstruction cannot be the cause" not in tex
    assert "which recurs among the CGs" not in tex
    assert "high-mass difference in quenched fraction" in main.split(r"\label{sec:paired}")[1]
    direct, check, photo = x["direct"], x["checks"], x["missing"]["photo"]
    for row in (direct["radial_same"], direct["shift"], direct["noncentral"], direct["incomplete_minus_complete"],
                check["exclude_central"]["all"], check["Q"]["all"], check["E"]["all"]):
        assert result(row) in scope
    discussion = main.split(r"\label{sec:coverage}")[1].split(r"\subsection{")[0]
    # A shortage of red galaxies does not account for the difference. The Halpha test hardly changes the classes.
    measured = check["measurement"]
    assert all(result(measured[key]) in discussion for key in ("colour", "halpha"))
    assert f"changes the class of only {measured['changed']} of the {measured['n']} companions" in discussion
    assert "Three separate tests" in discussion and "we detect no excess" in discussion
    assert "do not simply contain fewer red galaxies" in discussion and "The group finder is not" not in tex
    conclusions = main.split(r"\label{sec:conclusion}")[1]
    weights = k["completed"]["physical"]["weights"], x["weights"]
    equal = [result(w["groups"]["radial"]["joint"]) for w in weights]
    assert f"With equal weight per group these values become {equal[0]} and {equal[1]}." in conclusions
    assert result(x["next_neighbour"]["high"]) in appendix
    for key in ("complete", "incomplete"):
        c = x["missing"]["census"][key]
        assert f"{c['missing_q']} of {c['n']}" in discussion
        for field in ("observed", "predicted"):
            assert rf"\({photo['check'][key][field]:.1f}\%\)" in discussion
    assert rf"\({photo['threshold']:.0f}\%\)" in discussion
    assert result(photo["difference"]) in discussion and result(photo["inside"]) in appendix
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
    for block in (primary, parent):
        for key in ("active_spiral", "quenched_spiral"):
            assert result(block[key]) in origin
        assert block["quenched_spiral"]["estimate"] < 0 < block["joint"]["low"]
    assert parent["active_spiral"]["high"] < 0
    # The caveat in the same section: no significant change of morphology at fixed quenching class.
    high = x["physical"]["pooled"]["high"]
    assert result(high["E"]) in origin and result(high["e_given_q"]) in origin
    assert high["e_given_q"]["low"] < 0 < high["E"]["low"]
    assert "usual mix of morphologies" in origin
    # The excess needs the neighbour distance in the model, in the primary sample and in all CGs.
    conclusions = tex.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    abstract = tex.split(r"\abstract", 1)[1].split(r"\keywords", 1)[0]
    for row in (x["joint"]["high"]["radial"], x["parent_sample"]["all"]["high"]["radial"]):
        assert row["low"] < 0 and all(result(row) in section for section in (abstract, conclusions))
    # Direct matching without the distance is in the results.
    scope = tex.split(r"\label{sec:visibility}")[1].split(r"\subsection{")[0]
    assert result(x["parent_sample"]["direct"]["radial_same"]) in scope
    # The balance between the two classes of spirals depends on the weights, so the conclusions name neither.
    assert "In the parent sample spirals are scarcer than expected, and quenched spirals show no excess." in conclusions


def test_weight_of_rich_groups_is_reported_in_both_directions():
    """Equal weight per group helps the high-mass excess and weakens the low-mass deficit. The text gives both."""
    tex, k = render()
    x = k["completed"]
    main, appendix = tex.split(r"\begin{appendix}")
    env, parent = x["physical"], x["parent_sample"]
    surroundings = main.split(r"\label{sec:isolation}")[1].split(r"\subsection{")[0]
    origin = main.split(r"\label{sec:origin}")[1].split(r"\subsection{")[0]
    conclusions = main.split(r"\label{sec:conclusion}")[1]
    assert all(result(env["richness"][key]) in surroundings and env["richness"][key]["low"] > 0 for key in ("radial", "distance"))
    for sample in (env, parent):
        for model in ("radial", "distance"):
            row = sample["weights"]["groups"][model]["joint"]
            assert row["low"] > 0 and result(row) in surroundings
        assert result(sample["weights"]["groups"]["distance"]["quenched_spiral"]) in origin
    groups = env["weights"]["groups"]["distance"]
    for key in ("low_Q", "Q", "Q_change"):
        assert groups[key]["low"] < 0 < groups[key]["high"] and result(groups[key]) in surroundings
    assert "All three intervals include zero" in surroundings and result(groups["low_Q"]) in conclusions
    # Few CGs carry the group-weighted change in morphology. The text gives the value without them, with the same weights.
    companions = env["weights"]["companions"]
    single, several, rest = companions["single"], companions["several"], companions["without_single"]["E_at_fixed_Q"]
    assert groups["E_at_fixed_Q"]["low"] > 0 and rest["low"] < 0 < rest["high"]
    assert f"gives {result(groups['E_at_fixed_Q'])} points at fixed quenching" in origin
    assert f"mostly because of the same {single['cgs']} CGs. Without them it gives {result(rest)}." in origin
    assert single["quenched_spirals"] == 1 and single["cgs"] == single["satellites"]
    assert (f"only one of these {single['satellites']} satellites is a quenched spiral, "
            f"against {several['quenched_spirals']} of {several['satellites']} in the other CGs") in origin
    assert "suggests otherwise" not in origin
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


def test_other_cgs_repeat_the_pattern():
    """The 97 CGs outside the primary sample give a separate check of the high-mass excess and of its limit."""
    tex, k = render()
    parent = k["completed"]["parent_sample"]
    scope = tex.split(r"\label{sec:visibility}")[1].split(r"\subsection{")[0]
    whole, lost = parent["left_out_complete"], parent["left_out_incomplete"]
    assert whole["cgs"] + lost["cgs"] == parent["left_out"]["cgs"]
    assert f"The {whole['cgs']} with no missing member give an excess of {result(whole['high']['distance'])} points" in scope
    assert f"The other {lost['cgs']} give {result(lost['high']['distance'])} points" in scope
    # The excess excludes zero only once the neighbour distance enters. The text says so.
    assert whole["high"]["radial"]["low"] < 0 < whole["high"]["distance"]["low"]
    assert f"it is {result(whole['high']['radial'])} points, and the interval includes zero" in scope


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
    for name in ("same_centre", "single", "split", "centre_only", "all_q", "all_classes", "noncentral", "photo"):
        r = p["missing"]["photo"] if name == "photo" else check[name]
        expected.append((r["complete"], r["incomplete"], r["difference"]))
    for direct in (d["radial"], d, d["noncentral"]):
        expected.append((direct["complete"], direct["incomplete"], direct["incomplete_minus_complete"]))
    assert len(rows) == len(expected)
    for cells, (a, b, delta) in zip(rows, expected):
        assert cells == [str(a["n"]), result(a.get("distance", a)), str(b["n"]), result(b.get("distance", b)),
                         result(delta) + r"\\"]


def test_catalogue_checks_are_rendered_from_results():
    def change(k):
        p = k["completed"]["parent_sample"]
        p["direct"]["radial_same"].update(estimate=43.7, low=41.2, high=51.0)
        p["missing"]["photo"].update(threshold=67.8)
        p["checks"]["centre_only"]["incomplete"].update(events=61, n=99)
        p["calipers"]["M_BGG"] = 0.7

    tex, _ = render(change)
    assert r"\(+43.7^{+7.3}_{-2.5}\)" in tex
    assert r"to \(68\%\)" in tex
    assert "Of their 99 classified massive companions, 61 are" in tex
    assert "0.7~mag in the absolute magnitude" in tex


def test_gas_removal_is_excluded_only_under_its_conditions():
    tex, k = render()
    x = k["completed"]
    parent, primary = x["parent_sample"], x["joint"]
    main, appendix = tex.split(r"\begin{appendix}")
    abstract = main.split(r"\abstract")[1].split(r"\keywords")[0]
    origin = main.split(r"\label{sec:origin}")[1].split(r"\subsection{")[0]
    conclusions = main.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    # At fixed visual class the fraction of early types cannot rise. It does, but only with the neighbour distance.
    for sample in (parent, primary):
        early = sample["early_types"]
        assert result(early["distance"]) in origin and result(early["radial"]) in origin
        assert early["distance"]["low"] > 0 > early["radial"]["low"]
    assert "both intervals include zero" in origin
    assert result(parent["early_types"]["spirals"]) in origin
    assert "every galaxy kept its visual class" in origin and "included more early types from the start" in origin
    assert "Gas removal" not in abstract and "unless faded spirals are mistaken for them" in conclusions
    # Two definitions of quenching, since the star formation rates of galaxies with weak lines use the 4000 A break.
    spectra = x["physical"]["dn4000"]
    assert all(result(row, 3) in origin for row in (spectra, spectra["halpha"], parent["colour"]))
    assert "In the primary sample their 4000~" in origin
    # The compactness of the group makes no visible difference.
    halves = parent["surface_brightness"]
    assert all(result(halves[key]) in origin for key in ("bright", "faint", "difference"))
    assert f"The {halves['bright']['groups']} CGs brighter than the median" in origin
    assert halves["difference"]["low"] < 0 < halves["difference"]["high"]


def test_massive_excess_with_other_morphologies_and_a_common_isolation_cut():
    tex, k = render()
    x = k["completed"]
    main, appendix = tex.split(r"\begin{appendix}")
    morphology = main.split(r"\label{sec:morphology}")[1].split(r"\subsection{")[0]
    auto = x["physical"]["auto"]
    assert all(result(auto[key]) in morphology for key in ("E", "DS", "sersic", "s0_minus_ell"))
    assert auto["sersic"]["low"] < 0 and "The last interval includes zero" in morphology
    surroundings = main.split(r"\label{sec:isolation}")[1].split(r"\subsection{")[0]
    table = appendix.split(r"\label{tab:veto}")[1].split(r"\end{table}")[0]
    rows = [row["high"]["joint"] for cut in ("strict", "relaxed") for row in x["common_quartets"][cut].values()]
    assert all(result(row["radial"]) in table for row in rows) and "The models omit" in table
    free = [row["radial"]["estimate"] for row in rows]
    assert rf"between \({min(free):+.1f}\) and \({max(free):+.1f}\) points" in surroundings
    assert f"by at most {max(abs(r['distance']['estimate'] - r['radial']['estimate']) for r in rows):.1f} points" in surroundings
    assert "can replace" not in surroundings
    assert sum(row["radial"]["low"] > 0 for row in rows) == 5 and len(rows) == 6
    assert "Five of the six intervals, from overlapping samples, exclude zero" in surroundings
    conclusions = main.split(r"\label{sec:conclusion}")[1]
    assert (rf"compact and ordinary quartets gives \({min(free):+.1f}\) to \({max(free):+.1f}\) points without this distance" in conclusions)
    # A sentence of an earlier version pointed to an illustration that no longer exists.
    assert "aperture illustration" not in tex


def test_same_massive_satellites_without_the_neighbour_distance():
    tex, k = render()
    x = k["completed"]
    main, appendix = tex.split(r"\begin{appendix}")
    joint = main.split(r"\label{sec:joint}")[1].split(r"\subsection{")[0]
    row = x["physical"]["pooled"]["high"]["direct"]["joint"]
    assert all(result(row[key]) in joint for key in ("before", "after", "shift"))
    env = x["physical"]
    assert f"{env['self_count']} of the {env['pooled']['low']['controls']} low-mass ordinary satellites" in appendix
    assert f"{env['self_count_high']} of the {env['pooled']['high']['controls']} massive ones" in appendix
    assert result(env["leave"]) in appendix and result(env["leave_high"]) in appendix
    assert all(result(x["distance_checks"]["no_overlap"][side]) in appendix for side in ("low", "high"))
