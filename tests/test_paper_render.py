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
    centre = format(x.quantize(quantum, rounding=ROUND_HALF_UP), "+f")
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
    assert main_figures == [f"fig_cores_{name}.pdf" for name in ("mass_field", "radial", "recovered", "references")]
    assert app_figures == ["fig_cores_halo.pdf"]
    all_figures = main_figures + app_figures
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
    for phrase in ("exploratory", "projected radii", "outside each core in kpc", "early type"):
        assert phrase in abstract
    assert f"{X['continuous']['n_cg']} satellites in {X['membership']['measured']} of the {X['selection']['total']}" in abstract
    assert f"{X['combined']['hosts']} ordinary groups" in abstract
    for key in ("main", "extension", "combined"):
        assert result(X[key]["low"]["Q"]) in main
    for row in (cat, pooled):
        assert result(row["low"]["Q"]) in abstract
        assert result(row["high"]["joint"]) in abstract
    assert result(pooled["low"]["direct"]["Q"]["after"]) in abstract
    assert f"{pooled['high']['joint_count']} are both quenched and early type" in abstract
    # The combined sample leads, and the whole parent catalogue gives the scope of the result.
    assert f"Our main results use all {X['selection']['total']}." in abstract
    for y, side in (("Q", "low"), ("joint", "high")):
        assert abstract.index(result(pooled[side][y])) < abstract.index(result(cat[side][y]))
    for key in ("selected", "all_257"):
        assert result(X["unselected_hmcg"][key]["low"]["Q"]) in abstract
    assert f"all {X['unselected_hmcg']['n_total_clean']} unflagged CGs" in abstract
    assert "account for about a quarter" not in tex
    assert "disappears only with the angular rule" not in tex
    # The class counts a formula as one word. The limit of the journal is 300.
    words = re.sub(r"[{}~]", " ", re.sub(r"\\\(.*?\\\)", "X", abstract))
    assert len(re.sub(r"\\[a-zA-Z,%]+", "", words).split()) <= 300
    assert result(X["active_low"], 3) in main
    assert result(pooled["active"], 3) in main
    assert f"for {X['selection']['recovered']} more" in abstract
    assert f"{X['selection']['published']} nearby CGs" in abstract
    assert "reconstructed groups alone show neither contrast clearly" in abstract
    assert "log odds" not in abstract
    assert r"\subtitle{Star formation and morphology" in main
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
    assert result(X["referee_checks"]["combined_M_BGG"]) in main
    for aperture in X["isolation"]["fixed_aperture"].values():
        assert result(aperture["low"]["Q"]) in appendix
    assert result(X["surface_brightness"]["all"]["individual"]) in main
    assert result(X["surface_brightness"]["all"]["collective"]) in main
    assert result(X["multiplicity"]["combined"]["low"]["quartets"]) in main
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
    assert discussion.count(r"\ref{app:open}") == 2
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
    table = main.split(r"\label{tab:q}")[1].split(r"\end{table*}")[0]
    for key in ("main", "extension", "combined"):
        for mass in ("low", "high"):
            row = x[key][mass]
            assert f"{row['events']}/{row['n']} & {row['observed']:.1f} & {row['expected']:.1f}" in table
            assert result(row["Q"]) in table
            assert result(row["E"]) in table
    assert table.index("Combined (") < table.index("Main (") < table.index("Matched in full (")
    for origin in ("published_clean", "recovered"):
        z = x["samples"][origin]
        for mass in ("low", "high"):
            assert f"{z[mass]['events']}/{z[mass]['n']} & {z[mass]['observed']:.1f} & {z[mass]['expected']:.1f}" in table
        for mass in ("low", "high", "change"):
            assert result(z[mass]["Q"]) in table and result(z[mass]["E"]) in table
    for ref in (x["physical"]["pooled"], x["isolation"]["isolated_hosts"]):
        for mass in ("low", "high", "change"):
            assert result(ref[mass]["Q"]) in table
            assert result(ref[mass]["E"]) in table
    for mass in ("low", "high"):
        row = x["field"]["Q"][mass]
        assert f"{row['events']}/{row['n']}" in main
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
    joint = section.split(r"\label{sec:joint}")[1]
    for fit in ("all", "shared"):
        assert result(env["roles"]["catalogue"][fit]["difference"]) in joint
    for term in (pooled["high"]["joint"], pooled["high"]["direct"]["joint"]["after"], pooled["change"]["E"],
                 cat["high"]["joint"], cat["high"]["direct"]["joint"]["after"], env["recovered"]["high"]["joint"]):
        assert result(term) in joint
    assert joint.index(result(pooled["high"]["joint"])) < joint.index(result(cat["high"]["joint"]))
    # The BGG test stays with the CGs matched in full, because few recovered BGGs have a class.
    extra = env["roles"]["pooled"]["all"]["cg"]["bggs"] - env["roles"]["catalogue"]["all"]["cg"]["bggs"]
    assert f"Only {extra} recovered CGs have a classified BGG" in joint
    conclusions = tex.split(r"\label{sec:conclusion}")[1].split(r"\section*{Data availability}")[0]
    assert f"{pooled['high']['joint_count']} of {pooled['high']['n']} massive satellites" in conclusions
    formed = pooled["low"]["n"] - pooled["low"]["events"]
    assert f"{formed} of {pooled['low']['n']} low-mass satellites are forming stars" in conclusions
    assert "time" in conclusions or "how long" in conclusions
    assert result(n["fixed"]["low"]["Q"]) in tex.split(r"\label{app:models}")[1]
    # The CGs left out of the sample.
    scope = tex.split(r"\label{sec:visibility}")[1].split(r"\subsection{")[0]
    row = u["left_out"]["low"]
    assert f"Of their {row['n']} low-mass companions, {row['events']} are quenched" in scope
    for value in (row["Q"], row["E"], u["selected"]["low"]["Q"], u["all_257"]["low"]["Q"],
                  u["selected_minus_left_out"]["low"]["Q"], u["selected_minus_left_out"]["high"]["Q"],
                  *u["same_dispersion"].values()):
        assert result(value) in scope
    assert "We have not established why the two sets differ" in scope
    for key in ("only_multi", "not_multi"):
        assert f"{u[key]['low']['events']} of {u[key]['low']['n']}" in scope and result(u[key]["low"]["Q"]) in scope
    # CGs dropped whole at the magnitude limit.
    limit = x["magnitude_limit"]
    assert f"We drop {limit['cgs']} of these CGs only because one member" in scope
    paragraph = tex.split(r"\paragraph{Magnitude limit.}")[1].split(r"\paragraph{")[0]
    for name, row in limit["completed"].items():
        for value in (row["low"]["radial"], row["low"]["distance"], row["high"]["joint"]):
            assert result(value) in paragraph
        assert name != "3.0" or all(result(row["low"][k]) in scope for k in ("radial", "distance"))
    assert re.findall(r"\d+", paragraph.split("HMCG~")[1].split(")")[0]) == [str(n) for n in limit["units"]]


def test_physical_discussion_and_projected_velocity_limits():
    tex, K = render()
    x = K["completed"]
    discussion = tex.split(r"\section{Discussion}")[1].split(r"\section{Conclusions}")[0]
    for study in (
        "Coenda+15", "Zandivarez+14", "Zandivarez+24", "Callen+26",
        "Zandivarez+26", "DiazGimenez+21", "Wetzel+13", "Mamon+10", "Mahajan+11",
        "Borthakur+10", "Cluver+13", "Alatalo+15", "Zucker+16", "Lisenfeld+17",
        "vandenBosch+08", "Peng+12", "Kauffmann+13", "McGee+09", "DeLucia+12", "Donnari+21",
    ):
        assert study in discussion
    for arm in ("low", "high"):
        assert f"{K['mass_split'][arm]['ha_E_ap']['estimate']:+.1f}" in discussion
    for row in x["radius"].values():
        assert f"{row['without']['estimate']:+.1f}" in discussion
    assert f"{x['morphology']['active']['estimate']:+.3f}" in discussion
    assert f"{x['main']['visible']['n_cg']} low-mass CG satellites" in discussion
    assert result(x["combined"]["visible_p84"]) in discussion
    assert result(x["no_halo_kpc"]["low"]) in discussion
    assert result(x["host_mass_kpc"]["low"]) in discussion
    v = x["velocity"]
    assert result(v["speed"], 2) in discussion
    for half in ("slow", "fast"):
        assert result(v[half]) in discussion
    assert f"{v['interlopers']:.2f}" in discussion
    assert "cannot determine orbital histories" in discussion
    assert "projected radius" in discussion


def test_counts_positions_and_effects_are_inserted_from_the_analysis():
    def change(k):
        x = k["completed"]
        x["within_cg"]["paired"].update(hosts=997, coexist=993, expected=975.4)
        x["isolation"]["direct"]["main"]["low"]["same_targets"]["Q"].update(
            estimate=-88.3, low=-95.0, high=-76.1)
        x["fixed_ssfr"]["change"]["Q"].update(estimate=91.2, low=85.0, high=97.3)
        x["combined"]["visible"]["n_cg"] = 911
        x["morphology"]["active"].update(estimate=0.123, low=0.102, high=0.173)

    tex, _ = render(change)
    assert "Of these 997, 993" in tex and "predicts 975.4 CGs" in tex
    assert tex.count("-88.3") == 2  # discussion and common-target table
    assert r"\(-88.3^{+12.2}_{-6.7}\)" in tex
    assert "+91.2" in tex and "911 combined" in tex and "+0.123" in tex


def test_offsets_are_computed_before_rounding():
    def change(k):
        k["completed"]["velocity"]["speed"].update(estimate=-0.074, low=-0.162, high=0.033)
        k["completed"]["main"]["low"]["Q"].update(estimate=-14.2, low=-24.1, high=-4.3)

    tex, _ = render(change)
    assert r"\(-0.07^{+0.11}_{-0.09}\)" in tex
    assert r"\(-14.2\pm9.9\)" in tex


def test_grid_and_accounting_statements_follow_from_the_results():
    tex, K = render()
    x = K["completed"]
    # Cells count four radius bins in each of three halo-mass bins, the first two below 10^13.4 solar masses.
    assert "all at \\(\\log M_{200{\\rm c}}<13.4\\)" in tex and max(x["halo"]["cell_rise"]["scaled"]["excluded_cells"]) < 8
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
    # The conclusions also give the weaker contrast of the whole catalogue.
    for key in ("selected", "all_257"):
        assert result(x["unselected_hmcg"][key]["low"]["Q"]) in conclusions
    # The catalogue of Lim et al. uses DR13 redshifts. DR7 remains only for the positional match of the votes.
    assert "SDSS DR7 group catalogue" not in tex and "DR13" in tex
    assert re.findall(r"DR7[^.]{0,25}", tex) == ["DR7 positional matches"]
