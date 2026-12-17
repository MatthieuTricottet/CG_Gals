"""Render smoke test for the Paper II manuscript (cores revision).

The LaTeX build itself is exercised by the pipeline; here we only check that
the Jinja template renders with the committed JSON outputs and that its
headline numbers come from output/cores/results.json.
"""

import os
import re

import pytest
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from src import config as co
from src import generate_report as gr


def render():
    build_data = gr._load_json(co.RESULTS_BUILD)
    results_data = gr._load_json(co.RESULTS)
    if not build_data or not results_data:
        pytest.skip("results JSON files are unavailable")
    ctx, _ = gr._build_render_context(build_data, results_data)
    if not ctx.get("K"):
        pytest.skip("cores analysis not run (python -m src.cores.run)")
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


def test_template_renders_the_cores_revision():
    tex, K = render()
    assert "<<" not in tex and "<%" not in tex
    for section in [
        r"\subsection{Cores of ordinary groups}",
        r"\subsection{Early-type satellites: from broad to matched cores}",
        r"\subsection{Satellite properties at fixed halo mass and projected radius}",
        r"\subsection{Local isolation in ordinary groups}",
        r"\section{Whole groups and embedded configurations}",
        r"\section{Tests at fixed halo mass and projected radius}",
        r"\section{Sensitivity of the main contrast}",
    ]:
        assert section in tex
    for name in ["fig_cores_selection.pdf", "fig_cores_ladder.pdf", "fig_cores_isolation.pdf"]:
        assert name in tex
    # Tables retain compact intervals and prose gives both CI bounds in brackets.
    assert not re.search(r"\\;\[[-+]?\d", tex)
    assert re.search(r"_\{[-+]?\d[\d.]*\}\^\{[-+]?\d[\d.]*\}", tex)
    main = K["ladder"]["models"]["cg75_cores"]
    assert f"{main['estimate']:+.1f}" in tex
    assert f"{K['selection']['cores']['hosts']} cores" in tex
    # Multiplicity classes come from separate selections, never from a split
    # of the matched cores; wholeness counts eligible members only.
    mu = K["multiplicity"]
    assert f"{mu['quartets']['E']['estimate']:+.1f}" in tex
    assert f"{mu['richer']['E']['estimate']:+.1f}" in tex
    iso = K["isolation"]["table"]
    assert f"The {iso['cg_whole']['hosts']} whole CGs" in tex
    assert "bounds the raw difference" not in tex
    abstract = tex.split(r"\abstract", 1)[1].split(r"\keywords", 1)[0]
    change = K["ladder"]["bootstrap"]["broad_to_cores"]
    for key in ("estimate", "low", "high"):
        assert f"{change[key]:+.1f}" in tex
        assert f"{main[key]:+.1f}" in abstract
    assert f"{K['meta']['z_max']:.4f}" in abstract
    wh = K["within_host"]
    assert f"in only {wh['hosts_with_radial_overlap']} of the {wh['hosts_with_both_memberships']} hosts" in tex
    hk = K["hickson"]
    assert f"Only {hk['cores']['isolated']} of the {hk['cores']['n']} matched cores pass local isolation" in tex
    assert f"the {hk['cores']['hmcg_like']} that pass all four reconstructed criteria" in tex
    assert "either side of zero" not in tex and "crossed quotas" not in tex
    assert "corrected for seeing" not in tex
    assert "DS18 lenticular" in tex and "DS18 elliptical" in tex
    pairs = K["isolation"]["rg_pairs"]
    assert f"We match {pairs['matched']} of the {iso['rg_whole']['hosts']} whole ordinary groups" in tex
    assert f"{pairs['pairs']} pairs have classified satellites" in tex
    assert "(-22.29 and -22.22)" not in tex
    assert "each whole ordinary group" not in tex.lower()
    assert "removes this excess" not in tex
    assert "arises from the one-core-per-group selection" not in tex


def test_exploratory_mass_section_and_richness_check():
    tex, K = render()
    ms = K["mass_split"]
    abstract = tex.split(r"\abstract", 1)[1].split(r"\keywords", 1)[0]
    exact = K["sensitivity"]["richness_pairs"]["0"]
    assert f"{exact['pairs']} pairs" in tex
    assert f"{exact['E']['estimate']:+.1f}" in tex
    assert r"\subsection{Dependence on satellite stellar mass}" in tex
    assert tex.count("fig_cores_mass_interactions.pdf") == 1
    assert r"\label{tab:interactions}" in tex
    for arm in ("low", "high"):
        assert f"{ms[arm]['ha_E_ap']['estimate']:+.1f}" in tex
        assert f"{ms[arm]['lssfr']['estimate']:+.2f}" in tex
    for k in ("estimate", "low", "high"):
        assert f"{ms['difference']['ha_E_ap'][k]:+.1f}" in tex
    assert "exploratory" in abstract
    assert r"_{-0.0}" not in tex and r"_{+0.0}" not in tex


def test_environment_and_emission_results_are_rendered():
    tex, K = render()
    abstract = tex.split(r"\abstract", 1)[1].split(r"\keywords", 1)[0]
    env = K["environment"]
    assert tex.count("fig_cores_environment.pdf") == 1
    assert tex.count("fig_cores_halo.pdf") == 1
    assert r"\label{tab:halo}" in tex and r"\citet{Zheng+22}" in tex
    checks = tex.split(r"\label{tab:halo_checks}", 1)[1].split(r"\end{table}", 1)[0]
    for model in ("no_radius", "physical", "lim_centre", "rich", "quartets", "matched"):
        for outcome in ("Q", "E"):
            assert f"{K['halo']['low'][model][outcome]['estimate']:+.1f}" in checks
    assert r"\label{tab:strong}" in tex and r"\label{tab:quartets}" in tex
    assert abstract.count("\n  {") == 5
    assert "local isolation" in abstract and "low-mass" in abstract
    conclusions = tex.split(r"\section{Conclusions}", 1)[1].split(r"\begin{acknowledgements}", 1)[0]
    assert r"H\(\alpha\)" not in abstract + conclusions
    for y in ("E", "Q"):
        row = K["halo"]["low"][y]
        for key in ("estimate", "low", "high"):
            assert f"{row[key]:+.1f}" in abstract
    assert "projected radii" in abstract
    assert "Gas depletion" not in tex
    for y in ("E", "low_Q"):
        contrasts = env[y]["base"]["contrasts"]
        for pair in ("cg_core", "cg_extended_iso"):
            for key in ("estimate", "low", "high"):
                assert f"{contrasts[pair][key]:+.1f}" in tex
    assert f"{env['low_Q']['base']['contrasts']['interaction']['estimate']:+.1f}" in tex
    for arm in ("cg", "ctrl"):
        row = K["bpt"]["strong_high"]["composite"]
        assert f"{row['pos_'+arm]}/{row['n_'+arm]}" in tex
    assert f"{K['mass_split']['active_low']['estimate']:+.3f}" in tex
    assert f"{env['quartets']['additional']['isolated']['estimate']:+.1f}" in tex


def test_extension_and_field_figure_follow_the_main_halo_comparison():
    tex, K = render()
    x = K["stellar_mass"]
    main = tex.split(r"\begin{appendix}")[0]
    assert main.count("fig_cores_mass_field.pdf") == 1
    assert main.index("tab:halo}") < main.index("tab:replication}") < main.index("fig_cores_mass_field.pdf")
    assert "fig_cores_environment.pdf" not in main
    assert r"\label{app:field}" in tex
    assert f"{x['selection']['hosts']} additional CGs" in main
    assert f"{x['continuous']['n_cg']} satellites" in main
    for key in ("main", "extension", "combined"):
        for mass in ("low", "high"):
            row = x[key][mass]
            assert f"{row['events']}/{row['n']}" in main
            assert f"{row['Q']['estimate']:+.1f}" in main
    for mass in ("low", "high"):
        row = x["field"]["Q"][mass]
        for key in ("field_d", "field_lo", "field_hi"):
            assert f"{row[key]:+.1f}" in main


def test_isolated_hosts_and_published_comparisons_are_quantified():
    tex, K = render()
    x = K["stellar_mass"]
    abstract = tex.split(r"\abstract", 1)[1].split(r"\keywords", 1)[0]
    conclusions = tex.split(r"\section{Conclusions}", 1)[1].split(r"\begin{acknowledgements}", 1)[0]
    for mass, y in [("low", "Q"), ("high", "Q"), ("high", "E")]:
        for key in ("estimate", "low", "high"):
            value = f"{x['isolation']['isolated_hosts'][mass][y][key]:+.1f}"
            assert value in abstract and value in conclusions
    discussion = tex.split(r"\section{Discussion}", 1)[1].split(r"\section{Conclusions}", 1)[0]
    for study in ("Coenda+15", "Zandivarez+24", "Callen+26"):
        assert rf"\citet{{{study}}}" in discussion
    for row in x["radius"].values():
        assert f"{row['without']['estimate']:+.1f}" in discussion


def test_projection_is_tested_with_velocities_and_its_limit_is_stated():
    tex, K = render()
    v = K["stellar_mass"]["velocity"]
    paragraph = tex.split("field galaxies seen in projection?", 1)[1].split("\n\n", 1)[0]
    for key in ("estimate", "low", "high"):
        assert f"{v['speed'][key]:+.2f}" in paragraph
        for half in ("slow", "fast"):
            assert f"{v[half][key]:+.1f}" in paragraph
    assert rf"about \({10 * round(10 * v['interlopers'])}\%\)" in paragraph
    assert "escape this test" in paragraph and "selection of CGs in projection" in paragraph
    for study in ("Mamon+10", "Mahajan+11"):
        assert rf"\citep{{{study}}}" in paragraph


def test_latex_build_is_out_of_scope_here():
    assert os.path.exists(os.path.join(co.TEMPLATE_PATH, co.TEMPLATE_FILE))
