"""Render smoke test for the Paper II manuscript (cores revision).

The LaTeX build itself is exercised by the pipeline; here we only check that
the Jinja template renders with the committed JSON outputs and that its
headline numbers come from output/cores/results.json.
"""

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


def test_template_renders_the_short_revision():
    tex, K = render()
    assert "<<" not in tex and "<%" not in tex and "n/a" not in tex
    main, appendix = tex.split(r"\begin{appendix}")
    assert r"\patchcmd{\appendix}" not in tex
    assert appendix.count(r"\section{") == 2
    assert r"\label{app:selection}" in appendix and r"\label{app:models}" in appendix
    figures = re.findall(r"\\includegraphics(?:\[.*?\])?\{(.*?)\}", main)
    assert figures == [f"fig_cores_{name}.pdf" for name in ("mass_field", "halo", "references")]
    assert r"\includegraphics" not in appendix
    for name in figures:
        assert (Path(co.FIGURES_PATH) / name).read_bytes() == (
            Path(co.OUTPUT_PATH) / "cores" / "figures" / name
        ).read_bytes()
    assert r"\label{tab:q}" in main
    assert main.index("fig_cores_mass_field.pdf") < main.index(r"\section{Discussion}")
    assert "Control4B" not in tex and "Control4C" not in tex
    assert f"{K['selection']['cores']['hosts']} cores" in main
    assert f"{K['stellar_mass']['selection']['hosts']} additional CGs" in main
    abstract = tex.split(r"\abstract", 1)[1].split(r"\keywords", 1)[0]
    assert abstract.count("\n  {") == 5
    for phrase in ("exploratory", "local isolation", "projected radii", "specific star-formation rate"):
        assert phrase in abstract
    for key in ("main", "extension"):
        row = K["stellar_mass"][key]["low"]["Q"]
        for term in ("estimate", "low", "high"):
            assert f"{row[term]:+.1f}" in abstract


def test_samples_and_sensitivity_rows():
    tex, K = render()
    x = K["stellar_mass"]
    main = tex.split(r"\begin{appendix}")[0]
    table = main.split(r"\label{tab:q}")[1].split(r"\end{table}")[0]
    for key in ("main", "extension"):
        for mass in ("low", "high"):
            row = x[key][mass]
            assert f"{row['events']}/{row['n']} & {row['observed']:.1f} & {row['expected']:.1f}" in table
            assert f"{row['Q']['estimate']:+.1f}" in table
    for mass in ("low", "high"):
        row = x["field"]["Q"][mass]
        assert f"{row['events']}/{row['n']}" in main
        for key in ("field_d", "field_lo", "field_hi"):
            assert f"{row[key]:+.1f}" in main
    checks = tex.split(r"\label{tab:checks}")[1].split(r"\end{table}")[0]
    for model in ("no_radius", "physical", "lim_centre", "rich", "quartets", "matched"):
        for outcome in ("Q", "E"):
            assert f"{K['halo']['low'][model][outcome]['estimate']:+.1f}" in checks
    wh = K["within_host"]
    assert f"only {wh['hosts_with_radial_overlap']} of the {wh['hosts_with_both_memberships']}" in main


def test_physical_discussion_and_projected_velocity_limits():
    tex, K = render()
    x = K["stellar_mass"]
    discussion = tex.split(r"\section{Discussion}")[1].split(r"\section{Conclusions}")[0]
    for study in ("Coenda+15", "Zandivarez+24", "Callen+26", "Wetzel+13", "Mamon+10", "Mahajan+11"):
        assert "{" + study + "}" in discussion
    for arm in ("low", "high"):
        assert f"{K['mass_split'][arm]['ha_E_ap']['estimate']:+.1f}" in discussion
    for row in x["radius"].values():
        assert f"{row['without']['estimate']:+.1f}" in discussion
    assert f"{x['morphology']['active']['estimate']:+.3f}" in discussion
    assert f"{x['main']['visible']['n_cg']} low-mass CG satellites" in discussion
    v = x["velocity"]
    for key in ("estimate", "low", "high"):
        assert f"{v['speed'][key]:+.2f}" in discussion
        for half in ("slow", "fast"):
            assert f"{v[half][key]:+.1f}" in discussion
    assert f"{v['interlopers']:.2f}" in discussion
    assert "cannot determine the orbital histories" in discussion
    assert "projected radius" in discussion


def test_counts_positions_and_effects_are_inserted_from_the_analysis():
    def change(k):
        x = k["stellar_mass"]
        x["within_cg"]["paired"].update(hosts=997, coexist=993, expected=975.4)
        x["isolation"]["direct"]["main"]["low"]["same_targets"]["Q"]["estimate"] = -88.3
        x["fixed_ssfr"]["change"]["Q"]["estimate"] = 91.2
        x["combined"]["visible"]["n_cg"] = 911
        x["morphology"]["active"]["estimate"] = 0.123

    tex, _ = render(change)
    assert "Of these 997, 993" in tex and "expectation of 975.4 CGs" in tex
    assert tex.count("-88.3") == 2  # discussion and common-target table
    assert "+91.2" in tex and "retain 911" in tex and "+0.123" in tex
