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
    assert main_figures == [f"fig_cores_{name}.pdf" for name in ("mass_field", "radial", "references")]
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
    assert f"{K['stellar_mass']['selection']['hosts']} additional CGs" in main
    abstract = tex.split(r"\abstract", 1)[1].split(r"\keywords", 1)[0]
    assert abstract.count("\n  {") == 5
    for phrase in ("exploratory", "locally isolated", "projected radii", "specific star-formation rate"):
        assert phrase in abstract
    for key in ("main", "extension"):
        assert result(K["stellar_mass"][key]["low"]["Q"]) in abstract
    assert r"\subtitle{" in main and "projected radii" in main.split(r"\maketitle")[0]
    cont = K["stellar_mass"]["continuous"]
    assert interval(cont["beta"], cont["beta_low"], cont["beta_high"], 2) in abstract
    assert "95\\% confidence intervals throughout" in abstract
    assert not re.search(r"\[\s*[+-]?\d+\.\d+\s*,\s*[+-]?\d+\.\d+\s*\]", tex)
    assert not re.search(r"\^\{\+(\d+(?:\.\d+)?)\}_\{-\1\}", tex)
    assert result(K["stellar_mass"]["continuous"]["change"]) in main
    assert result(K["stellar_mass"]["continuous_no_radius"]["change"]) in main
    assert f"{K['stellar_mass']['continuous_curvature']['chi2_joint']:.2f}" in main
    assert result(K["stellar_mass"]["low_subbins"]["mid"]["contrast"]) in main
    assert result(K["stellar_mass"]["classes"]["Q_at_E"]) in main
    assert result(K["stellar_mass"]["referee_checks"]["combined_M_BGG"]) in main
    assert result(K["stellar_mass"]["isolation"]["fixed_aperture"]["r072"]["low"]["Q"]) in main
    assert result(K["stellar_mass"]["isolation"]["fixed_aperture"]["r072"]["high"]["Q"]) in main
    assert result(K["stellar_mass"]["surface_brightness"]["all"]["individual"]) in main
    assert result(K["stellar_mass"]["surface_brightness"]["all"]["collective"]) in main
    assert result(K["stellar_mass"]["multiplicity"]["combined"]["low"]["quartets"]) in main
    assert result(K["stellar_mass"]["referee_checks"]["bgg_conformity"]["with_Q_bgg"]) in main
    assert result(K["stellar_mass"]["unselected_hmcg"]["all_excl_diff_bgg"]["low"]["Q"]) in main
    assert f"excluding {K['stellar_mass']['selection']['excluded_hmcg_hosts']} hosts" in main
    assert r"\section*{Data availability}" in main
    assert "CDS/Zenodo" in main
    assert "http://www.sdss.org/" in main and "https://www.sdss4.org/" in main
    assert "29\\,316" in main and "11\\,031" in tex
    assert "29316" not in tex and "11031" not in tex
    for y in ("DS", "sersic", "Q", "E"):
        assert result(K["stellar_mass"]["morphology"]["shared_change"][y]) in appendix
    gzc = K["gz1_composition"]
    assert f"{gzc['n_matched']} matched galaxies" in appendix
    assert f"{gzc['s0_n']} lenticulars" in appendix
    dn = K["mass_split"]["interactions"]["dn4000"]
    assert interval(dn["beta"], dn["beta_low"], dn["beta_high"], 3) in main
    assert "standard error" not in tex


def test_membership_appendix_uses_computed_counts_and_intervals():
    def change(k):
        g = k["stellar_mass"]["membership"]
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
    g = K["stellar_mass"]["membership"]
    for key in ("combined", "none", "eligible", "difference"):
        assert result(g["low"][key]) in section
    for row in g["high"].values():
        for y in ("Q", "E"):
            assert result(row[y]) in section


def test_samples_and_sensitivity_rows():
    tex, K = render()
    x = K["stellar_mass"]
    main = tex.split(r"\begin{appendix}")[0]
    table = main.split(r"\label{tab:q}")[1].split(r"\end{table*}")[0]
    for key in ("main", "extension", "combined"):
        for mass in ("low", "high"):
            row = x[key][mass]
            assert f"{row['events']}/{row['n']} & {row['observed']:.1f} & {row['expected']:.1f}" in table
            assert result(row["Q"]) in table
            assert result(row["E"]) in table
    for ref in (x["isolation"]["fixed_aperture"]["r072"], x["isolation"]["isolated_hosts"]):
        for mass in ("low", "high"):
            assert result(ref[mass]["Q"]) in table
            assert result(ref[mass]["E"]) in table
    for mass in ("low", "high"):
        row = x["field"]["Q"][mass]
        assert f"{row['events']}/{row['n']}" in main
        assert interval(row["field_d"], row["field_lo"], row["field_hi"]) in main
    checks = tex.split(r"\label{tab:checks}")[1].split(r"\end{table}")[0]
    for model in ("no_radius", "physical", "no_halo_kpc", "host_mass_kpc", "lim_centre", "rich", "quartets", "matched"):
        assert result(K["halo"]["low"][model]["Q"]) in checks
        assert f"{K['halo']['low'][model]['E']['estimate']:+.1f}" in checks
    assert result(K["halo"]["low"]["E"]) in checks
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


def test_physical_discussion_and_projected_velocity_limits():
    tex, K = render()
    x = K["stellar_mass"]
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
        x = k["stellar_mass"]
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
        k["stellar_mass"]["velocity"]["speed"].update(estimate=-0.074, low=-0.162, high=0.033)
        k["stellar_mass"]["main"]["low"]["Q"].update(estimate=-14.2, low=-24.1, high=-4.3)

    tex, _ = render(change)
    assert r"\(-0.07^{+0.11}_{-0.09}\)" in tex
    assert r"\(-14.2\pm9.9\)" in tex
