"""Sample membership, joint denominators and references for the mass-dependent comparison."""

import json

import numpy as np
import pandas as pd
import pytest

from src.cores.common import COSMO, M_LIM, OUT
from src.cores.hickson import C_KMS
from src.cores.registry import load_registry
from src.cores.stellar_mass import LABELS, PUBLISHED, _velocities


@pytest.fixture(scope="module")
def samples():
    table = pd.read_csv(OUT / "galaxies.csv")
    main = table[table.population == "CG"]
    extra = pd.read_csv(OUT / "extension.csv")
    return main, extra, json.loads((OUT / "results.json").read_text())["stellar_mass"]


def test_fainter_groups_are_separate_and_selected_before_measuring_satellites(samples):
    main, extra, x = samples
    assert (main.host.nunique(), extra.host.nunique()) == (75, 35)
    assert not extra.host.isin(main.host).any()
    assert not extra.objid.isin(main.objid).any()
    reg = load_registry().set_index("cg").loc[extra.unit.unique()]
    assert (reg.identified & (reg.flag == 0) & (reg.nlim == 1) & reg.all_eligible & ~reg.volume).all()
    assert extra.groupby("host").size().value_counts().to_dict() == {4: 31, 5: 4}
    assert (extra.M_BGG >= M_LIM).all() and (extra.M_r <= extra.M_BGG + 3).all()
    assert extra.objid.is_unique
    assert (
        extra[extra.sat == 0]
        .set_index("unit")
        .objid.sort_index()
        .equals(reg.bgg.astype("int64").sort_index())
    )
    assert extra.sat.sum() == x["selection"]["eligible"] == 109


def test_individual_and_joint_counts(samples):
    main, extra, x = samples
    for key, frame in [("main", main), ("extension", extra), ("combined", pd.concat([main, extra]))]:
        a = frame[frame.sat == 1].dropna(subset=["mass", "E", "Q"])
        for mass in ["low", "high"]:
            b = a[(a.mass < 10) == (mass == "low")]
            row = x[key][mass]
            assert (b.host.nunique(), len(b), b.Q.sum()) == (row["hosts"], row["n"], row["events"])
            assert 100 * b.Q.mean() - row["expected"] == pytest.approx(row["Q"]["estimate"])
        for y in ["Q", "E"]:
            assert x[key]["change"][y]["estimate"] == pytest.approx(
                x[key]["high"][y]["estimate"] - x[key]["low"][y]["estimate"]
            )
    assert x["isolation"]["both"]["n"] == sum(x["isolation"][k]["n"] for k in ("parent", "additional"))
    for name in ("parent", "additional", "both"):
        item = x["isolation"][name]
        assert item["difference"]["estimate"] == pytest.approx(
            item["Q"]["estimate"] - item["E"]["estimate"]
        )


def test_field_and_ordinary_comparisons(samples):
    _, _, x = samples
    data = pd.read_csv(OUT / "mass_field.csv")
    for (sample, y), cells in data.groupby(["sample", "outcome"]):
        source, tag = ("field", "combined") if sample == "both" else ("field_uniform", "uniform")
        summary = x[source][y]
        bins = cells.set_index("bin").loc[LABELS]
        assert (bins.n > 0).all()
        assert 0 < x[source]["distinct"] <= x[source]["n_field"]
        assert x[source]["mass_p95"] < 0.06 and x[source]["redshift_p95"] < 0.003
        np.testing.assert_allclose(100 * cells.events / cells.n, cells.cg)
        for k in ("field", "ordinary"):
            np.testing.assert_allclose(cells.cg - cells[k], cells[k + "_d"], atol=1e-6)
            assert (cells[k + "_lo"] < cells[k + "_d"]).all()
            assert (cells[k + "_hi"] > cells[k + "_d"]).all()
            # The shading of Fig. 1 leaves out the scatter of the CG satellites.
            band = cells[k + "_fit_hi"] - cells[k + "_fit_lo"]
            assert (band > 0).all() and (band < cells[k + "_hi"] - cells[k + "_lo"]).all()
        assert ((0 <= cells.cg_lo) & (cells.cg_lo < cells.cg)).all()
        assert ((cells.cg < cells.cg_hi) & (cells.cg_hi <= 100)).all()
        for mass, rows in [("low", bins.iloc[:2]), ("high", bins.iloc[2:])]:
            assert rows.n.sum() == x[tag][mass]["n"] == summary[mass]["n"]
            for k in ("cg", "ordinary", "field"):
                assert np.average(rows[k], weights=rows.n) == pytest.approx(summary[mass][k])
            separate = [summary["by_catalogue"][key][mass] for key in ("main", "extension")]
            assert np.average(
                [s["estimate"] for s in separate], weights=[s["n"] for s in separate]
            ) == pytest.approx(summary[mass]["field_d"])
        for key, ref in [("field_change", "field_d"), ("change", "ordinary_d")]:
            assert summary[key]["estimate"] == pytest.approx(summary["high"][ref] - summary["low"][ref])
            assert summary[key]["low"] < summary[key]["estimate"] < summary[key]["high"]


@pytest.mark.parametrize("combined", [False, True])
def test_published_mass_ranges_with_and_without_projected_radius(samples, combined):
    main, extra, x = samples
    if combined:
        x = json.loads((OUT / "results.json").read_text())["completed"]
        a = pd.read_csv(OUT / "completed_satellites.csv")
    else:
        a = pd.concat([main, extra])
        a = a[a.sat == 1].dropna(subset=["mass", "E", "Q"])
    for key, (low, high) in PUBLISHED.items():
        b = a[(a.mass >= low) & (a.mass < high)]
        fit = x["radius"][key]
        for row in (fit["with"], fit["without"]):
            assert (row["n_cg"], row["pos_cg"]) == (len(b), b.Q.sum())
        assert fit["with"]["n_ctrl"] == fit["without"]["n_ctrl"]
        shift = fit["shift"]
        assert shift["estimate"] == pytest.approx(fit["with"]["estimate"] - fit["without"]["estimate"])
        # Host pairing makes the uncertainty smaller than treating these fits as independent.
        independent = np.hypot(*(fit[k]["high"] - fit[k]["estimate"] for k in ("with", "without")))
        assert 0 < shift["high"] - shift["estimate"] < independent
    pooled = x["combined"]["low"]["Q"]["estimate"]
    assert x["radius"]["below_10"]["with"]["estimate"] == pytest.approx(pooled)
    if combined:
        broad = x["radius"]["below_10.5"]
        assert broad["with"]["estimate"] < 0 < broad["without"]["estimate"]
        assert broad["shift"]["high"] < 0


def test_local_radial_prediction_uses_each_bins_actual_satellites():
    """Compare the predicted means and intervals to a separate unscaled GLM."""
    import statsmodels.api as sm
    from src.cores import halo, stellar_mass as stellar

    rng = np.random.default_rng(126)
    host = np.repeat(np.arange(600), 4)
    n = len(host)
    frame = stellar.halo_terms(pd.DataFrame(dict(
        host=host, cg=(host < 150).astype(int), extra=host % 2, Nelig=5,
        mass=rng.uniform(9, 11, n), r=10 ** rng.uniform(1, 3, n), r200=450,
        halo=rng.normal(13, 0.3, 600).repeat(4), zbg=rng.uniform(0.01, 0.045, 600).repeat(4),
        Q=rng.integers(2, size=n), E=rng.integers(2, size=n),
    )))
    _, profile, _ = stellar._radial_profile(frame)
    # Quenched early types have a profile at high mass only.
    assert profile.groupby("mass_bin").outcome.unique().map(list).to_dict() == dict(low=["Q"], high=["Q", "joint"])
    frame["joint"] = frame.Q * frame.E
    for (side, outcome), table in profile.groupby(["mass_bin", "outcome"]):
        sub = frame[frame.mass.ge(10) == (side == "high")]
        ordinary, cg = sub[sub.cg == 0], sub[sub.cg == 1]
        design = sm.add_constant(sub[stellar.COMBINED])
        fit = sm.GLM(ordinary[outcome], design.loc[ordinary.index], family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": ordinary.host}
        )
        rows = table[table.kind == "cg_bin"].set_index("idx")
        for idx, part in cg.groupby(np.digitize(cg.r / cg.r200, halo.CG_RADIAL_EDGES)):
            z = design.loc[part.index]
            p = fit.predict(z)
            grad = 100 * (p * (1 - p)) @ z / len(z)
            half = 1.959963984540054 * np.sqrt(grad @ fit.cov_params() @ grad)
            mean = 100 * p.mean()
            assert (rows.at[idx, "n"], rows.at[idx, "events"]) == (len(part), part[outcome].sum())
            np.testing.assert_allclose(rows.loc[idx, ["local", "local_lo", "local_hi"]].to_numpy(float),
                                       [mean, mean - half, mean + half])


def test_velocity_halves_partition_the_low_mass_satellites(samples):
    _, _, x = samples
    v, low = x["velocity"], x["combined"]["low"]
    for key in ("n", "events", "controls"):
        assert v["slow"][key] + v["fast"][key] == low[key]
    assert (v["speed"]["n_cg"], v["speed"]["n_ctrl"]) == (low["n"], low["controls"])
    assert v["speed_main"]["n_cg"] + v["speed_extension"]["n_cg"] == low["n"]
    difference = v["slow"]["estimate"] - v["fast"]["estimate"]
    assert v["slow_minus_fast"]["estimate"] == pytest.approx(difference)


def test_distant_interlopers_would_raise_the_velocity_offsets():
    """Units of the offsets, and a positive control with simulated interlopers."""
    rng = np.random.default_rng(7)
    t = pd.DataFrame({"host": np.repeat(np.arange(600), 5)})
    by_host = pd.DataFrame(
        {"zbg": rng.uniform(0.02, 0.045, 600), "halo": rng.normal(13.2, 0.3, 600), "r200": rng.uniform(300, 600, 600)}
    )
    t = t.join(by_host, on="host").assign(
        sat=1, cg=(t.host < 100).astype(int), extra=t.host % 2, mass=rng.uniform(9, 9.99, len(t)),
        log_x=rng.uniform(-1.5, 0, len(t)), Q=(rng.random(len(t)) < 0.3).astype(float),
    )
    t["m2"] = (t.mass - 10.5) ** 2
    t["bend_x"] = (t.log_x + 0.5).clip(lower=0)
    t["cross_x"] = (t.halo - 13.2) * (t.log_x + 0.5)
    unit = 10 * COSMO.H(t.zbg.to_numpy()).value / 1000 * t.r200 / C_KMS * (1 + t.zbg)
    offset = rng.normal(0, 0.6, len(t))
    same = _velocities(t.assign(z=t.zbg + offset * unit))
    assert same["cut"] == pytest.approx(np.median(abs(offset[t.cg == 1])))
    assert same["speed"]["low"] < 0 < same["speed"]["high"]
    far = (t.cg == 1) & (rng.random(len(t)) < 0.8)
    offset[far] = rng.uniform(-2, 2, far.sum())
    mixed = _velocities(t.assign(z=t.zbg + offset * unit))
    assert mixed["speed"]["low"] > 0.2 and mixed["beyond"]["low"] > 0


def test_contrasts_with_isolated_hosts_use_the_same_cg_satellites(samples):
    main, _, x = samples
    iso = x["isolation"]
    for mass in ("low", "high"):
        assert iso["isolated_hosts"][mass]["n"] == x["combined"][mass]["n"]
        for y in ("Q", "E"):
            difference = iso["isolated_hosts"][mass][y]["estimate"] - x["combined"][mass][y]["estimate"]
            assert iso["isolated_shift"][mass][y]["estimate"] == pytest.approx(difference)


def test_inspection_is_exactly_the_low_mass_star_forming_gz1_e_subset(samples):
    main, _, x = samples
    cases = pd.read_csv(OUT / "visual_check.csv")
    expected = main[(main.sat == 1) & (main.mass < 10) & (main.E == 1) & (main.Q == 0)]
    assert cases.objid.is_unique and set(cases.objid) == set(expected.objid)
    assert cases.unit.tolist() == [99, 175, 188, 197, 204, 373, 386]
    assert (cases.p_E > 0.5).all()
    assert (cases.ng < 2).sum() == x["morphology"]["small_ng"] == 6


def test_continuous_interaction_and_low_mass_subbins(samples):
    _, _, x = samples
    assert x["selection"]["hosts"] + x["selection"]["ctrl_hosts"] + x["selection"]["excluded_hmcg_hosts"] == 436
    for key in ("continuous", "continuous_no_radius", "continuous_main", "continuous_extension"):
        row = x[key]
        assert row["beta"] > 0 and row["p"] < 0.03
        assert row["change"]["estimate"] == pytest.approx(row["high"]["estimate"] - row["low"]["estimate"])
        assert row["change"]["low"] > 0
    assert x["continuous"]["p"] < 0.005 and x["continuous_no_radius"]["p"] < 0.005
    assert x["continuous_curvature"]["beta"] < 0 and x["continuous_curvature"]["p"] < 0.05
    sub = x["low_subbins"]
    assert sub["below"]["n"] + sub["mid"]["n"] == x["combined"]["low"]["n"]
    assert sub["below"]["events"] + sub["mid"]["events"] == x["combined"]["low"]["events"]
    assert sub["mid"]["contrast"]["high"] < 0
    for key in ("no_halo_kpc", "host_mass_kpc"):
        assert x[key]["low"]["high"] < 0
        assert x[key]["continuous"]["p"] < 0.005
    assert x["log_ml_p84"] > x["log_ml"]
    assert x["combined"]["visible_p84"]["n_cg"] < x["combined"]["visible"]["n_cg"]
    assert x["combined"]["visible_p84"]["high"] < 0
    # Automated morphologies track the mass shift; Q deficit persists at fixed morphology and under referee checks.
    for y in ("DS", "sersic", "Q"):
        assert x["morphology"]["shared_change"][y]["estimate"] > 10
    assert x["classes"]["Q_at_E"]["high"] < 0
    assert x["classes"]["S"]["contrast"]["high"] < 0 and x["classes"]["E"]["contrast"]["high"] < 0
    checks = x["referee_checks"]
    for key in ("combined_M_BGG", "main_M_BGG", "main_aperture", "main_no_close_bgg"):
        assert checks[key]["high"] < 0
    assert checks["missing_low_ssfr"]["main_cg"]["missing"] == 0
    assert checks["missing_low_ssfr"]["extension_cg"]["missing"] == 0


def test_referee_diagnostics_and_radial_profiles(samples):
    _, _, x = samples
    # Joint linear+quadratic curvature Wald test
    curv = x["continuous_curvature"]
    assert curv["chi2_joint"] > 10 and curv["p_joint"] < 0.005
    assert curv["beta_lin_low"] > 0

    # Surface-brightness flux removal at fixed geometry
    sb = x["surface_brightness"]
    for subset in ("all", "visible", "visible_p84"):
        assert sb[subset]["individual"]["high"] < 0
        assert sb[subset]["collective"]["high"] < 0
        assert sb[subset]["collective"]["n_cg"] <= sb[subset]["individual"]["n_cg"]

    # CG multiplicity partition (quartets vs quintets/sextets)
    mult = x["multiplicity"]["combined"]["low"]
    assert mult["quartets"]["n_cg"] + mult["richer"]["n_cg"] == x["combined"]["low"]["n"]
    assert mult["quartets"]["high"] < 0
    # Their difference refers to CG positions, so it matches the separate contrasts and is no better known.
    for sample in ("stellar_mass", "completed"):
        mult = json.loads((OUT / "results.json").read_text())[sample]["multiplicity"]
        a, b, gap = mult["combined"]["low"]["quartets"], mult["combined"]["low"]["richer"], mult["combined_low_diff"]
        assert gap["estimate"] == pytest.approx(a["estimate"] - b["estimate"], abs=2)
        assert gap["high"] - gap["low"] > 0.95 * (b["high"] - b["low"])

    # Fixed virial-aperture isolation (0.72 r200c)
    fa = x["isolation"]["fixed_aperture"]["r072"]
    assert fa["low"]["Q"]["high"] < 0 and fa["high"]["Q"]["low"] > 0
    assert fa["continuous"]["p"] < 0.01
    for mass in ("low", "high"):
        for y in ("Q", "E"):
            assert fa["shift"][mass][y]["estimate"] == pytest.approx(
                fa[mass][y]["estimate"] - x["combined"][mass][y]["estimate"]
            )

    # BGG conformity, DR12/DR16 agreement and host-cluster bootstraps
    rc = x["referee_checks"]
    bc = rc["bgg_conformity"]
    for key in (
        "with_Q_bgg",
        "with_mass_bgg",
        "with_both_bgg",
        "only_quenched_bgg",
        "with_richness_low",
        "with_host_sigma",
    ):
        assert bc[key]["high"] < 0
    # The BGG properties do not move the deficit when both fits use the same satellites.
    change = bc["change"]
    assert (change["n"], change["controls"]) == (bc["with_both_bgg"]["n_cg"], bc["with_both_bgg"]["n_ctrl"])
    assert change["low"] < 0 < change["high"] and change["high"] - change["low"] < 2
    assert rc["dr12_dr16"]["cg_low_agree"] == rc["dr12_dr16"]["cg_low_n"]
    assert rc["dr12_dr16"]["uniform_continuous"]["p"] < 0.005
    for key in ("main", "extension", "combined"):
        assert rc["bootstrap_low"][key]["draws"] == 999
        assert rc["bootstrap_low"][key]["high"] < 0

    # Unselected (DR7-unmatched and multi-host) HMCGs
    un = x["unselected_hmcg"]
    assert un["n_total_clean"] == 257 and un["n_dropped"] == 81 and un["n_multi"] == 46
    assert un["plus_dropped"]["low"]["Q"]["high"] < 0
    assert un["all_excl_diff_bgg"]["low"]["Q"]["high"] < 0

    # Radial profile tables for Fig. 2
    rp = pd.read_csv(OUT / "radial_profile.csv")
    rd = pd.read_csv(OUT / "radial_distribution.csv")
    assert set(rp["kind"]) == {"cg_bin", "ord_bin", "ord_curve"}
    for mass in ("low", "high"):
        cg_bins = rp[(rp["mass_bin"] == mass) & (rp["kind"] == "cg_bin") & (rp["outcome"] == "Q")]
        assert int(cg_bins["n"].sum()) == x["combined"][mass]["n"]
        assert len(rd[(rd["mass_bin"] == mass) & (rd["cg"] == 1)]) == x["combined"][mass]["n"]
