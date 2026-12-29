"""CGs recovered after incomplete Lim–Tempel matches and their cleaned reference."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from src.cores import completed as C
from src.cores.common import COSMO, DELTA_MAG, M_LIM, OUT, Z_MAX, Z_MIN
from src.cores.registry import load_registry


@pytest.fixture(scope="module")
def results():
    return json.loads((OUT / "results.json").read_text())


@pytest.fixture(scope="module")
def restored():
    return C.load_restored(load_registry())


@pytest.fixture(scope="module")
def satellites():
    return pd.read_csv(OUT / "completed_satellites.csv", dtype={"objid": "int64"})


def test_restored_table_follows_from_the_catalogues(restored):
    fresh = C.restore(load_registry())
    assert fresh.index.equals(restored.index)
    for column in ("contrast", "lm180", "dmag", "M1"):
        assert fresh[column].to_numpy() == pytest.approx(restored[column].to_numpy(), rel=1e-6)
    recovered = fresh.lost & C.meets_criteria(fresh)
    assert recovered.eq(restored.recovered).all() and recovered.sum() == 50
    r = restored[restored.recovered]
    assert r.z1.between(Z_MIN, Z_MAX).all() and (r.dmag <= DELTA_MAG).all()
    assert (r.contrast >= C.BACKGROUND).all() and (r.brighter == 0).all()
    reg = load_registry().set_index("cg").loc[r.index]
    assert reg.flag.eq(0).all() and not reg.all_found.any()


def test_a_galaxy_listed_twice_counts_once(restored):
    d = C.members()
    assert not d.objid.duplicated().any()
    # The two entries of the BGG of HMCG 181 are 0.06 arcsec apart; the one in Tempel et al. is kept.
    assert 1237651272436875291 in d.objid.values and 1237671751364313102 not in d.objid.values
    assert restored.loc[181, "n"] == 4 and restored.loc[181, "bgg"] == 1237651272436875291


def test_magnitude_gaps_never_mix_two_photometries(restored):
    d = C.members()
    b = d[d.sat == 0].set_index("cg")
    mixed = ~(d.in_tempel & d.cg.map(b.in_tempel))
    assert np.allclose(d.gap[mixed], (d.r0 - d.cg.map(b.r0))[mixed])
    assert np.allclose(d.gap[~mixed], (d.M - d.cg.map(b.M))[~mixed])
    assert restored.loc[30, "dmag"] == pytest.approx(16.521 - 13.549, abs=1e-3)


@pytest.mark.parametrize("R", [40.0, 150.0, 600.0])
def test_density_contrast_projects_an_nfw_halo(R):
    """Compare the closed form with a line-of-sight integral of the NFW profile of the same halo."""
    lm180, z = 13.0, 0.03
    r180 = 1330 / COSMO.h * 10 ** ((lm180 - 14) / 3) / (1 + z)
    m200 = C.lmass_200(lm180 - np.log10(COSMO.h), z)
    rs = C.r_200_kpc(m200, z) / C._c_lcdm(10**m200, z)
    c = r180 / rs
    # Mean overdensity of 180 inside r180 fixes the amplitude.
    volume = 3 / c**3 * quad(lambda x: x / (1 + x) ** 2, 0, c)[0]

    def rho(l):
        x = np.hypot(R, l) / rs
        return 180 / volume / (x * (1 + x) ** 2)

    column = 2 * sum(quad(rho, a, b, limit=200)[0] for a, b in [(0, rs), (rs, 30 * rs), (30 * rs, np.inf)])
    sigma = 418 * 10 ** (0.3367 * (lm180 - 14))
    for dv in (0.0, 200.0):
        dz = dv * (1 + z) / 299792.458
        velocity = np.exp(-0.5 * (dv / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma * (1 + z))
        expected = COSMO.H0.value * column / 1000 * velocity
        assert C.density_contrast(R, dz, lm180, z)[0] == pytest.approx(expected, rel=1e-3)


def test_membership_rule_reproduces_the_published_hosts(results, restored):
    full = restored[~restored.lost]
    one = full.contrast >= C.BACKGROUND
    row = results["completed"]["selection"]["validation"]
    assert row == dict(n=len(full), agree=int((one == full.nlim.eq(1)).sum()))
    assert row["agree"] / row["n"] > 0.85


def test_reference_and_published_groups_pass_the_same_bgg_test(results):
    x = results["completed"]["selection"]
    assert (x["ordinary_hosts"], x["wrong_bgg_hosts"], x["published_wrong_bgg"]) == (980, 65, 0)
    # A synthetic centre next to a bright galaxy that Lim et al. lack is flagged only if it is fainter.
    t = C.tempel()
    g = t[~t.in_lim & (t.M < -22) & t.z.between(0.02, 0.04)].iloc[0]
    near = pd.DataFrame(dict(objid=[-1, -2, -3], ra=g.ra, dec=g.dec + 0.01, z=[g.z, g.z, g.z + 0.01], M=[-21.0, g.M - 1, -21.0]))
    assert C.wrong_bgg(near).tolist() == [True, False, False]


def test_counts_and_contrasts_follow_from_the_satellite_table(results, satellites):
    x = results["completed"]
    groups = pd.read_csv(OUT / "completed_groups.csv").set_index("cg")
    assert groups["sample"].value_counts().to_dict() == {"main": 75, "recovered": 50, "extension": 35}
    assert satellites.objid.is_unique and satellites.unit.isin(groups.index).all()
    assert (satellites.host < 0).equals(satellites.unit.map(groups["sample"]).eq("recovered"))
    assert satellites[satellites.host < 0].extra.eq((satellites.M_BGG >= M_LIM).astype(int)[satellites.host < 0]).all()
    for side, v in [("low", satellites[satellites.mass < 10]), ("high", satellites[satellites.mass >= 10])]:
        row = x["combined"][side]
        assert (row["n"], row["events"], row["hosts"]) == (len(v), v.Q.sum(), v.host.nunique())
        assert 100 * v.Q.mean() - row["expected"] == pytest.approx(row["Q"]["estimate"])
        for y in "QE":
            assert 100 * (v[y] - v["p" + y]).mean() == pytest.approx(x["field"][y][side]["ordinary_d"], abs=1e-6)
    # Satellites below the mass range of Wetzel et al. (2013).
    assert x["field"]["below97"] == (satellites.mass < 9.7).sum()
    assert x["combined"]["low"]["Q"]["estimate"] == pytest.approx(-10.67, abs=0.01)
    assert x["continuous"]["beta"] == pytest.approx(0.653, abs=1e-3)


def test_counts_of_recovered_groups_follow_from_the_tables(results, restored, satellites):
    x = results["completed"]["selection"]
    r = restored[restored.recovered]
    for key, part in [("main", r[r.M1 < M_LIM]), ("extension", r[r.M1 >= M_LIM])]:
        v = satellites[satellites.unit.isin(part.index)]
        assert x["counts"][key] == dict(
            hosts=len(part), satellites=int((part.n - 1).sum()), low=int((v.mass < 10).sum()), high=int((v.mass >= 10).sum()))
    published = results["funnel"]["galaxies"]["final_satellites"]
    assert x["main_satellites"] == published + x["counts"]["main"]["satellites"]
    assert x["membership"] == dict(n=110, agree=100)


def test_missing_galaxies_are_bright_or_close(results, restored):
    d = C.members()
    lost = d[d.cg.isin(restored.index[restored.lost])]
    # Direct pairwise distances for one group against the tree search.
    q = lost[lost.cg == lost.cg.iloc[0]]
    dec = np.deg2rad(q.dec.to_numpy())
    dra = np.deg2rad(q.ra.to_numpy()[:, None] - q.ra.to_numpy()) * np.cos((dec[:, None] + dec) / 2)
    apart = np.rad2deg(np.hypot(dra, dec[:, None] - dec)) * 3600 + np.diag(np.full(len(q), np.inf))
    assert C.nearest_member(q).to_numpy() == pytest.approx(apart.min(axis=1), rel=1e-3)
    gone = lost.assign(sep=C.nearest_member(lost))[~lost.in_lim]
    x = results["completed"]["selection"]
    assert (x["missing_members"], x["missing_bright"], x["missing_close"]) == (
        len(gone), (gone.r0 < C.BRIGHT).sum(), (gone.sep < C.FIBRE).sum())
    assert x["missing_either"] == ((gone.r0 < C.BRIGHT) | (gone.sep < C.FIBRE)).sum() > 0.9 * len(gone)


def test_missing_mass_scenarios_at_fixed_expectation():
    rng = np.random.default_rng(1)
    mag = np.r_[rng.uniform(-22, -18, 200), -19.0, -19.5, -21.5]
    cg = pd.DataFrame(dict(M_r=mag, mass=-0.5 * mag, Q=1.0))  # log M* < 10 fainter than -20
    cg.loc[200:, ["mass", "Q"]] = np.nan
    x = C._unmeasured(cg, dict(events=2, n=8, expected=40.0))
    assert (x["satellites"], x["low_mass"]) == (3, 2) and x["scatter"] == pytest.approx(0, abs=1e-9)
    assert (x["active"], x["quenched"]) == (pytest.approx(20 - 40), pytest.approx(40 - 40))


def test_interlopers_that_would_produce_the_deficit(results):
    """Replacing this share of ordinary satellites by field galaxies gives the observed fraction."""
    x = results["completed"]
    low, share = x["physical"]["pooled"]["low"], x["velocity"]["interlopers"]
    field = x["field"]["Q"]["low"]["field"]
    for key, rate in (("field", field), ("none_quenched", 0.0)):
        assert 0 < share[key] < 1
        assert (1 - share[key]) * low["expected"] + share[key] * rate == pytest.approx(low["observed"])


def test_samples_connect_the_published_and_completed_results(results):
    x, k = results["completed"]["samples"], results["stellar_mass"]
    for side in ("low", "high", "change"):
        for y in "QE":
            assert x["published"][side][y]["estimate"] == pytest.approx(k["combined"][side][y]["estimate"])
            assert x["completed"][side][y] == pytest.approx(results["completed"]["combined"][side][y])
    assert x["published"]["continuous"]["beta"] == pytest.approx(k["continuous"]["beta"])
    for side in ("low", "high"):
        assert x["completed"][side]["n"] == x["published"][side]["n"] + x["recovered"][side]["n"]


def test_ordinary_only_predictions_are_not_touched_by_restored_groups(results, satellites):
    """The slope comparison between the two CG sets rests on one common ordinary prediction."""
    s = results["completed"]["heterogeneity"]["slope"]
    assert s["draws"] == C.PERMUTATIONS and s["p_permutation"] < 0.01 and s["without_one"]["p_max"] < 0.01
    from scipy.special import expit, logit
    from src.cores import models as M

    m, f = satellites.mass - 10, (satellites.host < 0).astype(float)
    X = np.column_stack([np.ones(len(m)), m, f, f * m])
    o, b = logit(satellites.pQ.to_numpy()), np.zeros(4)
    for _ in range(50):
        p = expit(o + X @ b)
        b = b + np.linalg.solve((X.T * (p * (1 - p))) @ X, X.T @ (satellites.Q - p))
    assert b[3] == pytest.approx(s["estimate"], abs=1e-4)
    assert M.Z95 == pytest.approx(1.96, abs=1e-3)


def test_missing_galaxies_do_not_flatten_the_trend_of_ordinary_groups(results):
    x = results["completed"]["heterogeneity"]["incomplete_hosts"]
    assert x["low"] < 0 < x["high"] and x["satellites"] > 400


def test_matched_core_comparison_hardly_depends_on_the_restored_groups_or_wrong_bggs(results):
    x, k = results["completed"], results["mass_split"]
    for block in ("matched_cores", "sound_cores"):
        assert x[block]["low"]["Q"]["high"] < 0 < x[block]["high"]["Q"]["high"]
        for side in ("low", "high"):
            assert abs(x[block][side]["Q"]["estimate"] - k[side]["Q"]["estimate"]) < 3
    assert x["sound_cores"]["removed"] == 5


def test_catalogue_match_is_distinct_from_absence_in_lim(results, restored):
    sel = results["completed"]["selection"]
    lost, recovered = restored[restored.lost], restored[restored.recovered]
    assert len(lost) == sel["lost"]
    assert lost.missing.gt(0).sum() == sel["absent_lim"] < sel["lost"]
    assert recovered.missing.eq(0).sum() == sel["recovered_complete_lim"]
    assert recovered.nlim.gt(1).sum() == sel["recovered_split"] < sel["split_one_host"]


def test_shared_reference_offset_covariance(results, satellites):
    """Check the four-parameter conditional fit against an independent implementation."""
    import statsmodels.api as sm
    from scipy.special import logit

    m = satellites.mass.to_numpy() - 10
    f = (satellites.host < 0).to_numpy(float)
    design = np.column_stack([np.ones(len(m)), m, f, f * m])
    fit = sm.GLM(satellites.Q, design, offset=logit(satellites.pQ), family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": satellites.host}, tol=1e-12
    )
    b, cov = C._offset_fit(satellites, f)
    np.testing.assert_allclose(b, fit.params, rtol=1e-6)
    np.testing.assert_allclose(cov, fit.cov_params(), rtol=1e-6)
    s = results["completed"]["heterogeneity"]["slope"]
    assert np.sqrt(cov[3, 3]) == pytest.approx(s["conditional_se"], abs=1e-5)
    assert s["recovered"]["estimate"] - s["matched"]["estimate"] == pytest.approx(s["estimate"])
    assert (s["high"] - s["estimate"]) / C.M.Z95 >= s["conditional_se"]


def test_recovered_groups_that_lost_no_satellite_disagree_too(results, restored, satellites):
    """Galaxies absent from Lim do not explain why the recovered CGs differ from the others."""
    import statsmodels.api as sm
    from scipy.special import logit

    x = results["completed"]["heterogeneity"]
    new = restored[restored.recovered]
    groups = {"satellites_in_lim": new[new.missing == new.bgg_missing.astype(int)],
              "conservative": new[new.nlim.eq(1) & new.missing.gt(0)]}
    for key, kept in groups.items():
        r = x[key]
        assert (r["cgs"], r["bgg_missing"]) == (len(kept), kept.bgg_missing.sum())
        part = satellites[satellites.host.isin(-kept.index)]
        fit = sm.GLM(part.Q, sm.add_constant(part.mass - 10), offset=logit(part.pQ),
                     family=sm.families.Binomial()).fit(tol=1e-12)
        assert fit.params["mass"] == pytest.approx(r["recovered"]["estimate"], abs=1e-5)
        # The 110 other CGs, and the gap between the two sets.
        assert r["matched"]["estimate"] == pytest.approx(x["slope"]["matched"]["estimate"], abs=1e-6)
        assert r["recovered"]["estimate"] - r["matched"]["estimate"] == pytest.approx(r["estimate"])
        assert r["recovered"]["estimate"] < 0 and r["high"] < 0


def test_inner_and_active_low_mass_populations(results, satellites):
    x = results["completed"]
    low = satellites[satellites.mass < 10]
    active = low[low.Q == 0]
    inner = low[low.r < 0.5 * low.r200]
    assert len(active) == x["active_low"]["n_cg"]
    assert active.lssfr.mean() == pytest.approx(x["active_low"]["raw_cg"])
    assert (len(inner), inner.Q.sum()) == (x["inner_low"]["n_cg"], x["inner_low"]["pos_cg"])


def test_common_apertures_and_paired_targets(results, satellites):
    groups = pd.read_csv(OUT / "completed_groups.csv").set_index("host")
    veto = pd.read_csv(OUT / "completed_quartet_vetoes.csv").set_index("host", verify_integrity=True)
    assert (veto.strict <= veto.relaxed).all()
    assert groups.loc[veto.index[veto.cg], "n"].eq(4).all()
    for cut in ("strict", "relaxed"):
        apertures = results["completed"]["common_quartets"][cut]
        for key, limit in [("angular", 3 * veto.radius), ("r072", 0.72), ("r100", 1.0)]:
            row = apertures[key]
            selected = veto[veto.cg & (veto.radius <= limit) & (veto[cut] > limit)]
            v = satellites[satellites.host.isin(selected.index)]
            assert row["cg_hosts"] == v.host.nunique()
            if key == "angular":
                actual = 3 * selected.loc[v.host.unique(), "radius"].median()
                assert actual == pytest.approx(row["cg_median_aperture"])
            for side, part in [("low", v[v.mass < 10]), ("high", v[v.mass >= 10])]:
                after, before = row[side], row["before"][side]
                assert after["n"] == before["n"] == len(part)
                assert after["events"] == before["events"] == part.Q.sum()
                assert after["shift"]["estimate"] == pytest.approx(before["expected"] - after["expected"])
            joint = row["high"]["joint"]
            assert joint["events"] == (part.Q * part.E).sum()
            # With the same cut on both sides, the neighbour distance hardly changes the excess.
            assert abs(joint["distance"]["estimate"] - joint["radial"]["estimate"]) < 1.1
            assert min(joint[k]["estimate"] for k in ("radial", "distance")) > 9
            assert joint["direct"]["estimate"] > 0


def test_quartet_matching_requires_three_hosts_in_the_same_bgg_range():
    from src.cores import halo, quartet_control

    # All galaxies coincide in the four continuous variables. Only the
    # main-range satellite has three distinct ordinary hosts in its range.
    sample = pd.DataFrame(dict(
        objid=np.arange(8), host=[-2, -1, 1, 2, 3, 4, 5, 5], cg=[1, 1] + [0] * 6,
        extra=[0, 1, 0, 0, 0, 1, 1, 1], mass=10.4, zbg=0.03, halo=13.0, log_x=-0.5,
        E=[1, 0, 0, 0, 0, 1, 1, 1], Q=1,
    ))
    a, b = sample.iloc[:2], sample.iloc[2:]
    assert halo._match_indices(a, b)[0] == [0, 1]
    keep, matches = halo._match_indices(a, b, calipers=quartet_control.CALIPERS)
    assert keep == [0] and set(matches[0]) == {0, 1, 2}
    fit = halo._matching(sample, calipers=quartet_control.CALIPERS)
    assert fit["n"] == 1 and fit["control_hosts"] == 3
    assert fit["E"]["estimate"] == pytest.approx(100.)


def test_quartet_direct_matches_and_paired_aperture_shifts(results, satellites):
    q = results["completed"]["common_quartets"]
    # Separating the BGG ranges affects both the reported target counts and
    # the bootstrap. The angular cut formerly admitted 80 targets at 3 mag.
    rows = [q[cut][key]["high"] for cut in ("strict", "relaxed") for key in ("angular", "r072", "r100")]
    assert [row["direct_targets"] for row in rows] == [71, 76, 59, 96, 85, 69]
    assert rows[0]["joint"]["direct"] == pytest.approx(dict(estimate=8.611, low=-6.236, high=23.176), abs=.001)
    assert [i for i, row in enumerate(rows) if row["joint"]["direct"]["low"] < 0] == [0, 2, 5]
    veto = pd.read_csv(OUT / "completed_quartet_vetoes.csv")
    both = veto[veto.cg & (veto.radius <= 1) & (veto.strict > 1) & (veto.strict > 3 * veto.radius)]
    targets = satellites[satellites.host.isin(both.host)]
    for side, high, estimate, halfwidth in (("low", False, 7.145, 5.817), ("high", True, 1.274, 6.747)):
        v = targets[targets.mass.ge(10) == high]
        pair = q["common_r100"][side]
        assert pair["n"] == len(v)
        assert pair["events"] == ((v.Q * v.E).sum() if high else v.Q.sum())
        shift = pair["shift"]
        assert shift["estimate"] == pytest.approx(pair["angular"]["estimate"] - pair["r100"]["estimate"])
        assert shift["estimate"] == pytest.approx(estimate, abs=.001)
        assert (shift["high"] - shift["low"]) / 2 == pytest.approx(halfwidth, abs=.001)


def test_veto_excludes_members_and_velocity_interlopers():
    from src.cores.quartet_control import neighbour_table

    sky = pd.DataFrame(dict(
        objid=np.arange(7), raj2000=[150.01, 149.99, 150., 150., 150.005, 150.02, 150.025],
        dej2000=[0., 0., 0.01, -0.01, 0., 0., 0.], zcmb=[0.03]*4 + [0.05, 0.03, 0.03],
        mag_r=[14., 15., 16., 16.9, 14., 16.9, 16.],
    ))
    members = sky.iloc[:4][["objid"]].assign(host=1, r200=450.)
    q = neighbour_table(members, sky).loc[1]
    assert q.strict / q.radius == pytest.approx(2, rel=1e-5)
    assert q.relaxed / q.radius == pytest.approx(2.5, rel=1e-5)


def test_nearest_neighbour_skips_the_core_and_faint_or_distant_galaxies():
    from src.cores.quartet_control import nearest_neighbour

    step = np.rad2deg(100 / COSMO.angular_diameter_distance(0.03).to_value("kpc"))  # 100 kpc
    # The BGG, a member of its core, a galaxy too faint, one at another redshift and two neighbours.
    sky = pd.DataFrame(dict(
        objid=np.arange(6), raj2000=150 + step * np.array([0, 0.5, 1, 2, 3, 4]), dej2000=0.0,
        zcmb=[0.03, 0.03, 0.03, 0.04, 0.0305, 0.03], absmag_r=[-22.0, -20.0, -18.9, -21.0, -19.1, -23.0],
    ))
    bgg = pd.DataFrame(dict(objid=0, RA=150.0, Dec=0.0, z=0.03, M_BGG=-22.0, r200=400.0), index=[7])
    core = {7: {0, 1}}
    assert nearest_neighbour(bgg, core, sky)[7] == pytest.approx(0.75, rel=1e-4)
    assert nearest_neighbour(bgg, core, sky, gap=2.0)[7] == pytest.approx(1, rel=1e-4)
    assert nearest_neighbour(bgg, core, sky, window=100.0)[7] == pytest.approx(1, rel=1e-4)
    assert np.isinf(nearest_neighbour(bgg, {7: set(range(6))}, sky)[7])


def test_groups_with_the_same_neighbour_distance(results, satellites):
    """The fit at fixed distance keeps every satellite, and the distances support what the text says."""
    from scipy.stats import mannwhitneyu

    x = results["completed"]
    n, counts = x["neighbours"], x["isolation"]["host_counts"]["combined"]
    d = pd.read_csv(OUT / "completed_neighbours.csv").set_index("host", verify_integrity=True)
    cg, ordinary, passing = d[d.cg == 1], d[d.cg == 0], d[d.isolated.eq(True)]
    assert set(satellites.host) == set(cg.index) and len(ordinary) == counts["total_hosts"]
    assert len(passing) == counts["iso_hosts"] and set(passing.index) <= set(ordinary.index)
    for key, part in [("cg", cg), ("ordinary", ordinary), ("isolated_quartet", passing)]:
        assert n["groups"][key]["n"] == len(part)
        assert n["groups"][key]["median"] == pytest.approx(part.distance.median(), rel=1e-6)
    far = satellites[satellites.host.map(d.distance) > 1]
    for side, part in [("low", far[far.mass < 10]), ("high", far[far.mass >= 10])]:
        fixed, free, beyond = n["fixed"][side], x["combined"][side], n["beyond_r200"][side]
        assert (beyond["n"], beyond["events"]) == (len(part), part.Q.sum())
        for key in ("n", "events", "controls", "hosts"):
            assert fixed[key] == free[key]
        for y in ("Q", "E"):
            assert n["shift"][side][y]["estimate"] == pytest.approx(fixed[y]["estimate"] - free[y]["estimate"])
    # Legacy distance in halo radii. Compare medians and the selected angular subsample.
    groups = {key: row["median"] for key, row in n["groups"].items()}
    assert abs(groups["cg"] - groups["ordinary"]) < 0.05
    assert mannwhitneyu(cg.distance, ordinary.distance).pvalue > 0.1
    assert 1.7 < groups["isolated_quartet"] / groups["cg"] < 2
    # Regression check for the original scaled-distance fit. This ratio is descriptive.
    deficit = x["combined"]["low"]["Q"]["estimate"]
    assert 0.2 < -n["shift"]["low"]["Q"]["estimate"] / deficit < 0.3
    assert n["fixed"]["low"]["Q"]["high"] < 0
    assert all(0.6 < row["low"]["estimate"] / deficit < 0.9 for row in n["variants"].values())
    # Point estimates for the three apertures. All intervals include zero.
    quartets = x["common_quartets"]["strict"]
    assert all(v["low"]["Q"]["low"] < 0 < v["low"]["Q"]["high"] for v in quartets.values())
    assert quartets["angular"]["low"]["Q"]["estimate"] > 0
    assert max(row["low"]["Q"]["estimate"] for row in (quartets["r072"], quartets["r100"], n["beyond_r200"])) < -3.5


def test_left_out_groups_complete_the_catalogue(results, restored):
    u, total = results["completed"]["unselected_hmcg"], results["completed"]["selection"]["total"]
    assert u["n_left_out"] == u["n_dropped"] + u["n_multi"] + u["n_diff_bgg"] == len(restored) - total
    for side in ("low", "high"):
        for key in ("n", "events", "hosts"):
            assert u["selected"][side][key] + u["left_out"][side][key] == u["all_257"][side][key]
            assert u["only_multi"][side][key] + u["not_multi"][side][key] == u["left_out"][side][key]
    # The two sets differ at low mass only, and the velocity dispersion does not explain it.
    gap = u["selected_minus_left_out"]
    assert u["left_out"]["low"]["Q"]["estimate"] > 0 and gap["low"]["Q"]["high"] < 0
    assert gap["high"]["Q"]["low"] < 0 < gap["high"]["Q"]["high"]
    assert u["med_sigma_left_out"] > u["med_sigma_selected"]
    assert u["same_dispersion"]["free"]["high"] < 0 and u["same_dispersion"]["fixed"]["high"] < 0
    # The whole catalogue shows no established deficit.
    assert u["selected"]["low"]["Q"]["high"] < 0 < u["all_257"]["low"]["Q"]["high"]


def test_other_measures_of_massive_quenched_early_types(results, satellites):
    from src.cores.common import parent_catalogue

    env = results["completed"]["physical"]
    known = parent_catalogue().set_index("objid")
    high = satellites[(satellites.extra == 0) & (satellites.mass >= 10)]
    auto = env["auto"]
    classified = known.index[known[["DS", "sersic", "ell", "s0"]].notna().all(axis=1)]
    assert auto["n"] == high.objid[high.host > 0].isin(classified).sum()
    # The light profile alone does not establish the excess.
    assert auto["E"]["low"] > 0 and auto["DS"]["low"] > 0 > auto["sersic"]["low"]


def test_restricting_recovery_and_fixing_the_quartet_sample(results, restored, satellites):
    x = results["completed"]
    omit = restored.index[restored.recovered & (restored.nlim.gt(1) | restored.missing.eq(0))]
    conservative = x["conservative_recovery"]
    assert sorted(omit) == conservative["omitted"]
    low = satellites[satellites.mass < 10]
    part = low[~low.unit.isin(omit)]
    assert (len(part), part.Q.sum()) == (conservative["low"]["n"], conservative["low"]["events"])
    assert low[low.unit.isin(restored.index[restored.recovered & restored.missing.eq(0)])].empty
    veto = pd.read_csv(OUT / "completed_quartet_vetoes.csv")
    both = veto[veto.cg & (veto.radius <= 0.72) & (veto.strict > 0.72) & (veto.strict > 3 * veto.radius)]
    targets = low[low.host.isin(both.host)]
    pair = x["common_quartets"]["common_low"]
    assert (len(targets), targets.Q.sum()) == (pair["n"], pair["events"])
    assert pair["angular"]["direct"]["n"] == pair["r072"]["direct"]["n"] == pair["direct_targets"]
    assert pair["shift"]["estimate"] == pytest.approx(pair["angular"]["fit"]["estimate"] - pair["r072"]["fit"]["estimate"])


def test_physical_isolation_and_galaxy_roles(results, satellites):
    """Check distances and categories directly from galaxy/host rows."""
    x = results["completed"]
    env = x["physical"]
    d = pd.read_csv(OUT / "completed_neighbours.csv", dtype={"neighbour_objid": "int64"}).set_index("host")
    assert d.distance_kpc.gt(0).all() and np.isfinite(d.distance_kpc).all()
    assert d.loc[d.index < 0, "internal"].isna().all()
    # The next neighbour replaces the first when that one is the ordinary satellite itself.
    assert d.second_kpc.ge(d.distance_kpc).all()
    for key, side, outcome in (("", "low", "Q"), ("_high", "high", "joint")):
        reference = env["pooled"][side]
        assert 0 < env["self_count" + key] < reference["controls"] / 10
        assert env["leave" + key]["estimate"] == pytest.approx(reference[outcome]["estimate"], abs=0.5)
    cg = d[(d.cg == 1) & (d.index > 0)]
    assert cg.internal.sum() == env["groups"]["catalogue"]["internal"]
    assert cg.distance_kpc.median() == pytest.approx(env["groups"]["catalogue"]["median"])
    assert not satellites.objid.eq(satellites.host.map(d.neighbour_objid)).any()
    scaled = satellites.host.map(d.distance_kpc) / satellites.r200
    assert np.minimum(scaled.values, 6.) == pytest.approx(np.minimum(satellites.host.map(d.distance), 6.).values)
    for name, mask in (("catalogue", satellites.host > 0), ("recovered", satellites.host < 0),
                       ("pooled", satellites.host.notna())):
        for mass, side in (("low", satellites.mass < 10), ("high", satellites.mass >= 10)):
            ref, sub = env[name][mass], satellites[mask & side]
            assert (ref["n"], ref["early"], ref["joint_count"]) == (len(sub), sub.E.sum(), (sub.E * sub.Q).sum())
            assert ref["direct"]["n"] <= ref["direct"]["n_base"] <= ref["n"]
            assert ref["direct"]["joint"]["events"] <= ref["direct"]["E"]["events"]
            for y in ("Q", "E", "joint"):
                r = ref["direct"][y]
                assert r["after"]["estimate"] - r["before"]["estimate"] == pytest.approx(r["shift"]["estimate"])
    assert x["selection"]["different_bgg"] + x["selection"]["same_bgg_excluded"] == x["unselected_hmcg"]["n_diff_bgg"]


def test_distance_sensitivities_keep_the_intended_targets(results, restored, satellites):
    x = results["completed"]
    checks = x["distance_checks"]
    groups = pd.read_csv(OUT / "completed_groups.csv").set_index("host")
    quartets = groups.index[groups.n.eq(4)]
    # Apply the extension's apparent flux limit to reconstructed BGGs in the
    # same photometry, keeping the BGG whose Tempel magnitude is unavailable.
    faint = restored[restored.recovered & (restored.M1 >= M_LIM)]
    apparent = faint.bgg.map(C.quartet_control._sky().set_index("objid").mag_r)
    flux = checks["flux"]
    assert (flux["n"], flux["available"]) == (len(faint), apparent.notna().sum())
    assert flux["limit"] == 14.77
    assert x["original_host_overlap"]["omitted"] == [335]
    assert flux["units"] == sorted(apparent.index[apparent > flux["limit"]]) == [102, 345]
    for side, part in (("low", satellites[satellites.mass < 10]), ("high", satellites[satellites.mass >= 10])):
        reference = x["physical"]["pooled"][side]
        assert checks["quartets"][side]["n"] == part.host.isin(quartets).sum()
        assert checks["quartets"][side]["controls"] < reference["controls"]
        assert flux[side]["n"] == (~part.unit.isin(flux["units"])).sum()
        assert flux[side]["controls"] == reference["controls"]
        # One CG shares a Lim host with another CG of the sample.
        kept = checks["no_overlap"][side]
        assert (kept["n"], kept["controls"]) == (part.unit.ne(335).sum(), reference["controls"])
        for variant in ("linear_radius", "quadratic_radius"):
            row = checks[variant][side]
            assert (row["n"], row["controls"]) == (len(part), reference["controls"])
    assert checks["quartets"]["low"]["estimate"] == pytest.approx(-8.580, abs=0.001)
    assert checks["quartets"]["high"]["estimate"] == pytest.approx(10.346, abs=0.001)


def test_joint_results_match_physical_fits_and_observed_classes(results, satellites):
    x = results["completed"]
    joint = x["joint"]
    for side, outcome in (("low", "Q"), ("high", "joint")):
        row = joint[side]
        for key, sample in (("distance", "pooled"), ("matched", "catalogue"), ("recovered", "recovered")):
            model = x["physical"][sample][side]
            assert row[key]["n"] == model["n"]
            for term in ("estimate", "low", "high"):
                assert row[key][term] == pytest.approx(model[outcome][term])
        assert row["strict"]["n"] == x["conservative_recovery"][side]["n"]
        assert row["uniform"]["n"] == x["uniform"][side]["n"]
        assert row["shift"]["estimate"] == pytest.approx(row["distance"]["estimate"] - row["radial"]["estimate"])
    high = satellites[satellites.mass >= 10]
    states = joint["multinomial"]
    for key, q, e in (("active_spiral", 0, 0), ("active_early", 0, 1),
                      ("quenched_spiral", 1, 0), ("joint", 1, 1)):
        assert states[key]["observed"] == pytest.approx(100 * (high.Q.eq(q) & high.E.eq(e)).mean())
    assert sum(state["expected"] for state in states.values()) == pytest.approx(100)
    assert joint["high"]["difference"]["estimate"] == pytest.approx(-13.891, abs=0.001)
    assert joint["high"]["uniform_difference"]["estimate"] == pytest.approx(-13.743, abs=0.001)
    assert joint["missing"]["cg"] == {"n": 19, "quenched": 14}
    assert joint["missing"]["ordinary"] == {"n": 144, "quenched": 92}


def test_galaxy_role_interaction_uses_paired_host_variance(results):
    from src.cores import models

    data = results["completed"]["physical"]
    for name in ("catalogue", "pooled"):
        arms = data["roles"][name]
        assert arms["all"]["satellite"] == data[name]["high"]["E"]
        for key, row in arms.items():
            s, b, d = (row[k] for k in ("satellite", "bgg", "difference"))
            assert d["estimate"] == pytest.approx(s["estimate"] - b["estimate"])
            def variance(r):
                return ((r["high"] - r["estimate"]) / models.Z95) ** 2
            assert variance(d) == pytest.approx(variance(s) + variance(b) - 2*row["covariance"])
            if key != "all":
                for sample in ("cg", "ordinary"):
                    a = row[sample]
                    assert a["common_hosts"] == a["satellite_hosts"] == a["bggs"]
