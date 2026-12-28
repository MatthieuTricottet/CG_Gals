"""Checks of the joint Q and E endpoint and comparisons with shared hosts."""

import numpy as np
import pandas as pd
import pytest

from src.cores import joint, models, stellar_mass as sm


@pytest.fixture(scope="module")
def samples():
    """Two satellites per mass range in each host, in both luminosity ranges."""
    rng = np.random.default_rng(216)
    hosts = np.r_[np.arange(-60, 0), np.arange(1, 241)]
    host = np.repeat(hosts, 4)
    n = len(host)
    mass = 9.5 + np.tile([0, 0, 1, 1], len(hosts)) + rng.uniform(-0.49, 0.49, n)
    frame = pd.DataFrame(dict(
        host=host, cg=(host <= 60).astype(int), sat=1, mass=mass, extra=host % 2, Nelig=5,
        Q=rng.integers(2, size=n), E=rng.integers(2, size=n),
        halo=rng.normal(13, 0.3, len(hosts)).repeat(4), zbg=rng.uniform(0.01, 0.045, len(hosts)).repeat(4),
        r=rng.uniform(20, 630, n), r200=450,
    ))
    full = sm.halo_terms(frame)
    # Omit some high-mass recovered satellites from the uniform sample.
    uniform = full[~((host < -50) & (mass > 10))]
    distances = pd.Series(rng.uniform(160, 900, len(hosts)), index=hosts)
    missing = full.iloc[[2, 6, 482, 486, 490]].assign(Q=[1, 0, 1, 1, 1], E=np.nan)
    # No distance measured for the last host, no morphology for these satellites.
    ssfr = pd.concat([full, missing, missing.iloc[:1].assign(host=-100)], ignore_index=True)
    return full, uniform, ssfr, distances, [1, 2, 3]


@pytest.fixture(scope="module")
def results(samples):
    return joint.diagnostics(*samples)


def test_routes_and_sensitivity_keep_the_correct_satellites(samples, results):
    frame, uniform, _, _, omitted = samples
    for side, high in (("low", False), ("high", True)):
        row = results[side]
        cg = frame[(frame.cg == 1) & (frame.mass.ge(10) == high)]
        events = cg.Q * cg.E if high else cg.Q
        assert row["distance"]["n"] == row["radial"]["n"] == len(cg)
        assert row["distance"]["events"] == row["radial"]["events"] == events.sum()
        assert row["strict"]["events"] == events[~cg.host.isin([-i for i in omitted])].sum()
        assert row["strict"]["n"] == len(cg) - 2 * len(omitted)
        assert row["uniform"]["n"] == ((uniform.cg == 1) & (uniform.mass.ge(10) == high)).sum()
        assert row["shift"]["estimate"] == pytest.approx(row["distance"]["estimate"] - row["radial"]["estimate"])
        assert row["difference"]["estimate"] == pytest.approx(
            row["recovered"]["estimate"] - row["matched"]["estimate"])
    assert results["low"]["uniform_difference"] == pytest.approx(results["low"]["difference"])
    assert results["high"]["uniform_difference"]["estimate"] != pytest.approx(
        results["high"]["difference"]["estimate"])


def test_route_difference_cancels_the_shared_ordinary_influence(monkeypatch, samples):
    full = samples[0]

    def scores(v, outcome, terms):
        assert set(v.loc[v.cg == 0, "host"]) == set(range(61, 241))
        if terms == sm.COMBINED:
            return -1.0, pd.Series({-2: 1.0, 61: -4.0, 62: 2.0})
        if (v.host > 0).all():
            return 5.0, pd.Series({2: 2.0, 61: -4.0, 62: 1.0})
        return -2.0, pd.Series({-2: 1.0, 61: -4.0, 62: 3.0})

    # Give both luminosity subsets the same controls for this artificial example.
    monkeypatch.setattr(joint, "_samples", lambda frame: dict(
        combined=frame, matched=frame[frame.host > 0], recovered=frame[(frame.cg == 0) | (frame.host < 0)]))
    monkeypatch.setattr(joint.sm, "_diff", scores)
    row = joint._endpoint(full, full, "Q", [])
    for name in ("difference", "uniform_difference"):
        assert row[name]["estimate"] == -7
        # Host 61 cancels. Host 62 contributes 3 - 1, and the two CG hosts enter once.
        assert row[name]["high"] == pytest.approx(-7 + models.Z95 * np.linalg.norm([2, 1, 2]))


def test_radial_joint_keeps_both_outcomes_and_the_covariance_across_mass(samples, results):
    t = samples[0]
    t = t.assign(joint=t.E * t.Q)
    for name, mask in (("main", t.extra == 0), ("extension", t.extra == 1),
                       ("matched", t.host > 0), ("recovered", t.host < 0), ("combined", t.cg == 1)):
        out = results["radial_joint"][name]
        g = t[(t.cg == 1) & mask]
        for side, v in (("low", g[g.mass < 10]), ("high", g[g.mass >= 10])):
            assert (out[side]["events"], out[side]["n"]) == (v.joint.sum(), len(v))
            assert out[side]["observed"] == pytest.approx(out[side]["expected"] + out[side]["estimate"])
        assert out["change"]["estimate"] == pytest.approx(out["high"]["estimate"] - out["low"]["estimate"])
    ordinary = sm._contrasts(t.assign(Q=t.joint), sm.COMBINED)
    assert results["radial_joint"]["combined"]["change"] == pytest.approx(ordinary["change"]["Q"])
    assert results["radial_joint"]["combined"]["high"] == pytest.approx(results["high"]["radial"])


def test_quenched_low_mass_satellites_by_class(samples, results):
    t = samples[0]
    a = t[(t.cg == 1) & (t.mass < 10)]
    x = results["quenched_by_class"]
    assert x["spiral"]["events"] == ((a.Q == 1) & (a.E == 0)).sum()
    assert x["early"]["events"] == ((a.Q == 1) & (a.E == 1)).sum()
    assert x["spiral"]["events"] + x["early"]["events"] == results["low"]["distance"]["events"]
    assert x["recovered_spirals"] == ((a.Q == 1) & (a.E == 0) & (a.host < 0)).sum()
    assert x["difference"]["estimate"] == pytest.approx(x["spiral"]["estimate"] - x["early"]["estimate"])


def test_morphology_scenarios_only_reclassify_missing_votes_in_hosts_with_distance(results):
    m = results["missing"]
    assert m["cg"] == {"n": 2, "quenched": 1}
    assert m["ordinary"] == {"n": 3, "quenched": 3}
    measured = results["high"]["distance"]
    assert m["all_early"]["n"] == m["all_spiral"]["n"] == measured["n"] + 2
    assert m["all_early"]["events"] == m["favourable"]["events"] == measured["events"] + 1
    assert m["all_spiral"]["events"] == m["adverse"]["events"] == measured["events"]
    assert m["adverse"]["estimate"] < m["all_spiral"]["estimate"] < m["favourable"]["estimate"]


def test_multinomial_intervals_against_host_counts():
    # With just two intercepts the fitted probabilities are the two empirical
    # distributions, and the host sandwich for each share has a closed form.
    state = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3])
    v = pd.DataFrame(dict(host=np.arange(len(state)) // 2, cg=np.arange(len(state)) >= 12,
                          Q=state // 2, E=state % 2, joint=state == 3, sat=1))
    scores, spirals = joint._multinomial(v, [])
    n, h, k = len(v), v.host.nunique(), 2 * 3
    correction = (h / (h - 1)) * ((n - 1) / (n - k))
    for i, name in enumerate(("active_spiral", "active_early", "quenched_spiral", "joint")):
        fraction = pd.Series(state == i).groupby(v.cg).transform("mean")
        influence = ((state == i) - fraction).groupby(v.host).sum() * (100 / 12)
        se = np.linalg.norm(influence) * np.sqrt(correction)
        delta = 100 * (fraction.iloc[-1] - fraction.iloc[0])
        assert scores[name]["estimate"] == pytest.approx(delta)
        assert scores[name]["high"] == pytest.approx(delta + models.Z95 * se)
    assert sum(row["expected"] for row in scores.values()) == pytest.approx(100)
    assert sum(row["estimate"] for row in scores.values()) == pytest.approx(0)
    value = pd.Series((state == 0).astype(float) - (state == 2))
    influence = (value - value.groupby(v.cg).transform("mean")).groupby(v.host).sum() * (100 / 12)
    assert spirals["estimate"] == pytest.approx(scores["active_spiral"]["estimate"] - scores["quenched_spiral"]["estimate"])
    assert spirals["high"] - spirals["estimate"] == pytest.approx(models.Z95 * np.linalg.norm(influence) * np.sqrt(correction))


def _galaxies(ordinary, compact):
    """One galaxy per host, from the numbers of active spirals, active early types, quenched spirals and both."""
    state = np.repeat(np.tile(np.arange(4), 2), [*ordinary, *compact])
    return pd.DataFrame(dict(host=np.arange(len(state)), cg=np.arange(len(state)) >= sum(ordinary),
                             Q=state // 2, E=state % 2, joint=state == 3, sat=1))


def test_gas_removal_at_fixed_class_leaves_the_early_type_fraction():
    # A fifth of the star-forming galaxies of each class are quenched.
    row = joint.early_types(_galaxies([40, 10, 20, 30], [32, 8, 28, 32]), radial=[], distance=[])
    assert row["distance"]["estimate"] == pytest.approx(0, abs=1e-6)
    assert row["spirals"]["estimate"] == pytest.approx(100 * (28 / 60 - 20 / 60))
    # The same number, but the quenched spirals become early types.
    row = joint.early_types(_galaxies([40, 10, 20, 30], [32, 8, 20, 40]), radial=[], distance=[])
    assert (row["distance"]["n"], row["distance"]["events"]) == (100, 48)
    assert row["distance"]["estimate"] == row["radial"]["estimate"] == pytest.approx(8)


def test_association_uses_the_cg_by_quenching_interaction():
    # One galaxy per host. In this saturated case each odds ratio follows from four counts.
    v = _galaxies([40, 10, 20, 30], [32, 8, 20, 40])
    out = joint.early_types(v, radial=[], distance=[])
    ratio = (32 * 40 / (8 * 20)) / (40 * 30 / (10 * 20))
    se = np.sqrt(sum(1 / n for n in (40, 10, 20, 30, 32, 8, 20, 40)) * len(v) / (len(v) - 4))
    test = out["association"]
    assert test["ratio"] == pytest.approx(ratio)
    assert test["high"] == pytest.approx(ratio * np.exp(models.Z95 * se))
    assert out["among_quenched"]["estimate"] == pytest.approx(100 * (40 / 60 - 30 / 50))


def test_fixed_ssfr_and_mass_checks_change_one_cut_at_a_time(samples):
    v = samples[0].copy()
    v = v.assign(joint=v.Q * v.E, lssfr=np.random.default_rng(16).choice([-12., -11., -10.], len(v)))
    rows = joint.threshold_checks(v, sm.COMBINED, "lssfr")
    for key, row in rows["mass"].items():
        a = v[v.mass.ge(float(key)) & v.cg.eq(1)]
        assert (row["n"], row["events"]) == (len(a), a.joint.sum())
    a = v[v.mass.ge(10) & v.cg.eq(1)]
    for key, row in rows["ssfr"].items():
        assert row["n"] == len(a)
        assert row["events"] == (a.lssfr.le(float(key)) & a.E.eq(1)).sum()
