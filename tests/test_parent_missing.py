"""GZ1 and photometric sensitivity of the parent-catalogue comparison."""

import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as api

from src.cores import halo, parent_missing as pm, stellar_mass as sm
from src.cores.common import OUT
from tests.test_radial_effect import _check, _difference, _fit


@pytest.fixture(scope="module")
def samples():
    rng = np.random.default_rng(77)
    hosts = np.r_[np.arange(-100, 0), np.arange(1, 401)]
    host = np.repeat(hosts, 4)
    n = len(host)
    log_r = rng.uniform(1, 3, n)
    ld = rng.uniform(2, 3, len(hosts)).repeat(4)
    luminosity = rng.uniform(-22, -19, n)
    # The photometric mass calibration has a known, exact solution.
    mass = 10.1 - 0.4 * (luminosity + 20)
    raw = pd.DataFrame(dict(
        objid=np.arange(n), host=host, cg=(host < 0).astype(int), mass=mass, m2=(mass - 10.5) ** 2,
        zbg=rng.uniform(0.01, 0.045, len(hosts)).repeat(4), log_r=log_r, bend_r=np.maximum(0, log_r - 2.2),
        extra=host % 2, ld=ld, ld2=ld**2, M_r=luminosity, colour=rng.uniform(0.4, 0.9, n),
        Q=rng.integers(2, size=n).astype(float), E=rng.integers(2, size=n).astype(float)))
    raw.loc[[1, 2, 201, 202, 401], ["mass", "m2", "Q", "E"]] = np.nan
    raw.loc[[1, 2, 201, 202, 401], "M_r"] = [-21, -19, -21, -21, -21]
    raw.loc[202, "colour"] = 1.4  # unusable colour
    raw.loc[201, "colour"] = 1.1  # valid, outside the ordinary calibration support
    raw.loc[1, "E"] = 1.0  # a GZ1 class but no spectrum
    raw.loc[3, "Q"] = np.nan  # known mass and GZ1 class
    raw.loc[[4, 204, 404], ["M_r", "mass", "m2", "Q", "E"]] = [-21, 10.5, 0, 1, np.nan]
    raw.loc[raw.host == 400, ["ld", "ld2"]] = np.nan
    complete = set(range(-100, -50))
    return raw, complete, pm.diagnostics(raw, complete)


def test_spectra_and_morphologies_have_different_denominators(samples):
    raw, complete, out = samples
    c = out["census"]
    assert c["ordinary"]["hosts"] == 399 and c["ordinary"]["n"] == 399 * 4
    assert (c["all"]["missing_q"], c["all"]["missing_both"], c["all"]["no_colour"]) == (5, 4, 1)
    high = raw[raw.mass.ge(10) & raw.Q.notna() & raw.cg.eq(1)]
    for key, v in (("complete", high[high.host.isin(complete)]), ("incomplete", high[~high.host.isin(complete)])):
        assert c[key]["missing_e"] == c[key]["quenched_missing_e"] == 1
        assert c[key]["high"] == out["q_only"][key]["n"] == len(v)
        assert out["q_only"][key]["events"] == v.Q.sum()
        for scenario in ("all_early", "all_spiral", "adverse", "incomplete_early"):
            assert out[scenario][key]["n"] == len(v)
            extra = scenario == "all_early" or (scenario == "incomplete_early" and key == "incomplete")
            assert out[scenario][key]["events"] == (v.Q * v.E).sum() + extra
    assert out["adverse"]["all"]["estimate"] < out["all_spiral"]["all"]["estimate"]


def test_common_controls_in_the_gz1_sensitivity(samples):
    raw, complete, out = samples
    high = raw[raw.mass.ge(10) & raw.Q.notna() & raw.ld.notna()]
    high = high.assign(joint=high.Q * high.E.fillna(1 - high.cg))
    ordinary = high.cg.eq(0)
    yes = sm._diff(high[ordinary | high.host.isin(complete)], "joint", pm.TERMS)
    no = sm._diff(high[~high.host.isin(complete)], "joint", pm.TERMS)
    assert out["adverse"]["difference"] == pytest.approx(halo._interval(halo._difference(no, yes)))


def test_photometry_only_adds_massive_companions_without_mass_and_ssfr(samples):
    raw, complete, out = samples
    p = out["photo"]
    assert p["scatter"] == pytest.approx(0, abs=1e-10)
    assert p["mass_fit"] == 399 * 4 - 1 and p["joint_fit"] == p["mass_fit"] - 1
    assert p["extrapolated"] == 1
    for key in ("complete", "incomplete", "ordinary"):
        assert out["census"][key]["added"] == 1
    # Object 2 falls below the threshold and object 202 lacks a usable colour.
    classified = raw[raw.mass.ge(10) & raw.cg.eq(1) & raw.Q.notna() & raw.E.notna()]
    assert p["all"]["n"] == len(classified) + 2
    assert p["all"]["events"] == pytest.approx(
        out["all_spiral"]["all"]["events"] + 2 * out["census"]["all"]["probability"] / 100)
    assert p["difference"]["estimate"] == pytest.approx(p["incomplete"]["estimate"] - p["complete"]["estimate"])
    assert p["inside"]["estimate"] != pytest.approx(p["difference"]["estimate"])
    # Changing measured CG outcomes cannot change an ordinary-only calibration.
    changed = raw.copy()
    mask = changed.cg.eq(1)
    changed.loc[mask, "E"] = 1 - changed.E[mask]
    reversed_classes = pm.diagnostics(changed, complete)
    assert reversed_classes["census"] == out["census"]
    for key, keep in (("complete", classified.host.isin(complete)), ("incomplete", ~classified.host.isin(complete))):
        check = p["check"][key]
        assert check["n"] == keep.sum()
        assert check["observed"] == pytest.approx(100 * (classified.Q[keep] * classified.E[keep]).mean())
        assert check["predicted"] == reversed_classes["photo"]["check"][key]["predicted"]


def test_photometric_contrasts_from_the_table():
    """Repeat both calibrations and the fits with statsmodels, then the case where every addition is a quenched early type."""
    t = pd.read_csv(OUT / "completed_parent.csv").dropna(subset=["ld"])
    stored = json.loads((OUT / "results.json").read_text())["completed"]["parent_sample"]["missing"]["photo"]
    usable, ordinary = t.colour.between(0, 1.3) & t.M_r.notna(), t.cg.eq(0)
    x = api.add_constant(pd.DataFrame(dict(m=t.M_r, c=t.colour, mm=t.M_r**2, cc=t.colour**2, mc=t.M_r * t.colour)))
    known = usable & ordinary & t.mass.notna() & t.Q.notna()
    mass = api.OLS(t.mass[known], x[known]).fit().predict(x)
    both = known & t.E.notna()
    chance = api.GLM((t.Q * t.E)[both], x[both], family=api.families.Binomial()).fit().predict(x)
    added = usable & t.mass.isna() & t.Q.isna() & mass.ge(10)
    measured = t.mass.ge(10) & t.Q.notna() & t.E.notna()
    v = t.assign(mass=t.mass.where(~added, mass), joint=(t.Q * t.E).where(~added, chance))[added | measured]
    v = v.assign(m2=(v.mass - 10.5) ** 2)
    sure = v.assign(joint=v.joint.where(~(v.complete.eq(False) & v.cg.eq(1) & v.Q.isna()), 1.0))
    # GZ1 spirals cannot be quenched early types, among the companions or among the ordinary satellites.
    spiral = v.Q.isna() & v.E.eq(0)
    kept = sure.assign(joint=sure.joint.where(~spiral, 0.0))
    assert stored["all_but_spirals"]["spirals"] == (spiral & v.cg.eq(1) & v.complete.eq(False)).sum() > 0
    for frame, row in ((v, stored["difference"]), (sure, stored["all_joint"]), (kept, stored["all_but_spirals"])):
        fits = [_fit(u, pm.TERMS, u.joint) for u in (frame[frame.cg.eq(0) | frame.complete.eq(arm)] for arm in (False, True))]
        _check(row, *_difference(*fits))
    assert stored["difference"]["estimate"] < stored["all_but_spirals"]["estimate"] < stored["all_joint"]["estimate"]


def test_parent_table_reproduces_the_catalogue_sensitivity():
    raw = pd.read_csv(OUT / "completed_parent.csv")
    groups = set(raw.host[raw.complete & raw.cg.eq(1)])
    result = pm.diagnostics(raw, groups)
    published = json.loads((OUT / "results.json").read_text())["completed"]["parent_sample"]
    for key in ("complete", "incomplete"):
        counts = result["census"][key]
        measured = published[key]["high"]["n"]
        assert counts["high"] - counts["missing_e"] == measured
        assert result["photo"][key]["n"] == measured + counts["added"]
        assert result["photo"]["check"][key]["n"] == measured
    for scenario in ("q_only", "all_early", "all_spiral", "adverse", "incomplete_early", "photo"):
        for key in ("all", "difference"):
            assert result[scenario][key] == pytest.approx(published["missing"][scenario][key], abs=1e-7)
    massive = raw[raw.cg.eq(1) & raw.classified & raw.mass.ge(10.6)]
    for key, arm in (("complete", True), ("incomplete", False)):
        assert result["census"][key]["classified_ge106"] == massive.complete.eq(arm).sum()
