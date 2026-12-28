"""GZ1 and photometric sensitivity of the parent-catalogue comparison."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.cores import halo, parent_missing as pm, stellar_mass as sm
from src.cores.common import OUT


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


def test_photometry_only_adds_massive_companions_without_any_measurements(samples):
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


def test_break_even_shifts_only_imputed_incomplete_logits(monkeypatch):
    """A fixed reference gives a closed-form mean probability at the crossing."""
    t = pd.DataFrame(dict(complete=[True, False, False, False, False], incomplete=[False, True, True, True, False],
                          missing_both=[True, False, True, True, True], eta=[0, np.nan, -1, 1, -2],
                          joint=[0.5, 0.0, expit(-1), expit(1), expit(-2)]))
    original = t.copy()

    def contrast(v, y, cols):
        assert v.index.tolist() == [1, 2, 3, 4]
        assert v.joint[1] == 0 and v.joint[4] == expit(-2)
        return 100 * v.loc[v.incomplete, y].mean(), pd.Series({-1: 3.0, 1: 20.0})

    monkeypatch.setattr(pm.SM, "_diff", contrast)
    # One fixed zero and two imputed values must average 50% over three cases.
    assert pm._threshold(t, 50.0) == pytest.approx(75.0)
    assert pm._threshold(t, 70.0) is None
    assert pm._threshold(t[~t.incomplete], 50.0) is None
    # The influence of shared ordinary host 1 cancels, leaving a 3-4-5 norm.
    scores = pd.Series({-2: 4.0, 1: 20.0})
    upper = pm._threshold(t, 50.0, complete_scores=scores)
    assert upper == pytest.approx(1.5 * (50.0 - 5.0 * pm.models.Z95))
    assert pm._threshold(t, 1.0, complete_scores=scores) is None
    pd.testing.assert_frame_equal(t, original)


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
    assert result["photo"]["threshold"] == pytest.approx(published["missing"]["photo"]["threshold"], abs=1e-7)
    assert result["photo"]["upper_threshold"] == pytest.approx(61.89208, abs=1e-5)
    assert result["census"]["incomplete"]["probability"] < result["photo"]["upper_threshold"]
    assert result["photo"]["upper_threshold"] < result["photo"]["threshold"] < 100
    for key, counts in (("complete", (84, 21)), ("incomplete", (29, 31))):
        census = result["census"][key]
        assert (census["classified_ge106"], census["added_ge106"]) == counts
