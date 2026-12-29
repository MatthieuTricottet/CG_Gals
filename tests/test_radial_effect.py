"""Reproduce the sequence of projected-radius fits and the covariance of their changes."""

import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.stats import norm

from src.cores import radial_effect
from src.cores.common import COSMO, DATA, OUT, parent_catalogue
from src.sample_construction import lmass_200, r_200_kpc


@pytest.fixture(scope="module")
def sample():
    """Recover the ordinary reference independently, using DR12 in the main volume and DR16 beyond it."""
    parent = pd.read_csv(OUT / "completed_parent.csv", float_precision="round_trip")
    kpc = pd.read_csv(OUT / "completed_neighbours.csv").set_index("host").distance_kpc
    cg = pd.read_csv(OUT / "completed_satellites.csv").assign(cg=1)
    ordinary = parent[parent.cg.eq(0)]
    pc = parent_catalogue().set_index("objid")
    main = ordinary[ordinary.extra == 0].copy()
    cols = ["mass", "E", "Q", "halo", "r200"]
    main[cols] = pc.loc[main.objid, cols].to_numpy()
    extra = ordinary[ordinary.extra == 1].copy()
    groups = pd.read_csv(DATA / "SDSS(L) group.dat", sep=r"\s+", skiprows=11, header=None,
                         usecols=[0, 5], names=["host", "mh"]).set_index("host")
    redshift = pd.read_csv(DATA / "supplementary_hosts.csv.gz").groupby("host").z.mean()
    mass = groups.mh - np.log10(COSMO.h)
    halos = {h: lmass_200(mass[h], redshift[h]) for h in extra.host.unique()}
    extra["halo"] = extra.host.map(halos)
    extra["r200"] = extra.host.map({h: r_200_kpc(m, redshift[h]) for h, m in halos.items()})
    controls = pd.concat([main, extra]).dropna(subset=["Q", "E", "mass"])
    primary = pd.concat([cg, controls.assign(r=controls.radius_kpc)], ignore_index=True)
    x = np.log10(primary.r / primary.r200)
    primary = primary.assign(m2=(primary.mass - 10.5)**2, log_x=x, bend_x=(x + .5).clip(lower=0),
                             cross_x=(primary.halo - 13.2) * (x + .5))
    result = radial_effect.compare(primary, kpc, parent)
    primary["ld"] = np.log10(primary.host.map(kpc))
    primary["ld2"] = primary.ld**2
    return primary, parent[parent.classified & (parent.mass >= 10)], result


def _fit(v, cols, y):
    """Standardise a statsmodels logit to the CG galaxies, retaining the score of every host."""
    data = v[cols]
    x = np.column_stack([np.ones(len(v)), v.cg, (data - data.mean()) / data.std()])
    model = sm.Logit(y.to_numpy(), x)
    fit = model.fit(disp=False)
    ref = x[v.cg == 1].copy()
    estimates, gradients = [], []
    for value in (0, 1):
        ref[:, 1] = value
        p = fit.predict(ref)
        estimates.append(p.mean())
        gradients.append((p * (1 - p)) @ ref / len(ref))
    influence = model.score_obs(fit.params) @ fit.cov_params() @ (gradients[1] - gradients[0])
    scores = pd.Series(influence, index=v.host).groupby(level=0).sum()
    n, k = x.shape
    correction = len(scores) / (len(scores) - 1) * (n - 1) / (n - k)
    return 100 * (estimates[1] - estimates[0]), 100 * scores * np.sqrt(correction)


def _check(row, estimate, scores):
    half = norm.ppf(.975) * np.linalg.norm(scores)
    assert [row["estimate"], row["low"], row["high"]] == pytest.approx(
        [estimate, estimate - half, estimate + half], abs=1e-6)


def _difference(a, b):
    return a[0] - b[0], a[1].subtract(b[1], fill_value=0)


def _check_sequence(row, v, base, radius):
    a, b, c = (_fit(v, cols, v.Q * v.E) for cols in (base, radius, radius + ["ld", "ld2"]))
    d = _fit(v, base + ["ld", "ld2"], v.Q * v.E)
    fits = dict(without=a, radial=b, distance=c, neighbour_only=d, radius_after_neighbour=_difference(c, d),
                radius_shift=_difference(b, a), distance_shift=_difference(c, b))
    for model, fit in fits.items():
        _check(row[model], *fit)
    return fits


def test_primary_models_and_paired_shifts(sample):
    v, _, results = sample
    v = v[v.mass >= 10]
    row = results["primary"]
    assert row["n"] == v.cg.sum() == 292 and (v.cg == 0).sum() == 2992
    base = ["mass", "m2", "zbg", "halo", "extra"]
    radius = base + ["log_x", "bend_x", "cross_x"]
    for y in ("Q", "E"):
        _check(row["without_" + y], *_fit(v, base, v[y]))
    _check_sequence(row, v, base, radius)


def test_low_mass_contrasts_without_any_distance(sample):
    v, _, results = sample
    v = v[v.mass < 10]
    row = results["primary_low"]
    assert row["n"] == v.cg.sum() == 152 and (v.cg == 0).sum() == 1614
    for key, y in (("without_Q", v.Q), ("without_E", v.E), ("without", v.Q * v.E)):
        _check(row[key], *_fit(v, ["mass", "m2", "zbg", "halo", "extra"], y))


def test_parent_models_and_shared_ordinary_controls(sample):
    _, parent, results = sample
    assert (parent.cg == 0).sum() == 2986
    base = ["mass", "m2", "zbg", "extra"]
    radius = base + ["log_r", "bend_r"]
    fits = {}
    for key, complete in [("parent", None), ("complete", True), ("incomplete", False)]:
        v = parent if complete is None else parent[(parent.cg == 0) | (parent.complete == complete)]
        assert results[key]["n"] == v.cg.sum()
        fits[key] = _check_sequence(results[key], v, base, radius)
    for model, fit in fits["incomplete"].items():
        gap = _difference(fit, fits["complete"][model])
        _check(results["incomplete_minus_complete"][model], *gap)


def test_stored_values_agree_with_the_primary_and_parent_fits(sample):
    _, _, results = sample
    x = json.loads((OUT / "results.json").read_text())["completed"]
    rows = x["radial_effect"]
    for key, row in results.items():
        for model, item in row.items():
            assert rows[key][model] == pytest.approx(item, abs=1e-6)
    for key, original in [("primary", x["joint"]["high"]), ("parent", x["parent_sample"]["all"]["high"]),
                          ("complete", x["parent_sample"]["complete"]["high"]),
                          ("incomplete", x["parent_sample"]["incomplete"]["high"])]:
        for model in ("radial", "distance"):
            for field in ("estimate", "low", "high"):
                assert rows[key][model][field] == pytest.approx(original[model][field], abs=1e-8)
    gap = x["parent_sample"]["incomplete_minus_complete"]["high"]
    assert rows["incomplete_minus_complete"]["distance"] == pytest.approx(gap)
