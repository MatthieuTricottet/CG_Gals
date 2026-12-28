"""Rebuild Tempel counts and paired CG contrasts independently of the pipeline fits."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from astropy.coordinates import angular_separation
from scipy.stats import norm

from src.cores import common, parent_density


@pytest.fixture(scope="module")
def sample():
    raw = pd.read_csv(common.OUT / "completed_parent.csv", float_precision="round_trip")
    cg = raw[raw.cg == 1]
    hmcg = common.hmcg_table()
    sky = pd.read_csv(common.INPUTS / "tempel_lowz.csv.gz").drop_duplicates("objid")
    ra, dec = np.deg2rad(sky.raj2000.to_numpy()), np.deg2rad(sky.dej2000.to_numpy())
    counts = {}
    for host, z in cg.groupby("host").zbg.first().items():
        centre = hmcg.loc[-host]
        angle = 1 / common.COSMO.angular_diameter_distance(z).value
        lat = np.deg2rad(centre.dec)
        near = (np.abs(dec - lat) <= angle) & (np.abs(sky.zobs.to_numpy() - z) <= 1000 * (1 + z) / 299792.458)
        sep = angular_separation(np.deg2rad(centre.ra), lat, ra[near], dec[near])
        counts[host] = int((sep <= angle).sum())
    return parent_density.diagnostics(raw), cg.assign(N=cg.host.map(counts), sigma=(-cg.host).map(hmcg.sig))


def test_counts_use_all_groups_and_only_measured_low_mass_companions(sample):
    results, cg = sample
    complete = cg[cg.complete].drop_duplicates("host")
    for label, selected in [("selected", True), ("left_out", False)]:
        counts = complete[complete.selected == selected].N
        assert results["complete"][label] == dict(hosts=len(counts), median=counts.median())
    low = cg[cg.classified & (cg.mass < 10)]
    for label, rows in [("low", low), ("le20", low[low.N <= 20]), ("gt40", low[low.N > 40])]:
        r = results[label]
        assert (r["n"], r["hosts"], r["events"], r["n_selected"]) == (
            len(rows), rows.host.nunique(), rows.Q.sum(), rows.selected.sum())


def _fit(v, adjusted):
    """Statsmodels logit, marginal contrast and its first-order influence by CG."""
    data = v[["mass", "m2", "zbg", "log_r", "bend_r", "extra", "ld", "ld2"]]
    if adjusted:
        data = data.assign(log_n=np.log10(v.N), log_sigma=np.log10(v.sigma))
    x = np.column_stack([np.ones(len(v)), ~v.selected, (data - data.mean()) / data.std()])
    fit = sm.Logit(v.Q.to_numpy(), x).fit(disp=False)
    target = x[~v.selected].copy()
    estimates, gradients = [], []
    for other in (0, 1):
        target[:, 1] = other
        p = fit.predict(target)
        estimates.append(p.mean())
        gradients.append((p * (1 - p)) @ target / len(target))
    influence = fit.model.score_obs(fit.params) @ fit.cov_params() @ (gradients[1] - gradients[0])
    groups = pd.Series(influence).groupby(v.host.to_numpy()).sum()
    n, k = x.shape
    correction = len(groups) / (len(groups) - 1) * (n - 1) / (n - k)
    return 100 * (estimates[1] - estimates[0]), 100 * groups * np.sqrt(correction)


@pytest.mark.parametrize("label", ["low", "le20"])
def test_standardisation_and_paired_uncertainty(sample, label):
    results, cg = sample
    v = cg[cg.classified & (cg.mass < 10)]
    if label == "le20":
        v = v[v.N <= 20]
    base, a = _fit(v, False)
    adjusted, b = _fit(v, True)
    for key, estimate, scores in [("base", base, a), ("adjusted", adjusted, b), ("change", adjusted - base, b - a)]:
        row = results[label][key]
        half = norm.ppf(0.975) * np.linalg.norm(scores)
        assert [row["estimate"], row["low"], row["high"]] == pytest.approx(
            [estimate, estimate - half, estimate + half], abs=1e-6)
