"""Independent fits using only classified companions of the parent CGs."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.special import expit, softmax
from scipy.stats import norm
from statsmodels.tools.numdiff import approx_fprime

from src.cores import parent_coverage as coverage, parent_sample
from src.cores.common import OUT


@pytest.fixture(scope="module")
def cg():
    raw = pd.read_csv(OUT / "completed_parent.csv", float_precision="round_trip")
    return raw[raw.cg.eq(1) & raw.classified]


@pytest.fixture(scope="module")
def factorial(cg):
    return coverage.factorial(cg)


@pytest.mark.parametrize("name", ["low_Q", "high_Q", "high_joint"])
@pytest.mark.parametrize("fit", ["distance", "colour"])
def test_factorial_contrasts_and_clustered_errors(cg, factorial, name, fit):
    """Fit the interaction explicitly, then differentiate the three marginal contrasts numerically."""
    side, outcome = name.split("_")
    v = cg[cg.mass.lt(10) == (side == "low")]
    row = factorial[name]
    assert (row["n"], row["hosts"]) == (len(v), v.host.nunique())
    cols = parent_sample.DISTANCE + (["colour"] if fit == "colour" else [])
    other, missing = ~v.selected, ~v.complete
    z = v[cols].astype(float)
    x = sm.add_constant((z - z.mean()) / z.std()).assign(other=other, missing=missing, both=other & missing)
    result = sm.Logit(v[outcome], x.astype(float)).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(v.host)[0]})

    def contrasts(beta):
        def fraction(i, j):
            return 100 * expit(x.assign(other=i, missing=j, both=i * j).to_numpy(float) @ beta).mean()

        # Standardise the covariates in each cell before marginalising over
        # the sample shares. The target distribution is shared by all cells.
        rates = np.array([[fraction(i, j) for j in (0, 1)] for i in (0, 1)])
        selection = np.mean((rates[1] - rates[0])[missing.astype(int)])
        coverage_gap = np.mean((rates[:, 1] - rates[:, 0])[other.astype(int)])
        interaction = rates[1, 1] - rates[1, 0] - rates[0, 1] + rates[0, 0]
        return np.array([selection, coverage_gap, interaction])

    beta = result.params.to_numpy()
    grad = approx_fprime(beta, contrasts, centered=True)
    widths = norm.ppf(.975) * np.sqrt(np.diag(grad @ result.cov_params().to_numpy() @ grad.T))
    for key, value, width in zip(("selection", "coverage", "interaction"), contrasts(beta), widths, strict=True):
        check = row[fit]["contrasts"][key]
        assert check["estimate"] == pytest.approx(value, abs=1e-6)
        assert (check["low"], check["high"]) == pytest.approx((value - width, value + width), abs=1e-5)


def test_conditional_slope_by_exact_enumeration(cg):
    """Enumerate all outcome allocations preserving the quenched count of each CG."""
    sets = []
    for _, v in cg.groupby("host"):
        q = int(v.Q.sum())
        if q in (0, len(v)):
            continue
        mass = v.mass - 10.5
        x = np.column_stack([mass, mass**2, v.log_r, v.bend_r, mass * ~v.complete])
        choices = np.array(list(combinations(range(len(v)), q)))
        sets.append(x[choices].sum(axis=1) - v.Q.to_numpy() @ x)

    beta = np.zeros(5)
    for _ in range(20):
        scores, info = [], np.zeros((5, 5))
        for x in sets:
            p = softmax(x @ beta)
            mean = p @ x
            scores.append(-mean)
            info += (x.T * p) @ x - np.outer(mean, mean)
        step = np.linalg.solve(info, np.sum(scores, axis=0))
        if np.max(abs(step)) < 1e-10:
            break
        beta += step
    else:
        pytest.fail("No convergence in enumerated logit")

    row = coverage.conditional_slope(cg)
    h, n = len(sets), len(cg[cg.groupby("host").Q.transform("nunique") == 2])
    assert (row["cgs"], row["n"]) == (h, n) == (146, 456)
    assert (row["complete"], row["incomplete"]) == (105, 41)
    spread = np.linalg.norm(np.array(scores) @ np.linalg.inv(info)[:, -1])
    half = norm.ppf(.975) * spread * np.sqrt(h / (h - 1) * (n - 1) / (n - len(beta)))
    assert row["estimate"] == pytest.approx(beta[-1], abs=1e-7)
    assert (row["low"], row["high"]) == pytest.approx((beta[-1] - half, beta[-1] + half), abs=1e-6)
