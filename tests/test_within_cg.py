"""Independent checks for the within-CG analysis and the support of Fig. 3."""

from itertools import combinations, product
import json

import numpy as np
import pandas as pd
import pytest

from src.cores.common import OUT
from src.cores.within_cg import coexistence_reference, ordinary_prediction
from src.cores import models as M


@pytest.fixture(scope="module")
def data():
    x = json.loads((OUT / "results.json").read_text())["stellar_mass"]
    return pd.read_csv(OUT / "within_cg.csv"), x


def test_coexistence_moments_against_exhaustive_assignment():
    # Unequal multiplicities. Sample without replacement in each range.
    low = [0, 0, 1, 2]
    high = [0, 1, 1, 2, 2]
    t = pd.DataFrame(dict(host=low + high, upper=[False] * 4 + [True] * 5, Q=[0, 1, 0, 1, 1, 1, 0, 0, 0]))
    counts = [len(set(a) & set(b)) for a, b in product(combinations(low, 2), combinations(high, 2))]
    assert coexistence_reference(t) == pytest.approx((np.mean(counts), np.var(counts)))


def test_coexistence_and_equal_host_weighting(data):
    t, x = data
    assert t.objid.is_unique
    assert t.upper.equals(t.mass.ge(10))
    assert t.mixed.equals(t.groupby("host").upper.transform("nunique").eq(2))
    assert t.groupby("host").extra.nunique().max() == 1
    assert len(t) == 317 and t.host.nunique() == 109
    w = x["within_cg"]
    assert w["paired"]["expected"] == pytest.approx(w["main"]["expected"] + w["extension"]["expected"])
    assert w["paired"]["sd"] ** 2 == pytest.approx(w["main"]["variance"] + w["extension"]["variance"])
    assert w["paired"]["expected"] == pytest.approx(45.6384, abs=1e-4)
    for name, flag, hosts, observed in [
        ("main", 0, 43, 29),
        ("extension", 1, 21, 17),
        ("paired", None, 64, 46),
    ]:
        a = t[t.mixed] if flag is None else t[t.mixed & t.extra.eq(flag)]
        b = w[name]
        assert a.host.nunique() == b["hosts"] == hosts
        q = a.groupby(["host", "upper"]).Q
        assert (
            ((q.min().unstack()[False] == 0) & (q.max().unstack()[True] == 1)).sum()
            == b["coexist"]
            == observed
        )
        assert b["low"] == (~a.upper).sum() and b["high"] == a.upper.sum()
        for y in ("Q", "E"):
            values = 100 * (a[y] - a["p" + y]).groupby([a.host, a.upper]).mean().unstack()
            assert values[False].mean() == pytest.approx(b[y]["low"]["estimate"])
            assert values[True].mean() == pytest.approx(b[y]["high"]["estimate"])
            assert (values[True] - values[False]).mean() == pytest.approx(b[y]["change"]["estimate"])
        for side in ("low", "high", "change"):
            expected = b["Q"][side]["estimate"] - b["E"][side]["estimate"]
            assert b["Q_minus_E"][side]["estimate"] == pytest.approx(expected)
    # With satellite weights, the fitted fractions must be those of Fig. 1.
    for y in ("Q", "E"):
        for side in ("low", "high"):
            row = x["field"][y][side]
            assert row["ordinary"] == pytest.approx(100 * t.loc[t.upper.eq(side == "high"), "p" + y].mean())
            assert row["ordinary_d"] == pytest.approx(w["satellites"][y][side]["estimate"])
    # Since the mass range was harmonised (8-12.5), the within-CG increase excludes zero.
    assert 0 < w["paired"]["Q"]["change"]["low"] < w["paired"]["Q"]["change"]["high"]
    assert w["paired"]["Q"]["low"]["high"] < 0
    assert w["satellites"]["Q_minus_E"]["change"]["low"] == pytest.approx(4.2079, abs=1e-4)


def test_matched_comparisons_have_common_support(data):
    t, x = data
    for cat, flag in [("main", 0), ("extension", 1)]:
        for side in ("low", "high"):
            a = t[(t.extra == flag) & (t.upper == (side == "high"))]
            row = x["isolation"]["direct"][cat][side]
            common = a[a.matched_isolated]
            for ref in ("same_targets", "isolated"):
                assert len(common) == row[ref]["n"]
                assert common.host.nunique() == row[ref]["hosts"]
            assert len(common) <= row["all"]["n"] <= len(a)
            if side == "low":
                assert row["same_targets"]["Q"]["estimate"] < row["isolated"]["Q"]["estimate"] < 0
    assert x["available_ssfr"]["low"]["n"] + x["available_ssfr"]["high"]["n"] == 337
    assert x["fixed_ssfr"]["low"]["Q"]["estimate"] == pytest.approx(-12.62, abs=0.05)
    assert x["available_ssfr"]["low"]["estimate"] == pytest.approx(-16.12, abs=0.05)
    assert x["isolation"]["strict_rich"]["low"]["Q"]["estimate"] == pytest.approx(-5.78, abs=0.05)


def test_prediction_influences_reproduce_sandwich_covariance():
    rng = np.random.default_rng(42)
    n = 120
    x = np.column_stack([np.ones(n), rng.normal(size=(n, 3))])
    c = pd.DataFrame({"host": np.repeat(np.arange(30), 4), "Q": rng.binomial(1, 0.6, n)})
    z = x[:9]
    pred, scores = ordinary_prediction(x, z, c, "Q")
    b = M.glm(x, c.Q.to_numpy(), np.ones(n))
    np.testing.assert_allclose(pred, 1 / (1 + np.exp(-z @ b)))
    cov = M.robust_cov(x, c.Q.to_numpy(), np.ones(n), b, c.host.to_numpy(), True)
    np.testing.assert_allclose(scores.T @ scores, cov)
