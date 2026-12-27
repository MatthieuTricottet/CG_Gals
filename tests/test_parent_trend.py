"""Quenching against stellar mass in the parent CGs without and with missing members (Fig. 5), rebuilt from the tables."""

import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.cores import common, parent_trend as T, stellar_mass as SM
from src.cores.common import OUT


@pytest.fixture(scope="module")
def trend():
    return json.loads((OUT / "results.json").read_text())["completed"]["parent_sample"]["trend"]


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(OUT / "completed_parent.csv")


@pytest.fixture(scope="module")
def cg(raw):
    return raw[(raw.cg == 1) & raw.classified]


def _slope(v, y="Q"):
    """Logistic fit among CG companions with host-clustered errors, written without the code of the paper."""
    m, lost = v.mass - 10.5, (~v.complete).astype(float)
    x = pd.DataFrame(dict(one=1.0, lost=lost, m=m, m2=m**2, zbg=v.zbg, log_r=v.log_r, bend=v.bend_r, extra=v.extra,
                          ld=v.ld, ld2=v.ld2, cross=lost * m))
    x[["zbg", "ld", "ld2"]] = (x[["zbg", "ld", "ld2"]] - x[["zbg", "ld", "ld2"]].mean()) / x[["zbg", "ld", "ld2"]].std()
    fit = sm.Logit(v[y].astype(float), x).fit(disp=0, cov_type="cluster", cov_kwds=dict(groups=pd.factorize(v.host)[0]))
    return fit.params["cross"], fit.bse["cross"]


@pytest.mark.parametrize("name", ["all", "selected", "left_out"])
def test_slopes_from_an_independent_fit(trend, cg, name):
    v = dict(all=cg, selected=cg[cg.selected], left_out=cg[~cg.selected])[name]
    row = trend["slopes"][name]
    slope, error = _slope(v)
    assert (row["n"], row["cgs"]) == (len(v), v.host.nunique())
    assert row["estimate"] == pytest.approx(slope, abs=1e-3)
    assert (row["high"] - row["low"]) / 2 == pytest.approx(1.96 * error, rel=0.03)


@pytest.mark.parametrize("name", ["all", "selected", "left_out"])
def test_weak_halpha_slopes_from_an_independent_fit(trend, cg, name):
    weak = cg.assign(weak=cg.ew_halpha > -3)
    v = dict(all=weak, selected=weak[weak.selected], left_out=weak[~weak.selected])[name]
    row = trend["halpha"][name]
    slope, error = _slope(v, "weak")
    assert (row["n"], row["cgs"]) == (len(v), v.host.nunique())
    assert row["estimate"] == pytest.approx(slope, abs=1e-3)
    assert (row["high"] - row["low"]) / 2 == pytest.approx(1.96 * error, rel=0.03)


def test_restricted_sets_follow_from_the_table(trend, raw, cg):
    companions = raw[raw.cg == 1]
    whole = companions.groupby("host").classified.all()
    assert trend["slopes"]["measured"]["cgs"] == whole.sum()
    only_centre = companions.groupby("host").apply(lambda v: v.in_lim.all() and not v.centre_in_lim.any(), include_groups=False)
    chosen = cg[cg.complete | cg.host.map(only_centre)]
    assert trend["slopes"]["centre_only"]["cgs"] == chosen.host.nunique()


def test_contrasts_repeat_the_published_joint_sets(trend, raw):
    """The two contrasts share the galaxies of the joint comparison, and the changes follow from their ends."""
    for key, flag in (("complete", True), ("incomplete", False)):
        row = trend["contrasts"][key]
        assert row["change"]["estimate"] == pytest.approx(row["high"]["estimate"] - row["low"]["estimate"])
        v = raw[raw.classified & ((raw.cg == 0) | (raw.complete == flag))]
        for side, arm in (("low", v.mass < 10), ("high", v.mass >= 10)):
            assert row[side]["estimate"] == pytest.approx(SM._diff(v[arm], "Q", T.DISTANCE)[0], abs=1e-6)
    gap = trend["contrasts"]["difference"]["change"]["estimate"]
    assert gap == pytest.approx(trend["contrasts"]["incomplete"]["change"]["estimate"] - trend["contrasts"]["complete"]["change"]["estimate"])


def test_bins_cover_every_companion_once(trend, cg):
    bins = pd.DataFrame(trend["bins"])
    for key, flag in (("complete", True), ("incomplete", False)):
        rows, v = bins[bins["sample"] == key], cg[cg.complete == flag]
        assert list(rows.bin) == list(SM.LABELS)
        assert rows.n.sum() == len(v) and rows.events.sum() == v.Q.sum()
        counts = pd.cut(v.mass, SM.EDGES, right=False).value_counts(sort=False)
        assert list(rows.n) == list(counts)
        assert np.allclose(rows.ordinary_d, rows.cg - rows.ordinary)
        assert ((rows.cg_lo <= rows.cg) & (rows.cg <= rows.cg_hi)).all()


def test_halpha_table_fills_the_gaps_without_changing_a_value():
    sdss = pd.read_pickle(common.DATA / "processed_sample.pkl")["SDSS_withAGN"].set_index("objid", verify_integrity=True)
    width, stored = common.halpha_width(sdss), sdss.h_alpha_eqw
    kept = stored[stored > -9000].dropna()
    assert width.index.is_unique and (width > -9000).all()
    assert np.array_equal(width.reindex(kept.index), kept)
    lines = common.parent_catalogue().drop_duplicates("objid").set_index("objid").ew_ha
    both = kept.index.intersection(lines.index[lines > -9000])
    assert len(both) > 2000 and np.allclose(kept[both], lines[both], atol=2e-3)
    assert len(width) > len(kept)
