"""Compactness and local isolation of ordinary cores, one HMCG criterion at a time."""

import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as api

from src.cores import one_criterion as oc
from src.cores.common import OUT, hmcg_members, hmcg_table
from src.cores.hickson import MU_MAX
from tests.test_radial_effect import _check, _difference, _fit, sample  # noqa: F401

BASE = ["mass", "m2", "zbg", "halo", "extra"]
RADIUS = BASE + ["log_x", "bend_x", "cross_x"]
KPC = ["mass", "m2", "zbg", "extra", "log_r", "bend_r"]
FLAGS = ["compact", "isolated"]
# Outcome of the two cuts for the quartets of each reference.
REFERENCES = dict(compact=(1, 0), isolated=(0, 1), neither=(0, 0), both=(1, 1))


@pytest.fixture(scope="module")
def stored():
    return json.loads((OUT / "results.json").read_text())["completed"]["one_criterion"]


@pytest.fixture(scope="module")
def quartets():
    return pd.read_csv(OUT / "completed_ordinary_quartets.csv")


@pytest.fixture(scope="module")
def primary(sample, quartets):  # noqa: F811
    return sample[0].drop(columns="mu").join(quartets.set_index("objid", verify_integrity=True).drop(columns="host"), on="objid")


def _keep(v, compact, isolated, cut="isolated"):
    """CG satellites and those of one kind of ordinary quartet. The flags are missing outside the quartets."""
    return v[v.cg.eq(1) | (v.compact.eq(bool(compact)) & v[cut].eq(bool(isolated)))]


def _outcomes(v):
    return dict(joint=("high", v.mass.ge(10), v.Q * v.E), low_Q=("low", v.mass.lt(10), v.Q))


def test_quartets_hold_the_three_nearest_satellites(quartets):
    columns = ["mu", "compact", "isolated", "isolated_strict"]
    assert quartets.groupby("host").size().eq(3).all() and quartets.groupby("host")[columns].nunique().eq(1).all().all()
    assert (quartets.compact == quartets.mu.le(MU_MAX)).all()
    # A deeper magnitude limit can only find more neighbours.
    assert not (quartets.isolated_strict & ~quartets.isolated).any()
    parent = pd.read_csv(OUT / "completed_parent.csv")
    ordinary = parent[parent.cg.eq(0)]
    nearest = ordinary[ordinary.groupby("host").radius_kpc.rank(method="first") <= 3]
    assert set(ordinary.host) <= set(quartets.host)
    assert set(nearest.objid) == set(quartets.objid[quartets.host.isin(ordinary.host)])


def test_flags_follow_the_galaxy_and_not_the_row():
    q = pd.DataFrame(dict(host=[1, 1, 2], objid=[11, 12, 21], compact=[True, True, False], isolated=[False, False, True]))
    t = pd.DataFrame(dict(objid=[21, 90, 11, 13], cg=[0, 1, 0, 0], Q=1.0, E=[1.0, 0.0, 1.0, 1.0]), index=[7, 3, 5, 1])
    f = oc.flag(t, [q.iloc[:2], q.iloc[2:]])
    assert f.loc[[7, 3, 5], FLAGS].to_numpy().tolist() == [[0, 1], [1, 1], [1, 0]]
    assert f.loc[1, FLAGS].isna().all() and f.joint.tolist() == [1, 0, 1, 1]
    with pytest.raises(AssertionError):
        oc.flag(t, [q.assign(compact=[True, False, False])])


def test_primary_contrasts_and_shared_cg_satellites(primary, stored):
    for y, (side, keep, outcome) in _outcomes(primary).items():
        for block, cut, columns in ((stored["primary"], "isolated", RADIUS),
                                    (stored["primary"]["strict"], "isolated_strict", RADIUS),
                                    (stored["primary"]["distance"], "isolated", RADIUS + ["ld", "ld2"])):
            fits = {}
            for name, flags in REFERENCES.items():
                v = _keep(primary[keep], *flags, cut)
                fits[name] = _fit(v, columns, outcome[v.index])
                _check(block[name][y], *fits[name])
                row, u, satellites = block[name][side], v[v.cg == 0], v[v.cg == 1]
                assert (row["n"], row["hosts"], row["events"]) == (len(u), u.host.nunique(), (u.Q * u.E).sum())
                assert row["median_x"] == pytest.approx((u.r / u.r200).median())
                assert row["median_kpc"] == pytest.approx((10 ** u.ld).median())
                assert row["cg_beyond"] == pytest.approx(100 * (satellites.ld > np.quantile(u.ld, 0.95)).mean())
            _check(block["difference"][y], *_difference(fits["isolated"], fits["compact"]))


def test_parent_contrasts(sample, quartets, stored):  # noqa: F811
    v = sample[1].join(quartets.set_index("objid")[FLAGS], on="objid")
    fits = {name: _fit(u, KPC, u.joint) for name, u in ((k, _keep(v, *flags)) for k, flags in REFERENCES.items())}
    for name, fit in fits.items():
        _check(stored["parent"][name]["joint"], *fit)
    _check(stored["parent"]["difference"]["joint"], *_difference(fits["isolated"], fits["compact"]))


def test_all_ordinary_satellites_give_the_results_of_the_paper(stored):
    x = json.loads((OUT / "results.json").read_text())["completed"]
    rows = [(stored["primary"]["all"]["joint"], x["joint"]["high"]["radial"]), (stored["primary"]["all"]["low_Q"], x["combined"]["low"]["Q"]),
            (stored["parent"]["all"]["joint"], x["parent_sample"]["all"]["high"]["radial"]),
            (stored["primary"]["distance"]["all"]["joint"], x["joint"]["high"]["distance"])]
    for mine, paper in rows:
        assert [mine[k] for k in ("estimate", "low", "high")] == pytest.approx([paper[k] for k in ("estimate", "low", "high")], abs=1e-6)


def test_median_richness_of_the_references(primary, stored):
    """Count the eligible galaxies of each host again, BGG included."""
    raw = pd.read_csv(OUT / "completed_parent.csv")
    richness = raw[raw.cg == 0].groupby("host").size() + 1
    for name, flags in REFERENCES.items():
        v = _keep(primary[primary.mass >= 10], *flags)
        assert stored["primary"][name]["high"]["median_richness"] == v.host[v.cg == 0].map(richness).median()


def test_quartets_that_pass_both_cuts_are_leftovers(primary, quartets):
    """Many hosts of HMCGs pass both cuts, but none of them is an ordinary group. The few others are not typical."""
    v = quartets[quartets.host.isin(primary.host[primary.cg == 0])]
    assert not v.objid.isin(hmcg_members().objid).any()
    ordinary, excluded = (u.drop_duplicates("host").eval("compact and isolated").mean() for u in (v, quartets.drop(v.index)))
    assert 0 < ordinary < 0.05 < 0.3 < excluded


def test_effect_of_each_cut_within_ordinary_groups(primary, sample, quartets, stored):  # noqa: F811
    """Quartets that pass one cut only against those that pass neither, at fixed radius."""
    parent = sample[1].join(quartets.set_index("objid")[FLAGS], on="objid")
    for name, t, columns in (("primary", primary[primary.mass >= 10], RADIUS), ("parent", parent, KPC)):
        for cut, other in (FLAGS, FLAGS[::-1]):
            v = t[t.cg.eq(0) & t[other].eq(False)]
            assert v[cut].isin([True, False]).all() and v[cut].nunique() == 2
            v = v.assign(cg=v[cut].astype(int))
            _check(stored[name]["effects"][cut], *_fit(v, columns, v.Q * v.E))


def test_additive_prediction(primary, stored):
    """CGs and the quartets that pass one cut or none, with one term per cut and one for the CGs."""
    v = primary[primary.mass.ge(10) & (primary.cg.eq(1) | (primary.compact.notna() & ~(primary.compact.eq(True) & primary.isolated.eq(True))))]
    x, cg = v[RADIUS], v.cg.to_numpy() == 1
    flags = v[FLAGS].where(v.cg.eq(0), True).astype(float)
    design = np.column_stack([np.ones(len(v)), flags, cg, (x - x.mean()) / x.std()])
    fit = api.Logit((v.Q * v.E).to_numpy(), design).fit(disp=False, cov_type="cluster", cov_kwds=dict(groups=v.host.to_numpy()))
    row = stored["primary"]["additive"]
    assert (row["n"], row["controls"]) == (cg.sum(), (~cg).sum())
    assert row["controls"] == sum(stored["primary"][name]["high"]["n"] for name in ("compact", "isolated", "neither"))
    on, off = design[cg].copy(), design[cg].copy()
    off[:, 3] = 0
    p, q = fit.predict(on), fit.predict(off)
    gradient = ((p * (1 - p)) @ on - (q * (1 - q)) @ off) / len(on)
    estimate, half = 100 * (p - q).mean(), 195.9964 * np.sqrt(gradient @ fit.cov_params() @ gradient)
    assert [row[k] for k in ("estimate", "low", "high")] == pytest.approx([estimate, estimate - half, estimate + half], abs=1e-4)
    assert [row["observed"], row["expected"]] == pytest.approx([100 * p.mean(), 100 * q.mean()], abs=1e-6)
    assert row["observed"] == pytest.approx(100 * (v.Q * v.E)[cg].mean(), abs=1e-6)


def _cores(excess, seed=3):
    """Ordinary cores where compactness raises and isolation lowers the outcome, and CGs with a further ``excess``."""
    rng = np.random.default_rng(seed)
    hosts, cgs = 4000, 800
    cg = np.r_[np.zeros(hosts, int), np.ones(cgs, int)]
    compact, isolated = (np.where(cg == 1, 1, rng.integers(2, size=hosts + cgs)) for _ in range(2))
    t = pd.DataFrame(dict(host=np.arange(hosts + cgs), cg=cg, compact=compact, isolated=isolated)).loc[lambda v: v.index.repeat(3)]
    t = t.reset_index(drop=True).assign(x=rng.normal(size=3 * len(cg)), mass=11.0)
    eta = 0.3 * t.x + 0.8 * t.compact - 0.9 * t.isolated + excess * t.cg
    # Every quenched galaxy is an early type and so are half the others.
    t["Q"] = (rng.random(len(t)) < 1 / (1 + np.exp(-eta))).astype(float)
    return t.assign(E=np.maximum(t.Q, rng.integers(2, size=len(t))), joint=lambda v: v.Q * v.E, ld=2.6)


def _massive(t):
    """``_contrasts`` needs both mass ranges, so repeat the same cores below the division."""
    return pd.concat([t, t.assign(mass=9.5)], ignore_index=True)


def test_known_effects_are_recovered():
    """Each reference isolates the criterion that it lacks. Only a further excess survives the additive prediction."""
    plain = _cores(0.0)
    rows = oc._contrasts(_massive(plain), ["x"])
    assert rows["compact"]["joint"]["high"] < -10 and rows["isolated"]["joint"]["low"] > 10
    additive, effects = oc._additive(plain, ["x"]), oc._effects(plain, ["x"])
    assert additive["low"] < 0 < additive["high"] and abs(additive["estimate"]) < 4
    assert effects["compact"]["low"] > 0 > effects["isolated"]["high"]
    assert oc._additive(_cores(0.8), ["x"])["low"] > 10
    # Ordinary quartets that pass both cuts change nothing, whatever their outcome.
    leftovers = plain.cg.eq(0) & plain.compact.eq(1) & plain.isolated.eq(1)
    changed = plain.assign(joint=plain.joint.where(~leftovers, 0.0))
    assert oc._additive(changed, ["x"]) == additive and oc._effects(changed, ["x"]) == effects
    assert changed.joint[leftovers].sum() == 0 < plain.joint[leftovers].sum()


def test_contrast_at_equal_surface_brightness(primary, stored):
    unit = pd.read_csv(OUT / "completed_satellites.csv").set_index("objid", verify_integrity=True).unit
    v = primary.assign(mu=primary.mu.where(primary.cg.eq(0), primary.objid.map(unit).map(hmcg_table().mu)))
    for y, (_, keep, outcome) in _outcomes(v).items():
        u, row = _keep(v[keep], *REFERENCES["compact"]), stored["primary"]["same_brightness"][y]
        _check(row, *_fit(u, RADIUS + ["mu"], outcome[u.index]))
        assert [row["ordinary"], row["cg"]] == pytest.approx(u.groupby("cg").mu.median().tolist())


def test_direct_matching_finds_every_satellite_with_three_hosts(primary, stored):
    calipers = dict(mass=0.18, zbg=0.008, halo=0.25, log_x=0.20, extra=0.5)
    for y, (_, keep, _) in _outcomes(primary).items():
        for name in FLAGS:
            v = _keep(primary[keep], *REFERENCES[name])
            ordinary, matched = v[v.cg == 0], 0
            for row in v[v.cg == 1].itertuples():
                near = np.logical_and.reduce([(ordinary[c] - getattr(row, c)).abs() <= limit for c, limit in calipers.items()])
                matched += ordinary.host[near].nunique() >= 3
            assert stored["primary"]["checks"][name][y]["direct"]["n"] == matched
