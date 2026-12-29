"""Equal weight per group, host richness and the 4000 A break of the primary sample."""

import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as api

from src.cores import group_weights as G, halo, neighbourhood, parent_sample, stellar_mass as SM
from src.cores.common import DATA, OUT


@pytest.fixture(scope="module")
def completed():
    return json.loads((OUT / "results.json").read_text())["completed"]


@pytest.fixture(scope="module")
def raw_parent():
    return pd.read_csv(OUT / "completed_parent.csv")


@pytest.fixture(scope="module")
def parent(raw_parent):
    return raw_parent[raw_parent.classified].copy()


@pytest.fixture(scope="module")
def parent_checks(raw_parent):
    return G.parent_checks(raw_parent, calipers=parent_sample.CALIPERS)


def _groups(sizes, cg, chance, rng, first=0):
    host = np.repeat(np.arange(first, first + len(sizes)), sizes)
    return pd.DataFrame(dict(host=host, cg=cg, x=rng.normal(size=len(host)), y=(rng.random(len(host)) < np.repeat(chance, sizes)).astype(float)))


def test_rich_groups_dominate_only_when_satellites_count_equally():
    """Without any CG effect, a rate that rises with richness gives a false deficit that equal group weights remove."""
    rng = np.random.default_rng(4)
    sizes = np.where(np.arange(1500) % 5 == 0, 16, 2)
    ordinary = _groups(sizes, 0, np.where(sizes > 2, 0.7, 0.3), rng)
    compact = _groups(np.full(1500, 3), 1, np.full(1500, 0.38), rng, first=5000)  # the mean over ordinary groups
    t = pd.concat([ordinary, compact], ignore_index=True)
    per_satellite = halo._interval(SM._diff(t, "y", ["x"]))
    per_group = halo._interval(SM._diff(t, "y", ["x"], weights=G.per_group(t)))
    assert per_satellite["high"] < -10
    assert per_group["low"] < 0 < per_group["high"]


def test_weights_only_matter_when_groups_differ_in_size():
    rng = np.random.default_rng(9)
    t = pd.concat([_groups(np.full(200, 4), 0, rng.uniform(0.2, 0.6, 200), rng),
                   _groups(np.full(60, 4), 1, rng.uniform(0.3, 0.7, 60), rng, first=900)], ignore_index=True)
    a, b = halo._interval(SM._diff(t, "y", ["x"])), halo._interval(SM._diff(t, "y", ["x"], weights=G.per_group(t)))
    assert a == pytest.approx(b)


def _per_group_scores(v, outcome, more=(), *, terms=parent_sample.DISTANCE, weighted_population=None):
    """Contrast and score of every host from statsmodels, weighting one or both populations by group."""
    cols = terms + list(more)
    x = (v[cols] - v[cols].mean()) / v[cols].std(ddof=0)
    X = np.column_stack([np.ones(len(v)), v.cg, x])
    w = 1 / v.groupby("host").host.transform("size").to_numpy(float)
    if weighted_population is not None:
        w[v.cg != weighted_population] = 1
    fit = api.GLM(v[outcome].to_numpy(float), X, family=api.families.Binomial(), var_weights=w).fit(tol=1e-12)
    rows, share = X[v.cg == 1], w[v.cg == 1] / w[v.cg == 1].sum()
    p = {}
    for cg in (0, 1):
        a = rows.copy()
        a[:, 1] = cg
        q = fit.predict(a)
        p[cg] = share @ q, (share * q * (1 - q)) @ a
    gradient = p[1][1] - p[0][1]
    # statsmodels does not fully support cov_type="cluster" with var_weights.
    # Aggregate the weighted score of the fitted GLM by host before forming the variance.
    influence = fit.model.score_obs(fit.params) @ np.linalg.solve(-fit.model.hessian(fit.params), gradient)
    by_host = pd.Series(influence).groupby(v.host.to_numpy()).sum()
    h, (n, k) = len(by_host), X.shape
    return 100 * (p[1][0] - p[0][0]), 100 * by_host * np.sqrt(h / (h - 1) * (n - 1) / (n - k))


def _per_group(v, outcome, more=(), **options):
    """Contrast and half-width of its interval."""
    estimate, scores = _per_group_scores(v, outcome, more, **options)
    return estimate, 1.959963984540054 * np.linalg.norm(scores)


@pytest.mark.parametrize("side, outcome, name", [("high", "joint", "joint"), ("low", "Q", "low_Q")])
def test_parent_contrasts_from_an_independent_fit(completed, parent, side, outcome, name):
    estimate, half = _per_group(parent[parent.mass >= 10] if side == "high" else parent[parent.mass < 10], outcome)
    row = completed["parent_sample"]["weights"]["groups"]["distance"][name]
    assert row["estimate"] == pytest.approx(estimate, abs=1e-6)
    assert (row["high"] - row["low"]) / 2 == pytest.approx(half, rel=1e-4)


@pytest.mark.parametrize("name, population", [("ordinary_only", 0), ("cg_only", 1)])
@pytest.mark.parametrize("model, terms", [("radial", SM.KPC), ("distance", parent_sample.DISTANCE)])
def test_parent_weight_one_population_at_a_time(parent, parent_checks, name, population, model, terms):
    estimate, half = _per_group(parent[parent.mass >= 10], "joint", terms=terms, weighted_population=population)
    row = parent_checks[name][model]
    assert row["estimate"] == pytest.approx(estimate, abs=1e-6)
    assert (row["high"] - row["low"]) / 2 == pytest.approx(half, rel=1e-4)


def test_one_massive_companion_requires_all_classifications_on_both_sides(raw_parent, parent_checks):
    missing = raw_parent.loc[~raw_parent.classified, "host"]
    high = raw_parent[(raw_parent.mass >= 10) & ~raw_parent.host.isin(missing)]
    single = high[high.groupby("host").host.transform("size") == 1]
    a, b = single[single.cg == 1], single[single.cg == 0]
    row = parent_checks["single_all_classified"]
    for name, t in (("cg", a), ("ordinary", b)):
        assert row[name] == dict(n=len(t), quenched_spirals=int(((t.Q == 1) & (t.E == 0)).sum()))
    _, matches = neighbourhood.nearest_hosts(a, b, parent_sample.CALIPERS)
    assert row["matched"] == (matches >= 3).sum() == 9
    assert row["cg"] == dict(n=37, quenched_spirals=1)
    assert row["ordinary"] == dict(n=110, quenched_spirals=27)


def test_contrasts_without_single_companions_from_an_independent_fit(completed, parent):
    v = parent[parent.mass >= 10].assign(quenched_spiral=lambda t: t.Q * (1 - t.E))
    single = (v.cg == 1) & (v.groupby("host").host.transform("size") == 1)
    companions = completed["parent_sample"]["weights"]["companions"]
    for key, u in (("single", v[single]), ("several", v[(v.cg == 1) & ~single])):
        assert companions[key] == dict(cgs=u.host.nunique(), satellites=len(u), quenched_spirals=int(u.quenched_spiral.sum()))
    for name, outcome, more in (("E_at_fixed_Q", "E", ["Q"]), ("quenched_spiral", "quenched_spiral", [])):
        estimate, half = _per_group(v[~single], outcome, more)
        row = companions["without_single"][name]
        assert row["estimate"] == pytest.approx(estimate, abs=1e-6)
        assert (row["high"] - row["low"]) / 2 == pytest.approx(half, rel=1e-4)


def test_single_companions_carry_the_group_weighted_morphology(completed):
    """Without the CGs with one classified massive satellite, equal group weights leave an ordinary mix of morphologies."""
    for sample in (completed["physical"], completed["parent_sample"]):
        weights = sample["weights"]
        full, rest = weights["groups"]["distance"], weights["companions"]["without_single"]
        for name in ("E_at_fixed_Q", "quenched_spiral"):
            assert abs(rest[name]["estimate"]) < 0.55 * abs(full[name]["estimate"])
            assert rest[name]["low"] < 0 < rest[name]["high"]
        # The main excess does not depend on them.
        assert rest["joint"]["low"] > 0
    primary = completed["physical"]["weights"]["companions"]
    assert primary["single"]["satellites"] + primary["several"]["satellites"] == completed["physical"]["pooled"]["high"]["n"]


def test_equal_weight_per_satellite_repeats_the_main_contrasts(completed):
    env, parent = completed["physical"], completed["parent_sample"]
    rows = env["weights"]["satellites"]["distance"]
    high, low = env["pooled"]["high"], env["pooled"]["low"]
    for key, published in (("joint", high["joint"]), ("Q", high["Q"]), ("E", high["E"]), ("E_at_fixed_Q", high["e_given_q"]),
                           ("low_Q", low["Q"]), ("Q_change", env["pooled"]["change"]["Q"])):
        assert rows[key] == pytest.approx(published), key
    assert parent["weights"]["satellites"]["distance"]["joint"] == pytest.approx(parent["all"]["high"]["distance"])
    assert parent["weights"]["satellites"]["radial"]["low_Q"] == pytest.approx(parent["all"]["low"]["radial"])


def test_rich_groups_explain_much_of_the_role_of_the_neighbour_distance(completed):
    """Without the distance the excess excludes zero at fixed richness and with equal weight per group."""
    env = completed["physical"]
    radial, distance = (env["weights"]["satellites"][model]["joint"] for model in ("radial", "distance"))
    assert radial["low"] < 0 < distance["low"]
    assert min(env["richness"][model]["low"] for model in ("radial", "distance")) > 0
    for sample in (env, completed["parent_sample"]):
        groups = sample["weights"]["groups"]
        assert groups["radial"]["joint"]["low"] > 0
        move = groups["distance"]["joint"]["estimate"] - groups["radial"]["joint"]["estimate"]
        assert 0 < move < 0.5 * (distance["estimate"] - radial["estimate"])
        hosts = sample["weights"]["hosts"]
        assert hosts["rich"]["joint"] > hosts["single"]["joint"] and hosts["rich"]["median_kpc"] < hosts["single"]["median_kpc"]
    # The same weights weaken the low-mass deficit and the trend with stellar mass.
    groups = env["weights"]["groups"]["distance"]
    assert groups["low_Q"]["high"] > 0 and groups["Q_change"]["low"] < 0


def test_counts_of_rich_ordinary_hosts(completed, parent):
    v = parent[(parent.cg == 0) & (parent.mass >= 10)]
    size = v.groupby("host").size()
    rich = completed["parent_sample"]["weights"]["hosts"]["rich"]
    assert (rich["hosts"], rich["satellites"], rich["controls"]) == ((size >= 8).sum(), size[size >= 8].sum(), len(v))
    assert rich["joint"] == pytest.approx(100 * v.joint[v.host.map(size) >= 8].mean())
    single, alone = completed["parent_sample"]["weights"]["hosts"]["single"], v[v.host.map(size) == 1]
    assert (single["hosts"], single["satellites"], single["quenched_spirals"]) == (
        len(alone), len(alone), (alone.Q * (1 - alone.E)).sum())


def test_4000_break_covers_the_primary_sample(completed):
    """The Paper I quartets have their own file. The second one completes the quenched early types and nothing else."""
    spectra = completed["physical"]["dn4000"]
    pooled = completed["physical"]["pooled"]["high"]
    assert spectra["of_cg"] == pooled["joint_count"]
    # SDSS gives no value for a single galaxy.
    assert spectra["n_cg"] + spectra["n_ctrl"] == spectra["of_cg"] + spectra["of_ordinary"] - 1
    old, new = (pd.read_csv(DATA / name, dtype={"specobjid": "int64"})
                for name in ("galspecindx_dr12.csv", "galspecindx_dr12_quenched_early.csv"))
    assert new.specobjid.is_unique and not new.specobjid.isin(old.specobjid).any() and len(new) == 638
    assert new.d4000_n_err.le(0).sum() == 1 and new.d4000_n[new.d4000_n_err > 0].between(1, 2.5).all()
    # Quenching by weak Halpha avoids the rates that rely on this index and gives the same answer.
    halpha = spectra["halpha"]
    assert halpha["n_cg"] == halpha["of_cg"] and halpha["of_ordinary"] - halpha["n_ctrl"] < 15
    for row in (spectra, halpha):
        assert row["low"] < 0 < row["high"]
