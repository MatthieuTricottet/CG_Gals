"""Radius, host and group properties behind the excess of the primary sample."""

import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as api
from scipy.special import expit

from src.cores import primary_checks as pc
from src.cores.common import COSMO, DATA, OTHER_SPECTRA, OUT, dr16, hmcg_members, hmcg_table, parent_catalogue
from src.cores.hickson import MU_MAX
from tests.test_group_weights import _per_group_scores
from tests.test_radial_effect import _check, _difference, _fit, sample  # noqa: F401

BASE = ["mass", "m2", "zbg", "halo", "extra"]
RADIUS = BASE + ["log_x", "bend_x", "cross_x"]
DISTANCE = RADIUS + ["ld", "ld2"]
Z95 = 1.959964


@pytest.fixture(scope="module")
def completed():
    return json.loads((OUT / "results.json").read_text())["completed"]


@pytest.fixture(scope="module")
def stored(completed):
    return completed["primary_checks"]


@pytest.fixture(scope="module")
def primary(sample):  # noqa: F811
    v = sample[0]
    unit = pd.read_csv(OUT / "completed_satellites.csv").set_index("objid", verify_integrity=True).unit
    return v.assign(joint=v.Q * v.E, unit=v.objid.map(unit))


@pytest.fixture(scope="module")
def members():
    """Satellites in the hosts of the CGs matched in full, with the radial terms of the paper."""
    v = pd.read_csv(OUT / "completed_host_satellites.csv")
    x = np.log10(v.r / v.r200)
    return v.assign(m2=(v.mass - 10.5) ** 2, log_x=x, bend_x=(x + .5).clip(lower=0), cross_x=(v.halo - 13.2) * (x + .5), joint=v.Q * v.E)


def _sides(v):
    return dict(joint=("joint", v.mass.ge(10)), low_Q=("Q", v.mass.lt(10)))


def _clustered(y, x, hosts, offset=None):
    model = api.GLM(np.asarray(y, float), x, family=api.families.Binomial(), offset=offset)
    return model.fit(cov_type="cluster", cov_kwds=dict(groups=np.asarray(hosts)))


def _values(row):
    return [row[k] for k in ("estimate", "low", "high")]


def test_satellites_inside_are_those_of_the_matched_cgs(members):
    cg = pd.read_csv(OUT / "completed_satellites.csv")
    kind = pd.read_csv(OUT / "completed_groups.csv").set_index("cg")["sample"]
    matched = cg[cg.unit.map(kind).isin(["main", "extension"])].set_index("objid", verify_integrity=True)
    inside = members[members.inside & members[["mass", "Q", "E"]].notna().all(axis=1)].set_index("objid", verify_integrity=True)
    assert set(inside.index) == set(matched.index) and len(matched) == 317
    for column in ("host", "mass", "Q", "E", "r", "r200", "halo", "extra"):
        assert np.allclose(inside.loc[matched.index, column], matched[column], rtol=1e-6)
    outside = members[~members.inside]
    assert set(outside.host) <= set(members.host[members.inside]) and outside.objid.is_unique
    assert not outside.objid.isin(hmcg_members().objid).any() and outside.r.gt(0).all()


def test_contrasts_inside_and_outside_the_cgs(primary, members, stored):
    for y, (outcome, _) in _sides(primary).items():
        ordinary = primary[primary.cg.eq(0) & _sides(primary)[y][1]]
        v = members[_sides(members)[y][1]].dropna(subset=["Q", "E"]).assign(cg=1)
        both = v.groupby("host").inside.transform("nunique") == 2
        for scope, u in (("all", v), ("shared", v[both])):
            fits = {}
            for zone, a in (("inside", u[u.inside]), ("outside", u[~u.inside])):
                frame = pd.concat([a, ordinary], ignore_index=True)
                fits[zone], row = _fit(frame, RADIUS, frame[outcome]), stored["inside_outside"][y][scope][zone]
                _check(row, *fits[zone])
                assert (row["n"], row["hosts"], row["events"]) == (len(a), a.host.nunique(), a[outcome].sum())
                assert row["median_x"] == pytest.approx((a.r / a.r200).median())
            _check(stored["inside_outside"][y][scope]["difference"], *_difference(fits["inside"], fits["outside"]))


def _shared(primary, members, y):
    """Outcome, ordinary satellites, and the classified satellites of the CG hosts that have some on both sides."""
    outcome, keep = _sides(primary)[y]
    v = members[_sides(members)[y][1]].dropna(subset=["Q", "E"])
    return outcome, primary[primary.cg.eq(0) & keep], v[v.groupby("host").inside.transform("nunique") == 2]


def _inside_minus_outside(v, ordinary, outcome, fit=_fit):
    """The two contrasts, then their difference. ``fit`` takes a frame, the columns and the outcome."""
    frames = (pd.concat([a.assign(cg=1), ordinary.assign(cg=0)], ignore_index=True) for a in (v[v.inside], v[~v.inside]))
    a, b = (fit(frame, RADIUS, frame[outcome]) for frame in frames)
    return a, b, _difference(a, b)


def test_shared_hosts_with_equal_weights_and_without_each_host(primary, members, stored):
    for y in ("joint", "low_Q"):
        outcome, ordinary, v = _shared(primary, members, y)
        row = stored["inside_outside"][y]["shared"]
        x = v.r / v.r200
        inner, outer = x[v.inside].groupby(v.host).max(), x[~v.inside].groupby(v.host).min()
        assert row["hosts"] == len(inner) == len(outer) and row["overlapping"] == (inner > outer).sum()
        largest = v[~v.inside].groupby("host").size().sort_values()[-6:]
        assert row["largest"] == dict(hosts=6, n=largest.sum())
        equal = _inside_minus_outside(v, ordinary, outcome, lambda t, columns, _: _per_group_scores(t, outcome, terms=columns))
        for key, (estimate, scores) in zip(("inside", "outside", "difference"), equal):
            half = Z95 * np.linalg.norm(scores)
            assert _values(row["equal_weights"][key]) == pytest.approx([estimate, estimate - half, estimate + half], abs=1e-3)
        # Leave out the hosts that weigh most, then compare with the stored range.
        low, high = row["without_one"]["estimates"]
        for host in largest.index[-3:]:
            estimate, scores = _inside_minus_outside(v[v.host != host], ordinary, outcome)[2]
            assert low - 1e-6 <= estimate <= high + 1e-6
            assert row["without_one"]["excluding_zero"] < row["hosts"] or abs(estimate) > Z95 * np.linalg.norm(scores)
    joint = stored["inside_outside"]["joint"]["shared"]
    assert joint["overlapping"] == 0 and joint["without_one"]["excluding_zero"] == joint["hosts"]


def test_joint_contrast_without_rich_cg_hosts(primary, members, stored):
    """Count all eligible members before the mass cut. Keep the full ordinary reference."""
    outcome, ordinary, v = _shared(primary, members, "joint")
    main = pd.read_csv(DATA / "PC_Gals.csv", usecols=["Group", "M_r"]).rename(columns={"Group": "host"})
    extra = pd.read_csv(DATA / "supplementary_hosts.csv.gz", usecols=["host", "M_r"])
    galaxies = pd.concat([main, extra], ignore_index=True)
    eligible = galaxies.M_r <= galaxies.groupby("host").M_r.transform("min") + 3
    richness = v.host.map(eligible.groupby(galaxies.host).sum())
    assert richness.notna().all()
    rows = stored["inside_outside"]["joint"]["shared"]["without_rich"]
    assert [row["limit"] for row in rows] == [20, 15, 12, 10]
    assert (rows[0]["omitted_hosts"], rows[0]["omitted_outside"]) == (4, 70)
    for row in rows:
        rich = richness > row["limit"]
        assert (row["omitted_hosts"], row["omitted_outside"]) == (v.host[rich].nunique(), (rich & ~v.inside).sum())
        _check(row["difference"], *_inside_minus_outside(v[~rich], ordinary, outcome)[2])


def test_the_same_split_in_ordinary_hosts_with_a_compact_core(primary, members, stored):
    """Inside means the central quartet. Its hosts leave the reference, for the CGs as well."""
    q = pd.read_csv(OUT / "completed_ordinary_quartets.csv")
    for y in ("joint", "low_Q"):
        outcome, ordinary, cgs = _shared(primary, members, y)
        a = ordinary[ordinary.host.isin(q.host[q.compact & ~q.isolated])]
        a = a.assign(inside=a.objid.isin(q.objid))
        a = a[a.groupby("host").inside.transform("nunique") == 2]
        others = ordinary[~ordinary.host.isin(a.host)]
        row, fits = stored["inside_outside"][y]["compact_hosts"], _inside_minus_outside(a, others, outcome)
        for key, fit in zip(("inside", "outside", "difference"), fits):
            _check(row[key], *fit)
        assert (row["hosts"], row["inside"]["n"], row["outside"]["n"]) == (a.host.nunique(), a.inside.sum(), (~a.inside).sum())
        cg_difference = _inside_minus_outside(cgs, others, outcome)[2]
        _check(row["cg_difference"], *cg_difference)
        _check(row["change"], *_difference(cg_difference, fits[2]))


def test_ordinary_fractions_by_radius_at_the_cg_masses(primary, stored):
    edges, haloes = (0.2, 0.4, 0.8), (13.0, 13.4)
    rows = stored["by_radius"]
    assert (tuple(rows["edges"]), tuple(rows["halo_edges"])) == (edges, haloes)
    for y, (outcome, keep) in _sides(primary).items():
        v = primary[keep]
        cg, radius = v.cg.to_numpy() == 1, np.digitize(v.r / v.r200, edges)
        assert rows[y]["observed"] == pytest.approx(100 * v[outcome][cg].mean(), abs=1e-6)
        for name, cell in (("all", radius), ("halo", 4 * np.digitize(v.halo, haloes) + radius)):
            codes, terms = np.where(cg, 0, 1 + cell), v[["mass", "m2", "zbg"]]
            x = np.column_stack([np.eye(codes.max() + 1)[codes], (terms - terms.mean()) / terms.std()])
            fit = _clustered(v[outcome], x, v.host)
            for i, row in enumerate(rows[y][name]):
                here, there = x[cg], x[cg].copy()
                there[:, 0], there[:, 1 + i] = 0, 1
                p, q = fit.predict(here), fit.predict(there)
                gradient = ((p * (1 - p)) @ here - (q * (1 - q)) @ there) / len(here)
                estimate, half = 100 * (p - q).mean(), 100 * Z95 * np.sqrt(gradient @ fit.cov_params() @ gradient)
                assert row["fraction"] == pytest.approx(100 * q.mean(), abs=1e-4)
                assert _values(row) == pytest.approx([estimate, estimate - half, estimate + half], abs=1e-3)
                assert (row["n"], row["cg"]) == ((~cg & (cell == i)).sum(), (cg & (cell == i)).sum())
                assert row["cg_events"] == v[outcome][cg & (cell == i)].sum()
                assert (row["halo_bin"], row["radius_bin"]) == (i // 4 if name == "halo" else None, i % 4)


def _beyond_ordinary(v, outcome):
    """Log odds of each CG satellite in the fit to ordinary satellites alone."""
    ordinary, a = v[v.cg == 0], v[v.cg == 1]
    terms = ordinary[RADIUS]
    x, at = (np.column_stack([np.ones(len(u)), (u[RADIUS] - terms.mean()) / terms.std()]) for u in (ordinary, a))
    return a, at @ api.Logit(ordinary[outcome].to_numpy(), x).fit(disp=False).params


def _logarithms(unit):
    table = hmcg_table().loc[unit]
    size = np.radians(table.diam.to_numpy() / 120) * COSMO.angular_diameter_distance(table.zz.to_numpy()).to_value("kpc")
    sigma = np.maximum(table.sig.to_numpy(), 30)
    return dict(surface_brightness=-0.4 * table.mu.to_numpy(), size=np.log10(size), dispersion=np.log10(sigma),
                crossing_time=np.log10(size / sigma))


def test_slopes_with_the_properties_of_the_cgs(primary, stored):
    for y, (outcome, keep) in _sides(primary).items():
        a, eta = _beyond_ordinary(primary[keep], outcome)
        for name, value in _logarithms(a.unit.astype(int)).items():
            fit = _clustered(a[outcome], np.column_stack([np.ones(len(a)), value - value.mean()]), a.host, offset=eta)
            row, half = stored["group_trends"][y][name], Z95 * fit.bse[1]
            assert _values(row) == pytest.approx([fit.params[1], fit.params[1] - half, fit.params[1] + half], abs=1e-4)
            assert row["sd"] == pytest.approx(value.std())


def test_a_trend_among_cgs_would_be_found(primary):
    """Redraw the outcome of the CG satellites with a known slope, then without any."""
    v = primary[primary.mass >= 10].copy()
    a, eta = _beyond_ordinary(v, "joint")
    unit, value = a.set_index("host").unit.astype(int).to_dict(), _logarithms(a.unit.astype(int))["crossing_time"]
    rng = np.random.default_rng(11)
    low = v.assign(mass=v.mass - 2)  # the function also fits the other mass range
    for slope in (0.0, -3.0):
        drawn = v.copy()
        drawn.loc[a.index, "joint"] = (rng.random(len(a)) < expit(eta + slope * (value - value.mean()))).astype(float)
        row = pc.group_trends(pd.concat([drawn, low], ignore_index=True), unit)["joint"]["crossing_time"]
        assert row["low"] < slope < row["high"] and (row["high"] < 0) == (slope < 0)


def test_trend_with_neighbour_distance_in_ordinary_groups(primary, completed):
    raw = pd.read_csv(OUT / "completed_parent.csv")
    richness = np.log10(raw[raw.cg == 0].groupby("host").size() + 1)
    v = primary[primary.cg.eq(0) & primary.mass.ge(10)]
    v = v.assign(logN=v.host.map(richness))
    row = completed["physical"]["ordinary_trend"]
    kpc = pd.read_csv(OUT / "completed_neighbours.csv").set_index("host").distance_kpc
    hosts = primary.host[primary.cg == 0].unique()
    assert row["kpc"] == pytest.approx(kpc.loc[hosts].quantile([.25, .75]).tolist()) and row["n"] == len(v)
    for key, columns in (("fixed", DISTANCE), ("richness", DISTANCE + ["logN"])):
        mean, sd = v[columns].mean(), v[columns].std()

        def design(frame):
            return np.column_stack([np.ones(len(frame)), (frame[columns] - mean) / sd])

        fit = _clustered(v.joint, design(v), v.host)
        near, far = (design(v.assign(ld=d, ld2=d ** 2)) for d in np.log10(row["kpc"]))
        p, q = fit.predict(far), fit.predict(near)
        gradient = ((p * (1 - p)) @ far - (q * (1 - q)) @ near) / len(v)
        estimate, half = 100 * (p - q).mean(), 100 * Z95 * np.sqrt(gradient @ fit.cov_params() @ gradient)
        assert [row[key]["near"], row[key]["far"]] == pytest.approx([100 * q.mean(), 100 * p.mean()], abs=1e-4)
        assert _values(row[key]) == pytest.approx([estimate, estimate - half, estimate + half], abs=1e-3)


def test_median_neighbour_distance_per_satellite(primary, completed):
    for side, keep in (("low", primary.mass < 10), ("high", primary.mass >= 10)):
        medians = (10 ** primary.ld[keep]).groupby(primary.cg).median()
        assert completed["physical"]["medians"][side] == pytest.approx(dict(cg=medians[1], ordinary=medians[0]))


def test_few_quenched_early_types_are_young(primary, completed):
    """Count them from the SDSS indices, by the spectrum of Paper I in the main volume and that of DR16 elsewhere."""
    # Some eBOSS identifiers need the 64th bit.
    first, added, others = (pd.read_csv(DATA / name, dtype={"specobjid": "UInt64"}).query("d4000_n_err > 0").set_index("specobjid").d4000_n
                            for name in ("galspecindx_dr12.csv", "galspecindx_dr12_quenched_early.csv", OTHER_SPECTRA.name))
    # Two photometric objects can share a spectrum, which gives them the same index.
    first, added = (index[~index.index.duplicated()] for index in (pd.concat([first, others]), pd.concat([added, others])))
    v = primary[primary.mass.ge(10) & primary.joint.eq(1)]
    value = v.objid.map(parent_catalogue().set_index("objid").specobjid.astype("UInt64")).map(first).astype(float)
    value = value.fillna(v.objid.map(dr16().specObjID.astype("UInt64")).map(added).astype(float))
    young = completed["physical"]["dn4000"]["young"]
    assert young["limit"] == 1.55
    for key, arm in (("cg", 1), ("ordinary", 0)):
        known = value[v.cg.eq(arm)].dropna()
        assert young[key] == dict(n=len(known), events=int((known < 1.55).sum()))


def test_excess_without_satellites_that_make_their_cg_bright_enough(primary, completed):
    h = hmcg_members()
    h["flux"] = 10 ** (-0.4 * h.r0)
    others = 1 - h.flux / h.groupby("cg").flux.transform("sum")
    faded = (h.cg.map(hmcg_table().mu) - 2.5 * np.log10(others)).groupby([h.cg, h.objid]).first()
    v = primary[primary.mass >= 10]
    a = v[v.cg == 1]
    bright = pd.Series([faded[int(u), o] <= MU_MAX for u, o in zip(a.unit, a.objid)], index=a.index)
    row = completed["surface_brightness"]["high"]
    assert (row["n"], row["removed"]) == (bright.sum(), (~bright).sum())
    u = v.drop(index=bright.index[~bright])
    _check(row, *_fit(u, RADIUS, u.joint))
