"""All unflagged HMCGs at fixed projected radius and neighbour distance, by sample and by catalogue match."""

import json

import numpy as np
import pandas as pd
import pytest

from src.cores import completed as C, joint, neighbourhood as N, parent_sample as PS, stellar_mass as SM
from src.cores.common import OUT, hmcg_members, hmcg_table
from src.cores.registry import load_registry


@pytest.fixture(scope="module")
def results():
    return json.loads((OUT / "results.json").read_text())["completed"]


@pytest.fixture(scope="module")
def sets():
    """The nine sets of CGs, rebuilt from the published tables."""
    s = C.load_restored(load_registry())
    everyone, complete = set(s.index), set(s.index[~s.lost])
    ours = set(pd.read_csv(OUT / "completed_groups.csv").cg)
    out = dict(all=everyone, selected=ours, left_out=everyone - ours, complete=complete, incomplete=everyone - complete)
    for name in ("selected", "left_out"):
        out[name + "_complete"] = out[name] & complete
        out[name + "_incomplete"] = out[name] - complete
    return out


def test_sets_follow_from_the_tables(results, sets):
    x = results["parent_sample"]
    counts = {name: len(group) for name, group in sets.items()}
    assert counts == dict(all=257, selected=160, left_out=97, complete=177, incomplete=80, selected_complete=110,
                          selected_incomplete=50, left_out_complete=67, left_out_incomplete=30)
    assert {name: x[name]["cgs"] for name in counts} == counts
    for a, b, both in (("selected", "left_out", "all"), ("complete", "incomplete", "all"),
                       ("selected_complete", "selected_incomplete", "selected"),
                       ("left_out_complete", "left_out_incomplete", "left_out")):
        for side in ("low", "high"):
            for key in ("n", "events", "hosts"):
                assert x[a][side][key] + x[b][side][key] == x[both][side][key]


def test_radial_fits_agree_with_the_earlier_comparison(results):
    """The same galaxies and reference enter both blocks. Only the neighbour distance is new."""
    x, u = results["parent_sample"], results["unselected_hmcg"]
    for name, key in (("all", "all_257"), ("selected", "selected"), ("left_out", "left_out")):
        for field in ("n", "events", "hosts"):
            assert x[name]["low"][field] == u[key]["low"][field]
        for field in ("estimate", "low", "high"):
            assert x[name]["low"]["radial"][field] == pytest.approx(u[key]["low"]["Q"][field], abs=1e-8)
        assert x[name]["high"]["n"] == u[key]["high"]["n"]
    # The massive satellites of our CGs give the result of the halo model.
    main = results["joint"]["high"]["uniform"]
    assert x["selected"]["high"]["distance"]["estimate"] == pytest.approx(main["estimate"], abs=1)


def test_statements_on_the_parent_catalogue(results):
    x = results["parent_sample"]
    high, low = ({name: x[name][side]["distance"] for name in x if "cgs" in x[name]} for side in ("high", "low"))
    # The high-mass excess extends to the whole catalogue once the neighbour distance enters, the deficit does not.
    assert high["all"]["low"] > 0 and x["all"]["high"]["radial"]["low"] < 0 < x["all"]["high"]["radial"]["estimate"]
    assert low["selected"]["high"] < 0 and low["all"]["low"] < 0 < low["all"]["high"]
    assert low["left_out"]["low"] > 0 and x["selected_minus_left_out"]["low"]["high"] < 0
    assert x["selected_minus_left_out"]["high"]["low"] < 0 < x["selected_minus_left_out"]["high"]["high"]
    # Complete matches show the excess inside and outside the sample, incomplete ones do not.
    for prefix in ("", "selected_", "left_out_"):
        assert high[prefix + "complete"]["estimate"] > 8 > 0 > high[prefix + "incomplete"]["estimate"]
        assert x[prefix + "incomplete_minus_complete"]["high"]["high"] < 0
    # In the 67 complete matches outside the primary sample alone, the interval just includes zero.
    assert min(high["complete"]["low"], high["selected_complete"]["low"]) > 0 > high["left_out_complete"]["low"] > -1
    assert x["complete"]["high"]["radial"]["low"] > 0
    # Neither the BGG magnitude nor the closest pair of members explains it.
    assert all(row["high"] < 0 for row in x["same_composition"].values())
    assert x["direct"]["low"] > 0 and x["direct"]["n"] < x["direct"]["of"] == x["all"]["high"]["n"]


def test_differences_share_the_ordinary_reference():
    rng = np.random.default_rng(12)
    hosts = np.r_[-np.arange(1, 121), np.arange(200, 360)]
    host = np.repeat(hosts, 4)
    n = len(host)
    mass = 9.5 + np.tile([0, 0, 1, 1], len(hosts)) + rng.uniform(-0.4, 0.4, n)
    log_r = rng.uniform(1.4, 2.8, n)
    ld = rng.uniform(2.2, 3.1, len(hosts)).repeat(4)
    t = pd.DataFrame(dict(
        objid=np.arange(n), host=host, cg=(host < 0).astype(int), mass=mass, m2=(mass - 10.5) ** 2,
        zbg=rng.uniform(0.01, 0.045, len(hosts)).repeat(4), log_r=log_r, bend_r=np.clip(log_r - 2.2, 0, None),
        extra=host % 2, ld=ld, ld2=ld**2, Q=rng.integers(2, size=n), E=rng.integers(2, size=n),
        M_BGG=rng.uniform(-23, -21, len(hosts)).repeat(4)))
    t["joint"] = t.Q * t.E
    cgs = set(hosts[hosts < 0])
    selected, complete = {h for h in cgs if h > -71}, {h for h in cgs if h % 3}
    x = PS.diagnostics(t, cgs, selected, complete, pd.Series(rng.uniform(5, 200, 120), index=list(cgs)))
    assert x["left_out_incomplete"]["cgs"] == len(cgs - selected - complete)
    low = t[t.mass < 10]
    for name, group in (("selected", selected), ("left_out", cgs - selected)):
        v = low[(low.cg == 0) | low.host.isin(group)]
        assert x[name]["low"]["distance"] == pytest.approx(PS.H._interval(SM._diff(v, "Q", PS.DISTANCE)))
        assert x[name]["low"]["events"] == v.Q[v.cg == 1].sum()
    row, a, b = (x[k]["low"] for k in ("selected_minus_left_out", "selected", "left_out"))
    assert row["estimate"] == pytest.approx(a["distance"]["estimate"] - b["distance"]["estimate"])
    # Common controls make the interval narrower than for two independent estimates.
    width = [r["high"] - r["estimate"] for r in (row, a["distance"], b["distance"])]
    assert width[0] < np.hypot(*width[1:])
    massive = t[(t.mass >= 10) & (t.cg == 1)]
    code = (~massive.host.isin(complete)).astype(int)
    first, second = PS.H._predictions(massive, "joint", PS.DISTANCE, code)
    assert x["same_composition"]["free"]["estimate"] == pytest.approx(second[0] - first[0])


def test_neighbours_come_from_outside_the_group(monkeypatch):
    """The core of each CG holds all its members, and ordinary hosts keep the distances of the main comparison."""
    seen = {}

    def distances(bgg, core, sky):
        seen.update(bgg=bgg, core=core)
        return pd.DataFrame(dict(d=[250.0]), index=bgg.index)

    monkeypatch.setattr(PS.N, "distances", distances)
    member = dict(cg=1, ra0=150.0, dec0=2.0, z0=0.03, zbg=0.03, mass=9.5, m2=1.0, log_r=2.0, bend_r=0.0, extra=0, Q=1.0)
    galaxies = pd.DataFrame([dict(member, host=-7, objid=1, rk=1, r=0.0, E=1.0, M1_h=-21.0),
                             dict(member, host=-7, objid=2, rk=2, r=100.0, E=1.0, M1_h=-21.0),
                             dict(member, host=-7, objid=3, rk=3, r=100.0, E=np.nan, M1_h=-21.0)])
    ordinary = pd.DataFrame([dict(member, host=5, objid=10, cg=0, E=0.0, M_BGG=-22.0),
                             dict(member, host=9, objid=11, cg=1, E=0.0, M_BGG=-22.0)])
    t = PS.satellites(galaxies, ordinary, pd.Series({5: 800.0, 9: 100.0}), pd.Series({1: -21.5}), None)
    assert seen["core"].loc[-7] == {1, 2, 3} and seen["bgg"].M_BGG.loc[-7] == -21.5
    assert t.objid.tolist() == [2, 10] and t.joint.tolist() == [1.0, 0.0]
    assert 10**t.ld.to_numpy() == pytest.approx([250.0, 800.0])


def test_direct_match_respects_every_tolerance():
    rng = np.random.default_rng(3)
    cuts = PS.CALIPERS
    a = pd.DataFrame({k: rng.uniform(0, 3 * v, 12) for k, v in cuts.items()})
    b = pd.DataFrame({k: rng.uniform(0, 3 * v, 4000) for k, v in cuts.items()}).assign(host=rng.integers(1, 900, 4000))
    weights, counts = N.nearest_hosts(a, b, cuts)
    for i, row in a.iterrows():
        gap = pd.DataFrame({k: (b[k] - row[k]).abs() / v for k, v in cuts.items()})
        inside = b[(gap <= 1).all(axis=1)].assign(d=(gap**2).sum(axis=1))
        nearest = inside.sort_values("d").drop_duplicates("host").head(10)
        assert counts[i] == len(nearest)
        expected = set(nearest.index) if len(nearest) >= 3 else set()
        assert set(np.flatnonzero(weights[i])) == expected
        assert weights[i].sum() == pytest.approx(1 if expected else 0)


def test_the_apparent_brightest_member_starts_the_radii():
    """Every member of the unflagged HMCGs enters, and radii start from the brightest in the HMCG photometry."""
    s = C.load_restored(load_registry())
    galaxies, rows = SM.unflagged_hmcgs(load_registry(), _no_measurements(), s.index)
    assert set(-galaxies.host) == set(rows.cg) == set(s.index)
    own = hmcg_members()
    own = own[own.cg.isin(s.index)]
    assert len(galaxies) == len(own)
    first = galaxies[galaxies.rk == 1].set_index("host").r0
    assert first.to_numpy() == pytest.approx(own.groupby("cg").r0.min().reindex(-first.index).to_numpy())
    assert (galaxies.r[galaxies.rk == 1] == 0).all() and (galaxies.r[galaxies.rk > 1] > 0).sum() > 800


def _no_measurements():
    """An SDSS table without any measurement, enough to build the positions and ranks."""
    return pd.DataFrame(dict(lgm=pd.Series(dtype=float), sSFR=pd.Series(dtype=float), p_E=pd.Series(dtype=float),
                             p_S=pd.Series(dtype=float)), index=pd.Index([], dtype="int64"))


@pytest.fixture(scope="module")
def census():
    return pd.read_csv(OUT / "completed_parent.csv", float_precision="round_trip",
                       dtype={"objid": "int64", "centre_objid": "Int64"})


def test_parent_census_precedes_the_mass_and_classification_cuts(census, sets):
    a = census[census.cg == 1]
    d = C.members()
    d = d[d.cg.isin(sets["all"])]
    # The duplicate BGG of HMCG 181 is excluded even when counting missing spectra.
    centres = d.sort_values(["cg", "r0", "objid"]).drop_duplicates("cg").set_index("cg").objid
    assert a.objid.is_unique and set(a.objid) == set(d.objid) - set(centres)
    assert a.centre_objid.eq((-a.host).map(centres)).all()
    assert set(-a.host[a.selected]) == sets["selected"]
    assert set(-a.host[a.complete]) == sets["complete"]
    assert set(-a.host[~a.same_centre]) == set(centres.index[~centres.isin(d.objid[d.sat == 0])])
    assert census.classified.eq(census[["mass", "E", "Q"]].notna().all(axis=1)).all()
    assert census.central.eq(census.objid.isin(N.central_galaxies().dropna())).all()
    assert census.in_lim.eq(census.objid.isin(C.HK.lim_catalogue().objid)).all()
    assert a.ld.notna().all() and (a.radius_kpc > 0).all()
    assert a.distance_kpc.to_numpy() == pytest.approx(10**a.ld.to_numpy())
    assert a.radius_kpc.to_numpy() == pytest.approx(10**a.log_r.to_numpy())
    assert a.host.nunique() == 257 and len(a) == 882
    assert a.loc[a.host == -181, "objid"].size == 3


def test_primary_and_other_cgs_share_no_companion(census):
    a = census[census.cg == 1]
    primary, others = (set(g.objid) for _, g in a.groupby(~a.selected.astype(bool)))
    assert primary and others and not primary & others


def test_classified_primary_overlap_by_galaxy(census, results):
    """Follow individual galaxies through the switch to DR16 and apparent centres."""
    primary = pd.read_csv(OUT / "completed_satellites.csv").set_index("objid")
    companions = census[census.cg.eq(1) & census.selected]
    parent = companions[companions.classified].set_index("objid")
    common = primary.index.intersection(parent.index)
    outgoing = primary.index.difference(parent.index)
    incoming = parent.index.difference(primary.index)
    old_centres = C.members().query("sat == 0").objid
    assert incoming.isin(old_centres).all()
    assert primary.loc[common, "mass"].ge(10).equals(parent.loc[common, "mass"].ge(10))
    changed = results["parent_sample"]["primary_overlap"]
    assert changed == dict(shared=len(common), became_centre=outgoing.isin(companions.centre_objid).sum(),
                           became_companion=len(incoming))
    assert changed == dict(shared=442, became_centre=2, became_companion=2)


def test_four_classes_in_the_parent_sample(census, results):
    """The shares follow from the table, the changes sum to zero, and the joint class agrees with its own fit."""
    x = results["parent_sample"]
    v = census[census.classified & (census.mass >= 10)]
    a = v[v.cg == 1]
    classes = x["classes"]
    shares = dict(active_spiral=(a.Q == 0) & (a.E == 0), active_early=(a.Q == 0) & (a.E == 1),
                  quenched_spiral=(a.Q == 1) & (a.E == 0), joint=(a.Q == 1) & (a.E == 1))
    for key, chosen in shares.items():
        assert classes[key]["observed"] == pytest.approx(100 * chosen.mean(), abs=1e-4)
    assert sum(row["estimate"] for row in classes.values()) == pytest.approx(0, abs=1e-6)
    assert classes["joint"]["estimate"] == pytest.approx(x["all"]["high"]["distance"]["estimate"], abs=0.5)
    again, spirals = joint._multinomial(v.assign(sat=1), PS.DISTANCE)
    assert x["spiral_difference"] == pytest.approx(spirals, abs=1e-6)
    for key, row in classes.items():
        assert again[key] == pytest.approx(row, abs=1e-6)


def test_catalogue_match_sensitivity_uses_all_companions_to_select_groups(census, results):
    a = census[census.cg == 1]
    v = census[census.classified & (census.mass >= 10)]
    check = results["parent_sample"]["checks"]
    for key, keep, counts in (
        ("all_q", a.Q.notna(), (142, 35)),
        ("all_classes", a.Q.notna() & a.E.notna(), (113, 27)),
        ("centre_only", a.complete | (a.in_lim & ~a.centre_in_lim), (177, 42)),
        ("same_centre", a.same_centre, (175, 73)),
        ("single", a.nlim == 1, (131, 42)),
        ("split", a.nlim > 1, (46, 38)),
    ):
        scores = []
        for name, group_count in zip(("complete", "incomplete"), counts):
            groups = set(a.host[a.complete == (name == "complete")]) - set(a.host[~keep])
            sub = v[(v.cg == 0) | v.host.isin(groups)]
            cg = sub[sub.cg == 1]
            row = check[key][name]
            assert row["groups"] == len(groups) == group_count
            assert (row["n"], row["hosts"], row["events"]) == (len(cg), cg.host.nunique(), (cg.Q * cg.E).sum())
            scores.append(SM._diff(sub, "joint", PS.DISTANCE))
        expected = PS.H._interval(PS.H._difference(scores[1], scores[0]))
        assert check[key]["difference"] == pytest.approx(expected)
    # Fewer CGs meet these two requirements. The difference stays the same and its interval just includes zero.
    for key in ("all_q", "all_classes"):
        assert abs(check[key]["difference"]["estimate"] - results["parent_sample"]["incomplete_minus_complete"]["high"]["estimate"]) < 1
        assert 0 < check[key]["difference"]["high"] < 1


def test_parent_estimates_survive_mass_and_centrality_checks(census, results):
    x = results["parent_sample"]
    check = x["checks"]
    t = census[census.classified]
    high = t[t.mass >= 10]
    assert x["calipers"] == PS.CALIPERS
    assert (x["all"]["high"]["n"], x["all"]["high"]["hosts"], x["all"]["high"]["events"]) == (446, 223, 236)
    assert check["central"] == dict(cg=67, ordinary=19, unknown=2, changed=9)
    for row, frame, y in (
        (check["Q"]["all"], high, "Q"), (check["E"]["all"], high, "E"),
        (check["exclude_central"]["all"], high[~high.central], "joint"),
        (check["noncentral"]["all"], high[~high.central & high.in_lim], "joint"),
        *((row, t[t.mass >= float(label)], "joint") for label, row in check["cuts"].items()),
    ):
        assert row["n"] == frame.cg.sum() and row["controls"] == frame.cg.eq(0).sum()
        assert row["events"] == frame.loc[frame.cg == 1, y].sum()
        contrast = PS.H._interval(SM._diff(frame, y, PS.DISTANCE))
        assert {k: row[k] for k in contrast} == pytest.approx(contrast)
        assert row["estimate"] > 5 and row["low"] > (-1 if row is check["cuts"]["10.2"] else 0)
    assert check["noncentral"]["all"]["n"] == x["direct"]["noncentral"]["of"] == 377


def _contrast(frame, outcome="joint"):
    return PS.H._interval(SM._diff(frame, outcome, PS.DISTANCE))


def test_early_types_and_colour_of_massive_companions(census, results):
    x = results["parent_sample"]
    early = x["early_types"]
    massive = census[census.classified & (census.mass >= 10)]
    for key, cols in (("radial", SM.KPC), ("distance", PS.DISTANCE)):
        contrast = PS.H._interval(SM._diff(massive, "E", cols))
        assert {k: early[key][k] for k in contrast} == pytest.approx(contrast)
    # The result depends on the neighbour distance, in both samples.
    primary = results["joint"]["early_types"]
    for block in (early, primary):
        assert block["distance"]["low"] > 0 > block["radial"]["low"]
    assert primary["distance"]["estimate"] == pytest.approx(results["physical"]["pooled"]["high"]["E"]["estimate"])
    spirals = massive[massive.E == 0]
    a = spirals[spirals.cg == 1]
    assert (early["spirals"]["n"], early["spirals"]["events"]) == (len(a), a.Q.sum())
    contrast = _contrast(spirals, "Q")
    assert {k: early["spirals"][k] for k in contrast} == pytest.approx(contrast)
    # Every quenched early type has a colour. Compare with ordinary least squares, clustering by host.
    import statsmodels.api as sm

    v = massive[massive.joint == 1]
    row = x["colour"]
    assert v.colour.notna().all() and (row["n_cg"], row["n_ctrl"]) == (v.cg.sum(), v.cg.eq(0).sum())
    assert row["n_cg"] == x["all"]["high"]["events"]
    fit = sm.OLS(v.colour, sm.add_constant(v[["cg", *PS.DISTANCE]].astype(float))).fit(
        cov_type="cluster", cov_kwds=dict(groups=v.host.to_numpy()))
    assert row["estimate"] == pytest.approx(fit.params.cg, abs=1e-9)
    assert row["high"] - row["estimate"] == pytest.approx(1.96 * fit.bse.cg, rel=0.01)
    assert row["low"] < 0 < row["high"]


def test_halves_of_the_catalogue_by_surface_brightness(census, results):
    block = results["parent_sample"]["surface_brightness"]
    mu = census[census.cg == 1].groupby("host").mu.agg(["first", "nunique"])
    assert mu["nunique"].eq(1).all() and census.mu[census.cg == 0].isna().all()
    mu = mu["first"]
    assert mu.to_numpy() == pytest.approx(hmcg_table().mu.reindex(-mu.index).to_numpy())
    assert block["median"] == pytest.approx(np.median(mu))
    high = census[census.classified & (census.mass >= 10)]
    scores = []
    # The smaller magnitude is the brighter group.
    for key, hosts in (("bright", mu.index[mu <= block["median"]]), ("faint", mu.index[mu > block["median"]])):
        sub = high[(high.cg == 0) | high.host.isin(hosts)]
        a, row = sub[sub.cg == 1], block[key]
        assert (row["groups"], row["n"], row["events"]) == (len(hosts), len(a), a.joint.sum())
        assert row["estimate"] == pytest.approx(_contrast(sub)["estimate"])
        scores.append(SM._diff(sub, "joint", PS.DISTANCE))
    assert block["bright"]["groups"] + block["faint"]["groups"] == 257
    assert block["difference"] == pytest.approx(PS.H._interval(PS.H._difference(*scores)))
    assert block["difference"]["low"] < 0 < block["difference"]["high"]


def test_no_ordinary_satellite_is_its_own_neighbour(census, results):
    # Compare the identifiers as text. As floats, nearby 64-bit integers merge.
    near = pd.read_csv(OUT / "completed_neighbours.csv", dtype={"neighbour_objid": str}).set_index("host")
    own = census.cg.eq(0) & census.objid.astype(str).eq(census.host.map(near.neighbour_objid))
    assert own.equals(census.distance_kpc.notna() & census.next_kpc.ne(census.distance_kpc))
    a = census[own]
    assert (a.next_kpc >= a.distance_kpc).all()
    assert a.next_kpc.to_numpy() == pytest.approx(a.host.map(near.second_kpc).to_numpy())
    # Each of these satellites does lie at the distance measured for the neighbour.
    assert np.abs(np.log(a.radius_kpc / a.distance_kpc)).max() < 0.1
    ld = np.log10(census.next_kpc)
    v = census.assign(ld=ld, ld2=ld**2)[census.classified]
    for side, outcome, part in (("low", "Q", v[v.mass < 10]), ("high", "joint", v[v.mass >= 10])):
        row = results["parent_sample"]["next_neighbour"][side]
        assert (row["own"], row["controls"]) == (own[part.index].sum(), part.cg.eq(0).sum())
        contrast = _contrast(part, outcome)
        assert {k: row[k] for k in contrast} == pytest.approx(contrast)
        assert row["estimate"] == pytest.approx(results["parent_sample"]["all"][side]["distance"]["estimate"], abs=0.5)


def test_missing_members_matter_at_fixed_colour_and_with_halpha(census, results):
    import statsmodels.api as sm

    a = census[census.classified & (census.mass >= 10) & (census.cg == 1)]
    a = a.assign(colour2=a.colour**2, weak=(a.ew_halpha > -3) * a.E)
    checks = results["parent_sample"]["checks"]["measurement"]
    assert checks["n"] == len(a) == 446 and a[["colour", "ew_halpha"]].notna().all().all()
    assert checks["changed"] == (a.weak != a.joint).sum() < 20
    for key, outcome, terms in (("colour", "joint", ["colour", "colour2"]), ("halpha", "weak", [])):
        x = sm.add_constant(a[PS.DISTANCE + terms].assign(missing=~a.complete).astype(float))
        fit = sm.Logit(a[outcome].astype(float), (x - x.mean()) / x.std().where(x.std() > 0, 1) + (x.std() == 0)).fit(disp=0)
        # Average over the companions in CGs with no missing member.
        z = ((x - x.mean()) / x.std().where(x.std() > 0, 1) + (x.std() == 0))[a.complete]
        other = z.assign(missing=(1 - x.missing.mean()) / x.missing.std())
        assert checks[key]["estimate"] == pytest.approx(100 * (fit.predict(other) - fit.predict(z)).mean(), abs=1e-3)
        assert checks[key]["high"] < 0
