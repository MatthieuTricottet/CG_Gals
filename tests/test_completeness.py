"""CGs dropped at the magnitude limit, satellites without spectra and the regression on matched targets."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.cores import completed as C, completeness as K, neighbourhood as N, stellar_mass as SM
from src.cores.common import DELTA_MAG, OUT, hmcg_members
from src.cores.registry import load_registry


@pytest.fixture(scope="module")
def results():
    return json.loads((OUT / "results.json").read_text())["completed"]


@pytest.fixture(scope="module")
def satellites():
    return pd.read_csv(OUT / "completed_satellites.csv", dtype={"objid": "int64"})


def test_groups_beyond_the_limit_fail_only_by_one_faint_member(results):
    reg = load_registry()
    s = C.load_restored(reg)
    cut = C.beyond_limit(s, reg)
    limit = results["magnitude_limit"]
    assert limit["units"] == sorted(cut) and limit["cgs"] == len(cut) == 11
    members = C.members()
    members = members[members.cg.isin(cut)]
    assert (members.gap > DELTA_MAG).groupby(members.cg).sum().eq(1).all()
    assert limit["excess"] == pytest.approx([f(members[members.gap > 3].gap) - DELTA_MAG for f in (min, max)])
    # The HMCG photometry keeps all their members within three magnitudes.
    own = hmcg_members().groupby("cg").r0.agg(np.ptp)
    assert (own[cut] <= DELTA_MAG).all()
    # None is in the sample. Those with incomplete matches pass once the magnitude rule is dropped.
    assert not pd.read_csv(OUT / "completed_groups.csv").cg.isin(cut).any()
    lost = cut[s.lost[cut]]
    assert limit["recovered_type"] == len(lost) == 8
    assert C.meets_criteria(s.loc[lost], dmag=np.inf).all() and not C.meets_criteria(s.loc[lost]).any()
    # The three others have one host with the same BGG and enough eligible satellites.
    whole = reg.set_index("cg").loc[cut.difference(lost)]
    assert whole.nlim.eq(1).all() and whole.bgg_is_host_bgg.all() and not whole.all_eligible.any()
    assert limit["smallest_host"] == s.Nelig[cut].min() >= 3


def test_both_populations_use_the_same_magnitude_range(monkeypatch):
    fitted = []

    def contrasts(frame, cols):
        fitted.append(set(frame.objid))
        return {side: dict(n=int(v.cg.sum()), events=int(v.Q[v.cg == 1].sum()), Q=len(cols))
                for side, v in [("low", frame[frame.mass < 10]), ("high", frame[frame.mass >= 10])]}

    monkeypatch.setattr(K.SM, "_contrasts", contrasts)
    monkeypatch.setattr(K.SM, "_diff", lambda *args: None)
    monkeypatch.setattr(K.H, "_interval", lambda value: value)
    # Hosts 1 (CG) and 2 (ordinary) belong to the sample. Host -3 loses its last satellite at the limit.
    t = pd.DataFrame(dict(host=[1, 1, 2, 2], objid=[11, 12, 21, 22], cg=[1, 1, 0, 0], mass=[9.5, 10.5, 9.5, 9.6],
                          Q=[0.0, 1, 1, 0], E=[0.0, 1, 1, 0]))
    added = pd.DataFrame(dict(host=-3, objid=[31, 32], cg=1, mass=[9.9, 9.8], Q=1.0, E=1.0))
    gap = pd.Series({11: 1.0, 12: 2.8, 21: 2.9, 22: 2.0, 31: 2.5, 32: 3.1})
    own = pd.Series({11: 2.9, 12: 2.7, 31: 2.4, 32: 2.95})
    scanned = []
    monkeypatch.setattr(K.SM, "_diff", lambda frame, y, cols: scanned.append((y, set(frame.objid))))
    x = K.magnitude_limit(t, added, pd.Series({1: 300.0, 2: 500.0, -3: 400.0}), gap, own)
    assert x["added"] == dict(n=2, events=2, hosts=1)
    # Satellite 11 lies near the limit in the HMCG photometry only.
    assert np.isnan(x["edge"].pop("scatter")) and x["edge"] == dict(cg=0.0, ordinary=50.0, own=100.0, completed=0.0)
    # The common limit then goes from 3.0 to 2.5 mag, with the CG put back.
    assert [row["limit"] for row in x["scan"]] == list(K.SCAN) and K.SCAN[0] == 3.0 and K.SCAN[-1] == 2.5
    assert [row["n"] for row in x["scan"]] == [2] * len(K.SCAN)
    last = scanned[-2 * len(K.SCAN):]
    assert last[0] == ("Q", {11, 21, 22, 31}) and last[1] == ("joint", {12})
    assert last[-2] == ("Q", {11, 22, 31}) and last[-1] == ("joint", set())
    assert [x["sample"][k]["low"]["n"] for k in K.LIMITS] == [1, 1]
    assert [x["completed"][k]["low"]["n"] for k in K.LIMITS] == [2, 2]
    assert [x["completed"][k]["high"]["n"] for k in K.LIMITS] == [1, 0]
    assert fitted[0] == fitted[1] == {11, 12, 21, 22} and fitted[2] == {11, 22}
    assert fitted[4] == {11, 12, 21, 22, 31} and fitted[6] == {11, 22, 31}


def test_magnitude_limit_results_extend_the_main_ones(results, satellites):
    limit, combined, distance = results["magnitude_limit"], results["combined"], results["physical"]["pooled"]
    same = limit["sample"]["3.0"]
    for side in ("low", "high"):
        assert (same[side]["n"], same[side]["events"]) == (combined[side]["n"], combined[side]["events"])
        assert same[side]["radial"]["estimate"] == pytest.approx(combined[side]["Q"]["estimate"])
        assert same[side]["distance"]["estimate"] == pytest.approx(distance[side]["Q"]["estimate"])
    assert same["high"]["joint"]["estimate"] == pytest.approx(distance["high"]["joint"]["estimate"])
    # Every CG put back lies within the counts quoted in the text.
    added, full = limit["added"], limit["completed"]["3.0"]["low"]
    assert full["n"] - same["low"]["n"] < added["n"] and full["events"] - same["low"]["events"] < added["events"]
    assert all(row["low"]["radial"]["high"] < 0 for row in limit["completed"].values())


def test_few_satellites_near_the_magnitude_limit(results, satellites):
    limit = results["magnitude_limit"]
    edge, scan = limit["edge"], limit["scan"]
    # Putting the CGs back hardly changes the share of satellites near the limit, unlike the HMCG photometry.
    assert edge["cg"] < edge["completed"] < edge["ordinary"] / 3
    assert edge["own"] > 3 * edge["cg"] and abs(edge["own"] - edge["ordinary"]) < 3
    low = satellites[satellites.mass < 10].objid
    members = C.members().set_index("objid")
    own = hmcg_members().groupby("cg").r0.transform("min")
    own = (hmcg_members().r0 - own).set_axis(hmcg_members().objid)
    assert edge["cg"] == pytest.approx(100 * (members.gap[low] > DELTA_MAG - K.EDGE).mean())
    assert edge["own"] == pytest.approx(100 * (own[low] > DELTA_MAG - K.EDGE).mean())
    assert edge["scatter"] == pytest.approx((members.gap[low] - own[low]).std())
    # No limit is preferred: the contrast has no trend and stays within the range quoted in the text.
    assert [row["limit"] for row in scan] == list(K.SCAN)
    first = limit["completed"]["3.0"]
    assert scan[0]["n"] == first["low"]["n"] and scan[0]["low"]["estimate"] == pytest.approx(first["low"]["distance"]["estimate"])
    assert scan[0]["high"]["estimate"] == pytest.approx(first["high"]["joint"]["estimate"])
    assert all(a["n"] >= b["n"] for a, b in zip(scan, scan[1:]))
    estimates = [row["low"]["estimate"] for row in scan]
    assert -8.1 < min(estimates) and max(estimates) < -4.6
    assert all(8 < row["high"]["estimate"] < 10.5 and row["high"]["low"] > 0 for row in scan)


def test_colour_classes_fill_only_the_missing_measurements():
    rng = np.random.default_rng(3)
    n = 3000
    M_r, colour = rng.uniform(-22.5, -19, n), rng.uniform(0.35, 0.95, n)
    truth = expit(15 * (colour - 0.65) - 0.4 * (M_r + 21))
    t = pd.DataFrame(dict(objid=np.arange(n), host=np.where(np.arange(n) < 200, -1, 5), cg=0.0, mass=1 - 0.45 * M_r,
                          Q=(rng.random(n) < truth).astype(float), M_BGG=-22.5, halo=13.0, r=100.0, r200=400.0, Nelig=4,
                          extra=0, zbg=0.03))
    t.loc[t.host < 0, "cg"] = 1.0
    t.loc[:99, ["mass", "Q"]] = np.nan  # half of the CG satellites have no spectrum
    colour[0] = 5.0  # one of them has a useless colour
    sky = pd.DataFrame(dict(objid=t.objid, absmag_r=M_r, mag_g=16 + colour, mag_r=16.0))
    out, summary = K.with_colour_classes(t, sky)
    out = out.set_index("objid")
    assert 0 not in out.index and len(out) == n - 1
    known = t.set_index("objid").loc[100:]
    assert out.Q[known.index].equals(known.Q) and out.mass[known.index].equals(known.mass)
    filled = np.arange(1, 100)
    np.testing.assert_allclose(out.Q[filled], truth[filled], atol=0.08)
    np.testing.assert_allclose(out.mass[filled], 1 - 0.45 * M_r[filled], atol=1e-6)
    np.testing.assert_allclose(out.m2, (out.mass - 10.5) ** 2)
    row = summary["recovered"]
    assert (row["n"], row["unmeasured"], row["added"]) == (200, 100, 99)
    assert summary["scatter"] == pytest.approx(0, abs=1e-6)


def test_colour_block_matches_the_rest_of_the_paper(results):
    x, selection = results["colour"], results["selection"]
    assert x["matched"]["n"] + x["recovered"]["n"] == selection["main_satellites"] + selection["eligible"]
    assert x["recovered"]["n"] == selection["recovered_satellites"]
    assert x["matched"]["unmeasured"] + x["recovered"]["unmeasured"] == results["unmeasured"]["satellites"]
    for key in ("spectra", "slope"):
        row = x[key]
        assert row["recovered"]["estimate"] - row["matched"]["estimate"] == pytest.approx(row["estimate"])
        assert row["high"] < 0  # the two sets still differ, as the text says
    assert x["slope"]["estimate"] > x["spectra"]["estimate"]
    assert x["recovered"]["quenched"]["unmeasured"] > x["recovered"]["quenched"]["measured"]
    assert x["no_colour"]["n"] == x["recovered"]["unmeasured"] - x["recovered"]["added"] >= x["no_colour"]["close"]


def test_satellites_in_lim_can_lack_a_measurement(results):
    """The recovered CGs without any satellite absent from Lim still have some without an sSFR."""
    s = C.load_restored(load_registry())
    whole = s.index[s.recovered & (s.missing == s.bgg_missing)]
    members = C.members()
    x = results["colour"]["satellites_in_lim"]
    assert len(whole) == results["heterogeneity"]["satellites_in_lim"]["cgs"]
    inside = members[members.cg.isin(whole) & (members.sat == 1)]
    assert x["n"] == len(inside) and inside.in_lim.all()
    measured = pd.read_csv(OUT / "completed_satellites.csv").objid.isin(inside.objid).sum()
    assert 0 < x["unmeasured"] <= x["n"] - measured
    assert x["slope"]["high"] < 0


def test_regression_on_matched_targets_uses_the_same_ordinary_satellites(monkeypatch):
    seen = []
    monkeypatch.setattr(N.sm, "_diff", lambda frame, y, cols: seen.append((y, cols, frame)))
    monkeypatch.setattr(N.halo, "_interval", lambda value: value)
    near = dict(mass=9.5, zbg=0.03, halo=13.0, log_x=-0.5, ld=2.5, extra=0, r=150.0, Q=1.0, E=1.0, joint=1.0)
    rows = [dict(near, host=1, objid=1, cg=1), dict(near, host=1, objid=2, cg=1, log_x=-1.5, r=15.0)]
    rows += [dict(near, host=h, objid=10 + h, cg=0) for h in (2, 3, 4)]
    x = N.direct(pd.DataFrame(rows))
    assert (x["n"], x["n_base"], x["median_r"], x["median_r_lost"]) == (1, 1, 150.0, 15.0)
    (y, cols, matched), (_, _, others) = seen
    assert y == "Q" and cols == N.COLUMNS
    assert set(matched.objid) == {1, 12, 13, 14} and set(others.objid) == {2, 12, 13, 14}


def test_inner_halo_and_matched_targets_of_the_combined_sample(results, satellites):
    row = results["physical"]["pooled"]
    for side, v in [("low", satellites[satellites.mass < 10]), ("high", satellites[satellites.mass >= 10])]:
        assert row[side]["inner"]["n"] == (v.r < 0.5 * v.r200).sum()
    low = row["low"]
    model = low["direct"]
    # The contrast of all satellites lies between those of the matched targets and of the others.
    assert model["model_unmatched"]["estimate"] < low["Q"]["estimate"] < model["model"]["estimate"] < 0
    assert model["median_r_lost"] < model["median_r"]
    assert low["inner"]["high"] < 0


def test_satellite_columns_give_the_terms_of_the_models():
    t = pd.DataFrame({k: [1.0] for k in SM.SATELLITE}).assign(objid=1, cg=0)
    t["r200"] = 2.0
    out = SM.eligible_satellites(t, t.assign(objid=2, host=2.0))
    assert set(SM.COMBINED) <= set(out.columns) and list(out.extra) == [0, 1]
    with pytest.raises(AssertionError):
        SM.eligible_satellites(t, t)
