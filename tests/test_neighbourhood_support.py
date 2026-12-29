"""Coverage and balance of the five-caliper match in the combined sample."""

import json

import numpy as np
import pandas as pd
import pytest

from src.cores import neighbourhood as N
from src.cores.common import OUT


def test_coverage_counts_hosts_and_balance_shares_each_target_weight(monkeypatch):
    # Targets 1--3 have zero, one and two admissible hosts. The nearest
    # satellite to 1 belongs to the wrong luminosity range, and host 20
    # supplies two candidates to 2. Boundaries belong to the outer bin.
    sample = pd.DataFrame(
        [
            (1, 10, 2.50, 1),
            (2, 15, 2.50, 0),
            (3, 30, 2.50, 0),
            (4, 50, 2.50, 0),
            (5, 60, 2.75, 0),
            (20, 10, 2.50, 0),
            (20, 15, 2.50, 0),
            (21, 30, 2.50, 0),
            (22, 30, 2.50, 0),
            (30, 50, 2.45, 0),
            (31, 55, 2.60, 0),
            (32, 57, 2.65, 0),
            (30, 60, 2.80, 0),
            (33, 65, 2.90, 0),
            (34, 40, 3.10, 0),
        ],
        columns=["host", "r", "ld", "extra"],
    )
    sample = sample.assign(
        cg=(sample.host < 10).astype(int), log_x=np.log10(sample.r / 100), r200=100,
        mass=9.5, zbg=0.03, halo=13.0, Q=1, joint=1, E=1,
    )
    # Record the satellite indices, including any repeats, passed to each regression.
    monkeypatch.setattr(N.sm, "_diff", lambda frame, y, cols: (list(frame.index), y, cols))
    monkeypatch.setattr(N.halo, "_interval", lambda x: x)
    for name in ("_unmatched_by_radius", "_far_ordinary", "_tolerances"):  # these have their own tests
        monkeypatch.setattr(N, name, lambda *args: None)
    result = N.direct(sample, support=True)
    support = result["support"]
    assert support["host_counts"] == [1, 1, 1, 2]
    assert support["radial"] == [dict(n=1, matched=0)] * 3 + [dict(n=2, matched=2)]
    # Dropping D adds host 34 to targets 4 and 5. Target 3 now matches too,
    # but its two additional controls (hosts 21 and 22) are outside the comparison.
    assert (result["n_base"], result["n"], result["radial_controls"]) == (3, 2, 6)

    # Targets 4 and 5 share two controls, and pick different members of host 30.
    # Direct matching gives 1/2 to each target, shared among 3 or 4 controls.
    expected = (np.mean([50, 55, 57]) + np.mean([55, 57, 60, 65])) / 2
    balance = support["balance"]["r"]
    assert balance["target"] == 55
    assert balance["control"] == pytest.approx(expected)
    assert balance["difference"] == pytest.approx(55 - expected)
    scale = np.sqrt(sample.groupby("cg").r.var().mean())
    assert balance["standardized"] == pytest.approx((55 - expected) / scale)
    assert support["balance"]["mass"]["standardized"] is None

    # The restricted fits instead use each of the five distinct controls once.
    assert (support["controls"], support["control_hosts"]) == (5, 4)
    for y in ("Q", "E", "joint"):
        for key, cols in (("radial", N.sm.COMBINED), ("distance", N.COLUMNS)):
            assert support["restricted"][y][key] == ([3, 4, 9, 10, 11, 12, 13], y, cols)
            assert support["matched"][y][key] == (list(range(3, 15)), y, cols)
            assert support["unmatched"][y][key] == ([0, 1, 2, *range(5, 15)], y, cols)


@pytest.mark.parametrize(
    "side, outcome, hosts, coverage, controls, radial_controls, restricted",
    [
        ("low", "Q", [26, 18, 19, 89], [5, 20, 37, 27], (364, 302), 451, -3.971),
        ("high", "joint", [33, 37, 21, 201], [40, 64, 61, 36], (660, 474), 888, 9.998),
    ],
)
def test_support_agrees_with_radial_profile_and_direct_comparison(
    side, outcome, hosts, coverage, controls, radial_controls, restricted
):
    rows = json.loads((OUT / "results.json").read_text())["completed"]["physical"]["pooled"]
    direct = rows[side]["direct"]
    support = direct["support"]
    profile = pd.read_csv(OUT / "completed_radial_profile.csv")
    bins = profile[(profile.mass_bin == side) & (profile.kind == "cg_bin") & (profile.outcome == outcome)].sort_values("idx")
    assert [row["n"] for row in support["radial"]] == bins.n.tolist()
    assert [row["matched"] for row in support["radial"]] == coverage
    assert support["host_counts"] == hosts
    assert sum(hosts) == rows[side]["n"]
    assert sum(coverage) == hosts[-1] == direct["n"]
    assert (support["controls"], support["control_hosts"]) == controls
    assert direct["radial_controls"] == radial_controls
    assert support["matched"]["Q"]["distance"] == direct["model"]
    assert support["unmatched"]["Q"]["distance"] == direct["model_unmatched"]
    assert support["restricted"][outcome]["distance"]["estimate"] == pytest.approx(restricted, abs=0.001)
    for column, width in {**N.halo.CALIPERS, "ld": 0.20}.items():
        term = support["balance"][column]
        assert term["difference"] == pytest.approx(term["target"] - term["control"])
        assert abs(term["difference"]) <= width


def test_wider_tolerances_keep_the_matched_targets():
    """Each tolerance on the neighbour distance matches at least the targets of the narrower ones."""
    rows = json.loads((OUT / "results.json").read_text())["completed"]["physical"]["pooled"]
    for side, outcome in (("low", "Q"), ("high", "joint")):
        direct = rows[side]["direct"]
        scan = direct["tolerances"]
        assert [row["width"] for row in scan] == list(N.TOLERANCES)
        assert all(a["n"] <= b["n"] for a, b in zip(scan, scan[1:])) and scan[-1]["n"] <= direct["n_base"]
        assert all(abs(row["offset"]) < row["width"] for row in scan)
        adopted = scan[N.TOLERANCES.index(N.TOLERANCE)]
        assert adopted["n"] == direct["n"]
        assert adopted[outcome] == pytest.approx(direct[outcome]["after"])
        assert adopted["offset"] == pytest.approx(direct["support"]["balance"]["ld"]["difference"])
    # At low mass the estimate follows the tolerance. At high mass the excess holds for all of them.
    low = [row["Q"]["estimate"] for row in rows["low"]["direct"]["tolerances"]]
    assert low == sorted(low, reverse=True) and low[0] > -1.5 and low[-1] < -7.5
    assert all(row["joint"]["low"] > 0 for row in rows["high"]["direct"]["tolerances"])


def test_unmatched_satellites_by_radius():
    rows = json.loads((OUT / "results.json").read_text())["completed"]["physical"]["pooled"]
    satellites = pd.read_csv(OUT / "completed_satellites.csv")
    distance = pd.read_csv(OUT / "completed_neighbours.csv").set_index("host").distance_kpc
    for side, v in (("low", satellites[satellites.mass < 10]), ("high", satellites[satellites.mass >= 10])):
        direct = rows[side]["direct"]
        zones = direct["support"]["unmatched_by_radius"]
        radial = direct["support"]["radial"]
        assert zones["inner"]["n"] == radial[0]["n"] - radial[0]["matched"]
        assert zones["inner"]["n"] + zones["outer"]["n"] == len(v) - direct["n"]
        events = int(v.Q.sum()) - direct["Q"]["events"]
        assert zones["inner"]["events"] + zones["outer"]["events"] == events
        for zone in zones.values():
            assert 100 * (zone["events"] - zone["expected"]) / zone["n"] == pytest.approx(zone["contrast"]["estimate"])
    # Most unmatched low-mass satellites are not close to their BGG. Their CGs have distant neighbours.
    outer = rows["low"]["direct"]["support"]["unmatched_by_radius"]["outer"]
    assert outer["n"] == 38 and outer["events"] == 3
    assert outer["median_d"] > 1.5 * outer["median_d_matched"] and outer["median_d"] > distance.median()


def test_ordinary_model_holds_where_neighbours_are_distant(monkeypatch):
    rows = json.loads((OUT / "results.json").read_text())["completed"]["physical"]["pooled"]
    far = rows["low"]["direct"]["support"]["far_ordinary"]
    assert far["n"] > 100 and abs(far["observed"] - far["predicted"]) < far["half_width"]
    # With an intercept alone the prediction is the mean fraction, and residuals add up within hosts.
    monkeypatch.setattr(N, "COLUMNS", ["ld"])
    b = pd.DataFrame(dict(host=[1, 1, 2, 3, 4], r=[30, 40, 10, 60, 30], r200=100, Q=[1.0, 0, 1, 0, 1],
                          ld=np.log10([800, 800, 900, 900, 200])))
    fit = N.halo.M.glm
    monkeypatch.setattr(N.halo.M, "glm", lambda x, y, w: np.array([fit(x[:, :1], y, w)[0], 0.0]))
    out = N._far_ordinary(b)
    assert (out["n"], out["hosts"]) == (2, 1)
    assert out["observed"] == 50 and out["predicted"] == pytest.approx(60)
    assert out["half_width"] == pytest.approx(100 * N.halo.M.Z95 * abs(0.4 - 0.6) / 2)
