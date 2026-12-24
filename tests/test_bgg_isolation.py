"""Small sky and matching examples for the independent Paper II isolation check."""

import numpy as np
import pandas as pd

from audit import bgg_isolation as iso


def test_projected_distance_and_membership(monkeypatch):
    z = 0.03
    da = iso.COSMO.angular_diameter_distance(z).to_value("kpc")
    bgg = pd.DataFrame(
        {"RA": [359.99], "Dec": [0.0], "z": [z], "M_BGG": [-22.0]}, index=[42]
    )
    # Skip a core member, a faint galaxy and a foreground galaxy. The fourth
    # galaxy is brighter than the BGG. The first non-host lies beyond 4 Mpc.
    ids = np.arange(6, dtype=np.int64) + 1237661872413605918
    radii = [10, 20, 30, 75, 120, 4500]
    sky = pd.DataFrame(
        {
            "objid": ids,
            "raj2000": (359.99 + np.rad2deg(np.array(radii) / da)) % 360,
            "dej2000": 0.0,
            "zcmb": [z, z, 0.01, z, z, z],
            "absmag_r": [-20, -18.9, -20, -22.5, -19, -20],
        }
    )
    lim = pd.DataFrame({"objid": ids, "limgroup": [42, 3, 10, 42, 42, 5]})
    monkeypatch.setattr(iso.hk, "lim_catalogue", lambda: lim)
    result = iso.distances(bgg, {42: {ids[0]}}, sky)
    assert result.at[42, "near"] == int(ids[3])
    assert result.at[42, "internal"]
    np.testing.assert_allclose(
        result.loc[42, ["d", "second", "other"]].to_numpy(float), radii[3:]
    )


def test_matching_requires_three_distinct_hosts():
    sample = pd.DataFrame(
        {
            "host": [1, 2, 2, 3, 4],
            "cg": [1, 0, 0, 0, 0],
            "mass": [9.5, 9.5, 9.54, 9.49, 9.6],
            "zbg": 0.02,
            "halo": 13.0,
            "log_x": -0.6,
            "ld": [2.4, 2.4, 2.4, 2.5, 2.61],
        }
    )
    np.testing.assert_allclose(iso.pairs(sample, None), [[1 / 3, 0, 1 / 3, 1 / 3]])
    assert not iso.pairs(sample, 0.20).any()
    assert np.isclose(iso.pairs(sample, 0.30).sum(), 1)
    sample["extra"] = [0, 0, 0, 0, 1]
    assert not iso.pairs(sample, 0.30, within=True).any()


def test_paired_contrast_preserves_common_draws():
    a = pd.DataFrame({"host": [1, 1], "Q": [0.0, 1.0]})
    b = pd.DataFrame({"host": [2, 3, 4], "Q": [1.0, 1.0, 0.0]})
    weights = np.full((2, 3), 1 / 3)
    result = iso.paired_ci(a, b, weights, weights, draws=99)
    assert np.isclose(result["matched_before"], -100 / 6)
    assert result["paired_shift_lo"] == result["paired_shift_hi"] == 0


def test_paired_contrast_uses_requested_classification():
    a = pd.DataFrame({"host": [1], "Q": [0.0], "E": [1.0]})
    b = pd.DataFrame({"host": [2, 3], "Q": [0.0, 0.0], "E": [0.0, 1.0]})
    base = np.array([[0.5, 0.5]])
    after = np.array([[1.0, 0.0]])
    result = iso.paired_ci(a, b, base, after, draws=99, outcome="E")
    assert result["matched_before"] == 50.0
    assert result["matched_after"] == 100.0
    assert result["paired_shift"] == 50.0


def test_morphology_difference_includes_shared_host_covariance(monkeypatch):
    from src.cores import host_contrasts as roles

    satellites = pd.DataFrame(
        dict(
            host=[1, 1, 2, 3],
            objid=[10, 11, 12, 13],
            mass=[10.2, 9.5, 11, 10.1],
            cg=[1, 1, 0, 0],
        )
    )
    centers = pd.DataFrame(dict(host=[1, 2, 4], objid=[14, 15, 16], cg=[1, 0, 1]))

    def scores(frame, outcome, terms):
        assert outcome == "E" and 11 not in frame.objid.values
        if terms == roles.SAT_TERMS:
            return 10.0, pd.Series({1: 2.0, 2: 1.0, 3: -3.0})
        return 4.0, pd.Series({1: 1.0, 2: -1.0, 4: 0.0})

    monkeypatch.setattr(roles.sm, "_diff", scores)
    result = roles.compare_roles(satellites, centers)
    assert result["difference"]["estimate"] == 6
    assert result["ordinary"]["common_hosts"] == result["cg"]["common_hosts"] == 1
    # Matched contributions 2-1 and 1-(-1), plus the two unmatched hosts.
    expected = np.linalg.norm([1, 2, -3, 0])
    assert np.isclose(result["difference"]["high"], 6 + roles.halo.M.Z95 * expected)
