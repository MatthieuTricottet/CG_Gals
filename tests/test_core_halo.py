"""Checks on the satellite samples, projected halo models and map in Paper II."""

import json

import numpy as np
import pandas as pd
import pytest

from src.cores import halo, models
from src.cores.analysis import Populations
from src.cores.common import OUT, parent_catalogue
from src.cores.registry import load_registry


@pytest.fixture(scope="module")
def comparison():
    galaxies = halo.satellites(Populations(parent_catalogue(), load_registry()))
    assert galaxies.objid.is_unique
    assert (galaxies.sat == 1).all()
    assert galaxies[galaxies.cg == 0].host.nunique() == 622
    observed = galaxies.dropna(subset=["E", "Q", *halo.SCALED])
    return observed, json.loads((OUT / "results.json").read_text())["halo"]


@pytest.mark.parametrize("label,n,controls", [("low", 60, 1019), ("high", 163, 2604)])
def test_standardisation_and_cluster_intervals(comparison, label, n, controls):
    galaxies, stored = comparison
    t = galaxies[(galaxies.mass < 10) == (label == "low")]
    a, b = t[t.cg == 1], t[t.cg == 0]
    assert (len(a), len(b)) == (n, controls)
    result = stored[label]
    assert (result["n"], result["controls"]) == (n, controls)
    for y in ("Q", "E"):
        # Check the multi-intercept code against the original binary model.
        binary = models.fit(t, y, halo.SCALED)
        assert result[y]["events"] == a[y].sum()
        assert result[y]["cg"] == pytest.approx(100 * a[y].mean())
        for field in ("estimate", "low", "high"):
            assert result[y][field] == pytest.approx(binary[field], abs=1.e-5)
    assert result["Q_minus_E"]["estimate"] == pytest.approx(result["Q"]["estimate"] - result["E"]["estimate"])


def test_paired_contrasts_and_direct_matching(comparison):
    _, out = comparison
    for y in ("E", "Q", "Q_minus_E"):
        assert out["high_minus_low"][y]["estimate"] == pytest.approx(
            out["high"][y]["estimate"] - out["low"][y]["estimate"])
    assert out["high_minus_low"]["Q_minus_E"]["low"] < 0
    low = out["low"]
    assert low["matched"]["n"] == 54
    assert low["matched"]["Q"]["estimate"] == pytest.approx(-14.04, abs=.01)
    assert low["matched"]["Q"]["high"] < 0
    assert low["quartets"]["Q"]["n_cg"] < low["n"]
    assert low["physical"]["Q"]["high"] < 0
    assert low["no_halo_kpc"]["Q"]["high"] < 0
    assert low["host_mass_kpc"]["Q"]["high"] < 0
    assert len(out["inner"]["low"]["n"]) == 3 and min(out["inner"]["low"]["n"]) > 0


def test_cells_partition_both_samples_but_share_reference(comparison):
    galaxies, out = comparison
    grid = pd.read_csv(OUT / "halo_cells.csv")
    assert len(grid) == 48
    for (mass, radius), cells in grid.groupby(["mass_bin", "radius"]):
        t = galaxies[(galaxies.mass < 10) == (mass == "low")]
        r = t.scaled if radius == "scaled" else t.r
        hbin = np.digitize(t.halo, [13., 13.4])
        rbin = np.digitize(r, [.2, .4, .8] if radius == "scaled" else [100., 200., 400.])
        assert len(cells) == 12
        for row in cells.itertuples():
            u = t[(hbin == row.halo_bin) & (rbin == row.radius_bin)]
            assert row.cg_inside == (u.cg == 1).sum()
            assert row.n == (u.cg == 0).sum()
            assert row.hosts == u[u.cg == 0].host.nunique()
        for y in ("E", "Q"):
            np.testing.assert_allclose(cells[y+"_cg"], out[mass][y]["cg"], atol=1.e-5)
            np.testing.assert_allclose(cells[y+"_cg"] - cells[y+"_ordinary"], cells[y+"_estimate"], atol=1.e-5)
            assert (cells[y+"_low"] < cells[y+"_estimate"]).all()
            assert (cells[y+"_high"] > cells[y+"_estimate"]).all()


@pytest.mark.parametrize("radius,n_including_zero", [("scaled", 7), ("kpc", 6)])
def test_quenching_rise_by_cell(comparison, radius, n_including_zero):
    galaxies, stored = comparison
    grid = pd.read_csv(OUT / "halo_cells.csv")
    rates = grid[grid.radius == radius].pivot(
        index=["halo_bin", "radius_bin"], columns="mass_bin", values="Q_ordinary")
    cg = galaxies[galaxies.cg == 1]
    rise = stored["cell_rise"][radius]
    assert rise["cg"] == pytest.approx(100 * (cg.Q[cg.mass >= 10].mean() - cg.Q[cg.mass < 10].mean()))
    np.testing.assert_allclose(rise["ordinary"], rates.high - rates.low, atol=1.e-5)
    assert rise["n_including_zero"] == n_including_zero


def test_cell_rise_pairs_shared_hosts():
    # A shift common to the two CG mass bins cancels before computing the interval.
    low = [(20., pd.Series({1: 10.})), (30., pd.Series({2: 1.}))]
    high = [(70., pd.Series({1: 10.})), (75., pd.Series({3: 1.}))]
    assert halo._cell_quenching_rise(low, high)["n_including_zero"] == 0
