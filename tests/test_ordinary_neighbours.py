"""Ordinary groups with a Tempel neighbour absent from Lim, using the parent sample's DR16 measurements."""

import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from astropy.coordinates import angular_separation
from scipy.stats import norm

from src.cores import completed as C
from src.cores.common import COSMO, DATA, OUT
from src.sample_construction import lmass_200, r_200_kpc


@pytest.fixture(scope="module")
def ordinary():
    raw = pd.read_csv(OUT / "completed_parent.csv", float_precision="round_trip")
    v = raw[raw.cg.eq(0) & raw.classified]
    main = pd.read_csv(DATA / "PC_Gals.csv", usecols=["Group", "rank_M", "RA", "Dec", "M_r", "z"])
    bgg = main[main.rank_M == 1].set_index("Group")
    bgg["r200"] = pd.read_csv(DATA / "PC_Groups.csv", index_col="Group").r_200_kpc
    extra = pd.read_csv(DATA / "supplementary_hosts.csv.gz").sort_values(["M_r", "objid"])
    extra = extra[extra.host.isin(v.host)]
    mass = pd.read_csv(DATA / "SDSS(L) group.dat", sep=r"\s+", skiprows=11, header=None,
                       usecols=[0, 5], index_col=0)[5] - np.log10(COSMO.h)
    radius = {h: r_200_kpc(lmass_200(mass[h], z), z) for h, z in extra.groupby("host").z.mean().items()}
    extra = extra.assign(r200=extra.host.map(radius)).drop_duplicates("host").set_index("host")
    centres = pd.concat([bgg, extra]).loc[v.host.unique()]
    sky = C.tempel()
    sky = sky[~sky.in_lim]
    ra, dec = np.deg2rad(sky.ra.to_numpy()), np.deg2rad(sky.dec.to_numpy())
    z, mag = sky.z.to_numpy(), sky.M.to_numpy()
    counts = {}
    for c in centres.itertuples():
        good = (abs(z - c.z) < 1000 * (1 + c.z) / 299792.458) & (mag <= c.M_r + 3)
        theta = angular_separation(np.deg2rad(c.RA), np.deg2rad(c.Dec), ra[good], dec[good])
        counts[c.Index] = int((theta * COSMO.angular_diameter_distance(c.z).to_value("kpc") <= c.r200).sum())
    return raw, v.assign(r200=v.host.map(centres.r200)), centres, pd.Series(counts)


def test_angular_search_and_flagged_hosts(ordinary):
    _, v, centres, counts = ordinary
    flags = C._missing_neighbours(v, centres)
    assert flags.to_dict() == counts.gt(0).to_dict()
    assert counts.value_counts().to_dict() == {0: 859, 1: 46, 2: 3, 5: 1}


def test_ordinary_slope_and_clustered_interval(ordinary):
    raw, v, _, counts = ordinary
    row = C._ordinary_slope(raw, counts.gt(0))
    missing = v.host.map(counts).gt(0).astype(float)
    mass, r, d = v.mass - 10, np.log10(v.radius_kpc), np.log10(v.distance_kpc)
    x = np.column_stack([np.ones(len(v)), missing, mass, mass**2, 100 * v.zbg, r, (r - 2.2).clip(lower=0),
                         v.extra, d, d**2, missing * mass])
    model = sm.Logit(v.Q.to_numpy(), x).fit(disp=False, cov_type="cluster", cov_kwds={"groups": v.host.to_numpy()})
    beta, half = model.params[-1], norm.ppf(0.975) * model.bse[-1]
    assert (row["hosts"], row["satellites"]) == (counts.gt(0).sum(), missing.sum()) == (50, 474)
    assert (row["total_hosts"], row["total_satellites"]) == (v.host.nunique(), len(v)) == (909, 4595)
    assert [row["estimate"], row["low"], row["high"]] == pytest.approx([beta, beta - half, beta + half], abs=1e-6)
    results = json.loads((OUT / "results.json").read_text())["completed"]
    assert results["parent_sample"]["trend"]["ordinary"] == pytest.approx(row)
    original = results["heterogeneity"]["incomplete_hosts"]
    assert (original["hosts"], original["satellites"]) == (50, 474)
    assert original["estimate"] == pytest.approx(0.02342838, abs=1e-6)
