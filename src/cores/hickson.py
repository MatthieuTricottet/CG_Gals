"""The HMCG criteria applied to compact groups and ordinary-group cores.

Diaz-Gimenez, Zandivarez & Taverna (2018) select compact groups in redshift
space with four tests on the galaxies within three magnitudes of the brightest
member (r_b): at least four such members within 1000 km/s of their median
velocity, a mean surface brightness mu <= 26.33 mag arcsec^-2 inside the
smallest circle that contains their centres (radius Theta_G), no other galaxy
within three magnitudes of r_b, or brighter, and within 1000 km/s inside
3 Theta_G of the circle centre (isolation), and r_b <= 14.77.

Here every configuration is tested with two kinds of neighbours. The other
members of its Lim-Tempel host are compared through their apparent Tempel r
magnitudes, like the members. Galaxies of other Lim groups with a redshift
come from the Lim et al. (2017) catalogue and are compared through its r-band
luminosities, which follow log10(Lum) of the parent catalogue to 0.04 dex. A
tolerance of 0.3 mag on the magnitude range absorbs photometric differences
with the HMCG parent catalogue near the three-magnitude limit.
"""

from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .common import DATA

C_KMS = 299792.458
MU_MAX = 26.33
DV_MAX = 1000.0
RB_MAX = 14.77
RANGE = 3.0
TOLERANCE = 0.3


def tangent(ra, dec, ra0, dec0):
    """Gnomonic projection, in arcsec, of positions (degrees) around (ra0, dec0)."""

    ra, dec, ra0, dec0 = (np.deg2rad(np.asarray(v, dtype=float)) for v in (ra, dec, ra0, dec0))
    c = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    x = np.cos(dec) * np.sin(ra - ra0) / c
    y = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / c
    return np.rad2deg(np.column_stack([x, y])) * 3600.0


def _circle(points):
    if len(points) == 2:
        c = points.mean(axis=0)
        return c, float(np.linalg.norm(points[0] - c))
    (ax, ay), (bx, by), (cx, cy) = points
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return None, np.inf
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
    c = np.array([ux, uy])
    return c, float(np.linalg.norm(points[0] - c))


def smallest_circle(p):
    """Smallest circle containing all points (exhaustive; fine for N <= 10)."""

    best = (None, np.inf)
    for k in (2, 3):
        for idx in itertools.combinations(range(len(p)), k):
            c, r = _circle(p[list(idx)])
            if c is not None and r < best[1] and np.all(np.linalg.norm(p - c, axis=1) <= r * (1 + 1e-9)):
                best = (c, r)
    return best


@lru_cache(maxsize=1)
def lim_catalogue() -> pd.DataFrame:
    """Lim et al. (2017) SDSS(L) galaxies: position, CMB redshift, r luminosity."""

    lim = pd.read_csv(
        DATA / "SDSS(L) galaxy.dat", sep=r"\s+", comment="#", header=None,
        usecols=[1, 2, 3, 4, 7, 12], names=["objid", "limgroup", "RA", "Dec", "z", "logL"],
    )
    lim = lim.drop_duplicates("objid").reset_index(drop=True)
    ra, dec = np.deg2rad(lim.RA.to_numpy()), np.deg2rad(lim.Dec.to_numpy())
    xyz = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    return lim.assign(x=xyz[:, 0], y=xyz[:, 1], zz=xyz[:, 2])


@lru_cache(maxsize=1)
def _lim_tree():
    lim = lim_catalogue()
    return cKDTree(lim[["x", "y", "zz"]].to_numpy())


def _unit(ra, dec):
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def measure(members: pd.DataFrame, pc: pd.DataFrame, tolerance: float = TOLERANCE) -> pd.DataFrame:
    """HMCG quantities of every configuration (one row per ``unit``).

    ``members`` holds the galaxies of the configurations (columns unit, host,
    objid); positions, redshifts and magnitudes are taken from ``pc``.
    ``ratio`` is Theta_N / Theta_G for neighbours within ``RANGE`` magnitudes
    of r_b, ``ratio_tol`` for neighbours within ``RANGE - tolerance``.
    """

    lim = lim_catalogue()
    tree = _lim_tree()
    logl = lim.set_index("objid").logL
    cols = ["objid", "host", "RA", "Dec", "z", "rmag", "Lum"]
    gal = pc[cols].set_index("objid")
    by_host = {h: q for h, q in pc[cols].groupby("host")}
    rows = []
    for unit, g in members.groupby("unit"):
        host = int(g.host.iloc[0])
        m = gal.loc[g.objid.to_numpy()]
        rb = float(m.rmag.min())
        brightest = m.rmag.idxmin()
        cz = C_KMS * m.z.to_numpy()
        vmed = float(np.median(cz))
        ra0, dec0 = float(m.RA.mean()), float(m.Dec.mean())
        p = tangent(m.RA, m.Dec, ra0, dec0)
        centre, rg = smallest_circle(p)
        flux = np.sum(10 ** (-0.4 * m.rmag.to_numpy()))
        mu = float(-2.5 * np.log10(flux / (np.pi * rg**2)))

        # Neighbours of the same host, with the members' own photometry.
        q = by_host[host]
        q = q[~q.objid.isin(g.objid) & (np.abs(C_KMS * q.z - vmed) <= DV_MAX)]
        dq = np.linalg.norm(tangent(q.RA, q.Dec, ra0, dec0) - centre, axis=1)
        dmag_host = q.rmag.to_numpy() - rb

        # Galaxies of other Lim groups within 3 Theta_G of the centre, in the
        # Lim luminosities relative to the brightest member.
        c_ra, c_dec = _centre_sky(centre, ra0, dec0)
        chord = 2 * np.sin(np.deg2rad(3 * rg / 3600.0) / 2) * 1.0001
        idx = tree.query_ball_point(_unit(c_ra, c_dec), chord)
        o = lim.iloc[idx]
        o = o[(o.limgroup != host) & (np.abs(C_KMS * o.z - vmed) <= DV_MAX)]
        do = np.linalg.norm(tangent(o.RA, o.Dec, ra0, dec0) - centre, axis=1)
        lb = float(logl.get(brightest, np.log10(m.Lum.max()) - 0.32))
        dmag_other = -2.5 * (o.logL.to_numpy() - lb)

        def nearest(limit):
            d = np.r_[dq[dmag_host <= limit], do[dmag_other <= limit]]
            return float(d.min()) if len(d) else np.inf

        rn, rn_tol = nearest(RANGE), nearest(RANGE - tolerance)
        host_only = dq[dmag_host <= RANGE - tolerance]
        rows.append(
            dict(
                unit=unit,
                host=host,
                n=len(g),
                rg_arcsec=rg,
                mu=mu,
                rb=rb,
                dv_max=float(np.max(np.abs(cz - vmed))),
                ratio=rn / rg,
                ratio_tol=rn_tol / rg,
                ratio_tol_host=(float(host_only.min()) if len(host_only) else np.inf) / rg,
            )
        )
    t = pd.DataFrame(rows)
    t["compact"] = t.mu <= MU_MAX
    t["isolated_strict"] = t.ratio >= 3
    t["isolated"] = t.ratio_tol >= 3
    t["isolated_host"] = t.ratio_tol_host >= 3
    t["concordant"] = t.dv_max <= DV_MAX
    t["bright"] = t.rb <= RB_MAX
    t["hmcg_like"] = t.compact & t.isolated & t.concordant & t.bright
    return t


def _centre_sky(centre, ra0, dec0):
    """Inverse gnomonic projection of a tangent-plane point (arcsec) to degrees."""

    x, y = np.deg2rad(np.asarray(centre, dtype=float) / 3600.0)
    ra0, dec0 = np.deg2rad(ra0), np.deg2rad(dec0)
    rho = np.hypot(x, y)
    if rho == 0:
        return np.rad2deg(ra0), np.rad2deg(dec0)
    c = np.arctan(rho)
    dec = np.arcsin(np.cos(c) * np.sin(dec0) + y * np.sin(c) * np.cos(dec0) / rho)
    ra = ra0 + np.arctan2(x * np.sin(c), rho * np.cos(dec0) * np.cos(c) - y * np.sin(dec0) * np.sin(c))
    return float(np.rad2deg(ra)), float(np.rad2deg(dec))
