"""Low-mass quenching inside and outside the primary sample at fixed galaxy count within 1 Mpc."""

import numpy as np
from scipy.spatial import cKDTree

from . import halo as H, hickson, parent_missing, quartet_control
from .common import COSMO, hmcg_table

RADIUS_MPC = 1.0


def _counts(groups, sky):
    """All Tempel galaxies, including CG members, in a proper cylinder about each HMCG sky centre.

    Both the projected scale and the rest-frame velocity window use the redshift
    of the brightest apparent member. Compare this with observed Tempel redshifts.
    """
    z = groups.zbg.to_numpy()
    da = COSMO.angular_diameter_distance(z).to_value("Mpc")
    centres = hickson._unit(groups.ra, groups.dec).T
    tree = cKDTree(hickson._unit(sky.raj2000, sky.dej2000).T)
    nearby = tree.query_ball_point(centres, 2 * np.sin(RADIUS_MPC / (2 * da)))
    observed = sky.zobs.to_numpy()
    return np.array([np.count_nonzero(abs(observed[i] - z0) * hickson.C_KMS / (1 + z0) <= hickson.DV_MAX)
                     for i, z0 in zip(nearby, z)])


def _census(v):
    return dict(n=len(v), hosts=int(v.host.nunique()), events=int(v.Q.sum()), n_selected=int(v.selected.sum()))


def _comparison(v):
    """Other minus primary, standardised to the other companions in this low-mass subset."""
    def score(terms):
        other, primary = H._predictions(v, "Q", terms, v.selected.astype(int))
        return H._difference(other, primary)

    base = score(parent_missing.TERMS)
    adjusted = score(parent_missing.TERMS + ["log_count", "log_sigma"])
    return dict(**_census(v), base=H._interval(base), adjusted=H._interval(adjusted),
                change=H._interval(H._difference(adjusted, base)))


def diagnostics(raw):
    """Count once per CG before requiring measurements, then fit only classified low-mass companions."""
    cg = raw[raw.cg == 1]
    groups = cg.groupby("host")[["zbg", "selected", "complete"]].first()
    # Parent-sample host identifiers are the negatives of the HMCG catalogue numbers.
    groups = groups.join(hmcg_table()[["ra", "dec", "sig"]], on=-groups.index)
    groups["count_mpc"] = _counts(groups, quartet_control._sky())
    if not ((groups.count_mpc > 0) & (groups.sig > 0)).all():
        raise ValueError("Logarithmic adjustment requires positive galaxy counts and velocity dispersions")

    complete = {}
    for key, flag in (("selected", True), ("left_out", False)):
        counts = groups.loc[groups.complete & groups.selected.eq(flag), "count_mpc"]
        complete[key] = dict(hosts=len(counts), median=float(counts.median()))
    low = cg[cg.classified & (cg.mass < 10)].join(groups[["count_mpc", "sig"]], on="host")
    low = low.assign(log_count=np.log10(low.count_mpc), log_sigma=np.log10(low.sig))
    return dict(complete=complete, low=_comparison(low), le20=_comparison(low[low.count_mpc <= 20]),
                gt40=_census(low[low.count_mpc > 40]))
