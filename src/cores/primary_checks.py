"""Where in the hosts does the excess of the primary sample arise, and in which CGs? Exploratory.

``by_radius`` finds the ordinary satellites that resemble those of CGs, at fixed stellar mass and redshift only.
``inside_outside`` splits the hosts of the CGs matched in full, each part against ordinary satellites at its own radii.
``group_trends`` relates what remains at fixed radius to the properties of the CGs.
"""

import numpy as np
import pandas as pd
from scipy.special import expit

from . import halo as H, models as M, stellar_mass as SM
from .common import COSMO, hmcg_members, hmcg_table

# Mass range and outcome of each contrast.
OUTCOMES = dict(joint=("high", "joint"), low_Q=("low", "Q"))
EDGES = H.RADIUS_EDGES["scaled"]
MIN_SIGMA = 30.0  # km/s, floor on the velocity dispersion for the crossing time


def _side(t, side):
    return t[t.mass < 10] if side == "low" else t[t.mass >= 10]


def by_radius(t):
    """Ordinary fractions per bin of x, for all hosts and per range of halo mass, at the CG masses and redshifts."""
    out = dict(edges=EDGES, halo_edges=H.LOG_HALO_EDGES)
    for key, (side, outcome) in OUTCOMES.items():
        v = _side(t, side)
        radial, cg, bins = np.digitize(v.r / v.r200, EDGES), v.cg.to_numpy() == 1, len(EDGES) + 1
        out[key] = {}
        for name, cell in (("all", radial), ("halo", np.digitize(v.halo, H.LOG_HALO_EDGES) * bins + radial)):
            reference, *ordinary = H._predictions(v, outcome, H.MASS_Z, np.where(cg, 0, cell + 1))
            out[key][name] = [
                dict(halo_bin=i // bins if name == "halo" else None, radius_bin=i % bins, n=int((~cg & (cell == i)).sum()),
                     cg=int((cg & (cell == i)).sum()), fraction=p[0], **H._interval(H._difference(reference, p)))
                for i, p in enumerate(ordinary)]
        out[key]["observed"] = reference[0]
    return out


def host_members(P, gal, extra, first, sdss):
    """Eligible satellites in the hosts of the CGs matched in full, without the members of any other HMCG."""
    main = P.pc[P.pc.eligible & P.pc.host.isin(P.cg.host)]
    more = SM._sdss(extra[extra.eligible & extra.host.isin(gal.host)], sdss)
    v = pd.concat([main.assign(inside=main.objid.isin(P.cg.objid), extra=0),
                   more.assign(inside=more.objid.isin(gal.objid), extra=1)], ignore_index=True)
    v = v[(v.r > 0) & (v.inside | ~v.objid.isin(hmcg_members().objid))]
    return SM.halo_terms(v.assign(zbg=v.host.map(first.z)))


def inside_outside(t, members):
    """Contrasts inside and outside the CG at fixed radius, then for the hosts with satellites on both sides."""
    out = {}
    for key, (side, outcome) in OUTCOMES.items():
        ordinary = _side(t[t.cg == 0], side)
        v = _side(members, side).assign(joint=lambda d: d.Q * d.E, cg=1).dropna(subset=["Q", "E", *SM.COMBINED])
        shared = v.host.map(v.groupby("host").inside.nunique()) == 2
        out[key] = {}
        for name, u in (("all", v), ("shared", v[shared])):
            row, scores = {}, {}
            for zone, a in (("inside", u[u.inside]), ("outside", u[~u.inside])):
                scores[zone] = SM._diff(pd.concat([a, ordinary]), outcome, SM.COMBINED)
                row[zone] = dict(n=len(a), hosts=int(a.host.nunique()), events=int(a[outcome].sum()),
                                 median_x=float((a.r / a.r200).median()), **H._interval(scores[zone]))
            row["difference"] = H._interval(H._difference(scores["inside"], scores["outside"]))
            out[key][name] = row
    return out


def _properties(units):
    """Decimal logarithms of the HMCG properties. The crossing time is the angular radius in kpc over the dispersion."""
    g = hmcg_table().loc[units]
    size = np.deg2rad(g.diam.to_numpy() / 120) * COSMO.angular_diameter_distance(g.zz.to_numpy()).to_value("kpc")
    sigma = g.sig.clip(lower=MIN_SIGMA).to_numpy()
    return dict(surface_brightness=-0.4 * g.mu.to_numpy(), size=np.log10(size), dispersion=np.log10(sigma),
                crossing_time=np.log10(size / sigma))


def group_trends(t, unit):
    """Slope per dex of the log odds in CGs with each group property, beyond the ordinary fit at fixed radius.

    The ordinary satellites alone set the prediction, which stays fixed. Errors are clustered by CG.
    """
    out = {}
    for key, (side, outcome) in OUTCOMES.items():
        v = _side(t, side)
        ordinary, a = v[v.cg == 0], v[v.cg == 1]
        x = ordinary[SM.COMBINED]
        design = [np.column_stack([np.ones(len(u)), (u[SM.COMBINED] - x.mean()) / x.std(ddof=0)]) for u in (ordinary, a)]
        eta = design[1] @ M.glm(design[0], ordinary[outcome].to_numpy(float), np.ones(len(ordinary)))
        y, w = a[outcome].to_numpy(float), np.ones(len(a))
        out[key] = dict(n=len(a))
        for name, value in _properties(a.host.map(unit).astype(int)).items():
            z = np.column_stack([w, value - value.mean()])
            beta = np.zeros(2)
            for _ in range(60):
                p = expit(eta + z @ beta)
                step = np.linalg.solve((z.T * (p * (1 - p))) @ z, z.T @ (y - p))
                beta += step
                if np.abs(step).max() < 1e-10:
                    break
            else:
                raise M.Unestimable("non-convergence")
            half = M.Z95 * np.sqrt(M.robust_cov(z, y, w, beta, a.host.to_numpy(), True, offset=eta)[1, 1])
            out[key][name] = dict(estimate=beta[1], low=beta[1] - half, high=beta[1] + half, sd=float(value.std()))
    return out


def compare(t, unit, members):
    """``unit`` maps the hosts of ``t`` to HMCG numbers. ``members`` comes from ``host_members``."""
    t = t.assign(joint=t.Q * t.E)
    return dict(by_radius=by_radius(t), inside_outside=inside_outside(t, members), group_trends=group_trends(t, unit))
