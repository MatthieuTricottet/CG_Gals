"""Where in the hosts does the excess of the primary sample arise, and in which CGs? Exploratory.

``by_radius`` finds the ordinary satellites that resemble those of CGs, at fixed stellar mass and redshift only.
``inside_outside`` splits the hosts of the CGs matched in full, each part against ordinary satellites at its own radii.
It compares this contrast with that in ordinary hosts with a compact core, using a common reference.
``group_trends`` relates what remains at fixed radius to the properties of the CGs.
"""

import numpy as np
import pandas as pd
from scipy.special import expit

from . import group_weights, halo as H, models as M, stellar_mass as SM
from .common import COSMO, hmcg_members, hmcg_table

# Mass range and outcome of each contrast.
OUTCOMES = dict(joint=("high", "joint"), low_Q=("low", "Q"))
EDGES = H.RADIUS_EDGES["scaled"]
MIN_SIGMA = 30.0  # km/s, floor on the velocity dispersion for the crossing time
LARGEST = 6  # hosts with the most satellites outside the CG
RICH_LIMITS = (20, 15, 12, 10)  # most eligible members in the CG hosts kept, including the BGG


def _side(t, side):
    return t[t.mass < 10] if side == "low" else t[t.mass >= 10]


def by_radius(t):
    """Ordinary fractions per bin of x, for all hosts and per range of halo mass, at the CG masses and redshifts.

    ``cg`` and ``cg_events`` count the CG satellites of each bin and those with the outcome.
    """
    out = dict(edges=EDGES, halo_edges=H.LOG_HALO_EDGES)
    for key, (side, outcome) in OUTCOMES.items():
        v = _side(t, side)
        radial, cg, bins = np.digitize(v.r / v.r200, EDGES), v.cg.to_numpy() == 1, len(EDGES) + 1
        out[key] = {}
        for name, cell in (("all", radial), ("halo", np.digitize(v.halo, H.LOG_HALO_EDGES) * bins + radial)):
            reference, *ordinary = H._predictions(v, outcome, H.MASS_Z, np.where(cg, 0, cell + 1))
            out[key][name] = [
                dict(halo_bin=i // bins if name == "halo" else None, radius_bin=i % bins, n=int((~cg & (cell == i)).sum()),
                     cg=int((cg & (cell == i)).sum()), cg_events=int(v[outcome][cg & (cell == i)].sum()), fraction=p[0],
                     **H._interval(H._difference(reference, p)))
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


def _zones(v, ordinary, outcome, *, equal=False):
    """Contrasts of the satellites inside and outside the core with ``ordinary`` ones at their radii, and the difference.

    ``equal`` gives each group the same weight in both contrasts.
    """
    scores = {}
    for zone, a in (("inside", v[v.inside]), ("outside", v[~v.inside])):
        frame = pd.concat([a.assign(cg=1), ordinary.assign(cg=0)], ignore_index=True)
        weights = group_weights.per_group(frame) if equal else None
        scores[zone] = SM._diff(frame, outcome, SM.COMBINED, weights=weights)
    return dict(scores, difference=H._difference(scores["inside"], scores["outside"]))


def _summary(v, scores, outcome):
    counts = {zone: dict(n=len(a), hosts=int(a.host.nunique()), events=int(a[outcome].sum()), median_x=float((a.r / a.r200).median()))
              for zone, a in (("inside", v[v.inside]), ("outside", v[~v.inside]))}
    return {key: dict(counts.get(key, {}), **H._interval(score)) for key, score in scores.items()}


def _on_both_sides(v):
    return v[v.groupby("host").inside.transform("nunique") == 2]


def _sensitivity(v, ordinary, outcome):
    """How far the comparison depends on a few rich hosts, and how many hosts have overlapping radii."""
    x, hosts = v.r / v.r200, v.host.unique()
    overlap = x[v.inside].groupby(v.host).max() > x[~v.inside].groupby(v.host).min()
    without = [H._interval(_zones(v[v.host != host], ordinary, outcome)["difference"]) for host in hosts]
    return dict(hosts=len(hosts), overlapping=int(overlap.sum()),
                equal_weights={key: H._interval(score) for key, score in _zones(v, ordinary, outcome, equal=True).items()},
                without_one=dict(estimates=[float(f(row["estimate"] for row in without)) for f in (min, max)],
                                 excluding_zero=int(sum(row["low"] > 0 or row["high"] < 0 for row in without))),
                largest=dict(hosts=LARGEST, n=int(v[~v.inside].groupby("host").size().nlargest(LARGEST).sum())))


def _without_rich(v, limit, ordinary, outcome):
    """The difference in the hosts with at most ``limit`` eligible members. The ordinary reference does not change."""
    rich = v.Nelig > limit
    return dict(limit=limit, omitted_hosts=int(v.host[rich].nunique()), omitted_outside=int((rich & ~v.inside).sum()),
                difference=H._interval(_zones(v[~rich], ordinary, outcome)["difference"]))


def _compact_hosts(v, ordinary, quartets, outcome):
    """The same split of the ordinary hosts whose central quartet is compact but not isolated, for comparison.

    The satellites of all other ordinary hosts serve as reference for them and for the hosts of the CGs in ``v``.
    ``change`` subtracts the ordinary hosts' contrast from ``cg_difference``, both on this common reference.
    """
    q = pd.concat(quartets, ignore_index=True)
    a = ordinary[ordinary.host.isin(q.host[q.compact & ~q.isolated])]
    a = _on_both_sides(a.assign(inside=a.objid.isin(q.objid)))
    others = ordinary[~ordinary.host.isin(a.host)]
    scores, cgs = _zones(a, others, outcome), _zones(v, others, outcome)
    return dict(_summary(a, scores, outcome), hosts=int(a.host.nunique()),
                cg_difference=H._interval(cgs["difference"]),
                change=H._interval(H._difference(cgs["difference"], scores["difference"])))


def inside_outside(t, members, quartets):
    """Contrasts inside and outside the CG at fixed radius, then for the hosts with satellites on both sides."""
    out = {}
    for key, (side, outcome) in OUTCOMES.items():
        ordinary = _side(t[t.cg == 0], side)
        v = _side(members, side).assign(joint=lambda d: d.Q * d.E).dropna(subset=["Q", "E", *SM.COMBINED])
        shared = _on_both_sides(v)
        out[key] = {name: _summary(u, _zones(u, ordinary, outcome), outcome) for name, u in (("all", v), ("shared", shared))}
        out[key]["shared"].update(_sensitivity(shared, ordinary, outcome))
        if key == "joint":
            out[key]["shared"]["without_rich"] = [_without_rich(shared, limit, ordinary, outcome) for limit in RICH_LIMITS]
        out[key]["compact_hosts"] = _compact_hosts(shared, ordinary, quartets, outcome)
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


def compare(t, unit, members, quartets):
    """``unit`` maps the hosts of ``t`` to HMCG numbers. ``members`` comes from ``host_members``."""
    t = t.assign(joint=t.Q * t.E)
    return dict(by_radius=by_radius(t), inside_outside=inside_outside(t, members, quartets), group_trends=group_trends(t, unit))
