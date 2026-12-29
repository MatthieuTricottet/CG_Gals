"""Compactness and local isolation, one HMCG criterion at a time.

Every HMCG passes a cut on surface brightness and another on local isolation. The central quartet of an ordinary group,
its BGG and three nearest eligible satellites, can pass either. The ``compact`` reference has quartets that pass the
first cut only, so they differ from the CGs by isolation. The ``isolated`` reference has quartets that pass the second
only and differ by compactness. Only the satellites of the quartets enter these references. Exploratory.
"""

import numpy as np
import pandas as pd
from scipy.special import expit

from . import group_weights, halo as H, models as M, stellar_mass as SM
from .common import hmcg_table

CRITERIA = ["compact", "isolated"]
# Mass range and outcome of each contrast.
OUTCOMES = dict(joint=("high", "joint"), Q=("high", "Q"), E=("high", "E"), low_Q=("low", "Q"))
CALIPERS = dict(H.CALIPERS, extra=0.5)  # the two BGG luminosity ranges never mix


def flag(t, quartets, isolation="isolated"):
    """Outcome of the two cuts for the quartet satellites of ``t``. The CGs pass both. Others stay missing."""
    q = pd.concat(quartets, ignore_index=True)
    assert q.objid.is_unique and q.groupby("host")[["compact", isolation]].nunique().max().max() == 1
    q = q.set_index("objid")[["compact", isolation]].astype(float).set_axis(CRITERIA, axis=1)
    flags = q.reindex(t.objid).set_axis(t.index)
    return t.assign(joint=t.Q * t.E, **{c: flags[c].where(t.cg == 0, 1.0) for c in CRITERIA})


def _references(t):
    ordinary = t.cg.eq(0)
    return dict(all=ordinary, compact=ordinary & t.compact.eq(1) & t.isolated.eq(0),
                isolated=ordinary & t.isolated.eq(1) & t.compact.eq(0),
                both=ordinary & t.compact.eq(1) & t.isolated.eq(1))


def _contrasts(t, columns):
    """CG satellites against each reference, and the first single-criterion contrast minus the second."""
    sides, out, scores = dict(low=t.mass < 10, high=t.mass >= 10), {}, {}
    for name, keep in _references(t).items():
        out[name] = {}
        for side, mass in sides.items():
            u = t[keep & mass]
            out[name][side] = dict(n=len(u), hosts=int(u.host.nunique()), Q=100 * u.Q.mean(), joint=100 * u.joint.mean(),
                                   events=int(u.joint.sum()), median_x=float((u.r / u.r200).median()) if "r200" in u else None)
        if name == "both":
            continue  # too few satellites for the radial terms, see ``_both``
        for y, (side, outcome) in OUTCOMES.items():
            v = t[sides[side] & (t.cg.eq(1) | keep)]
            scores[name, y] = SM._diff(v, outcome, columns)
            out[name][y] = H._interval(scores[name, y])
    out["difference"] = {y: H._interval(H._difference(scores["isolated", y], scores["compact", y])) for y in OUTCOMES}
    return out


def _both(t, columns):
    """Ordinary quartets that pass both cuts, without the radial terms because there are so few."""
    v = t[t.mass.ge(10) & (t.cg.eq(1) | _references(t)["both"])]
    return H._interval(SM._diff(v, "joint", columns))


def _additive(t, columns, outcome="joint"):
    """Massive CG satellites minus the prediction for a quartet passing both cuts, whose effects add in log odds.

    ``effects`` averages the effect of each cut, at fixed radius and for the same other cut, over the ordinary quartets.
    """
    v = t[t.mass.ge(10) & t.compact.notna()]
    x = v[columns].to_numpy(float)
    x = np.column_stack([np.ones(len(v)), v[CRITERIA], v.cg, (x - x.mean(0)) / x.std(0)])
    y, w = v[outcome].to_numpy(float), np.ones(len(v))
    beta = M.glm(x, y, w)
    cov = M.robust_cov(x, y, w, beta, v.host.to_numpy(), True)

    def switch(rows, column):
        """Predictions for the same satellites with one of the indicators on, then off."""
        on, off = rows.copy(), rows.copy()
        on[:, column], off[:, column] = 1, 0
        p, q = expit(on @ beta), expit(off @ beta)
        gradient = 100 * ((p * (1 - p)) @ on - (q * (1 - q)) @ off) / len(rows)
        estimate, half = 100 * (p - q).mean(), M.Z95 * np.sqrt(gradient @ cov @ gradient)
        return 100 * p.mean(), 100 * q.mean(), dict(estimate=estimate, low=estimate - half, high=estimate + half)

    cg = v.cg.to_numpy() == 1
    observed, expected, excess = switch(x[cg], 1 + len(CRITERIA))
    return dict(n=int(cg.sum()), controls=int((~cg).sum()), observed=observed, expected=expected, **excess,
                effects={c: switch(x[~cg], 1 + i)[2] for i, c in enumerate(CRITERIA)})


def _checks(t, columns):
    """Direct matching and equal weight per group for the two single-criterion references."""
    out = {}
    for name in CRITERIA:
        keep = _references(t)[name]
        out[name] = {}
        for y in ("joint", "low_Q"):
            side, outcome = OUTCOMES[y]
            v = t[(t.mass.ge(10) if side == "high" else t.mass.lt(10)) & (t.cg.eq(1) | keep)]
            matched = H._matching(v.assign(Q=v[outcome]), calipers=CALIPERS)
            groups = SM._diff(v, outcome, columns, weights=group_weights.per_group(v))
            out[name][y] = dict(direct=dict(n=matched["n"], **matched["Q"]), groups=H._interval(groups))
    return out


def _same_brightness(t, quartets, unit, columns):
    """Contrasts with compact quartets on adding the surface brightness of the group, whose medians come first."""
    mu = pd.concat(quartets).set_index("objid").mu
    t = t.assign(mu=t.objid.map(mu).where(t.cg == 0, t.host.map(unit).map(hmcg_table().mu)))
    out = {}
    for y in ("joint", "low_Q"):
        side, outcome = OUTCOMES[y]
        v = t[(t.mass.ge(10) if side == "high" else t.mass.lt(10)) & (t.cg.eq(1) | _references(t)["compact"])]
        out[y] = dict(cg=float(v.mu[v.cg == 1].median()), ordinary=float(v.mu[v.cg == 0].median()),
                      **H._interval(SM._diff(v, outcome, columns + ["mu"])))
    return out


def compare(satellites, quartets, parent, unit):
    """Both samples at fixed projected radius, then with the neighbour distance as well.

    The parent model has radii in kpc and no halo mass. ``unit`` maps the hosts of the CGs to HMCG numbers.
    """
    parent = parent[parent.classified]
    out = {}
    for name, frame, columns, base in (("primary", satellites, SM.COMBINED, H.HALO + ["extra"]),
                                       ("parent", parent, SM.KPC, H.MASS_Z + ["extra"])):
        t = flag(frame, quartets)
        out[name] = dict(_contrasts(t, columns), both_without_radius=_both(t, base), additive=_additive(t, columns),
                         strict=_contrasts(flag(frame, quartets, "isolated_strict"), columns),
                         distance=_contrasts(t, columns + ["ld", "ld2"]))
    t = flag(satellites, quartets)
    out["primary"].update(checks=_checks(t, SM.COMBINED), same_brightness=_same_brightness(t, quartets, unit, SM.COMBINED))
    return out
