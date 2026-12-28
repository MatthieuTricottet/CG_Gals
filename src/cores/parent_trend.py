"""Quenching against stellar mass in the CGs with and without missing members.

Both sets of CGs share one ordinary reference, at fixed projected radius and neighbour distance in kpc.
The slopes compare CG companions with one another, without any ordinary satellite.
"""

import numpy as np
import pandas as pd
from scipy.special import expit

from . import halo as H, models as M, parent_missing, quartet_control, stellar_mass as SM
from .common import hmcg_members
from .within_cg import ordinary_prediction

DISTANCE = parent_missing.TERMS
SETS = ("complete", "incomplete")
BRIGHT = 14.5  # Apparent HMCG r magnitude of the companion, not the brightest member.


def _design(t):
    """Smooth dependence on stellar mass, whose effect may vary with radius and BGG luminosity range."""
    ordinary, m = t[t.cg == 0], t.mass.to_numpy()
    x = np.column_stack([m, *SM._spline(m, ordinary), t[["zbg", "log_r", "bend_r", "extra", "ld", "ld2"]],
                         (m - 10) * t.log_r, (m - 10) * t.extra])
    z = x[t.cg == 0]
    return np.column_stack([np.ones(len(t)), (x - z.mean(0)) / z.std(0)])


def _bins(t):
    """Observed and expected quenched fractions per mass bin. The prediction uses ordinary satellites alone."""
    x, cg, ordinary = _design(t), t.cg.eq(1).to_numpy(), t[t.cg == 0]
    a, z = t[cg].reset_index(drop=True), x[cg]
    p, influence = ordinary_prediction(x[~cg], z, ordinary, "Q")
    rows = []
    for key in SETS:
        for label, low, high in zip(SM.LABELS, SM.EDGES, SM.EDGES[1:]):
            v = (a.complete.eq(key == "complete") & (a.mass >= low) & (a.mass < high)).to_numpy()
            q, model, host = a.Q[v], p[v], a.host[v]
            residual = q - model
            cluster = (residual - residual.mean()).groupby(host).sum()
            spread = np.sqrt(len(cluster) / (len(cluster) - 1) * (cluster**2).sum()) / v.sum()
            reference = np.linalg.norm(influence @ ((model * (1 - model)) @ z[v])) / v.sum()
            fit, gap = 100 * M.Z95 * reference, 100 * M.Z95 * np.hypot(spread, reference)
            expected, d = 100 * model.mean(), 100 * residual.mean()
            lo, hi = SM._fraction_interval(q, host)
            rows.append(dict(sample=key, bin=label, n=int(v.sum()), hosts=host.nunique(), events=int(q.sum()),
                             med_mass=a.mass[v].median(), cg=100 * q.mean(), cg_lo=lo, cg_hi=hi, ordinary=expected,
                             ordinary_fit_lo=expected - fit, ordinary_fit_hi=expected + fit,
                             ordinary_d=d, ordinary_lo=d - gap, ordinary_hi=d + gap))
    return pd.DataFrame(rows)


def _contrasts(t):
    """Quenching contrasts below and above 10^10 Msun, their change, and incomplete minus complete CGs."""
    scores, out = {}, {}
    for key in SETS:
        v = t[(t.cg == 0) | t.complete.eq(key == "complete")]
        low, high = (SM._diff(v[arm], "Q", DISTANCE) for arm in (v.mass < 10, v.mass >= 10))
        scores[key] = dict(low=low, high=high, change=H._difference(high, low))
        out[key] = {term: H._interval(s) for term, s in scores[key].items()}
    out["difference"] = {term: H._interval(H._difference(scores["incomplete"][term], scores["complete"][term]))
                         for term in ("low", "high", "change")}
    return out


def _slope_score(companions):
    """Mass interaction as in models.mass_interaction, retaining the influence of each CG for paired changes."""
    v = companions.assign(cg=(~companions.complete).astype(float), sat=1, mass_offset=companions.mass - 10)
    d = M.Design(v, "Q", DISTANCE, slope="mass_offset")
    beta = M.glm(d.X, d.yv, d.w)
    p = expit(d.X @ beta)
    # Only the last coefficient enters the incomplete minus complete slope difference.
    n, k = d.X.shape
    direction = np.linalg.solve((d.X.T * (p * (1 - p))) @ d.X, np.eye(k)[-1])
    scores = pd.Series((d.yv - p) * (d.X @ direction)).groupby(d.hosts).sum()
    h = len(scores)
    return beta[-1], scores * np.sqrt(h / (h - 1) * (n - 1) / (n - k))


def _slope(companions):
    """Incomplete minus complete CGs: difference in the slope of the log odds of quenching per dex in stellar mass."""
    v = companions.assign(cg=(~companions.complete).astype(float), sat=1)
    row = M.mass_interaction(v, "Q", DISTANCE)
    return dict(n=len(v), cgs=int(v.host.nunique()), estimate=row["beta"], low=row["beta_low"], high=row["beta_high"],
                p=row["p"])


def _joint_score(high):
    """As in parent_sample._among_cgs, average over the complete CGs in the current sample."""
    complete, incomplete = H._predictions(high, "joint", DISTANCE, (~high.complete).astype(int))
    return H._difference(incomplete, complete)


def _brightness(companions):
    """Separate an unavailable sSFR from a missing spectrum, then omit bright companions from both CG sets."""
    sky = quartet_control._sky()
    spectra = sky.loc[sky.specobjid > 0, "objid"]
    missing = companions[companions.log_ssfr.isna()]
    census = {}
    for key in SETS:
        ids = missing.loc[missing.complete.eq(key == "complete"), "objid"]
        census[key] = dict(n=len(ids), with_specid=int(ids.isin(spectra).sum()))

    cg = companions[companions.classified]
    r = cg.objid.map(hmcg_members().set_index("objid", verify_integrity=True).r0)
    assert r.notna().all()
    out = dict(limit=BRIGHT, missing_ssfr=census)
    for key, frame, score in (("slope", cg, _slope_score), ("joint", cg[cg.mass >= 10], _joint_score)):
        kept = frame[r.loc[frame.index] >= BRIGHT]
        restricted = score(kept)
        out[key] = dict(n=len(kept), cgs=int(kept.host.nunique()), **H._interval(restricted))
        out[key + "_change"] = H._interval(H._difference(restricted, score(frame)))
    return out


def diagnostics(raw):
    """``raw`` holds every companion and ordinary satellite, measured or not (see ``parent_sample.compare``)."""
    a = raw[raw.cg == 1]
    t = raw[raw.classified]
    cg = t[t.cg == 1]
    measured = a.classified.groupby(a.host).all()
    centre_only = (a.in_lim & ~a.centre_in_lim).groupby(a.host).all()
    slopes = dict(
        all=cg,
        selected=cg[cg.selected],
        left_out=cg[~cg.selected],
        measured=cg[cg.host.isin(measured.index[measured])],
        centre_only=cg[cg.complete | cg.host.isin(centre_only.index[centre_only])],
    )
    # Weak Halpha emission as the criterion for quenching. Every classified companion has an equivalent width.
    assert cg.ew_halpha.notna().all()
    weak = cg.assign(Q=(cg.ew_halpha > -3).astype(float))
    halpha = dict(all=weak, selected=weak[weak.selected], left_out=weak[~weak.selected])
    without = [_slope(cg[cg.host != h])["estimate"] for h in cg.host.unique()]
    return dict(contrasts=_contrasts(t), slopes={key: _slope(v) for key, v in slopes.items()},
                halpha={key: _slope(v) for key, v in halpha.items()},
                brightness=_brightness(a), without_one=[min(without), max(without)]), _bins(t)
