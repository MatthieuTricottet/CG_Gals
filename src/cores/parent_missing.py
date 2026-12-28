"""Sensitivity of the parent-catalogue comparison to missing measurements.

Vary the GZ1 class of massive companions with known quenching status. In a separate
test add companions lacking all three measurements (mass, sSFR and morphology)
using Tempel photometry. Keep the same ordinary reference for the two sets of CGs
in each comparison, with paired host influences for their difference.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.spatial import Delaunay
from scipy.special import expit

from . import completeness, halo as H, models, stellar_mass as SM

TERMS = SM.KPC + ["ld", "ld2"]


def _contrasts(t, y, *, thresholds=False):
    """Massive companions of all, complete and incomplete CGs against the common controls."""
    out, scores = {}, {}
    for key, keep in (("all", t.cg.eq(1)), ("complete", t.complete), ("incomplete", t.incomplete)):
        scores[key] = SM._diff(t[t.cg.eq(0) | keep], y, TERMS)
        a = t[keep]
        events = float(a[y].sum())
        out[key] = dict(n=len(a), hosts=int(a.host.nunique()), events=int(events) if float(events).is_integer() else events,
                        **H._interval(scores[key]))
    out["difference"] = H._interval(H._difference(scores["incomplete"], scores["complete"]))
    if thresholds:
        estimate, influences = scores["complete"]
        out["threshold"] = _threshold(t, estimate)
        out["upper_threshold"] = _threshold(t, estimate, complete_scores=influences)
    return out


def _photometric(t):
    """Predict log mass and the probability of the joint class directly, using ordinary satellites.

    The mass calibration uses the same regressors and colour bounds as completeness.with_colour_classes.
    The second fit needs both measured labels. Flag any extrapolation in the colour-magnitude plane.
    """
    a, b = t.M_r + 21, (t.colour - 0.7) / 0.1
    design = np.column_stack([np.ones(len(t)), a, b, a * a, b * b, a * b])
    fit = t.usable & t.cg.eq(0) & t.Q.notna() & t.mass.notna()
    both = fit & t.E.notna()
    lm = np.linalg.lstsq(design[fit], t.mass[fit], rcond=None)[0]
    log_odds = models.glm(design[both], t.joint[both].to_numpy(float), np.ones(both.sum()))
    predicted = design @ lm
    add = t.usable & t.missing_both & (predicted >= 10)
    extra = t[add].assign(mass=predicted[add], m2=(predicted[add] - 10.5) ** 2,
                          eta=design[add] @ log_odds)
    extra["joint"] = expit(extra.eta)
    plane = t[["M_r", "colour"]].to_numpy()
    extra["outside"] = Delaunay(plane[both]).find_simplex(plane[add]) < 0

    # A common ordinary calibration can underestimate a genuine CG excess.
    # Compare predictions to observed classes in the two held-out CG populations.
    check = {}
    for key in ("complete", "incomplete"):
        known = t[key] & t.usable & t.mass.ge(10) & t.joint.notna()
        if known.any():
            check[key] = dict(n=int(known.sum()), predicted=float(100 * expit(design[known] @ log_odds).mean()),
                              observed=float(100 * t.joint[known].mean()))
    return extra, dict(mass_fit=int(fit.sum()), joint_fit=int(both.sum()), check=check,
                       scatter=float((t.mass[fit] - predicted[fit]).std()), extrapolated=int(extra.outside.sum()))


def _threshold(t, complete_estimate, *, complete_scores=None):
    """Mean imputed percentage at which the difference or its upper 95% limit is zero.

    Shift the log odds only for the added companions of incompletely matched CGs.
    Keep the assigned masses and calibration fixed. For the upper limit, recompute
    the paired host influences at each shift to account for the shared controls.
    """
    v = t[~t.complete].copy()
    change = v.incomplete & v.missing_both
    if not change.any():
        return None
    eta = v.loc[change, "eta"]

    def gap(shift):
        v.loc[change, "joint"] = expit(eta + shift)
        estimate, scores = SM._diff(v, "joint", TERMS)
        difference = estimate - complete_estimate
        if complete_scores is None:
            return difference
        paired = scores.subtract(complete_scores, fill_value=0)
        return difference + models.Z95 * np.linalg.norm(paired)

    limit = 40 + eta.abs().max()
    if gap(-limit) * gap(limit) > 0:
        return None
    shift = brentq(gap, -limit, limit)
    return float(100 * expit(eta + shift).mean())


def _census(v, extra):
    high = v[v.mass.ge(10) & v.Q.notna()]
    missing = high[high.E.isna()]
    added = extra[extra.host.isin(v.host)]
    return dict(n=len(v), hosts=int(v.host.nunique()), missing_q=int(v.Q.isna().sum()),
                missing_both=int(v.missing_both.sum()), no_colour=int((v.missing_both & ~v.usable).sum()),
                high=len(high), missing_e=len(missing), quenched_missing_e=int(missing.Q.sum()),
                classified_ge106=int((high.mass.ge(10.6) & high.E.notna()).sum()),
                added_ge106=int(added.mass.ge(10.6).sum()),
                added=len(added), probability=float(100 * added.joint.mean()) if len(added) else None)


def diagnostics(raw, complete):
    """Assess measurement coverage before any cut on mass or classification.

    ``complete`` lists CG hosts with a full Lim–Tempel cross-identification. All fits
    require a neighbour distance. Photometric intervals condition on the predicted
    masses and probabilities. Cases lacking a single classification stay out of the
    photometric check, so the GZ1 and photometric scenarios never compound.
    """
    t = raw[np.isfinite(raw.ld)].copy()
    t["complete"] = t.cg.eq(1) & t.host.isin(complete)
    t["incomplete"] = t.cg.eq(1) & ~t.complete
    t["joint"] = t.Q * t.E
    t["usable"] = t.colour.between(*completeness.COLOURS) & np.isfinite(t.M_r)
    t["missing_both"] = t.mass.isna() & t.Q.isna() & t.E.isna()
    extra, calibration = _photometric(t)
    census = {k: _census(t[mask], extra) for k, mask in (
        ("all", t.cg.eq(1)), ("complete", t.complete), ("incomplete", t.incomplete), ("ordinary", t.cg.eq(0)))}
    high = t[t.mass.ge(10) & t.Q.notna()]
    out = dict(census=census, q_only=_contrasts(high, "Q"))
    for key, code in (("all_early", 1), ("all_spiral", 0), ("adverse", 1 - high.cg),
                      ("incomplete_early", high.incomplete.astype(int))):
        out[key] = _contrasts(high.assign(joint=high.Q * high.E.fillna(code)), "joint")

    classified = high[high.E.notna()]
    augmented = pd.concat([classified, extra], ignore_index=True)
    photo = _contrasts(augmented, "joint", thresholds=True)
    inside = pd.concat([classified, extra[~extra.outside]], ignore_index=True)
    out["photo"] = dict(**photo, **calibration, inside=_contrasts(inside, "joint")["difference"])
    return out
