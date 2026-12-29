"""Sensitivity of the parent-catalogue comparison to missing measurements.

Vary the GZ1 class of massive companions with known quenching status. In a separate
test add companions without a stellar mass and an sSFR using Tempel photometry alone,
whether or not they have a GZ1 class (``other_spectra`` uses that class instead). Keep
the same ordinary reference for the two sets of CGs in each comparison, with paired
host influences for their difference.
"""

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from scipy.special import expit

from . import completeness, halo as H, models, stellar_mass as SM

TERMS = SM.KPC + ["ld", "ld2"]


def _contrasts(t, y):
    """Massive companions of all, complete and incomplete CGs against the common controls."""
    out, scores = {}, {}
    for key, keep in (("all", t.cg.eq(1)), ("complete", t.complete), ("incomplete", t.incomplete)):
        scores[key] = SM._diff(t[t.cg.eq(0) | keep], y, TERMS)
        a = t[keep]
        events = float(a[y].sum())
        out[key] = dict(n=len(a), hosts=int(a.host.nunique()), events=int(events) if float(events).is_integer() else events,
                        **H._interval(scores[key]))
    out["difference"] = H._interval(H._difference(scores["incomplete"], scores["complete"]))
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
    masses and probabilities. Companions that lack only a GZ1 class stay out of the
    photometric check, so the GZ1 and photometric scenarios never compound.
    """
    t = raw[np.isfinite(raw.ld)].copy()
    t["complete"] = t.cg.eq(1) & t.host.isin(complete)
    t["incomplete"] = t.cg.eq(1) & ~t.complete
    t["joint"] = t.Q * t.E
    t["usable"] = t.colour.between(*completeness.COLOURS) & np.isfinite(t.M_r)
    t["missing_both"] = t.mass.isna() & t.Q.isna()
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
    photo = _contrasts(augmented, "joint")
    # The largest effect: every companion added to CGs with missing members is a quenched early type.
    certain = augmented.assign(joint=np.where(augmented.incomplete & augmented.missing_both, 1.0, augmented.joint))
    # The photometry ignores the Galaxy Zoo classes. A spiral cannot be a quenched early type, in either population.
    spiral = augmented.missing_both & augmented.E.eq(0)
    plausible = certain.assign(joint=certain.joint.where(~spiral, 0.0))
    inside = pd.concat([classified, extra[~extra.outside]], ignore_index=True)
    out["photo"] = dict(**photo, **calibration, inside=_contrasts(inside, "joint")["difference"],
                        all_joint=_contrasts(certain, "joint")["difference"],
                        all_but_spirals=dict(spirals=int((spiral & augmented.incomplete).sum()), **_contrasts(plausible, "joint")["difference"]))
    return out
