"""Separate primary-sample selection from Lim–Tempel coverage using CG companions alone."""

import numpy as np
from scipy.optimize import root
from statsmodels.discrete.conditional_models import ConditionalLogit

from . import halo, models, parent_missing

CELLS = ("selected_complete", "selected_incomplete", "left_out_complete", "left_out_incomplete")


def _compare(v, outcome):
    """Four intercepts allow a selection by coverage interaction on the logit scale.

    Standardise all four fractions to all classified companions in the mass range.
    For each marginal contrast weight the other factor by its companion shares in
    that range. The last contrast is the difference of coverage gaps in points.
    """
    other, missing = ~v.selected, ~v.complete
    s, m = other.mean(), missing.mean()
    contrasts = np.array([[m - 1, -m, 1 - m, m], [s - 1, 1 - s, -s, s], [1, -1, -1, 1]])
    data = v.assign(sat=1, arm=2 * other.astype(int) + missing.astype(int))
    out = dict(n=len(v), hosts=v.host.nunique())
    for key, cols in (("distance", parent_missing.TERMS), ("colour", parent_missing.TERMS + ["colour"])):
        if data[[outcome, *cols]].isna().any().any():
            raise models.Unestimable("Both fits require measurements for the same companions")
        out[key] = models.four_arm_adjusted(
            data, cols, outcome, arms=CELLS, reference=range(4),
            labels=("selection", "coverage", "interaction"), contrasts=contrasts,
        )
    return out


def factorial(companions):
    """Compare other minus primary and incomplete minus complete CGs in each mass range."""
    low, high = companions[companions.mass < 10], companions[companions.mass >= 10]
    return dict(low_Q=_compare(low, "Q"), high_Q=_compare(high, "Q"), high_joint=_compare(high, "joint"))


def conditional_slope(companions):
    """Mass slope of the log odds of quenching, incomplete minus complete, per dex.

    Conditioning on the number quenched removes each CG intercept and all
    host-level covariates. Only hosts with both classes inform the slope.
    """
    v = companions[companions.groupby("host").Q.transform("nunique") == 2]
    x = v[["mass", "m2", "log_r", "bend_r"]].assign(mass=v.mass - 10, mass_gap=(v.mass - 10) * ~v.complete)
    model = ConditionalLogit(v.Q, x, groups=v.host)
    fit = root(model.score, np.zeros(x.shape[1]), jac=model.hessian)
    if not fit.success:
        raise models.Unestimable("Conditional logit failed to converge")
    beta = fit.x
    # One conditional score per CG. Apply the same finite-sample correction
    # as in models.robust_cov, counting only informative companions and CGs.
    n, k = x.shape
    h = v.host.nunique()
    scores = np.vstack([model.score_grp(i, beta) for i in range(h)])
    direction = np.linalg.solve(-model.hessian(beta), np.eye(k)[-1])
    influence = scores @ direction * np.sqrt(h / (h - 1) * (n - 1) / (n - k))
    return dict(n=n, cgs=h, complete=v.host[v.complete].nunique(), incomplete=v.host[~v.complete].nunique(),
                **halo._interval((beta[-1], influence)))
