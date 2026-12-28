"""Quenching at low mass and quenched early types at high mass.

Each contrast is standardised to the CG satellites in its own fit. The fits
for catalogue matches and reconstructions share their ordinary comparison
sample, so differences use paired host influences throughout.
"""

import numpy as np
from scipy.stats import norm
from statsmodels.discrete.discrete_model import MNLogit

from . import halo, models, stellar_mass as sm
from .host_contrasts import SAT_TERMS


def _summary(frame, outcome, score):
    observed = frame.loc[frame.cg == 1, outcome]
    fraction = 100 * observed.mean()
    return dict(n=len(observed), events=int(observed.sum()), observed=fraction,
                expected=fraction - score[0], **halo._interval(score))


def _samples(frame):
    """Keep the same ordinary hosts for both catalogue routes."""
    return dict(
        combined=frame,
        main=frame[frame.extra == 0],
        extension=frame[frame.extra == 1],
        matched=frame[(frame.cg == 0) | (frame.host > 0)],
        recovered=frame[(frame.cg == 0) | (frame.host < 0)],
    )


def _terms(sample, *, distance=False):
    if sample in ("main", "extension"):
        return halo.SCALED + ["ld", "ld2"] if distance else halo.SCALED
    return SAT_TERMS if distance else sm.COMBINED


def _radial_joint(frame):
    """Joint outcome in the same samples and radial models as the Q and E columns."""
    out = {}
    for sample, v in _samples(frame).items():
        low, high = v[v.mass < 10], v[v.mass >= 10]
        a, b = (sm._diff(side, "joint", _terms(sample)) for side in (low, high))
        out[sample] = dict(low=_summary(low, "joint", a), high=_summary(high, "joint", b),
                           change=halo._interval(halo._difference(b, a)))
    return out


def _endpoint(frame, uniform, outcome, ambiguous):
    """Compare changes of model and catalogue route for one mass range."""
    samples = _samples(frame)
    scores = {
        name: sm._diff(v, outcome, _terms(name, distance=True))
        for name, v in samples.items()
    }
    radial = sm._diff(frame, outcome, sm.COMBINED)
    strict = frame[~frame.host.isin(-np.asarray(ambiguous))]
    dr16 = _samples(uniform)
    out = {name: _summary(samples[name], outcome, scores[name]) for name in samples}
    out["distance"] = out.pop("combined")
    out["radial"] = _summary(frame, outcome, radial)
    out["shift"] = halo._interval(halo._difference(scores["combined"], radial))
    out["difference"] = halo._interval(halo._difference(scores["recovered"], scores["matched"]))
    out["strict"] = _summary(strict, outcome, sm._diff(strict, outcome, SAT_TERMS))
    out["uniform"] = _summary(uniform, outcome, sm._diff(uniform, outcome, SAT_TERMS))
    out["uniform_difference"] = halo._interval(halo._difference(
        sm._diff(dr16["recovered"], outcome, SAT_TERMS), sm._diff(dr16["matched"], outcome, SAT_TERMS)))
    return out


def _quenched_by_class(low):
    """Quenched spirals and quenched early types at low mass, and the difference between the two contrasts."""
    v = low.assign(spiral=low.Q * (1 - low.E))
    spiral, early = (sm._diff(v, y, SAT_TERMS) for y in ("spiral", "joint"))
    return dict(spiral=_summary(v, "spiral", spiral), early=_summary(v, "joint", early),
                difference=halo._interval(halo._difference(spiral, early)),
                recovered_spirals=int(v.spiral[v.host < 0].sum()))


def _missing(high):
    """Assign only missing morphologies, holding measured Q and the distance sample fixed."""
    missing = high[high.E.isna()]
    out = {}
    for name, cg in (("cg", 1), ("ordinary", 0)):
        q = missing.loc[missing.cg == cg, "Q"]
        out[name] = dict(n=len(q), quenched=int(q.sum()))
    for name, cg, ordinary in (("all_early", 1, 1), ("all_spiral", 0, 0),
                               ("adverse", 0, 1), ("favourable", 1, 0)):
        early = high.E.fillna(high.cg.map({1: cg, 0: ordinary}))
        v = high.assign(joint=early * high.Q)
        out[name] = _summary(v, "joint", sm._diff(v, "joint", SAT_TERMS))
    return out


def _multinomial(high, terms=SAT_TERMS):
    """Fit the four exclusive states with an active spiral as the baseline.

    The probability derivatives for a non-reference logit j are p_k (I[k=j] - p_j).
    MNLogit orders covariance rows by logit, then by regressor.
    """
    design = models.Design(high, "joint", terms)
    state = (2 * design.v.Q + design.v.E).to_numpy(int)
    if not np.array_equal(np.unique(state), np.arange(4)):
        raise models.Unestimable("The multinomial check needs all four Q and E states")
    # Reconstructed hosts have negative IDs. Cluster bins must be non-negative.
    clusters = np.unique(design.hosts, return_inverse=True)[1]
    fit = MNLogit(state, design.X).fit(disp=False, cov_type="cluster", cov_kwds={"groups": clusters})
    if not fit.mle_retvals["converged"] or not np.isfinite(fit.params).all():
        raise models.Unestimable("Multinomial fit did not converge")

    def predictions(x):
        p = fit.predict(x)
        gradients = [((p[:, [k]] * (indicator - p[:, 1:])).T @ x).ravel()
                     for k, indicator in enumerate(np.eye(4)[:, 1:])]
        return 100 * p.mean(axis=0), 100 * np.asarray(gradients) / len(x)

    observed, ga = predictions(design.A)
    expected, gc = predictions(design.C)

    def contrast(d, gradient):
        se = np.sqrt(gradient @ fit.cov_params() @ gradient)
        return dict(estimate=d, low=d - models.Z95 * se, high=d + models.Z95 * se,
                    p=2 * norm.sf(abs(d / se)))

    delta, gradient = observed - expected, ga - gc
    classes = ("active_spiral", "active_early", "quenched_spiral", "joint")
    out = {name: dict(observed=observed[k], expected=expected[k], **contrast(delta[k], gradient[k]))
           for k, name in enumerate(classes)}
    # Subtract gradients before propagating the covariance of the four shares.
    return out, contrast(delta[0] - delta[2], gradient[0] - gradient[2])


def _association(high, terms):
    """Ratio of Q–E odds ratios (compact / ordinary) from the CG × Q term."""
    d = models.Design(high, "E", [*terms, "Q"], slope="Q")
    b = models.glm(d.X, d.yv, d.w)
    cov = models.robust_cov(d.X, d.yv, d.w, b, d.hosts, True)
    se = np.sqrt(cov[-1, -1])
    return dict(ratio=np.exp(b[-1]), low=np.exp(b[-1] - models.Z95 * se),
                high=np.exp(b[-1] + models.Z95 * se), p=2 * norm.sf(abs(b[-1] / se)))


def threshold_checks(frame, terms, ssfr):
    """Change one classification threshold at a time, keeping both distances in each fit."""
    high = frame[frame.mass >= 10]
    if not np.isfinite(high[ssfr]).all():
        raise ValueError("Missing sSFR in the classified massive sample")

    def fit(v):
        return _summary(v, "joint", sm._diff(v, "joint", terms))

    return dict(mass={str(cut): fit(frame[frame.mass >= cut]) for cut in (9.8, 10.2, 10.4)},
                ssfr={str(cut): fit(high.assign(joint=high.E * high[ssfr].le(cut)))
                      for cut in (-11.2, -11.0, -10.8)})


def early_types(high, *, radial, distance):
    """Early-type fraction of massive satellites, without and with the neighbour distance.

    Also compare Q among spirals, E among quenched galaxies and the association of Q with E.
    """
    spirals = high[high.E == 0]
    quenched = high[high.Q == 1]
    return dict(radial=_summary(high, "E", sm._diff(high, "E", radial)),
                distance=_summary(high, "E", sm._diff(high, "E", distance)),
                association=_association(high, distance),
                among_quenched=_summary(quenched, "E", sm._diff(quenched, "E", distance)),
                spirals=_summary(spirals, "Q", sm._diff(spirals, "Q", distance)))


def diagnostics(t, uniform, ssfr, distances, ambiguous):
    """Use the host distances of the joint sample also for DR16 and missing-GZ1 checks.

    ``ambiguous`` gives positive HMCG identifiers. Reconstructed hosts have the
    negatives of those identifiers in the satellite tables.
    """
    def prepare(frame):
        ld = np.log10(frame.host.map(distances))
        assert np.isfinite(ld).all()
        return frame.assign(ld=ld, ld2=ld**2, joint=frame.Q * frame.E)

    full = prepare(t)
    dr16 = prepare(uniform[uniform.host.isin(distances.index)])
    high = full[full.mass >= 10]
    all_high = prepare(ssfr[(ssfr.mass >= 10) & ssfr.host.isin(distances.index)])
    classes, spiral_difference = _multinomial(high)
    return dict(
        low=_endpoint(full[full.mass < 10], dr16[dr16.mass < 10], "Q", ambiguous),
        high=_endpoint(high, dr16[dr16.mass >= 10], "joint", ambiguous),
        radial_joint=_radial_joint(full),
        quenched_by_class=_quenched_by_class(full[full.mass < 10]),
        missing=_missing(all_high),
        multinomial=classes,
        spiral_difference=spiral_difference,
        early_types=early_types(high, radial=sm.COMBINED, distance=SAT_TERMS),
    )
