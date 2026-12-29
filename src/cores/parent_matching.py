"""Direct comparisons of massive HMCG companions with ordinary satellites in kpc."""

import numpy as np

from . import halo, neighbourhood as N


def _counts(a, total):
    return dict(n=len(a), of=total, events=int(a.joint.sum()), hosts=a.host.nunique())


def _interval(estimate, boot):
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(estimate=estimate, low=lo, high=hi)


def _matched(a, b, weights, kept, complete):
    """Bootstrap one match and contrast the two Lim–Tempel subsets.

    Draw one weight per host as in neighbourhood.paired_ci. Reuse the same
    weighted ordinary matches in the pooled and subset estimates. Normalise
    target weights separately within each subset before taking the difference.
    """
    catalogued = a.host.isin(complete).to_numpy()
    total, n_complete = len(a), int(catalogued.sum())
    a = a[kept]
    known = catalogued[kept]
    if not known.any() or known.all():
        raise ValueError("Both Lim–Tempel subsets require matched companions")
    weights = weights[kept]
    used = (weights > 0).any(axis=0)
    b, weights = b[used], weights[:, used]
    rng = np.random.default_rng(20261224)

    def draws(hosts):
        labels, index = np.unique(hosts, return_inverse=True)
        return rng.exponential(size=(halo.DRAWS, len(labels)))[:, index]

    w, z = draws(a.host), draws(b.host)
    residual = a.joint.to_numpy() - weights @ b.joint.to_numpy()
    predicted = ((z * b.joint.to_numpy()) @ weights.T) / (z @ weights.T)
    boot = a.joint.to_numpy() - predicted

    def contrast(mask):
        target = w[:, mask]
        target = target / target.sum(axis=1, keepdims=True)
        return 100 * residual[mask].mean(), 100 * np.sum(target * boot[:, mask], axis=1)

    out = _counts(a, total)
    out.update(controls=len(b), control_hosts=b.host.nunique(), **_interval(*contrast(slice(None))))
    first, first_boot = contrast(known)
    second, second_boot = contrast(~known)
    out["complete"] = dict(**_counts(a[known], n_complete), **_interval(first, first_boot))
    out["incomplete"] = dict(**_counts(a[~known], total - n_complete), **_interval(second, second_boot))
    out["incomplete_minus_complete"] = _interval(second - first, second_boot - first_boot)
    return out


def diagnostics(t, complete, calipers, noncentral):
    """Compare matches with and without D and rematch Lim non-centrals on both sides.

    The pooled match and its two subsets share draws over the controls used
    with D alone. The paired change in the match instead needs the union of
    the controls used by both rules on the same targets.
    """
    high = t.mass >= 10
    a, b = t[high & (t.cg == 1)], t[high & (t.cg == 0)]
    after, counts = N.nearest_hosts(a, b, calipers)
    kept = counts >= 3
    out = _matched(a, b, after, kept, complete)

    radial = {name: width for name, width in calipers.items() if name != "ld"}
    before, base_counts = N.nearest_hosts(a, b, radial)
    assert (base_counts[kept] >= 3).all()
    out["radial"] = _matched(a, b, before, base_counts >= 3, complete)
    out["radial_controls"] = int((before[kept] > 0).any(axis=0).sum())
    pair = N.paired_ci(a[kept], b, before[kept], after[kept], outcome="joint")
    out["radial_same"] = dict(**_counts(a[kept], len(a)), estimate=pair["matched_before"],
                              low=pair["matched_before_lo"], high=pair["matched_before_hi"])
    out["shift"] = dict(estimate=pair["paired_shift"], low=pair["paired_shift_lo"], high=pair["paired_shift_hi"])

    known = t[high & noncentral]
    a, b = known[known.cg == 1], known[known.cg == 0]
    weights, counts = N.nearest_hosts(a, b, calipers)
    out["noncentral"] = _matched(a, b, weights, counts >= 3, complete)
    return out
