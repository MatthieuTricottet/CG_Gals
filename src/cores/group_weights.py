"""Do rich ordinary groups explain the role of the neighbour distance?

Our models count each satellite once, so rich groups weigh more. Their satellites have closer bright neighbours and
are more often quenched early types. Here we repeat the contrasts with equal weight per group. Unlike host richness,
which we only know for the primary sample, these weights apply to both samples.
"""

import numpy as np

from . import halo, parent_missing, stellar_mass as sm

RICH = 8  # classified massive satellites in one host
# Mass range, outcome and further covariates of each contrast.
CONTRASTS = dict(
    joint=("high", "joint", []),
    Q=("high", "Q", []),
    E=("high", "E", []),
    E_at_fixed_Q=("high", "E", ["Q"]),
    quenched_spiral=("high", "quenched_spiral", []),
    low_Q=("low", "Q", []),
)


def per_group(t):
    """Weights that sum to one in every group."""
    return 1 / t.groupby("host").host.transform("size").to_numpy(float)


def _ordinary_hosts(high):
    """Massive satellites of the ordinary hosts with a single one and with at least ``RICH``."""
    v = high[high.cg == 0]
    n = v.groupby("host").host.transform("size")
    out = {key: dict(hosts=int(u.host.nunique()), satellites=len(u), controls=len(v), joint=100 * u.joint.mean(),
                     quenched_spirals=int(u.quenched_spiral.sum()), median_kpc=float((10**u.ld).median()))
           for key, u in (("single", v[n == 1]), ("rich", v[n >= RICH]))}
    return dict(minimum=RICH, **out)


def _companions(high, terms):
    """CGs with a single classified massive satellite, and the group-weighted contrasts without them.

    Equal weight per group gives these satellites two or three times the weight of the others.
    """
    cg = high.cg == 1
    single = cg & (high.groupby("host").host.transform("size") == 1)
    out = {key: dict(cgs=int(u.host.nunique()), satellites=len(u), quenched_spirals=int(u.quenched_spiral.sum()))
           for key, u in (("single", high[single]), ("several", high[cg & ~single]))}
    rest = high[~single]
    out["without_single"] = {}
    for name in ("joint", "E_at_fixed_Q", "quenched_spiral"):
        _, y, more = CONTRASTS[name]
        out["without_single"][name] = halo._interval(sm._diff(rest, y, terms + more, weights=per_group(rest)))
    return out


def parent_checks(raw, *, calipers):
    """Reweight one population at a time and check single massive companions in the parent sample."""
    high = raw[raw.classified & (raw.mass >= 10)]
    inverse_size = per_group(high)
    out = {}
    for name, population in (("ordinary_only", 0), ("cg_only", 1)):
        weights = np.where(high.cg == population, inverse_size, 1.0)
        out[name] = {model: halo._interval(sm._diff(high, "joint", terms, weights=weights))
                     for model, terms in (("radial", sm.KPC), ("distance", parent_missing.TERMS))}

    # Require classifications for every companion, including those without a measured mass.
    measured = raw.groupby("host").classified.all()
    single = high[high.host.map(measured) & ~high.host.duplicated(keep=False)]
    cg, ordinary = single[single.cg == 1], single[single.cg == 0]
    counts = {name: dict(n=len(t), quenched_spirals=int((t.Q * (1 - t.E)).sum()))
              for name, t in (("cg", cg), ("ordinary", ordinary))}
    # Each control now represents a distinct host. Count targets with at least three eligible matches.
    x, z = (t[list(calipers)].to_numpy(float) / list(calipers.values()) for t in (cg, ordinary))
    eligible = (np.abs(x[:, None] - z) <= 1).all(axis=2)
    counts["matched"] = int((eligible.sum(axis=1) >= 3).sum())
    out["single_all_classified"] = counts
    return out


def compare(t, radial, distance):
    """Contrasts without (``radial``) and with the neighbour distance, for equal weight per satellite and per group."""
    t = t.assign(quenched_spiral=t.Q * (1 - t.E))
    sides = dict(low=t[t.mass < 10], high=t[t.mass >= 10])
    out = dict(hosts=_ordinary_hosts(sides["high"]), companions=_companions(sides["high"], distance))
    for weighting in ("satellites", "groups"):
        weights = {side: per_group(v) if weighting == "groups" else None for side, v in sides.items()}
        out[weighting] = {}
        for model, terms in (("radial", radial), ("distance", distance)):
            scores = {name: sm._diff(sides[side], y, terms + more, weights=weights[side])
                      for name, (side, y, more) in CONTRASTS.items()}
            scores["Q_change"] = halo._difference(scores["Q"], scores["low_Q"])
            out[weighting][model] = {name: halo._interval(score) for name, score in scores.items()}
    return out
