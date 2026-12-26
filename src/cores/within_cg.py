"""Joint comparison of quenching and morphology with the smooth ordinary reference.

The two mass bins refer to the same set of CGs in the within-host analysis.
Predictions come from the same ordinary-only fit as the field figure.
"""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t as student

from . import models as M


def ordinary_prediction(x, z, controls, y):
    """CG predictions and ordinary host influences, with fixed spline knots."""
    obs = controls[y].to_numpy()
    beta = M.glm(x, obs, np.ones(len(x)))
    p = expit(x @ beta)
    inv = np.linalg.inv((x.T * (p * (1 - p))) @ x)
    score = pd.DataFrame(x * (obs - p)[:, None]).groupby(controls.host.to_numpy()).sum()
    n, h = len(obs), len(score)
    influence = score.to_numpy() @ inv.T * np.sqrt(h / (h - 1) * (n - 1) / (n - x.shape[1]))
    return expit(z @ beta), influence


def coexistence_reference(target, high_class="Q"):
    """Exact mean and variance of the count under random reassignment.

    Within one BGG luminosity range, permute Q among low-mass satellites and
    the chosen high-mass indicator (Q or Q and E together) among massive ones.
    This keeps each group's multiplicities and the two marginal counts fixed.
    For pairs of CGs account for sampling without replacement.
    """
    counts = target.groupby(["host", "upper"]).size().unstack()
    assert counts.notna().all().all()
    arms = [target.loc[~target.upper, "Q"], target.loc[target.upper, high_class]]
    misses = [int(arms[0].sum()), int((1 - arms[1]).sum())]

    def miss(k, m):
        return comb(misses[k], int(m)) / comb(len(arms[k]), int(m))

    sizes = list(zip(counts[False], counts[True]))
    mean = sum((1 - miss(0, l)) * (1 - miss(1, h)) for l, h in sizes)
    moment = mean
    for a, b in combinations(sizes, 2):
        together = 1.0
        for k in (0, 1):
            together *= 1 - miss(k, a[k]) - miss(k, b[k]) + miss(k, a[k] + b[k])
        moment += 2 * together
    return mean, moment - mean**2


def _contrasts(a, z, influences, paired):
    """Combine the two mass ranges and both outcomes before forming intervals."""
    by = a.groupby(["host", "upper"])
    n = a.host.nunique()
    if paired:
        assert by.ngroups == 2 * n
        weight = 1 / by.mass.transform("size") / n
    else:
        weight = 1 / a.groupby("upper").mass.transform("size")
    result = dict(hosts=n, low=int((~a.upper).sum()), high=int(a.upper.sum()))
    scores = {}
    for y in ("Q", "E"):
        pred = a["p" + y]
        delta = a[y] - pred
        # Centre within each mass range. Hosts and ordinary fit coefficients
        # are shared across the two ranges and outcomes.
        centred = delta - a.upper.map((delta * weight).groupby(a.upper).sum())
        for side, sign in (("low", ~a.upper), ("high", a.upper)):
            w = weight * sign
            cg = (w * centred).groupby(a.host).sum().to_numpy() * np.sqrt(n / (n - 1))
            grad = (w * pred * (1 - pred)).to_numpy() @ z[a.index]
            scores[y, side] = ((w * delta).sum(), np.r_[cg, -influences[y] @ grad])
        scores[y, "change"] = _subtract(scores[y, "high"], scores[y, "low"])
    for side in ("low", "high", "change"):
        scores["Q_minus_E", side] = _subtract(scores["Q", side], scores["E", side])
    for (y, side), (estimate, influence) in scores.items():
        half = student.ppf(0.975, n - 1) * np.linalg.norm(influence)
        result.setdefault(y, {})[side] = dict(
            estimate=100 * estimate, low=100 * (estimate - half), high=100 * (estimate + half)
        )
    return result


def _subtract(a, b):
    return a[0] - b[0], a[1] - b[1]


def _pooled_counts(main, extension):
    """Each host belongs to one luminosity range, so the two variances add."""
    return dict(
        coexist=main["coexist"] + extension["coexist"],
        expected=main["expected"] + extension["expected"],
        sd=np.sqrt(main["variance"] + extension["variance"]),
    )


def comparisons(targets, design, influences):
    """Return equal-host and satellite-weighted comparisons, plus audit rows."""
    a = targets.reset_index(drop=True).copy()
    a["upper"] = a.mass.ge(10)
    a["joint"] = a.Q * a.E
    a["mixed"] = a.groupby("host").upper.transform("nunique").eq(2)
    assert a.groupby("host").extra.nunique().max() == 1
    mixed = a[a.mixed]
    out = dict(
        satellites=_contrasts(a, design, influences, False),
        paired=_contrasts(mixed, design, influences, True),
    )
    for key, flag in [("main", 0), ("extension", 1)]:
        sub = mixed[mixed.extra == flag]
        row = _contrasts(sub, design, influences, True)
        active = sub.loc[~sub.upper & sub.Q.eq(0), "host"]
        row["joint"] = {}
        for high_class, counts in [("Q", row), ("joint", row["joint"])]:
            massive = sub.loc[sub.upper & sub[high_class].eq(1), "host"]
            counts["coexist"] = int(massive[massive.isin(active)].nunique())
            counts["expected"], counts["variance"] = coexistence_reference(sub, high_class)
        row["measured_hosts"] = a[a.extra == flag].host.nunique()
        out[key] = row
    out["paired"].update(_pooled_counts(out["main"], out["extension"]))
    out["paired"]["joint"] = _pooled_counts(out["main"]["joint"], out["extension"]["joint"])
    return out, a[["objid", "host", "extra", "mass", "upper", "mixed", "Q", "E", "pQ", "pE"]].sort_values(
        ["extra", "host", "mass"]
    )
