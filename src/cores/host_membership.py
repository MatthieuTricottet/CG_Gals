"""Appendix C. Other members of the Lim host, independent of the local isolation aperture."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from . import halo as H
from . import models as M
from .common import V_disp_gapper


def classify_hosts(main, extension):
    """Classify each CG before requiring masses, star formation rates or morphology."""
    cols = ["unit", "host", "sat", "Ntot", "Nelig", "z"]
    members = pd.concat([main[cols], extension[cols]], ignore_index=True)
    bgg = members[members.sat == 0].set_index("host", verify_integrity=True).copy()
    n = members.groupby("host").size().reindex(bgg.index)
    assert bgg.unit.is_unique and n.sum() == len(members)
    assert (n <= bgg.Nelig).all() and (bgg.Nelig <= bgg.Ntot).all()
    bgg["sigma"] = members.groupby("host")[["z"]].apply(V_disp_gapper)
    bgg["other_members"] = np.select(
        [n == bgg.Ntot, n == bgg.Nelig], ["none", "fainter_only"], default="eligible"
    )
    return bgg


def _residual(fit, mask, outcome):
    """Satellite-weighted difference from the smooth fit with one influence per host, in points."""
    a, design, influences = fit
    sub = a.loc[mask]
    p = sub["p" + outcome]
    residual = sub[outcome] - p
    mean = residual.mean()
    cg = (residual - mean).groupby(sub.host).sum() / len(sub)
    g = len(cg)
    if g < 2:
        raise M.Unestimable("A host-clustered interval requires at least two CG hosts")
    # Keep both the CG and ordinary hosts in a common order across subsets.
    cg = cg.reindex(a.host.unique(), fill_value=0).to_numpy() * np.sqrt(g / (g - 1))
    grad = (p * (1 - p)).to_numpy() @ design[mask.to_numpy()] / len(sub)
    return 100 * mean, 100 * np.r_[cg, -influences[outcome] @ grad]


def _difference(left, right):
    # The same ordinary-only fit predicts both subsets, even when their CG hosts are disjoint.
    return H._interval((left[0] - right[0], left[1] - right[1]))


def comparison(hosts, fit):
    """Count both outcomes on common targets and retain the shared reference covariance."""
    a = fit[0]
    kind = a.host.map(hosts.other_members)
    assert kind.notna().all() and a.objid.is_unique
    low = a.mass < 10
    rows = {}
    for key, group in hosts.groupby("other_members"):
        row = dict(hosts=len(group), median_z=group.z.median(), median_sigma=group.sigma.median())
        for label, mass in [("low", low), ("high", ~low)]:
            v = a[kind.eq(key) & mass]
            row[label] = dict(n=len(v), hosts=v.host.nunique(), Q=int(v.Q.sum()), E=int(v.E.sum()))
        rows[key] = row

    # Drop the entire intermediate category, including hosts with no low-mass satellites.
    keep = low & kind.ne("fainter_only")
    none = _residual(fit, low & kind.eq("none"), "Q")
    eligible = _residual(fit, low & kind.eq("eligible"), "Q")
    lower = dict(
        n=int(keep.sum()), quenched=int(a.Q[keep].sum()), expected=a.pQ[keep].sum(),
        combined=H._interval(_residual(fit, keep, "Q")),
        none=H._interval(none), eligible=H._interval(eligible),
        difference=_difference(eligible, none),
    )
    upper = {}
    for key, additional in [("any", kind.ne("none")), ("eligible", kind.eq("eligible"))]:
        with_other, without = ~low & additional, ~low & ~additional
        upper[key] = dict(n_with=int(with_other.sum()), n_without=int(without.sum()))
        for y in ("Q", "E"):
            upper[key][y] = _difference(
                _residual(fit, with_other, y), _residual(fit, without, y)
            )
    return dict(hosts=len(hosts), measured=a.host.nunique(), rows=rows, low=lower, high=upper)


def different_bgg(pc, registry):
    """Feasibility only, outside the two CG samples. Match within the host, without reuse."""
    groups = registry[registry.single & ~registry.aligned]
    sat = pc[pc.eligible & pc.rank_M.gt(1) & pc.r.gt(0)].dropna(subset=["mass", "Q", "E"])
    targets = low_targets = pairs = low_pairs = 0
    for row in groups.itertuples():
        v = sat[sat.host == row.host]
        a = v[v.hmcg.eq(row.cg) & v.objid.ne(row.bgg)]
        b = v[v.hmcg.isna()]  # No member of any HMCG can serve as a comparison.
        targets += len(a)
        low_targets += int((a.mass < 10).sum())
        if a.empty or b.empty:
            continue
        dm = np.subtract.outer(a.mass.to_numpy(), b.mass.to_numpy()) / H.CALIPERS["mass"]
        # The host r200 cancels in the ratio of the two scaled radii.
        dx = np.log10(np.divide.outer(a.r.to_numpy(), b.r.to_numpy())) / H.CALIPERS["log_x"]
        allowed = (np.abs(dm) <= 1) & (np.abs(dx) <= 1)
        # One forbidden edge costs more than all admissible edges combined.
        cost = np.where(allowed, np.hypot(dm, dx), 2 * len(a) + 1)
        i, j = linear_sum_assignment(cost)
        matched = a.iloc[i[allowed[i, j]]]
        pairs += len(matched)
        low_pairs += int((matched.mass < 10).sum())
    return dict(
        groups=len(groups), all_eligible=int(groups.all_eligible.sum()), targets=targets,
        low_targets=low_targets, pairs=pairs, low_pairs=low_pairs,
        mass_tolerance=H.CALIPERS["mass"], radius_tolerance=H.CALIPERS["log_x"],
    )
