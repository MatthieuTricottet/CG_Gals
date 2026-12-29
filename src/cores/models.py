"""Standardised contrasts with host-clustered errors and common host bootstraps.

The main estimand is the difference, in percentage points for binary
outcomes, between the predicted outcome of the compact-group galaxies and the
prediction for the same galaxies had they been in the comparison population,
averaged over the observed covariates of the compact-group galaxies
(compact group minus comparison).  Logistic or linear models contain an
indicator of compact-group membership and common slopes for standardised
covariates.  Standard errors are clustered on the physical Lim host and
propagated with the delta method.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

from .common import SEED

Z95 = 1.959963984540054
BINARY = {"E", "DS", "ell", "s0", "sersic", "Q", "ha", "agn", "agn_strong", "missE", "missQ", "close"}


class Unestimable(ValueError):
    """Raised when a model is singular, separated or lacks support."""


def _newton(X, y, w, b, max_iter, damped=False):
    """Maximise a weighted logistic likelihood, or return None without convergence.

    With ``damped``, a step that lowers the likelihood is halved until it no longer does.
    """

    def likelihood(b):
        eta = X @ b
        return w @ (y * eta - np.logaddexp(0, eta))

    for _ in range(max_iter):
        p = expit(X @ b)
        try:
            step = np.linalg.solve(X.T @ ((w * p * (1 - p))[:, None] * X), X.T @ (w * (y - p)))
        except np.linalg.LinAlgError:
            return None
        while damped and np.max(np.abs(step)) > 1e-8 and not likelihood(b + step) >= likelihood(b):
            step = step / 2
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            return b
    return None


def glm(X, y, w, binary=True, b=None, max_iter=60):
    """Weighted logistic (Newton) or least-squares fit."""

    if not binary:
        return np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
    start = np.zeros(X.shape[1]) if b is None else b
    b = _newton(X, y, w, start, max_iter)
    if b is None:
        # A galaxy with a large weight and an extreme mass can make the plain iteration oscillate.
        b = _newton(X, y, w, start, max_iter, damped=True)
    if b is None:
        raise Unestimable("non-convergence")
    if np.max(np.abs(b)) > 25:
        raise Unestimable("separation")
    return b


def robust_cov(X, y, w, b, clusters, binary, *, offset=0.0):
    """Cluster-robust sandwich covariance with the usual small-sample factor."""

    eta = X @ b + offset
    p = expit(eta) if binary else eta
    bread = np.linalg.inv(X.T @ (((w * p * (1 - p)) if binary else w)[:, None] * X))
    scores = (w * (y - p))[:, None] * X
    labels, k = np.unique(clusters, return_inverse=True)
    meat = np.zeros((len(labels), X.shape[1]))
    np.add.at(meat, k, scores)
    g, (n, d) = len(labels), X.shape
    return (bread @ meat.T @ meat @ bread) * g / (g - 1) * (n - 1) / (n - d)


def panel(a: pd.DataFrame, b: pd.DataFrame, pop: str = "sat") -> pd.DataFrame:
    """Stack compact-group (cg = 1) and comparison (cg = 0) galaxies."""

    if set(a.objid) & set(b.objid):
        raise ValueError("the two populations share galaxies")
    u = pd.concat([a.assign(cg=1.0), b.assign(cg=0.0)], ignore_index=True)
    if pop == "sat":
        u = u[u.sat == 1]
    elif pop == "BGG":
        u = u[u.sat == 0]
    return u.reset_index(drop=True)


class Design:
    """Model frame, standardised design matrix and the CG reference rows."""

    def __init__(self, u, y, cols, weights=None, slope=None, target=None):
        cols = list(dict.fromkeys(cols))
        if u.sat.nunique() > 1 and "sat" not in cols:
            cols.append("sat")
        need = [y, *cols] + ([slope] if slope else [])
        v = u.dropna(subset=need).reset_index(drop=True)
        if v.cg.nunique() < 2:
            raise Unestimable("one arm empty")
        mat = v[cols].to_numpy(dtype=float)
        mu, sd = mat.mean(0), mat.std(0)
        if np.any(sd == 0):
            raise Unestimable("constant covariate")
        self.v, self.y, self.cols, self.slope = v, y, cols, slope
        self.binary = y in BINARY
        self.mu, self.sd = mu, sd
        self.X = self.matrix(v, v.cg.to_numpy())
        ref = v[v.cg == 1] if target is None else v[(v.cg == 1) & v.objid.isin(target)]
        if len(ref) == 0:
            raise Unestimable("no reference rows")
        self.ref = ref
        self.A = self.matrix(ref, 1.0)
        self.C = self.matrix(ref, 0.0)
        if weights is None:
            self.w = np.ones(len(v))
            rw = np.ones(len(ref))
        elif weights == "host":
            self.w = 1.0 / v.groupby(["cg", "host"]).host.transform("size").to_numpy()
            rw = 1.0 / ref.groupby("host").host.transform("size").to_numpy()
        else:
            self.w = v[weights].to_numpy(dtype=float)
            rw = ref[weights].to_numpy(dtype=float)
        self.rw = rw / rw.sum()
        self.yv = v[y].to_numpy(dtype=float)
        self.hosts = v.host.to_numpy()

    def matrix(self, df, arm):
        Z = np.column_stack(
            [np.ones(len(df)), np.broadcast_to(arm, len(df)), (df[self.cols].to_numpy(dtype=float) - self.mu) / self.sd]
        )
        if self.slope:
            Z = np.column_stack([Z, df[self.slope].to_numpy(dtype=float) * arm])
        return Z

    def contrast(self, b):
        return self._contrast(b, self.A, self.C)

    def _contrast(self, b, A, C):
        if self.binary:
            p1, p0 = expit(A @ b), expit(C @ b)
            d = 100 * self.rw @ (p1 - p0)
            grad = 100 * ((self.rw * p1 * (1 - p1)) @ A - (self.rw * p0 * (1 - p0)) @ C)
            return d, grad
        return self.rw @ ((A - C) @ b), self.rw @ (A - C)

    def mass_curve(self, b, cov, grid):
        """Pointwise CG minus core contrasts at a common CG covariate mix."""
        curve = []
        for m in grid:
            ref = self.ref.assign(mass=m, mass_offset=m - 10.0, m2=(m - 10.5) ** 2)
            est, grad = self._contrast(b, self.matrix(ref, 1.0), self.matrix(ref, 0.0))
            half = Z95 * np.sqrt(grad @ cov @ grad)
            curve.append(dict(mass=m, estimate=est, low=est - half, high=est + half))
        return curve


def mass_interaction(u, y, cols, grid=None, split=None):
    """CG x log stellar mass, per dex on the linear predictor scale."""
    d = Design(u.assign(mass_offset=u.mass - 10.0), y, cols, slope="mass_offset")
    b = glm(d.X, d.yv, d.w, d.binary)
    cov = robust_cov(d.X, d.yv, d.w, b, d.hosts, d.binary)
    se = float(np.sqrt(cov[-1, -1]))
    out = dict(outcome=y, covariates=d.cols, binary=d.binary, n_cg=len(d.ref),
               n_ctrl=len(d.v) - len(d.ref), beta=float(b[-1]), se=se,
               beta_low=float(b[-1] - Z95 * se), beta_high=float(b[-1] + Z95 * se),
               p=float(2 * norm.sf(abs(b[-1] / se))))
    if grid is not None:
        out["curve"] = d.mass_curve(b, cov, grid)
    if split is not None:
        m = d.ref.mass.to_numpy()
        parts = {}
        for label, mask in [("low", m < split), ("high", m >= split)]:
            A, C = d.A[mask], d.C[mask]
            rw = d.rw[mask] / d.rw[mask].sum()
            if d.binary:
                p1, p0 = expit(A @ b), expit(C @ b)
                est = float(100 * rw @ (p1 - p0))
                grad = 100 * ((rw * p1 * (1 - p1)) @ A - (rw * p0 * (1 - p0)) @ C)
            else:
                est = float(rw @ ((A - C) @ b))
                grad = rw @ (A - C)
            parts[label] = (est, grad)
        parts["change"] = (parts["high"][0] - parts["low"][0], parts["high"][1] - parts["low"][1])
        for label, (est, grad) in parts.items():
            s = float(np.sqrt(grad @ cov @ grad))
            out[label] = dict(estimate=est, low=est - Z95 * s, high=est + Z95 * s, se=s)
    return out


def fit(u, y="E", cols=("mass", "z", "logL", "sigma"), weights=None, slope=None, target=None, min_arm=20, **meta):
    """Adjusted contrast of y between compact groups and the comparison."""

    d = Design(u, y, cols, weights, slope, target)
    a, t = d.v[d.v.cg == 1], d.v[d.v.cg == 0]
    if min(len(a), len(t)) < min_arm:
        raise Unestimable("too few galaxies")
    b = glm(d.X, d.yv, d.w, d.binary)
    cov = robust_cov(d.X, d.yv, d.w, b, d.hosts, d.binary)
    est, grad = d.contrast(b)
    se = float(np.sqrt(grad @ cov @ grad))
    if not np.isfinite(se) or se < 1e-8:
        raise Unestimable("degenerate variance")
    se_b = np.sqrt(cov[1, 1])
    mult = 100.0 if d.binary else 1.0
    row = dict(
        **meta,
        outcome=y,
        covariates="+".join(d.cols),
        n_cg=int(len(a)),
        n_ctrl=int(len(t)),
        hosts_cg=int(a.host.nunique()),
        hosts_ctrl=int(t.host.nunique()),
        n_ref=int(len(d.ref)),
        raw_cg=float(mult * a[y].mean()),
        raw_ctrl=float(mult * t[y].mean()),
        raw=float(mult * (a[y].mean() - t[y].mean())),
        estimate=float(est),
        low=float(est - Z95 * se),
        high=float(est + Z95 * se),
        se=se,
        p=float(2 * norm.sf(abs(b[1] / se_b))),
    )
    if d.binary:
        row.update(
            pos_cg=int(a[y].sum()),
            pos_ctrl=int(t[y].sum()),
            odds_ratio=float(np.exp(b[1])),
            or_low=float(np.exp(b[1] - Z95 * se_b)),
            or_high=float(np.exp(b[1] + Z95 * se_b)),
        )
    if slope:
        row["p_interaction"] = float(2 * norm.sf(abs(b[-1] / np.sqrt(cov[-1, -1]))))
    return row


def try_fit(*args, **kwargs):
    try:
        return fit(*args, **kwargs)
    except (Unestimable, np.linalg.LinAlgError) as err:
        return dict(**kwargs.get("meta", {}), status=f"unestimable: {err}")


class CommonBootstrap:
    """Multinomial host weights shared by every model, so differences between
    models are resampled on the same physical hosts."""

    def __init__(self, hosts, n_draws=3999, seed=SEED):
        self.ids = np.sort(np.unique(hosts))
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(len(self.ids), np.ones(len(self.ids)) / len(self.ids), size=n_draws).astype("int16")
        self.n = n_draws

    def draws(self, u, y="E", cols=("mass", "z", "logL", "sigma"), slope=None, weights=None):
        """Point estimate followed by the bootstrap estimates (CG reference fixed)."""

        d = Design(u, y, cols, weights, slope)
        h = np.searchsorted(self.ids, d.hosts)
        assert np.array_equal(self.ids[h], d.hosts)
        b0 = glm(d.X, d.yv, d.w, d.binary)
        out = np.empty(self.n + 1)
        out[0] = d.contrast(b0)[0]
        for k, wr in enumerate(self.W, start=1):
            try:
                b = glm(d.X, d.yv, d.w * wr[h], d.binary, b=b0)
                out[k] = d.contrast(b)[0]
            except (Unestimable, np.linalg.LinAlgError):
                out[k] = np.nan
        return out

    @staticmethod
    def summary(x):
        x0, xs = x[0], x[1:][np.isfinite(x[1:])]
        lo, hi = np.quantile(xs, [0.025, 0.975])
        k = len(xs)
        p = min(1.0, 2 * (min((xs >= 0).sum(), (xs <= 0).sum()) + 1) / (k + 1))
        return dict(estimate=float(x0), low=float(lo), high=float(hi), p_cross=float(p), draws=int(k))


# ---------------------------------------------------------------------------
# Four-population (isolation) contrasts
# ---------------------------------------------------------------------------

ARMS = ["cg_whole", "cg_other", "rg_whole", "cores"]
LABELS = ["cg_whole_minus_other", "rg_whole_minus_cores", "interaction", "cg_whole_minus_rg", "cg_other_minus_cores"]
CONTRASTS = np.array([[1, -1, 0, 0], [0, 0, 1, -1], [1, -1, -1, 1], [1, 0, -1, 0], [0, 1, 0, -1]], float)


def measured(v, y="E"):
    return v[(v.sat == 1)].dropna(subset=["mass", y])


def four_arm_bootstrap(u, y="E", n_draws=9999, seed=SEED):
    """Raw satellite fractions per arm, hosts resampled separately in each arm."""

    rng = np.random.default_rng(seed)
    v = measured(u, y)
    ratio, per_group = [], []
    for arm in range(4):
        z = v[v.arm == arm].groupby("host")[y].agg(["sum", "count"])
        W = np.vstack([np.ones(len(z)), rng.multinomial(len(z), np.ones(len(z)) / len(z), size=n_draws)])
        xy = W @ z.to_numpy(dtype=float)
        ratio.append(xy[:, 0] / xy[:, 1])
        per_group.append(W @ (z["sum"] / z["count"]).to_numpy() / len(z))
    out = {}
    for kind, sets in [("satellites", ratio), ("group_mean", per_group)]:
        vals = 100 * np.stack(sets, axis=1)
        con = vals @ CONTRASTS.T
        out[kind] = {
            "fractions": {ARMS[i]: float(vals[0, i]) for i in range(4)},
            "fraction_ci": {ARMS[i]: [float(x) for x in np.quantile(vals[1:, i], [0.025, 0.975])] for i in range(4)},
            "contrasts": {
                LABELS[j]: dict(estimate=float(con[0, j]), low=float(np.quantile(con[1:, j], 0.025)), high=float(np.quantile(con[1:, j], 0.975)))
                for j in range(len(LABELS))
            },
        }
    return out


def four_arm_adjusted(u, cols, y="E", *, arms=ARMS, labels=LABELS, contrasts=CONTRASTS, reference=(0, 1)):
    """Logistic model with one intercept per arm and common slopes; predictions
    averaged over the compact-group satellites; delta-method intervals."""

    w = measured(u, y).dropna(subset=cols)
    mat = w[cols].to_numpy(dtype=float)
    mat = (mat - mat.mean(0)) / mat.std(0)
    arm = w.arm.to_numpy()
    Z = np.column_stack([np.eye(4)[arm], mat])
    ref = mat[np.isin(arm, reference)]
    if not len(ref) or set(arm) != set(range(4)):
        raise Unestimable("incomplete four-population comparison")
    yy = w[y].to_numpy(dtype=float)
    ones = np.ones(len(w))
    b = glm(Z, yy, ones)
    cov = robust_cov(Z, yy, ones, b, w.host.to_numpy(), True)
    est, jac = [], []
    for k in range(4):
        pred = np.column_stack([np.broadcast_to(np.eye(4)[k], (len(ref), 4)), ref])
        f = expit(pred @ b)
        est.append(f.mean())
        jac.append((f * (1 - f)) @ pred / len(pred))
    d = 100 * contrasts @ np.array(est)
    D = 100 * contrasts @ np.array(jac)
    err = np.sqrt(np.diag(D @ cov @ D.T))
    return {
        "covariates": "+".join(cols),
        "fractions": {arms[i]: float(100 * est[i]) for i in range(4)},
        "contrasts": {
            labels[j]: dict(estimate=float(d[j]), low=float(d[j] - Z95 * err[j]), high=float(d[j] + Z95 * err[j]), p=float(2 * norm.sf(abs(d[j] / err[j]))))
            for j in range(len(labels))
        },
    }


def paired_fraction_difference(left, right, pairs, y="E", n_draws=9999, seed=SEED):
    """Pooled satellite fraction difference over matched configuration pairs."""

    rng = np.random.default_rng(seed)
    ta = measured(left, y).groupby("host")[y].agg(["sum", "count"]).reindex(pairs.whole).to_numpy(dtype=float)
    tb = measured(right, y).groupby("host")[y].agg(["sum", "count"]).reindex(pairs.partial).to_numpy(dtype=float)
    keep = np.isfinite(ta[:, 0]) & np.isfinite(tb[:, 0])
    ta, tb = ta[keep], tb[keep]
    W = np.vstack([np.ones(len(ta)), rng.multinomial(len(ta), np.ones(len(ta)) / len(ta), size=n_draws)])
    fa, fb = (W @ ta[:, 0]) / (W @ ta[:, 1]), (W @ tb[:, 0]) / (W @ tb[:, 1])
    diff = 100 * (fa - fb)
    return dict(
        pairs=int(keep.sum()),
        n_whole=int(ta[:, 1].sum()),
        n_partial=int(tb[:, 1].sum()),
        pos_whole=int(ta[:, 0].sum()),
        pos_partial=int(tb[:, 0].sum()),
        whole=float(100 * fa[0]),
        partial=float(100 * fb[0]),
        estimate=float(diff[0]),
        low=float(np.quantile(diff[1:], 0.025)),
        high=float(np.quantile(diff[1:], 0.975)),
    ), diff
