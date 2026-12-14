"""Comparison populations: ordinary-group cores and the other controls.

Cores are built around the BGG of a control host: the BGG and its N-1 nearest
eligible companions in projection (no skipped member).  Every host may offer
several configurations (one per N); at most one is retained per host.  The
retained set maximises the number of hosts under quotas that reproduce the
compact-group multiplicities within bins of mean pair separation, and, at that
maximum, minimises the 1-Wasserstein distance between the size distributions.
No galaxy property enters the selection.
"""

from __future__ import annotations

import json
from hashlib import sha256

import numpy as np
import pandas as pd
from astropy.coordinates import angular_separation
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from .common import COSMO, DATA, MULTIPLICITIES, SEED, SIZE_BINS, configuration_frame, size_bin

REFERENCE = DATA / "cores_reference_20261213.json"


# ---------------------------------------------------------------------------
# Compact groups and the control pool
# ---------------------------------------------------------------------------


def compact_groups(pc: pd.DataFrame, reg: pd.DataFrame) -> pd.DataFrame:
    """Galaxies of the 75 compact groups with configuration quantities (unit = HMCG id)."""

    final = reg[reg.final].set_index("cg")
    members = pc[pc.hmcg.isin(final.index)].copy()
    members["unit"] = members.hmcg.astype(int)
    cg = configuration_frame(members)
    assert cg.unit.nunique() == len(final) and cg.host.nunique() == len(final)
    assert (cg.groupby("unit").size() == final.n.loc[cg.unit.unique()].to_numpy()).all()
    assert cg.eligible.all() and (cg.rank_M.eq(1) == cg.rk.eq(1)).all()
    return cg


def non_split_groups(pc: pd.DataFrame, reg: pd.DataFrame) -> pd.DataFrame:
    """The 84 non-split compact groups in the volume, centred or not, eligible or not."""

    ns = reg[reg.single].set_index("cg")
    members = pc[pc.hmcg.isin(ns.index)].copy()
    members["unit"] = members.hmcg.astype(int)
    return configuration_frame(members)


def control_pool(pc: pd.DataFrame) -> pd.DataFrame:
    """Eligible members of the hosts sharing no galaxy with any of the 462 HMCG."""

    t = pc[pc.eligible & ~pc.touch_hmcg].sort_values(["host", "r", "objid"]).copy()
    t["rank_r"] = t.groupby("host").cumcount() + 1
    return t


def prefixes(pool: pd.DataFrame, nmin: int = 4) -> pd.DataFrame:
    """All BGG + nearest-companion configurations of each host with N >= nmin."""

    rows = []
    for host, q in pool.groupby("host"):
        ra, dec = np.deg2rad(q[["RA", "Dec"]].to_numpy(dtype=float).T)
        i, j = np.triu_indices(len(q), 1)
        ang = angular_separation(ra[i], dec[i], ra[j], dec[j])
        dist = COSMO.angular_diameter_distance(q.z.expanding().mean().to_numpy()).to_value("kpc")
        for n in range(max(nmin, 2), len(q) + 1):
            keep = j < n
            b = ang[keep] * dist[n - 1]
            rows.append(
                dict(
                    host=host,
                    n=n,
                    dm=b.mean(),
                    dmed=np.median(b),
                    rmax=b[: n - 1].max(),
                    Nelig=int(q.Nelig.iloc[0]),
                    Ntot=int(q.Ntot.iloc[0]),
                    halo=q.halo.iloc[0],
                    z1=q.z.iloc[0],
                    M1=q.M_r.iloc[0],
                )
            )
    return pd.DataFrame(rows)


def members_of(pool: pd.DataFrame, configs: pd.DataFrame, weights=None) -> pd.DataFrame:
    """Galaxies of the selected configurations (one per host), unit = host."""

    n = configs.set_index("host").n
    out = pool[pool.host.isin(n.index)].copy()
    out = out[out.rank_r <= out.host.map(n)]
    out["unit"] = out.host
    if weights is not None:
        out["weight"] = out.host.map(weights)
    return configuration_frame(out)


# ---------------------------------------------------------------------------
# Quota selection by integer linear programming
# ---------------------------------------------------------------------------


def allocate(freq: np.ndarray, m: int) -> np.ndarray:
    """Split m units in proportion to freq with the largest-remainder rule."""

    freq = np.asarray(freq, dtype=int)
    counts = m * freq // freq.sum()
    order = np.argsort(-(m * freq % freq.sum()), kind="stable")
    counts[order[: m - counts.sum()]] += 1
    return counts


class QuotaSelector:
    """Integer programme over candidate configurations, one per host at most.

    Modes: ``N`` balances multiplicity, ``T`` balances size bins, ``NT`` both
    margins separately, ``NTX`` multiplicity within each size bin (each cell
    within one unit of its share).
    """

    def __init__(self, candidates: pd.DataFrame, targets: pd.DataFrame, mode: str, bins=SIZE_BINS):
        self.mode = mode
        self.bins = tuple(bins)
        q = candidates[candidates.n <= max(MULTIPLICITIES)] if "N" in mode else candidates
        self.q = q.reset_index(drop=True)
        self.targets = targets
        self.n_freq = np.array([int((targets.n == n).sum()) for n in MULTIPLICITIES])
        nb = len(self.bins) + 1
        self.t_freq = np.bincount(size_bin(targets.dm, self.bins), minlength=nb)
        hosts = np.unique(self.q.host)
        hid = np.searchsorted(hosts, self.q.host)
        nq = len(self.q)
        blocks = [sparse.csr_matrix((np.ones(nq), (hid, np.arange(nq))), shape=(len(hosts), nq))]
        self.freqs = []
        if "N" in mode:
            blocks.append(sparse.csr_matrix((self.q.n.to_numpy()[None, :] == np.array(MULTIPLICITIES)[:, None]).astype(float)))
            self.freqs.append(self.n_freq)
        if "T" in mode:
            lab = size_bin(self.q.dm, self.bins)
            blocks.append(sparse.csr_matrix((lab[None, :] == np.arange(nb)[:, None]).astype(float)))
            self.freqs.append(self.t_freq)
        if mode == "NTX":
            k = len(MULTIPLICITIES)
            cell_q = k * size_bin(self.q.dm, self.bins) + self.q.n.to_numpy() - MULTIPLICITIES[0]
            cell_t = k * size_bin(targets.dm, self.bins) + targets.n.to_numpy() - MULTIPLICITIES[0]
            self.cells = np.bincount(cell_t, minlength=k * nb)
            blocks.append(sparse.csr_matrix((np.ones(nq), (cell_q, np.arange(nq))), shape=(len(self.cells), nq)))
        self.A = sparse.vstack(blocks, format="csc")
        self.n_hosts = len(hosts)

    def _bounds(self, m: int):
        b = np.concatenate([allocate(f, m) for f in self.freqs]) if self.freqs else np.array([])
        lo = np.r_[np.zeros(self.n_hosts), b]
        hi = np.r_[np.ones(self.n_hosts), b]
        if self.mode == "NTX":
            total = len(self.targets)
            lo = np.r_[lo, self.cells * m // total]
            hi = np.r_[hi, (self.cells * m + total - 1) // total]
        return lo, hi

    def feasible_quick(self, m: int, exact: bool = False) -> bool:
        total = len(self.targets)
        if exact and (("N" in self.mode and np.any((self.n_freq * m) % total)) or ("T" in self.mode and np.any((self.t_freq * m) % total))):
            return False
        if "N" in self.mode and (allocate(self.n_freq, m) > np.bincount(self.q.n - 4, minlength=3)[:3]).any():
            return False
        if "T" in self.mode:
            want = allocate(self.t_freq, m)
            if any(want[: i + 1].sum() > self.q.loc[self.q.dm < x, "host"].nunique() for i, x in enumerate(self.bins)):
                return False
        return True

    def solve(self, m: int, cost=None, wasserstein: bool = False):
        """Indices (in self.q) of a feasible selection of m hosts, or None."""

        lo, hi = self._bounds(m)
        nq = len(self.q)
        cost = np.zeros(nq) if cost is None else np.asarray(cost, dtype=float)
        if wasserstein:
            # Integrated absolute difference of the two empirical CDFs, written
            # with two non-negative slack variables per support point.
            xx = np.unique(np.r_[self.targets.dm, self.q.dm])
            k = len(xx)
            delta = np.diff(xx, append=xx[-1])
            ag = np.searchsorted(xx, self.targets.dm)
            ac = np.searchsorted(xx, self.q.dm)
            qq = sparse.csr_matrix((np.ones(nq), (ac, np.arange(nq))), shape=(k, nq))
            dd = sparse.diags([np.ones(k), -np.ones(k - 1)], [0, -1])
            big = sparse.bmat([[self.A, None, None], [qq, -dd, dd]], format="csc")
            base = np.bincount(ag, minlength=k) * m / len(self.targets)
            sol = milp(
                np.r_[cost, delta, delta],
                integrality=np.r_[np.ones(nq), np.zeros(2 * k)],
                bounds=Bounds(0, np.r_[np.ones(nq), np.full(2 * k, m)]),
                constraints=LinearConstraint(big, np.r_[lo, base], np.r_[hi, base]),
                options=dict(mip_rel_gap=1e-8),
            )
        else:
            sol = milp(
                cost,
                integrality=1,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(self.A, lo, hi),
                options=dict(mip_rel_gap=0.0),
            )
        if sol.status == 2:
            return None
        assert sol.success, sol.message
        sel = np.flatnonzero(sol.x[:nq] > 0.5)
        v = self.q.iloc[sel]
        assert v.host.is_unique and len(v) == m
        if wasserstein:
            assert np.isclose(sol.fun / m, wasserstein_distance(v.dm, self.targets.dm), rtol=1e-5)
        return sel

    def maximum(self, exact: bool = False) -> int:
        for m in range(self.q.host.nunique(), 0, -1):
            if self.feasible_quick(m, exact) and self.solve(m) is not None:
                return m
        return 0

    def select(self, m: int | None = None) -> pd.DataFrame:
        m = self.maximum() if m is None else m
        return self.q.iloc[self.solve(m, wasserstein=True)].copy()


def geometry_targets(cg: pd.DataFrame) -> pd.DataFrame:
    """One row per compact group: N, mean separation, radius."""

    return cg.groupby("unit").agg(host=("host", "first"), n=("n", "first"), dm=("dm", "first"), rmax=("rmax", "first"), dmed=("dmed", "first"), Nelig=("Nelig", "first"), Ntot=("Ntot", "first"), halo=("halo", "first")).reset_index()


def describe_selection(v: pd.DataFrame, targets: pd.DataFrame) -> dict:
    lab = size_bin(v.dm)
    return dict(
        hosts=int(len(v)),
        satellites=int((v.n - 1).sum()),
        by_n={str(n): int((v.n == n).sum()) for n in sorted(v.n.unique())},
        by_bin=[int(x) for x in np.bincount(lab, minlength=len(SIZE_BINS) + 1)],
        median_size=float(v.dm.median()),
        w1=float(wasserstein_distance(v.dm, targets.dm)),
        median_rmax=float(v.rmax.median()),
        median_Nelig=float(v.Nelig.median()),
        median_Ntot=float(v.Ntot.median()),
        median_halo=float(v.halo.median()),
        whole_groups=int((v.n == v.Nelig).sum()),
    )


def cell_table(v: pd.DataFrame) -> list[list[int]]:
    """Counts by size bin (rows) and multiplicity (columns 4, 5, 6)."""

    lab = size_bin(v.dm)
    return [[int(((lab == b) & (v.n == n)).sum()) for n in MULTIPLICITIES] for b in range(len(SIZE_BINS) + 1)]


def fingerprint(cg: pd.DataFrame, cores: pd.DataFrame) -> str:
    lines = sorted(f"{case},{x.host},{x.objid}" for case, df in [("CG", cg), ("NTX_138", cores)] for x in df.itertuples())
    return sha256("\n".join(lines).encode()).hexdigest()


def reference_selection():
    return json.loads(REFERENCE.read_text())


def random_allocation(pool: pd.DataFrame, quotas: dict, rng) -> pd.DataFrame:
    """Random multiplicities for every pool host under fixed quotas (free size)."""

    hosts = pool.groupby("host").Nelig.first()
    left = hosts.copy()
    assigned = {}
    for n in sorted(quotas, reverse=True):
        if n == min(quotas):
            continue
        cand = left[left >= n].index.to_numpy()
        take = rng.choice(cand, size=quotas[n], replace=False)
        assigned.update({h: n for h in take})
        left = left.drop(take)
    assigned.update({h: min(quotas) for h in left.index})
    return pd.DataFrame({"host": list(assigned), "n": list(assigned.values())})


# ---------------------------------------------------------------------------
# Matching whole groups with configurations of other hosts
# ---------------------------------------------------------------------------


def pair_configurations(a: pd.DataFrame, b: pd.DataFrame, caliper: float = 0.08, extras: dict | None = None) -> pd.DataFrame:
    """Find a maximum set of pairs with distinct hosts on both sides.

    Same N, |log size difference| within the caliper (and optional extra
    calipers), each host used once, total standardised distance minimised.
    A zero extra caliper requires equality without adding a distance term.
    """

    extras = extras or {}
    cols = {"ldm": caliper, **{c: v for c, v in extras.items() if v != 0}}
    a = a.reset_index(drop=True).assign(ldm=lambda x: np.log10(x.dm))
    b = b.reset_index(drop=True).assign(ldm=lambda x: np.log10(x.dm))
    na = a[list(cols)].to_numpy() / np.array(list(cols.values()))
    nb = b[list(cols)].to_numpy() / np.array(list(cols.values()))
    cost = cdist(na, nb)
    ok = (cdist(na, nb, metric="chebyshev") <= 1 + 1e-8) & (a.n.to_numpy()[:, None] == b.n.to_numpy()[None, :])
    for col, tolerance in extras.items():
        if tolerance == 0:
            ok &= a[col].to_numpy()[:, None] == b[col].to_numpy()[None, :]
    hosts = np.unique(b.host.to_numpy())
    H = np.searchsorted(hosts, b.host.to_numpy())
    d = np.full((len(a), len(hosts)), 1e6)
    idx = np.full(d.shape, -1, dtype=int)
    for i, j in zip(*ok.nonzero()):
        if d[i, H[j]] > cost[i, j]:
            d[i, H[j]] = cost[i, j]
            idx[i, H[j]] = j
    i, j = linear_sum_assignment(np.c_[d, np.full((len(a), len(a)), 1e3)])
    keep = j < len(hosts)
    i, j = i[keep], j[keep]
    left, right = a.iloc[i], b.iloc[idx[i, j]]
    assert left.host.is_unique and right.host.is_unique
    return pd.DataFrame(dict(whole=left.host.to_numpy(), partial=right.host.to_numpy(), n=left.n.to_numpy(), dm_whole=left.dm.to_numpy(), dm_partial=right.dm.to_numpy()))


def default_rng():
    return np.random.default_rng(SEED)
