"""Paper II satellite comparisons in projected host coordinates.

Two different questions use the same complete cases. Compare each CG satellite
at its own position, or compare the full CG population with each ordinary
mass/radius cell after standardising stellar mass and BGG redshift only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.spatial import cKDTree
from scipy.stats import norm

from . import models as M
from .common import DATA, projected_kpc

LOG_HALO_EDGES = (13., 13.4)
CG_RADIAL_EDGES = (0.15, 0.30, 0.50)
RADIUS_EDGES = {"scaled": (.2, .4, .8), "kpc": (100., 200., 400.)}
MASS_Z = ["mass", "m2", "zbg"]
HALO = MASS_Z + ["halo"]
SCALED = HALO + ["log_x", "bend_x", "cross_x"]
PHYSICAL = HALO + ["log_r", "bend_r", "cross_r"]
NO_HALO_KPC = MASS_Z + ["log_r", "bend_r"]
HOST_MASS_KPC = MASS_Z + ["logMstar_host", "log_r", "bend_r"]
CALIPERS = {"mass": .18, "zbg": .008, "halo": .25, "log_x": .20}
DRAWS = 3999


def satellites(P):
    ordinary = P.pool[P.pool.rank_M > 1].assign(sat=1.)
    t = M.panel(P.cg, ordinary)
    assert t.objid.is_unique and t.groupby("host").cg.nunique().max() == 1
    assert (t.r > 0).all() and (t.r200 > 0).all()
    t["zbg"] = t.host.map(P.pc[P.pc.rank_M == 1].set_index("host").z)
    mstar_host = (
        P.pc[P.pc.eligible].dropna(subset=["mass"]).groupby("host").mass
        .apply(lambda s: np.log10(np.sum(10.0 ** s)))
    )
    t["logMstar_host"] = t.host.map(mstar_host[mstar_host.index > 0])  # see stellar_mass._catalogues
    t["scaled"] = t.r / t.r200
    centres = pd.read_csv(DATA / "SDSS(L) group.dat", sep=r"\s+", skiprows=11, header=None,
                          usecols=[0, 2, 3], names=["host", "ra", "dec"]).set_index("host")
    centres = pd.concat([centres, *getattr(P, "centres", [])])
    offset = projected_kpc(t.RA, t.Dec, t.host.map(centres.ra), t.host.map(centres.dec),
                           t.Yang_z_CMB_group)
    for key, radius, pivot in [("x", t.scaled, -.5), ("r", t.r, 2.2), ("c", offset / t.r200, -.5)]:
        t["log_" + key] = np.log10(radius)
        t["bend_" + key] = (t["log_" + key] - pivot).clip(lower=0)
        t["cross_" + key] = (t.halo - 13.2) * (t["log_" + key] - pivot)
    t["mass_radius"] = (t.mass - 10) * t.log_x
    t["mass_halo"] = (t.mass - 10) * (t.halo - 13.2)
    return t


def _predictions(t, y, cols, codes, *, full_reference=False, weights=None):
    """Standardised percentages and host influence vectors, fixed reference rows.

    The ordinary sandwich marginal variances agree with models.fit. Retain
    individual host contributions to take paired differences across outcomes
    and mass bins, even when only some hosts contribute to both fits.
    Satellites count once unless ``weights`` says otherwise, in the fit and in the reference rows.
    """
    codes = np.asarray(codes, dtype=int)
    k = codes.max() + 1
    if not np.array_equal(np.unique(codes), np.arange(k)):
        raise M.Unestimable("Empty halo cell")
    x = t[cols].to_numpy(float)
    x = (x - x.mean(0)) / x.std(0)
    design = np.column_stack([np.eye(k)[codes], x])
    obs = t[y].to_numpy(float)
    w = np.ones(len(t)) if weights is None else np.asarray(weights, dtype=float)
    beta = M.glm(design, obs, w)
    p = expit(design @ beta)
    bread = np.linalg.inv((design.T * (w * p * (1 - p))) @ design)
    scores = pd.DataFrame(design * (w * (obs - p))[:, None]).groupby(t.host.values).sum()
    n, h = len(t), len(scores)
    influence = scores.to_numpy() @ bread.T * np.sqrt(h / (h - 1) * (n - 1) / (n - design.shape[1]))
    # For isolation within ordinary groups, standardise to all quartets.
    keep = np.full(len(t), True) if full_reference else codes == 0
    ref, share = x[keep], w[keep] / w[keep].mean()
    predictions = []
    for j in range(k):
        a = np.column_stack([np.tile(np.eye(k)[j], (len(ref), 1)), ref])
        pred = expit(a @ beta)
        grad = 100 * (share * pred * (1 - pred)) @ a / len(ref)
        predictions.append((100 * (share * pred).mean(), pd.Series(influence @ grad, index=scores.index)))
    return predictions


def _difference(a, b):
    return a[0] - b[0], a[1].subtract(b[1], fill_value=0)


def _interval(pair):
    d, scores = pair
    se = np.linalg.norm(scores)
    return dict(estimate=d, low=d - M.Z95 * se, high=d + M.Z95 * se, p=2 * norm.sf(abs(d / se)))


def _cells(t, radius, edges):
    """Standardise each ordinary cell to all CG satellites in this stellar-mass bin."""
    values = t.scaled if radius == "scaled" else t.r
    cells = np.digitize(t.halo, LOG_HALO_EDGES) * (len(edges) + 1) + np.digitize(values, edges)
    codes = np.where(t.cg == 1, 0, cells + 1)
    predictions = {y: _predictions(t, y, MASS_Z, codes) for y in ("E", "Q")}
    reference = t[t.cg == 1]
    rows = []
    for cell in range((len(edges) + 1) * (len(LOG_HALO_EDGES) + 1)):
        ordinary = t[codes == cell + 1]
        inside = reference.mass.between(ordinary.mass.min(), ordinary.mass.max()) & reference.zbg.between(
            ordinary.zbg.min(), ordinary.zbg.max())
        row = dict(radius=radius, halo_bin=cell // (len(edges) + 1), radius_bin=cell % (len(edges) + 1),
                   n=len(ordinary), hosts=ordinary.host.nunique(), cg_inside=int(((cells == cell) & (t.cg == 1)).sum()),
                   overlap=inside.mean())
        for y, pred in predictions.items():
            row[y] = dict(cg=pred[0][0], ordinary=pred[cell + 1][0], **_interval(_difference(pred[0], pred[cell + 1])))
        rows.append(row)
    # Distinct conditional check with a common CG coefficient in occupied cells.
    keep = np.isin(cells, np.intersect1d(cells[t.cg == 1], cells[t.cg == 0]))
    u = t[keep]
    indicators = pd.get_dummies(cells[keep], prefix="cell", drop_first=True, dtype=float)
    indicators.index = u.index
    u = u.join(indicators)
    same = {y: M.fit(u, y, MASS_Z + list(indicators.columns)) for y in ("E", "Q")}
    return rows, same, predictions["Q"]


def _cell_quenching_rise(low, high):
    """Compare the two mass ranges, pairing contributions from shared hosts."""
    # In both fits the CG reference comes first, then cells in halo/radius order.
    cg, *ordinary = [_difference(h, l) for h, l in zip(high, low, strict=True)]
    intervals = [_interval(_difference(cg, cell)) for cell in ordinary]
    excluded = [i for i, ci in enumerate(intervals) if not (ci["low"] <= 0 <= ci["high"])]
    return dict(cg=cg[0], ordinary=[cell[0] for cell in ordinary],
                n_including_zero=sum(ci["low"] <= 0 <= ci["high"] for ci in intervals),
                excluded_cells=excluded,
                excluded_by_radius=[sum(1 for i in excluded if i % 4 == r) for r in range(4)])


def _match_indices(a, b, *, calipers=CALIPERS):
    """Target and control positions meeting all calipers in at least three hosts."""
    x, z = [frame[list(calipers)].to_numpy(float) / list(calipers.values()) for frame in (a, b)]
    candidates = cKDTree(z).query_ball_point(x, 1, p=np.inf)
    targets, sets = [], []
    hosts = b.host.to_numpy()
    for i, ids in enumerate(candidates):
        chosen = {}
        for j in sorted(ids, key=lambda j: np.sum((x[i] - z[j]) ** 2)):
            chosen.setdefault(hosts[j], j)
            if len(chosen) == 10:
                break
        if len(chosen) >= 3:
            sets.append(list(chosen.values()))
            targets.append(i)
    return targets, sets


def _matching(t, *, calipers=CALIPERS):
    """Equal weight per target. Neighbours may be reused across targets."""
    a, b = t[t.cg == 1], t[t.cg == 0]
    targets, sets = _match_indices(a, b, calipers=calipers)
    a, b = a.iloc[targets], b.iloc[np.concatenate(sets)]
    sizes = np.array(list(map(len, sets)))
    idx = np.repeat(np.arange(len(a)), sizes)
    start = np.r_[0, sizes.cumsum()[:-1]]
    cols = ["E", "Q", *calipers]
    target, ctrl = a[cols].to_numpy(), b[cols].to_numpy()
    delta = (target - np.add.reduceat(ctrl, start, axis=0) / sizes[:, None]).mean(0)
    ha, ia = np.unique(a.host, return_inverse=True)
    hb, ib = np.unique(b.host, return_inverse=True)
    rng = np.random.default_rng(20261215)
    boot = []
    for offset in range(0, DRAWS, 100):
        n = min(DRAWS - offset, 100)
        wa = rng.exponential(size=(n, len(ha)))[:, ia]
        wb = rng.exponential(size=(n, len(hb)))[:, ib]
        wb /= np.add.reduceat(wb, start, axis=1)[:, idx]
        d = (wa @ target[:, :2] - (wb * wa[:, idx]) @ ctrl[:, :2]) / wa.sum(1)[:, None]
        boot.append(100 * np.column_stack([d, d[:, 1] - d[:, 0]]))
    lo, hi = np.quantile(np.concatenate(boot), [.025, .975], axis=0)
    out = dict(n=len(a), hosts=len(ha), controls=b.objid.nunique(), control_hosts=len(hb),
               balance=dict(zip(calipers, delta[2:])))
    for i, y in enumerate(("E", "Q", "Q_minus_E")):
        d = delta[i] if i < 2 else delta[1] - delta[0]
        out[y] = dict(estimate=100 * d, low=lo[i], high=hi[i])
    return out


def halo_comparison(P):
    satellites_all = satellites(P)
    both = satellites_all.dropna(subset=["E", "Q", *SCALED]).copy()
    out = dict(n_ordinary=int((satellites_all.cg == 0).sum()), halo_edges=LOG_HALO_EDGES,
               radius_edges=RADIUS_EDGES, calipers=CALIPERS, draws=DRAWS)
    pairs, grid, cell_q = {}, [], {}
    for label, t in [("low", both[both.mass < 10]), ("high", both[both.mass >= 10])]:
        a, b = t[t.cg == 1], t[t.cg == 0]
        results = dict(n=len(a), hosts=a.host.nunique(), controls=len(b), control_hosts=b.host.nunique(),
                       x=a.scaled.median(), matched=_matching(t), same_cell={})
        for y in ("E", "Q"):
            cg, ctrl = _predictions(t, y, SCALED, 1 - t.cg)
            pairs[label, y] = _difference(cg, ctrl)
            results[y] = dict(events=int(a[y].sum()), cg=cg[0], ordinary=ctrl[0], **_interval(pairs[label, y]))
        pairs[label, "Q_minus_E"] = _difference(pairs[label, "Q"], pairs[label, "E"])
        results["Q_minus_E"] = _interval(pairs[label, "Q_minus_E"])
        for name, covariates in [
            ("no_radius", HALO), ("physical", PHYSICAL), ("no_halo_kpc", NO_HALO_KPC),
            ("host_mass_kpc", HOST_MASS_KPC), ("rich", SCALED + ["logN"]),
            ("lim_centre", HALO + ["log_c", "bend_c", "cross_c"]), ("quartets", SCALED),
        ]:
            u = t[(t.cg == 0) | (t.n == 4)] if name == "quartets" else t
            results[name] = {y: M.fit(u, y, covariates) for y in ("E", "Q")}
        for radius, edges in RADIUS_EDGES.items():
            cells, same, cell_q[label, radius] = _cells(t, radius, edges)
            grid.extend(dict(mass_bin=label, **row) for row in cells)
            results["same_cell"][radius] = same
        out[label] = results
    out["cell_rise"] = {
        radius: _cell_quenching_rise(cell_q["low", radius], cell_q["high", radius])
        for radius in RADIUS_EDGES
    }
    out["high_minus_low"] = {
        y: _interval(_difference(pairs["high", y], pairs["low", y])) for y in ("E", "Q", "Q_minus_E")
    }
    out["continuous"] = {
        key: {y: M.mass_interaction(both, y, cols) for y in ("E", "Q")}
        for key, cols in [("base", SCALED), ("flex", SCALED + ["mass_halo", "mass_radius"])]
    }
    out["cuts"] = {str(cut): M.fit(both[both.mass < cut], "Q", SCALED) for cut in (9.8, 10.2)}
    low = satellites_all[satellites_all.mass < 10]
    out["available"] = M.fit(low, "Q", SCALED)
    out["at_fixed_E"] = M.fit(low, "Q", SCALED + ["E"])
    out["morphologies"] = {}
    for y in ("DS", "sersic"):
        v = low.dropna(subset=[y, "Q"])
        out["morphologies"][y] = {key: M.fit(v, key, SCALED) for key in (y, "Q")}
    # Keep the entire cell table available independently of the plotting code.
    inner = [row for row in grid if row["radius"] == "scaled" and row["radius_bin"] == 0]
    out["inner"] = {
        label: {
            "n": [int(row["n"]) for row in inner if row["mass_bin"] == label],
            **{y: [row[y]["ordinary"] for row in inner if row["mass_bin"] == label] for y in ("E", "Q")},
        }
        for label in ("low", "high")
    }
    out["example"] = next(row for row in grid if row["radius"] == "scaled" and row["mass_bin"] == "low"
                          and row["halo_bin"] == 1 and row["radius_bin"] == 2)
    out["inner_low_left"] = next(row for row in grid if row["radius"] == "scaled" and row["mass_bin"] == "low"
                                 and row["halo_bin"] == 0 and row["radius_bin"] == 0)
    cells = pd.json_normalize(grid, sep="_")
    return out, cells
