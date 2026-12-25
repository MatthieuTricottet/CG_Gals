"""Proper projected distances, matching and joint satellite classifications for Paper II."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import halo, hickson as hk, host_contrasts, stellar_mass as sm
from .common import COSMO, DATA, parent_catalogue

COLUMNS = host_contrasts.SAT_TERMS


def distances(bgg, core, sky):
    """First and second non-core galaxies in proper projected kpc. Expand search until complete."""
    da = COSMO.angular_diameter_distance(bgg.z.to_numpy()).to_value("kpc")
    centre = hk._unit(bgg.RA.to_numpy(), bgg.Dec.to_numpy()).T
    unit = hk._unit(sky.raj2000.to_numpy(), sky.dej2000.to_numpy()).T
    tree = cKDTree(unit)
    z, mag, ids = (sky[k].to_numpy() for k in ("zcmb", "absmag_r", "objid"))
    lim = hk.lim_catalogue().set_index("objid")
    lim_id = sky.objid.map(lim.limgroup).fillna(-1).to_numpy(int)
    rows = []
    for b, d, u in zip(bgg.itertuples(), da, centre):
        radius = 4000.0
        while True:
            angle = min(radius / d, np.pi)
            i = np.asarray(tree.query_ball_point(u, 2 * np.sin(angle / 2)), int)
            dv = abs(z[i] - b.z) * hk.C_KMS / (1 + b.z)
            i = i[(mag[i] <= b.M_BGG + 3) & (dv <= 1000)]
            i = i[~np.isin(ids[i], list(core[b.Index]))]
            dist = 2 * np.arcsin(np.linalg.norm(unit[i] - u, axis=1) / 2) * d
            order = np.argsort(dist)
            dist, i = dist[order], i[order]
            outside = lim_id[i] != b.Index
            if len(i) >= 2 and outside.any():
                break
            if angle == np.pi:
                raise RuntimeError(f"No neighbours for host {b.Index}")
            radius *= 2
        rows.append(
            (
                b.Index,
                dist[0],
                ids[i[0]],
                dist[1],
                dist[outside][0],
                not outside[0],
                lim_id[i[0]],
                float(mag[i[0]] - b.M_BGG),
                float((z[i[0]] - b.z) * hk.C_KMS / (1 + b.z)),
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "host",
            "d",
            "near",
            "second",
            "other",
            "internal",
            "near_group",
            "gap",
            "dv",
        ],
    ).set_index("host")


def pairs(u, width, within=False):
    """Match 3 to 10 distinct hosts. Use the existing four calipers and optionally one on D."""
    a, b = u[u.cg == 1], u[u.cg == 0]
    cuts = dict(halo.CALIPERS)
    if width:
        cuts["ld"] = width
    if within:
        # A binary change of catalogue must fall outside the unit search box.
        cuts["extra"] = 0.5
    x, z = [f[list(cuts)].to_numpy() / list(cuts.values()) for f in (a, b)]
    choices = cKDTree(z).query_ball_point(x, 1, p=np.inf)
    result = np.zeros((len(a), len(b)))
    hosts = b.host.to_numpy()
    for i, ids in enumerate(choices):
        chosen = {}
        for j in sorted(ids, key=lambda j: np.sum((x[i] - z[j]) ** 2)):
            chosen.setdefault(hosts[j], j)
            if len(chosen) == 10:
                break
        if len(chosen) >= 3:
            result[i, list(chosen.values())] = 1 / len(chosen)
    return result


def paired_ci(a, b, base, adjusted, draws=3999, *, outcome="Q"):
    """Common host draws for targets and controls, paired between the two matching rules."""
    use = ((base + adjusted) > 0).any(axis=0)
    b = b[use]
    ha, ia = np.unique(a.host, return_inverse=True)
    hb, ib = np.unique(b.host, return_inverse=True)
    rng = np.random.default_rng(20261224)
    w = rng.exponential(size=(draws, len(ha)))[:, ia]
    w = w / w.sum(1, keepdims=True)
    z = rng.exponential(size=(draws, len(hb)))[:, ib]

    def delta(m):
        m = m[:, use]
        num = (z * b[outcome].to_numpy()) @ m.T
        den = z @ m.T
        boot = 100 * np.sum(w * (a[outcome].to_numpy() - num / den), axis=1)
        return 100 * (a[outcome].to_numpy() - m @ b[outcome].to_numpy()).mean(), boot

    val, boot = delta(base)
    val2, boot2 = delta(adjusted)
    row = {}
    for tag, d, s in [
        ("matched_before", val, boot),
        ("matched_after", val2, boot2),
        ("paired_shift", val2 - val, boot2 - boot),
    ]:
        row[tag] = d
        row[tag + "_lo"], row[tag + "_hi"] = np.quantile(s, [0.025, 0.975])
    return row


def direct(t):
    """Hold the targets fixed and require the same BGG luminosity range."""
    before = pairs(t, None, within=True)
    after = pairs(t, 0.20, within=True)
    kept = after.sum(axis=1) > 0
    a, b = t[t.cg == 1], t[t.cg == 0]
    assert (before[kept].sum(axis=1) > 0).all()
    result = dict(
        n=int(kept.sum()),
        n_base=int((before.sum(axis=1) > 0).sum()),
        median_r=a[kept].r.median(),
        median_r_lost=a[~kept].r.median(),
        # The regression on the matched satellites alone and on the others.
        **{
            k: halo._interval(sm._diff(pd.concat([v, b]), "Q", COLUMNS))
            for k, v in [("model", a[kept]), ("model_unmatched", a[~kept])]
        },
    )
    for y in ("Q", "E", "joint"):
        p = paired_ci(a[kept], b, before[kept], after[kept], outcome=y)
        result[y] = dict(events=int(a[kept][y].sum()))
        for label, key in [
            ("before", "matched_before"),
            ("after", "matched_after"),
            ("shift", "paired_shift"),
        ]:
            result[y][label] = dict(
                estimate=p[key], low=p[key + "_lo"], high=p[key + "_hi"]
            )
    return result


def summarize(v):
    summary = sm._contrasts(v, COLUMNS)
    summary["hosts"] = v[v.cg == 1].host.nunique()
    summary["active"] = halo.M.fit(v[(v.mass < 10) & (v.Q == 0)], "lssfr", COLUMNS)
    for name, p in (("low", v[v.mass < 10]), ("high", v[v.mass >= 10])):
        a = p[p.cg == 1]
        q, e = (sm._diff(p, outcome, COLUMNS) for outcome in ("Q", "E"))
        row = summary[name]
        row.update(
            early=int(a.E.sum()),
            joint_count=int(a.joint.sum()),
            joint=halo._interval(sm._diff(p, "joint", COLUMNS)),
            e_given_q=halo._interval(sm._diff(p, "E", COLUMNS + ["Q"])),
            e_minus_q=halo._interval(halo._difference(e, q)),
            shift=halo._interval(halo._difference(q, sm._diff(p, "Q", sm.COMBINED))),
        )
        row["direct"] = direct(p)
        inner = p[p.r < 0.5 * p.r200]
        row["inner"] = dict(
            n=int(inner.cg.sum()),
            controls=int((inner.cg == 0).sum()),
            **halo._interval(sm._diff(inner, "Q", COLUMNS)),
        )
    return summary


def central_galaxies():
    """Map Lim's internal galaxy ID to the original 64-bit survey ID."""
    galaxies = pd.read_csv(
        DATA / "SDSS(L) galaxy.dat",
        sep=r"\s+",
        comment="#",
        header=None,
        usecols=[0, 1],
        names=["id", "objid"],
    ).set_index("id")
    groups = pd.read_csv(
        DATA / "SDSS(L) group.dat",
        sep=r"\s+",
        skiprows=11,
        header=None,
        usecols=[0, 1],
        names=["host", "id"],
    ).set_index("host")
    return groups.id.map(galaxies.objid.astype("Int64"))


def physical(t, bgg, core, ordinary, sky, sdss):
    """Measure D outside the core and distinguish a common host from a reconstructed one."""
    hosts = bgg.loc[bgg.index.isin(t.host)].copy()
    h = hosts.join(distances(hosts, core, sky))
    assert h.d.gt(0).all() and np.isfinite(h.d).all()
    h["cg"] = t.groupby("host").cg.first().astype(int)
    h["isolated"] = ordinary.groupby("host").isolated.first()
    h["agrees"] = h.objid.eq(central_galaxies().reindex(h.index))
    recovered = h.index < 0
    h["internal"] = h.internal.astype("boolean").mask(recovered)
    h.loc[recovered, "other"] = np.nan
    h["ld"] = np.log10(h.d)
    h["ld2"] = h.ld**2
    v = t.join(h[["ld", "ld2", "near", "second", "other", "agrees"]], on="host")
    v["joint"] = v.E * v.Q
    roles, _ = host_contrasts.compare_samples(v, h, sdss)
    catalogue = v[v.host > 0]
    arms = dict(catalogue=catalogue, recovered=v[(v.cg == 0) | (v.host < 0)], pooled=v)
    out = {k: summarize(p) for k, p in arms.items()}
    out["roles"] = roles
    out["groups"] = {}
    for key, frame in [
        ("cg", h[h.cg == 1]),
        ("catalogue", h[(h.cg == 1) & (h.index > 0)]),
        ("ordinary", h[h.cg == 0]),
        ("isolated", h[h.isolated.eq(True)]),
    ]:
        out["groups"][key] = dict(
            n=len(frame),
            median=frame.d.median(),
            q25=frame.d.quantile(0.25),
            q75=frame.d.quantile(0.75),
            internal=(
                int(frame.internal.sum()) if frame.internal.notna().all() else None
            ),
        )
    low = v[v.mass < 10]
    out["medians"] = {
        k: float((10**p.ld).median())
        for k, p in [("cg", low[low.cg == 1]), ("ordinary", low[low.cg == 0])]
    }
    is_target = low.objid.eq(low.near)
    assert not is_target[low.cg == 1].any()
    leave = low.ld.where(~is_target, np.log10(low.second))
    out["self_count"] = int(is_target.sum())
    out["leave"] = halo._interval(
        sm._diff(low.assign(ld=leave, ld2=leave**2), "Q", COLUMNS)
    )
    external = catalogue[catalogue.mass < 10]
    ld = np.log10(external.other)
    out["outside"] = halo._interval(
        sm._diff(external.assign(ld=ld, ld2=ld**2), "Q", COLUMNS)
    )
    out["central"] = sm._contrasts(catalogue[catalogue.agrees], COLUMNS)
    high = catalogue[(catalogue.mass >= 10) & (catalogue.extra == 0)]
    auto = high.join(
        parent_catalogue().set_index("objid")[["DS", "sersic", "ell", "s0"]], on="objid"
    ).dropna(subset=["DS", "sersic", "ell", "s0"])
    scores = {
        y: sm._diff(auto, y, halo.SCALED + ["ld", "ld2"])
        for y in ["E", "DS", "sersic", "ell", "s0"]
    }
    out["auto"] = dict(
        n=int(auto.cg.sum()),
        **{k: halo._interval(s) for k, s in scores.items()},
        s0_minus_ell=halo._interval(halo._difference(scores["s0"], scores["ell"])),
    )
    return out, h[["d", "near", "internal"]].rename(
        columns={"d": "distance_kpc", "near": "neighbour_objid"}
    )
