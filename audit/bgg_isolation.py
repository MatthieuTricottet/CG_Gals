"""Audit the Paper II selection and projected isolation without changing the manuscript.

Run from the repository root with PYTHONPATH=.:src .venv_clean/bin/python audit/bgg_isolation.py.
The optional historical Lim–Tempel table (LIM_TEMPEL) is used only for the
catalogue cross-checks. Estimates use the same satellite data as the current
manuscript. All reported intervals are nominal and conditional on selection.
"""

import os
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.cores import analysis, completed, halo, registry
from src.cores import hickson as hk
from src.cores import quartet_control as qc
from src.cores import stellar_mass as sm
from src.cores.common import (
    DATA,
    parent_catalogue,
    hmcg_members,
    OUT,
    COSMO,
    projected_kpc,
)
from src.cores.environment import environment

DEST = OUT.parent / "bgg_isolation"


def samples():
    reg = registry.load_registry()
    s = completed.load_restored(reg)
    sdss = pd.read_pickle(DATA / "processed_sample.pkl")["SDSS_withAGN"].set_index(
        "objid"
    )
    parent = analysis.Populations(parent_catalogue(), reg)
    _, hick = analysis.hickson_criteria(parent)
    _, _, extra, quartets = environment(parent, hick)
    _, gal, _, _, first, *_ = sm._catalogues(parent, reg, extra, sdss)
    published = pd.Index(pd.concat([parent.cg.host, gal.host]).unique())
    _, bad = completed._reference(parent, extra, first, published)
    q, restored, faint = completed.completed_inputs(
        parent, reg, extra, s, s.index[s.recovered], bad, sdss
    )
    _, gal, t, _, first, _, _, _ = sm._catalogues(q, restored, faint, sdss)
    cg = pd.concat([q.cg, gal], ignore_index=True)
    ordinary = pd.concat(quartets, ignore_index=True)
    ordinary = ordinary[ordinary.host.isin(t.loc[t.cg == 0, "host"])]
    cols = ["objid", "RA", "Dec", "z", "M_BGG", "r200", "halo"]
    bgg = pd.concat(
        [
            cg[cg.sat == 0].set_index("host")[cols],
            first.loc[ordinary.host.unique(), cols],
        ]
    ).rename_axis("host")
    bgg["cg"] = bgg.index.isin(cg.host)
    bgg["n"] = bgg.index.map(cg.groupby("host").size()).fillna(4).astype(int)
    bgg["unit"] = bgg.index.map(cg.groupby("host").unit.first()).fillna(-1).astype(int)
    bgg["isolated"] = bgg.index.map(ordinary.groupby("host").isolated.first())
    core = (
        pd.concat([u[["host", "objid"]] for u in (cg, ordinary, bgg.reset_index())])
        .groupby("host")
        .objid.agg(set)
    )
    assert (bgg.n == core.map(len).reindex(bgg.index)).all()
    lum = pd.read_csv(
        DATA / "SDSS(L) galaxy.dat",
        sep=r"\s+",
        comment="#",
        header=None,
        usecols=[0, 1, 2],
        names=["id", "objid", "host"],
    )
    groups = pd.read_csv(
        DATA / "SDSS(L) group.dat",
        sep=r"\s+",
        skiprows=11,
        header=None,
        usecols=[0, 1, 2, 3, 4, 7],
        names=["host", "id", "ra", "dec", "z", "edge"],
    ).set_index("host")
    # Keep 64-bit object IDs exact even when reindexing to include reconstructed hosts.
    groups["cenid"] = groups.id.map(lum.set_index("id").objid)
    assert groups.cenid.notna().all()
    bg = bgg[bgg.index > 0]
    bgg["agrees"] = bgg.objid.eq(
        groups.cenid.astype("Int64").reindex(bgg.index)
    ).astype("boolean")
    apparent = (
        hmcg_members()
        .sort_values(["cg", "r0", "objid"])
        .drop_duplicates("cg")
        .set_index("cg")
        .objid
    )
    bgg["apparent"] = bgg.unit.map(apparent.astype("Int64"))
    bgg["same_rank"] = bgg.objid.eq(bgg.apparent).astype("boolean")
    bgg["in_lim"] = bgg.objid.isin(lum.objid)
    bgg["central_in_lim"] = (
        bgg.objid.isin(groups.cenid).astype("boolean").where(bgg.in_lim)
    )
    bgg["nlim"] = bgg.unit.map(s.nlim.astype("Int64"))
    bgg.loc[bg.index, "offset"] = (
        projected_kpc(
            bg.RA,
            bg.Dec,
            groups.loc[bg.index, "ra"],
            groups.loc[bg.index, "dec"],
            groups.loc[bg.index, "z"],
        )
        / bg.r200
    )
    bgg["edge"] = bgg.index.map(groups.edge)
    bgg["measured"] = bgg.index.isin(t.host)
    return bgg, core, t, ordinary, reg, s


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


def enrich(bgg, core, t, ordinary):
    hosts = bgg[bgg.measured].copy()
    sky = qc._sky()
    hosts = hosts.join(distances(hosts, core, sky))
    hosts["scaled"] = hosts.d / hosts.r200
    hosts["paper"] = hosts.scaled.clip(upper=6.0)
    original = pd.read_csv(OUT / "completed_neighbours.csv").set_index("host")
    assert set(hosts.index) == set(original.index)
    np.testing.assert_allclose(
        hosts.paper, original.distance.reindex(hosts.index).clip(upper=6), rtol=1e-7
    )
    assert (
        hosts.scaled.gt(6) == np.isinf(original.distance.reindex(hosts.index))
    ).all()
    hosts["internal"] = hosts.internal.astype("boolean").mask(hosts.index < 0)
    hosts.loc[hosts.index < 0, "other"] = np.nan
    v = t.join(
        hosts[
            [
                "d",
                "near",
                "second",
                "other",
                "internal",
                "near_group",
                "paper",
                "scaled",
                "n",
                "agrees",
                "same_rank",
                "offset",
            ]
        ],
        on="host",
    )
    v["self"] = v.objid == v.near
    assert not v.loc[v.cg == 1, "self"].any()
    v["leave"] = np.where(v.self, v.second, v.d)
    v["core"] = (v.cg == 1) | v.objid.isin(ordinary.objid)
    assert not v.loc[v.core, "self"].any()
    v["cross_r"] = (v.halo - 13.2) * (v.log_r - 2.2)
    return hosts, v


def effect(v, col="d", cols=sm.COMBINED):
    """Same CG galaxies, fits and correlated host scores with and without the isolation adjustment."""
    w = np.log10(v[col].astype(float))
    u = v.assign(ld=w, ld2=w**2)
    a = sm._diff(u, "Q", cols)
    b = sm._diff(u, "Q", cols + ["ld", "ld2"])
    d = halo._difference(b, a)
    c = u[u.cg == 1]
    result = dict(
        n=len(c),
        quenched=int(c.Q.sum()),
        cg_hosts=c.host.nunique(),
        controls=int(u.cg.eq(0).sum()),
        ctrl_hosts=u[u.cg == 0].host.nunique(),
        projected_kpc_cg=c.d.median(),
        projected_kpc_control=u.loc[u.cg == 0, "d"].median(),
    )
    for name, pair in (("baseline", a), ("adjusted", b), ("shift", d)):
        r = halo._interval(pair)
        result[name] = r["estimate"]
        result[name + "_95"] = r["high"] - r["estimate"]
    return result


def comparisons(v):
    out = []
    both = v.host > 0
    full = v[both]
    agreed = full[full.agrees]
    select_recovered = (v.cg == 0) | (v.host < 0)
    q = v[v.core & (v.n == 4)]
    panels = {
        "pooled": v,
        "catalogue": full,
        "central_id": agreed,
        "central_and_rank": agreed[agreed.cg.eq(0) | agreed.same_rank],
        "recovered": v[select_recovered],
        "low_offset_02": full[full.offset <= 0.2],
        "low_offset_03": full[full.offset <= 0.3],
        "core": v[v.core],
        "quartets": q,
        "catalogue_core": full[full.core],
        "catalogue_quartets": full[full.core & (full.n == 4)],
        "high_purity_quartets": agreed[agreed.core & (agreed.n == 4)],
    }
    for size, panel in panels.items():
        for arm, part in [
            ("low", panel[panel.mass < 10]),
            ("high", panel[panel.mass >= 10]),
        ]:
            for col in ["d", "paper", "leave"] + (
                ["other"] if (part.host > 0).all() else []
            ):
                out.append(dict(sample=size, mass=arm, metric=col, **effect(part, col)))
            if size in ("pooled", "catalogue", "central_id", "catalogue_quartets"):
                for name, cols in [
                    ("R_kpc", halo.PHYSICAL + ["extra"]),
                    ("no_halo", halo.NO_HALO_KPC + ["extra"]),
                    ("richness", sm.COMBINED + ["logN"]),
                    ("luminosity", sm.COMBINED + ["M_BGG"]),
                ]:
                    out.append(
                        dict(
                            sample=size,
                            mass=arm,
                            metric=name,
                            **effect(part, "d", cols),
                        )
                    )
                for k, sub in [
                    ("main", part[part.extra == 0]),
                    ("extension", part[part.extra == 1]),
                ]:
                    out.append(
                        dict(
                            sample=size,
                            mass=arm,
                            metric=k,
                            **effect(sub, "d", halo.SCALED),
                        )
                    )
                if arm == "low":
                    for r in [250, 500, 750]:
                        z = part[part.d > r]
                        a = sm._diff(z, "Q", sm.COMBINED)
                        y = z[z.cg == 1]
                        out.append(
                            dict(
                                sample=size,
                                mass=arm,
                                metric=f"beyond_{r}",
                                n=len(y),
                                quenched=int(y.Q.sum()),
                                cg_hosts=y.host.nunique(),
                                controls=int(z.cg.eq(0).sum()),
                                ctrl_hosts=z[z.cg == 0].host.nunique(),
                                baseline=a[0],
                                baseline_95=halo._interval(a)["high"] - a[0],
                            )
                        )
    return pd.DataFrame(out)


def break_down(reg, s, bgg, lt):
    """Same convention as the 257-group comparison. Separate departures from the selection."""
    first = (
        lt.sort_values(["Group", "M_r", "objid"])
        .drop_duplicates("Group")
        .set_index("Group")
        .objid
    )
    other = reg[reg.cg.isin(s.index) & ~reg.cg.isin(bgg.unit)].set_index("cg")
    confirmed = other[other.nlim == 1]
    chosen = bgg[bgg.cg & (bgg.index > 0)]
    assert chosen.objid.eq(first.reindex(chosen.index)).all()
    assert chosen.index.is_unique
    assert reg.set_index("cg").loc[chosen.unit, "nlim"].eq(1).all()
    same = confirmed.bgg == confirmed.host.map(first.astype("Int64"))
    tags = pd.Series("selected", index=s.index)
    tags.loc[other.index[~other.all_found]] = "failed"
    tags.loc[other.index[other.nlim.gt(1)]] = "split"
    tags.loc[confirmed.index[same]] = "same BGG but ineligible"
    tags.loc[confirmed.index[~same]] = "different BGG"
    assert tags.eq("selected").sum() == bgg.cg.sum()
    hm = hmcg_members()
    g = hm[hm.cg.isin(tags.index)].sort_values(["cg", "r0", "objid"])
    sdss = pd.read_pickle(DATA / "processed_sample.pkl")["SDSS_withAGN"].set_index(
        "objid"
    )
    g = sm._sdss(g, sdss)
    g["origin"] = g.cg.map(tags)
    g["rk"] = g.groupby("cg").cumcount() + 1

    v = g[(g.rk > 1) & g.Q.notna() & g.E.notna() & (g.mass < 10)]
    result = tags.value_counts().rename("groups").to_frame()
    result["low_n"] = v.groupby("origin").size()
    result["low_q"] = v.groupby("origin").Q.sum()
    # Do not call all these galaxies halo satellites. The reference object
    # here is the apparent brightest HMCG member, including in split groups.
    result["hosts_with_low"] = v.groupby("origin").cg.nunique()
    result["hmcg_ids"] = tags.groupby(tags).apply(lambda g: " ".join(map(str, g.index)))
    return result


def diagnostics(v):
    rows = []
    for name, p in [
        ("pooled", v),
        ("catalogue", v[v.host > 0]),
        ("recovered", v[(v.cg == 0) | (v.host < 0)]),
    ]:
        u = p.assign(ld=np.log10(p.d), ld2=np.log10(p.d) ** 2)

        def change(cols):
            return halo._difference(
                *(sm._diff(sub, "Q", cols) for sub in (u[u.mass >= 10], u[u.mass < 10]))
            )

        for key, pair in [
            ("gap_base", change(sm.COMBINED)),
            ("gap_kpc", change(sm.COMBINED + ["ld", "ld2"])),
            (
                "gap_shift",
                halo._difference(
                    change(sm.COMBINED + ["ld", "ld2"]), change(sm.COMBINED)
                ),
            ),
        ]:
            rows.append(dict(sample=name, test=key, **halo._interval(pair)))
        a = halo.M.fit(
            u[(u.mass < 10) & (u.Q == 0)], "lssfr", sm.COMBINED + ["ld", "ld2"]
        )
        rows.append(
            dict(
                sample=name,
                test="active_log_ssfr",
                **{k: a[k] for k in ("estimate", "low", "high", "p")},
            )
        )
    return pd.DataFrame(rows)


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


def support(v, metric="d"):
    """Hold the same CG targets fixed across two direct matching rules."""
    rows = []
    for arm, p in [
        ("pooled", v),
        ("pooled_within", v),
        ("catalogue_within", v[v.host > 0]),
        ("catalogue", v[v.host > 0]),
        ("catalogue_core", v[(v.host > 0) & v.core]),
        ("recovered", v[(v.cg == 0) | (v.host < 0)]),
        ("catalogue_quartets", v[(v.host > 0) & v.core & (v.n == 4)]),
        ("central_id", v[(v.host > 0) & v.agrees.fillna(False)]),
    ]:
        if metric == "other" and (p.host < 0).any():
            continue
        for high in (False, True):
            u = p[p.mass.ge(10) == high].copy()
            u["ld"] = np.log10(u[metric])
            a, b = u[u.cg == 1], u[u.cg == 0]
            within = arm.endswith("_within")
            m0 = pairs(u, None, within)
            has = m0.sum(1) > 0
            da = (a.Q.to_numpy() - m0 @ b.Q.to_numpy()) * 100
            for width in (0.15, 0.2, 0.3) if metric == "d" and not high else (0.2,):
                m = pairs(u, width, within)
                ok = m.sum(1) > 0
                assert (has[ok]).all()
                z = a[ok]
                row = dict(
                    metric=metric,
                    sample=arm,
                    mass=("high" if high else "low"),
                    caliper=width,
                    n_total=len(a),
                    n_base=has.sum(),
                    n=len(z),
                    hosts=z.host.nunique(),
                    q=int(z.Q.sum()),
                    q_total=int(a.Q.sum()),
                    n_ctrl=(m.sum(0) > 0).sum(),
                    all_base=da[has].mean(),
                    lost_base=da[has & ~ok].mean(),
                    median_r_kept=z.r.median(),
                    median_r_lost=a[~ok].r.median(),
                    median_d_kept=z.d.median(),
                    median_d_lost=a[~ok].d.median(),
                    median_mass_kept=z.mass.median(),
                    median_mass_lost=a[~ok].mass.median(),
                )
                row.update(paired_ci(z, b, m0[ok], m[ok]))
                for col in [*halo.CALIPERS, "ld"]:
                    row["balance_" + col] = (
                        z[col].to_numpy() - m[ok] @ b[col].to_numpy()
                    ).mean()
                for col in ["ld", "logN", "log_x", "Q"]:
                    ref = b[col].to_numpy()
                    row["target_" + col] = z[col].mean()
                    row["before_" + col] = (m0[ok] @ ref).mean()
                    row["after_" + col] = (m[ok] @ ref).mean()
                eff = effect(u[(u.cg == 0) | u.objid.isin(z.objid)], metric)
                row["refit_baseline"] = eff["baseline"]
                row["refit_adjusted"] = eff["adjusted"]
                row["refit_95"] = eff["adjusted_95"]
                rows.append(row)
    return pd.DataFrame(rows)


def distance_summary(h, v):
    """Report one distance per host and then one per classified low-mass satellite."""
    rows = []
    for group, hosts in [
        ("ordinary", h[~h.cg]),
        ("isolated", h[h.isolated.eq(True)]),
        ("catalogue", h[h.cg & (h.index > 0)]),
        ("recovered", h[h.index < 0]),
        ("pooled", h[h.cg]),
    ]:
        low = v[(v.mass < 10) & v.host.isin(hosts.index)]
        for label, tab in (("host", hosts), ("satellite", low)):
            rows.append(
                dict(
                    sample=group,
                    weight=label,
                    n=len(tab),
                    q25=tab.d.quantile(0.25),
                    median_kpc=tab.d.median(),
                    q75=tab.d.quantile(0.75),
                    median_scaled=tab.scaled.median(),
                    self_count=int(low.self.sum()) if label == "satellite" else None,
                    same_lim_host=(
                        int(tab.internal.sum()) if tab.internal.notna().all() else None
                    ),
                )
            )
    return pd.DataFrame(rows)


def main():
    bgg, core, t, ordinary, reg, s = samples()
    h, v = enrich(bgg, core, t, ordinary)
    fits = comparisons(v)
    direct = pd.concat(
        [support(v, metric) for metric in ("d", "leave", "other")], ignore_index=True
    )
    check = direct.query(
        "sample == 'pooled' and mass == 'low' and metric == 'd' and caliper == 0.2"
    ).iloc[0]
    assert check.n_base == 131 and check.n == 97
    np.testing.assert_allclose(check.all_base, -11.4506846, atol=1.0e-5)
    assert bgg.index.is_unique and t.objid.is_unique
    assert not v.loc[v.cg == 1, "self"].any()
    assert ((h.index > 0) & h.cg & ~h.agrees).sum() == 1
    assert not v.loc[v.host < 0, "internal"].notna().any()
    centres = bgg[bgg.cg].reset_index().sort_values("unit")
    assert centres.unit.is_unique and centres.same_rank.notna().all()
    assert centres.loc[centres.host.gt(0), "agrees"].sum() == 109
    assert len(centres) == 160 and centres.host.gt(0).sum() == 110
    results = dict(
        centres=centres,
        hosts=h.reset_index(),
        distances=distance_summary(h, v),
        fits=fits,
        direct=direct,
        interactions=diagnostics(v),
    )
    legacy = os.environ.get("LIM_TEMPEL") or registry.LT_DEFAULT
    if os.path.exists(legacy):
        lt = pd.read_csv(legacy, dtype={"objid": "int64"})
        results["selection"] = (
            break_down(reg, s, bgg, lt).rename_axis("selection").reset_index()
        )
        assert results["selection"].groups.sum() == 257
    else:
        print(
            "No historical Lim–Tempel file. Skipping verification of the 97 excluded systems."
        )
    DEST.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(DEST / (name + ".csv"), index=False, float_format="%.10g")
    print(
        fits.query("sample in ['catalogue','recovered','pooled'] and metric=='d'")
        .round(2)
        .to_string(index=False)
    )
    print("Written to", DEST)


if __name__ == "__main__":
    main()
