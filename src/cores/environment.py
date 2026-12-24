"""Separate local HMCG isolation, proximity to another group and host membership.

All selections precede cuts on the availability of satellite measurements.
The supplementary quartets are a disjoint test, never a source of matched cores.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from astropy.coordinates import angular_separation
from scipy.special import expit

from . import hickson as H
from . import models as M
from . import selection as S
from .common import (
    BASE, CONTEXT, COSMO, DATA, DELTA_MAG, EXCLUDED_HOSTS, Z_MAX, Z_MIN,
    _ssfr_boundary, configuration_frame, hmcg_members, projected_kpc,
)
from .registry import LT_DEFAULT
from ..sample_construction import lmass_200, r_200_kpc

DISTANCE_MPC = 1.5
EXTENDED_KPC = (400., 600.)
SUPPLEMENT = DATA / "supplementary_hosts.csv.gz"
ARMS = ("cg", "core", "extended_iso", "extended_other")
DIFFERENCES = {
    "cg_core": [1, -1, 0, 0],
    "cg_extended_iso": [1, 0, -1, 0],
    "cg_extended_other": [1, 0, 0, -1],
    "core_extended_other": [0, 1, 0, -1],
    "extended_gap": [0, 0, 1, -1],
    "interaction": [1, -1, -1, 1],
}


def neighbour_distances(groups, hosts, dv=H.DV_MAX, own=None):
    """Nearest *other* Lim centre with >=4 catalogued members in the CMB cylinder.

    ``own`` lists further Lim groups to skip for a host, those over which its members are spread.
    """
    centres = groups.loc[sorted(set(hosts))]
    others = groups[groups.nt >= 4].sort_values("z")
    ids = others.index.to_numpy()
    cz = others.z.to_numpy()
    ra, dec = np.deg2rad(others[["ra", "dec"]].to_numpy().T)
    da = COSMO.angular_diameter_distance(centres.z.to_numpy()).value
    rows = []
    for h, dist in zip(centres.itertuples(), da):
        lo = np.searchsorted(cz, h.z - dv / H.C_KMS)
        hi = np.searchsorted(cz, h.z + dv / H.C_KMS, side="right")
        idx = np.arange(lo, hi)[~np.isin(ids[lo:hi], [h.Index, *(own or {}).get(h.Index, ())])]
        if not len(idx):
            raise ValueError(f"No qualifying neighbour for Lim host {h.Index}")
        angle = angular_separation(np.deg2rad(h.ra), np.deg2rad(h.dec), ra[idx], dec[idx])
        k = idx[angle.argmin()]
        rows.append((h.Index, ids[k], dist * angle.min(), H.C_KMS * abs(h.z - cz[k])))
    return pd.DataFrame(rows, columns=["host", "neighbour", "D4", "abs_dv"]).set_index("host")


def build_supplement(parent_hosts, path=None):
    """Freeze only columns needed to reconstruct the additional low-z systems."""
    cols = ["Group", "objid", "M_r", "rmag", "z", "RA", "Dec", "Lum", "Yang_z_CMB_group"]
    x = pd.read_csv(path or os.environ.get("LIM_TEMPEL", LT_DEFAULT), usecols=cols,
                    dtype={"objid": "int64"}).rename(columns={"Group": "host"})
    x = x[~x.host.isin(set(parent_hosts) | set(EXCLUDED_HOSTS))].sort_values(["host", "M_r", "objid"])
    b = x.drop_duplicates("host").set_index("host")
    eligible = x.M_r <= x.host.map(b.M_r) + DELTA_MAG
    keep = (b.z > Z_MIN) & (b.z < Z_MAX) & (b.rmag <= H.RB_MAX) & (eligible.groupby(x.host).sum() >= 4)
    # All members, including faint neighbours needed to apply the isolation test.
    return x[x.host.isin(b.index[keep])]


def supplementary_hosts(pc, rebuild=False):
    if rebuild:
        x = build_supplement(pc.host.unique())
        x.to_csv(SUPPLEMENT, index=False, compression={"method": "gzip", "mtime": 0})
    x = pd.read_csv(SUPPLEMENT, dtype={"objid": "int64"}).sort_values(["host", "M_r", "objid"])
    if x.host.isin(pc.host).any() or x.objid.isin(pc.objid).any() or x.host.isin(EXCLUDED_HOSTS).any():
        raise ValueError("Supplement overlaps the parent or an excluded group")
    b = x.drop_duplicates("host").set_index("host")
    x["M_BGG"] = x.host.map(b.M_r)
    x["eligible"] = x.M_r <= x.M_BGG + DELTA_MAG
    x["Nelig"] = x.groupby("host").eligible.transform("sum")
    x["Ntot"] = x.groupby("host").objid.transform("size")
    x["r"] = projected_kpc(x.RA, x.Dec, x.host.map(b.RA), x.host.map(b.Dec), x.Yang_z_CMB_group)
    touched = x.loc[x.objid.isin(hmcg_members().objid), "host"]
    x["touch_hmcg"] = x.host.isin(touched)
    if not ((b.z > Z_MIN) & (b.z < Z_MAX) & (b.rmag <= H.RB_MAX)).all() or x.Nelig.min() < 4:
        raise ValueError("Supplement inconsistent with BGG or multiplicity selection")
    sdss = pd.read_pickle(DATA / "processed_sample.pkl")["SDSS_withAGN"].set_index("objid", verify_integrity=True)
    x["mass"] = x.objid.map(sdss.lgm.where(sdss.lgm.between(8, 12.5)))
    ssfr = x.objid.map(sdss.sSFR)
    valid = x.mass.notna() & ssfr.between(-25, -5)
    x["Q"] = np.where(valid, (ssfr <= _ssfr_boundary()(x.mass)).astype(float), np.nan)
    return x


def _quartets(pc, neighbours):
    members = pc[pc.eligible].sort_values(["host", "r", "objid"]).groupby("host").head(4)
    q = configuration_frame(members.assign(unit=members.host))
    flags = H.measure(q, pc).set_index("host")
    # Retain the full Lim sky search but remove other members of the same host.
    external = H.measure(q, q).set_index("host")
    internal = ~flags.isolated_host
    outside = ~external.isolated
    assert (flags.isolated == ~(internal | outside)).all()
    flags["internal_only"] = internal & ~outside
    flags["external_only"] = outside & ~internal
    flags["both"] = internal & outside
    b = q[q.sat == 0].set_index("host")
    s = q[q.sat == 1].join(flags[["compact", "isolated", "isolated_strict", *NEIGHBOURS]], on="host")
    s["far"] = s.host.map(neighbours.D4) >= DISTANCE_MPC
    s["zb"] = s.host.map(b.z)
    s["logN"] = np.log10(s.Nelig)
    s["m2"] = (s.mass - 9.8)**2
    s["radius"] = np.log10(s.r.clip(lower=15) / 120)
    s["hinge"] = s.radius.clip(lower=0)
    s["u"] = np.log10(s.r.clip(lower=15) / s.r200)
    s["bend"] = (s.u + .5).clip(lower=0)
    return s


NEIGHBOURS = ["internal_only", "external_only", "both"]


def _quartet_effects(s, local="isolated", *, size=False, split=False, halo=False):
    """Average predicted differences, keeping the three neighbour classes exclusive."""
    cols = ["mass", "m2", "zb", "M_BGG", "logN", "radius", "hinge"]
    if size:
        cols.append("ld")
    if halo:
        cols = ["mass", "m2", "zb", "halo", "logN", "u", "bend", "ld"]
    flags = ["compact", "far", *NEIGHBOURS] if split else ["compact", local, "far"]
    v = s[s.mass < 10].dropna(subset=["Q", *cols, *flags])
    x = v[cols].to_numpy(float)
    z = np.column_stack([np.ones(len(v)), (x - x.mean(0)) / x.std(0), v[flags].to_numpy(float)])
    y, w = v.Q.to_numpy(float), np.ones(len(v))
    beta = M.glm(z, y, w)
    cov = M.robust_cov(z, y, w, beta, v.host.to_numpy(), True)
    res = dict(hosts=s.host.nunique(), measured_hosts=v.host.nunique(), n=len(v),
               q=int(v.Q.sum()), covariates=cols, flags=flags)
    gradients = {}
    if split:
        res["isolated_hosts"] = v[v.isolated].host.nunique()
    for col, flag in enumerate(flags, 1 + len(cols)):
        a, b = z.copy(), z.copy()
        if flag in NEIGHBOURS:
            a[:, -len(NEIGHBOURS):] = 0
            b[:, -len(NEIGHBOURS):] = 0
        a[:, col], b[:, col] = 1, 0
        pa, pb = expit(a @ beta), expit(b @ beta)
        d = 100 * (pa - pb).mean()
        grad = 100 * ((pa * (1 - pa)) @ a - (pb * (1 - pb)) @ b) / len(v)
        margin = M.Z95 * np.sqrt(grad @ cov @ grad)
        res[flag] = dict(estimate=d, low=d - margin, high=d + margin)
        if flag in NEIGHBOURS:
            res[flag]["hosts"] = v[v[flag]].host.nunique()
            gradients[flag] = grad
    if split:
        delta = res["internal_only"]["estimate"] - res["external_only"]["estimate"]
        grad = gradients["internal_only"] - gradients["external_only"]
        margin = M.Z95 * np.sqrt(grad @ cov @ grad)
        res["inside_minus_outside"] = dict(estimate=delta, low=delta - margin, high=delta + margin)
    return res


def _crossed(arms, neighbours):
    u = pd.concat([frame.assign(arm=i) for i, frame in enumerate(arms)], ignore_index=True)
    if not u.objid.is_unique or u.groupby("host").arm.nunique().max() > 1:
        raise ValueError("Shared galaxy or host in the four populations")
    u = u.join(neighbours, on="host")
    assert u.D4.ge(DISTANCE_MPC).all()
    u["logD4"] = np.log10(u.D4)
    u["radius"] = np.log10(u.r.where(u.r > 0) / u.r200)
    results = {}
    groups = u[u.sat == 0][["host", "arm", "n", "dm", "Nelig", "D4", "neighbour", "abs_dv"]].copy()
    groups["arm"] = groups.arm.map(dict(enumerate(ARMS)))
    results["groups"] = {}
    for key in ARMS:
        b = groups[groups.arm == key]
        sat = u[(u.sat == 1) & u.host.isin(b.host)]
        results["groups"][key] = dict(
            hosts=len(b), size=b.dm.median(), richness=b.Nelig.median(), distance=b.D4.median(),
            poor=int((b.Nelig <= 6).sum()), radius=(sat.r / sat.r200).median(),
            by_n=b.n.value_counts().sort_index().to_dict(),
        )
    rich = ["mass", "z", "M_BGG", "logN", "logD4"]
    for measure, y, data in [("E", "E", u), ("low_Q", "Q", u[u.mass < 10]), ("all_Q", "Q", u)]:
        models = {}
        for name, cols in [("base", BASE), ("context", BASE + CONTEXT), ("multiplicity", BASE + ["n"]),
                           ("richness", rich), ("radial", rich + ["radius"])]:
            v = M.measured(data, y).dropna(subset=cols)
            if v.groupby("arm").size().reindex(range(4), fill_value=0).min() < 20:
                raise M.Unestimable("Too few satellites in an environment cell")
            result = M.four_arm_adjusted(v, cols, y, arms=ARMS, labels=list(DIFFERENCES),
                                         contrasts=np.array(list(DIFFERENCES.values())), reference=(0,))
            if name == "base":
                result["observed"] = {
                    ARMS[i]: dict(n=len(t), hosts=t.host.nunique(), events=int(t[y].sum()))
                    for i, t in v.groupby("arm")
                }
            models[name] = result
        results[measure] = models
    # Use the same objects for morphology and quenching within each mass bin.
    joint = u[u.sat == 1].dropna(subset=["E", "Q", *BASE])
    results["paired"] = {}
    for label, subset in [("low", joint[joint.mass < 10]), ("high", joint[joint.mass >= 10])]:
        estimates = {}
        for outcome in ("E", "Q", "fixed_E"):
            y, cols = ("Q", BASE + ["E"]) if outcome == "fixed_E" else (outcome, BASE)
            estimates[outcome] = M.four_arm_adjusted(
                subset, cols, y, arms=ARMS, labels=list(DIFFERENCES),
                contrasts=np.array(list(DIFFERENCES.values())), reference=(0,))
        estimates["observed"] = {
            ARMS[i]: dict(n=len(t), hosts=t.host.nunique(), E=int(t.E.sum()), Q=int(t.Q.sum()))
            for i, t in subset.groupby("arm")
        }
        results["paired"][label] = estimates
    return results, groups


def environment(P, hick, rebuild=False):
    """Re-select without using outcomes, then fit the exploratory comparisons."""
    extra = supplementary_hosts(P.pc, rebuild)
    # Ten numbered header lines plus one continuation in the SDSS(L) group file.
    groups = pd.read_csv(DATA / "SDSS(L) group.dat", sep=r"\s+", skiprows=11, header=None,
                         usecols=[0, 2, 3, 4, 5, 6], names=["host", "ra", "dec", "z", "mh", "nt"])
    # Convert the Lim log mass in solar masses / h as in Paper I, Eq. A11.
    lm180 = groups.set_index("host").mh - np.log10(COSMO.h)
    assert np.allclose(P.pc.logM_180, P.pc.host.map(lm180))
    means = extra.groupby("host").z.mean()
    mass = {h: lmass_200(lm180[h], z) for h, z in means.items()}
    extra["halo"] = extra.host.map(mass)
    extra["r200"] = extra.host.map({h: r_200_kpc(mass[h], z) for h, z in means.items()})
    d = neighbour_distances(groups.set_index("host", verify_integrity=True), set(P.pc.host) | set(extra.host))
    distant = d.index[d.D4 >= DISTANCE_MPC]
    cg_flags = pd.concat([hick["cg_whole"], hick["cg_embedded"]])
    cg_far = P.cg[P.cg.host.isin(distant)]
    cg = cg_far[cg_far.host.isin(cg_flags.loc[cg_flags.hmcg_like, "host"])]
    # Only the extended configurations have to exhaust the eligible host.
    wide = P.rg[P.rg.dm.between(*EXTENDED_KPC)].copy()
    wide_flags = H.measure(wide, P.pc)
    assert not wide_flags.compact.any()
    extended = wide[wide.host.isin(distant)]
    isolated = extended.host.isin(wide_flags.loc[wide_flags.isolated, "host"])
    cap = P.capped.merge(hick["candidates"], on=["host", "n"], validate="1:1")
    candidates = cap[cap.bright & cap.concordant & cap.compact & ~cap.isolated]
    original = S.QuotaSelector(candidates, P.targets, "NTX").select()
    subset = candidates[candidates.host.isin(distant) & ~candidates.host.isin(extended.host)]
    # Match the CG catalogue first. The reconstructed flags are a final check.
    selected = S.QuotaSelector(subset, S.geometry_targets(cg_far), "NTX").select()
    core = S.members_of(P.pool, selected)
    out, table = _crossed([cg, core, extended[isolated], extended[~isolated]], d)
    apertures = pd.concat([a[["host", "rg_arcsec", "isolated", "isolated_host"]]
                           for a in (cg_flags, selected, wide_flags)]).set_index(
        "host", verify_integrity=True)
    assert table.host.isin(apertures.index).all()
    table["isolated"] = table.host.map(apertures.isolated)
    table["internal_veto"] = ~table.host.map(apertures.isolated_host)
    assert table.isolated.eq(table.arm.isin(["cg", "extended_iso"])).all()
    z = P.pc.groupby("host").Yang_z_CMB_group.first().reindex(table.host).to_numpy()
    r200 = P.pc.groupby("host").r200.first().reindex(table.host).to_numpy()
    angle = np.deg2rad(3 * table.host.map(apertures.rg_arcsec).to_numpy() / 3600.)
    table["isolation_kpc"] = angle * COSMO.angular_diameter_distance(z).to_value("kpc")
    table["isolation_scaled"] = table.isolation_kpc / r200
    for key, t in table.groupby("arm"):
        out["groups"][key].update(isolation_kpc=t.isolation_kpc.median(), isolation_scaled=t.isolation_scaled.median(),
                                  external_only=int((~t.isolated & ~t.internal_veto).sum()))
    out["selection"] = dict(
        d_min=DISTANCE_MPC, size_kpc=EXTENDED_KPC, catalog_size=len(groups),
        distant_cg=cg_far.host.nunique(), wide=wide.host.nunique(), distant_wide=extended.host.nunique(),
        wide_isolated=int(wide_flags.isolated.sum()), internal_veto=int((~selected.isolated_host).sum()),
        distant_cores=int(hick["cores"].host.isin(distant).sum()),
        distant_failed=int((~hick["cores"].isolated & hick["cores"].host.isin(distant)).sum()),
        cg_n=cg_far.groupby("host").n.first().value_counts().to_dict(),
    )
    out["checks"] = {}
    retained = P.cores[~P.cores.host.isin(hick["cores"].loc[hick["cores"].hmcg_like, "host"])]
    for name, control in [("excluding_like", retained), ("nonisolated", S.members_of(P.pool, original))]:
        panel = M.panel(P.cg, control)
        out["checks"][name] = dict(hosts=control.host.nunique(), E=M.fit(panel, "E", BASE),
                                   low_Q=M.fit(panel[panel.mass < 10], "Q", BASE))
    out["regimes"] = {}
    for name, mask in [("strict", P.cg.iso_tot), ("fainter", P.cg.iso & ~P.cg.iso_tot), ("embedded", ~P.cg.iso)]:
        v = P.cg[mask & (P.cg.sat == 0)]
        out["regimes"][name] = dict(n=len(v), sigma=v.sigma.median(), distance=v.host.map(d.D4).median())
    out["radii"] = {}
    for name, v in [("cg", P.cg), ("core", P.cores), ("broad", P.broad)]:
        sat = v[v.sat == 1]
        out["radii"][name] = (sat.r / sat.r200).median()
    # Compare like-sized extended systems on either side of the external cut.
    far = wide.host.isin(distant)
    wide_panel = M.panel(wide[far], wide[~far])
    out["extended_far_near"] = M.fit(wide_panel[wide_panel.mass < 10], "Q",
                                     ["mass", "z", "M_BGG", "logN", "ld"])
    parent, supplement = _quartets(P.pc, d), _quartets(extra, d)
    out["quartets"] = {
        "parent": _quartet_effects(parent), "ordinary": _quartet_effects(parent[~parent.touch_hmcg]),
        "additional": _quartet_effects(supplement),
        "additional_ordinary": _quartet_effects(supplement[~supplement.touch_hmcg]),
        "additional_strict": _quartet_effects(supplement, "isolated_strict"),
    }
    out["neighbours"] = {}
    for key, s in [("parent", parent), ("additional", supplement)]:
        out["neighbours"][key] = dict(size=_quartet_effects(s, size=True),
                                      classes=_quartet_effects(s, size=True, split=True),
                                      ordinary_halo=_quartet_effects(s[~s.touch_hmcg], halo=True))
    # Visibility at a typical passive M/L, an illustration of luminosity selection
    # rather than a hard stellar-mass completeness limit.
    passive = P.pc[P.pc.eligible & (P.pc.rank_M > 1) & P.pc.Q.eq(1) & P.pc.mass.between(9.8, 10.8)]
    ml = passive.mass - (4.68 - passive.M_r) / 2.5
    log_ml = ml.median()
    log_ml_p84 = float(ml.quantile(0.84))
    out["visibility"] = dict(log_ml=log_ml, log_ml_p84=log_ml_p84, calibration=len(passive))
    for label, sample in [("cg", P.cg), ("core", P.cores), ("additional", supplement)]:
        low = M.measured(sample, "Q")
        low = low[low.mass < 10]
        visible = low.mass > (4.68 - low.M_BGG - DELTA_MAG) / 2.5 + log_ml
        out["visibility"][label] = dict(n=len(low), visible=int(visible.sum()))
        if label == "additional":
            out["quartets"]["visible"] = _quartet_effects(low[visible])
    # Keep the selected quartet members and flags intact for the extension.
    # No measurement cut has been made on these frames.
    return out, table, extra, (parent, supplement)
