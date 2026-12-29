"""Stellar-mass dependence in the main CG sample and a disjoint, fainter extension.

The two selections are never merged for the matched-core analysis. Ordinary
satellites for the projected-halo model exclude all catalogue HMCG hosts.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit
from . import halo as H, hickson as HK, models as M, host_membership, within_cg
from .common import BASE, COSMO, DATA, DELTA_MAG, M_LIM, V_disp_gapper, dr16, hmcg_members, hmcg_table, projected_kpc, _ssfr_boundary
from .hickson import C_KMS, lim_catalogue

COMBINED = H.SCALED + ["extra"]
# Regressors of the joint threshold-free fits: spline in log Mstar and mass-dependent environment.
_SPLINE = ["mass", "sp1", "sp2", "sp3", "zbg"]
SPLINE_HALO = _SPLINE + ["halo", "log_x", "bend_x", "cross_x", "extra", "m_logx", "m_halo", "m_extra"]
SPLINE_FLAT = _SPLINE + ["halo", "extra", "m_halo", "m_extra"]
SPLINE_KPC = _SPLINE + ["log_r", "bend_r", "extra", "m_logr", "m_extra"]
SPLINE_HOST_MASS = _SPLINE + ["logMstar_host", "log_r", "bend_r", "extra", "m_logr", "m_mstar_host", "m_extra"]
SPLINE_SINGLE = _SPLINE + ["halo", "log_x", "bend_x", "cross_x", "m_logx", "m_halo"]
EDGES = [-np.inf, 9.7, 10.0, 10.3, 10.6, np.inf]
LABELS = ["<9.7", "9.7–10.0", "10.0–10.3", "10.3–10.6", "≥10.6"]
KNOTS = [0.05, 0.275, 0.5, 0.725, 0.95]
N_FIELD, CANDIDATES = 60, 600
SATELLITE = ["objid", "host", "M_BGG", "r", "r200", "halo", "mass", "Q", "E", "Nelig", "cg", "sat", "z", "zbg", "lssfr"]
# Mass ranges of published comparisons, made without matching projected radius.
PUBLISHED = {"below_10": (-np.inf, 10.0), "10_to_10.5": (10.0, 10.5), "below_10.5": (-np.inf, 10.5)}


def _sdss(frame, sdss):
    """Common source for the extension, one-member groups and a sensitivity fit."""
    x = frame.copy()
    x["mass"] = x.objid.map(sdss.lgm.where(sdss.lgm.between(8, 12.5)))
    x["m2"] = (x.mass - 10.5) ** 2
    ss = x.objid.map(sdss.sSFR)
    x["lssfr"] = ss
    x["Q"] = np.where(
        x.mass.notna() & ss.between(-25, -5),
        (ss <= _ssfr_boundary()(x.mass.fillna(10))).astype(float),
        np.nan,
    )
    pe, ps = x.objid.map(sdss.p_E), x.objid.map(sdss.p_S)
    x["E"] = np.where(pe > 0.5, 1.0, np.where(ps > 0.5, 0.0, np.nan))
    return x


def extension_members(reg, extra):
    """Apply the group-level criteria before looking at any satellite property."""
    first = extra.sort_values(["host", "M_r", "objid"]).drop_duplicates("host").set_index("host")
    selected = reg[
        reg.identified
        & reg.nlim.eq(1)
        & reg.host.isin(first.index)
        & reg.all_eligible.eq(True)
        & reg.bgg.eq(reg.host.map(first.objid))
    ].copy()
    assert selected.host.is_unique and not selected.volume.any() and (selected.M1 >= M_LIM).all()
    ids = hmcg_members()
    members = ids.loc[ids.cg.isin(selected.cg), ["cg", "objid"]].rename(columns={"cg": "unit"})
    assert members.objid.is_unique and len(members) == selected.n.sum()
    gal = members.merge(extra, how="left", on="objid", validate="1:1")
    assert gal.host.notna().all() and gal.eligible.all()
    assert gal.host.eq(gal.unit.map(selected.set_index("cg").host)).all()
    gal["sat"] = gal.objid.ne(gal.host.map(first.objid)).astype(int)
    return selected, gal.sort_values(["unit", "sat", "M_r"])


def halo_terms(t):
    """Regressors of the halo and physical-radius models from the basic columns."""
    t = t.copy()
    t["m2"] = (t.mass - 10.5) ** 2
    t["logN"] = np.log10(t.Nelig)
    t["log_x"] = np.log10(t.r / t.r200)
    t["bend_x"] = (t.log_x + 0.5).clip(lower=0)
    t["cross_x"] = (t.halo - 13.2) * (t.log_x + 0.5)
    t["log_r"] = np.log10(t.r)
    t["bend_r"] = (t.log_r - 2.2).clip(lower=0)
    return t


def eligible_satellites(main, fainter):
    """Satellites of both luminosity ranges with the regressors of the halo models, measured or not."""
    t = pd.concat([main[SATELLITE].assign(extra=0), fainter[SATELLITE].assign(extra=1)], ignore_index=True)
    assert t.objid.is_unique and t.groupby("host").cg.nunique().max() == 1
    assert (t.r > 0).all() and (t.r200 > 0).all()
    return halo_terms(t)


def _catalogues(P, reg, extra, sdss):
    selected, gal = extension_members(reg, extra)
    first = pd.concat(
        [P.pc[P.pc.rank_M == 1], extra.sort_values(["host", "M_r", "objid"]).drop_duplicates("host")],
        ignore_index=True,
    ).set_index("host", verify_integrity=True)
    b = extra[
        extra.eligible
        & (extra.objid != extra.host.map(first.objid))
        & (~extra.touch_hmcg | extra.objid.isin(gal.objid))
    ].copy()
    b["cg"] = b.objid.isin(gal.objid).astype(int)
    b["sat"] = 1
    b["zbg"] = b.host.map(first.z)
    b = _sdss(b, sdss)
    a = H.satellites(P)
    all_sat = eligible_satellites(a, b)
    extra_m = extra.assign(mass=extra.objid.map(sdss.lgm.where(sdss.lgm.between(8, 12.5))))
    elig_m = pd.concat([P.pc[P.pc.eligible][["host", "mass"]], extra_m[extra_m.eligible][["host", "mass"]]])
    mstar_host = elig_m.dropna(subset=["mass"]).groupby("host").mass.apply(lambda s: np.log10(np.sum(10.0 ** s)))
    # The BGG of a restored CG (negative host) often has no spectrum and thus no stellar mass.
    all_sat["logMstar_host"] = all_sat.host.map(mstar_host[mstar_host.index > 0])
    common = all_sat.dropna(subset=["Q", "E", *COMBINED])
    uniform = _sdss(all_sat, sdss).dropna(subset=["Q", "E", *COMBINED])
    meta = dict(
        hosts=len(selected),
        main_hosts=P.cg.host.nunique(),
        total_hosts=P.cg.host.nunique() + len(selected),
        by_n=selected.n.value_counts().to_dict(),
        bright=selected.M1.min(),
        faint=selected.M1.max(),
        ctrl_hosts=extra.loc[~extra.touch_hmcg, "host"].nunique(),
        excluded_hmcg_hosts=int(extra.loc[extra.touch_hmcg, "host"].nunique() - len(selected)),
        eligible=int(gal.sat.sum()),
        ordinary_satellites=int((b.cg == 0).sum()),
    )
    assert meta["hosts"] + meta["ctrl_hosts"] + meta["excluded_hmcg_hosts"] == extra.host.nunique()
    gal = _sdss(gal, sdss)
    return meta, gal, common, uniform, first, a, all_sat.dropna(subset=["Q", *COMBINED]), b


def _diff(t, y, cols, weights=None):
    return H._difference(*H._predictions(t, y, cols, 1 - t.cg, weights=weights))


def _contrasts(t, cols):
    """Use one clustered influence per host, including across mass ranges."""
    out = {}
    scores = {}
    for key, v in [("low", t[t.mass < 10]), ("high", t[t.mass >= 10])]:
        a = v[v.cg == 1]
        scores[key] = {y: _diff(v, y, cols) for y in ["Q", "E"]}
        out[key] = dict(
            n=len(a),
            hosts=a.host.nunique(),
            controls=len(v) - len(a),
            events=int(a.Q.sum()),
            observed=100 * a.Q.mean(),
            expected=100 * a.Q.mean() - scores[key]["Q"][0],
            **{y: H._interval(s) for y, s in scores[key].items()}
        )
    out["change"] = {y: H._interval(H._difference(scores["high"][y], scores["low"][y])) for y in ["Q", "E"]}
    return out


def _radius(t):
    """Compare the two fits on identical satellites, pairing influences by host."""
    flat = [c for c in COMBINED if c not in ("log_x", "bend_x", "cross_x")]
    out = {}
    for key, (low, high) in PUBLISHED.items():
        v = t[(t.mass >= low) & (t.mass < high)]
        out[key] = {
            "without": M.fit(v, "Q", flat),
            "with": M.fit(v, "Q", COMBINED),
            "shift": H._interval(H._difference(_diff(v, "Q", COMBINED), _diff(v, "Q", flat))),
        }
    return out


def _velocities(t):
    """Could projection or first infall produce the low-mass quenching deficit?

    Interlopers beyond about eight virial radii are spread evenly in velocity
    (Mamon et al. 2010) and satellites crossing the inner halo for the first
    time are fast. Both would raise the offsets from the BGG in CGs. Nearer
    interlopers have offsets like those of satellites and go undetected.
    """
    low = t[t.mass < 10].copy()
    v200 = 10 * COSMO.H(low.zbg.to_numpy()).value / 1000 * low.r200  # circular velocity at r200c
    low["speed"] = C_KMS * (low.z - low.zbg).abs() / (1 + low.zbg) / v200
    low["beyond"] = (low.speed > 1).astype(float)
    cut = low.speed[low.cg == 1].median()
    halves = {"slow": low[low.speed <= cut], "fast": low[low.speed > cut]}
    scores = {key: _diff(v, "Q", COMBINED) for key, v in halves.items()}
    out = dict(
        cut=cut,
        speed=M.fit(low, "speed", COMBINED),
        beyond=H._interval(_diff(low, "beyond", COMBINED)),
        slow_minus_fast=H._interval(H._difference(scores["slow"], scores["fast"])),
    )
    for key, v in halves.items():
        a = v[v.cg == 1]
        out[key] = dict(
            n=len(a), events=int(a.Q.sum()), controls=len(v) - len(a), **H._interval(scores[key])
        )
    for key, flag in [("main", 0), ("extension", 1)]:
        out["speed_" + key] = M.fit(low[low.extra == flag], "speed", H.SCALED)
    return out


def _direct_support(t, iso):
    """Use exactly the same CG targets for two direct ordinary comparisons."""
    result, shared = {}, set()
    for key, flag in [("main", 0), ("extension", 1)]:
        result[key] = {}
        for side, high in [("low", False), ("high", True)]:
            v = t[(t.extra == flag) & (t.mass.ge(10) == high)]
            ordinary = v[v.cg == 0]
            restricted = ordinary[ordinary.host.map(iso)]
            cg = v[v.cg == 1]
            targets, _ = H._match_indices(cg, restricted)
            common = pd.concat([cg.iloc[targets], ordinary], ignore_index=True)
            row = dict(
                all=H._matching(v),
                same_targets=H._matching(common),
                isolated=H._matching(common[(common.cg == 1) | common.host.map(iso)]),
            )
            assert row["same_targets"]["n"] == row["isolated"]["n"] == len(targets)
            shared.update(cg.iloc[targets].objid)
            result[key][side] = row
    return result, shared


def _ordinary_isolation(t, quartets, P=None, extra=None, hick=None, ts=None, sp_scaled=None):
    flags = pd.concat(
        [x[["objid", "host", "ld", "isolated", "compact", "far", "bend", "u"]] for x in quartets]
    )
    # Restored CGs (completed.py) have no Lim host. Only ordinary hosts need these flags.
    assert t[t.cg == 0].host.isin(flags.host).all()
    hosts = t.host.unique()
    iso = flags.groupby("host").isolated.first().reindex(hosts, fill_value=False)
    q = t[(t.cg == 0) & (t.mass < 10)].merge(flags, on=["host", "objid"], validate="1:1")
    cols = H.HALO + ["logN", "u", "bend", "ld", "compact", "far"]
    results = {}
    for name, v, design in [
        ("parent", q[q.extra == 0], cols),
        ("additional", q[q.extra == 1], cols),
        ("both", q, cols + ["extra"]),
    ]:
        scores = {
            y: H._difference(*H._predictions(v, y, design, (~v.isolated).astype(int), full_reference=True))
            for y in ["Q", "E"]
        }
        results[name] = dict(
            n=len(v),
            hosts=v.host.nunique(),
            Q=H._interval(scores["Q"]),
            E=H._interval(scores["E"]),
            difference=H._interval(H._difference(scores["Q"], scores["E"])),
        )
    isolated = t[(t.cg == 1) | t.host.map(iso)]
    results["isolated_hosts"] = _contrasts(isolated, COMBINED)
    results["direct"], shared = _direct_support(t, iso)
    strict = pd.concat(quartets).groupby("host").isolated_strict.first().reindex(hosts, fill_value=False)
    results["strict_rich"] = _contrasts(t[(t.cg == 1) | t.host.map(strict)], COMBINED + ["logN"])
    results["strict_only"] = _contrasts(t[(t.cg == 1) | t.host.map(strict)], COMBINED)
    # Ordinary host and satellite counts under local isolation.
    hc = {}
    for name, fl in [("main", 0), ("extension", 1), ("combined", None)]:
        sub = t[t.cg == 0] if fl is None else t[(t.cg == 0) & (t.extra == fl)]
        sub_i = sub[sub.host.map(iso)]
        hc[name] = dict(
            total_hosts=int(sub.host.nunique()),
            total_sats=int(len(sub)),
            iso_hosts=int(sub_i.host.nunique()),
            iso_sats=int(len(sub_i)),
            iso_low=int((sub_i.mass < 10).sum()),
            iso_high=int((sub_i.mass >= 10).sum()),
        )
    results["host_counts"] = hc
    if ts is not None and sp_scaled is not None:
        results["isolated_continuous"] = M.mass_interaction(
            _spline_terms(isolated), "Q", sp_scaled, split=10.0
        )
    if P is not None and extra is not None and sp_scaled is not None:
        results["fixed_aperture"] = _fixed_aperture_isolation(P, extra, t, sp_scaled)
    if P is not None and hick is not None:
        hcores = hick["cores"]
        iso_hosts = set(hcores.loc[hcores.isolated, "host"])
        p_ic = M.panel(P.cg, P.cores[P.cores.host.isin(iso_hosts)])
        ic_out = dict(
            n_isolated=int(hcores.isolated.sum()),
            n_compact=int(hcores.compact.sum()),
            n_hmcg_like=int(hcores.hmcg_like.sum()),
        )
        for side, mask in [("all", p_ic.mass.notna()), ("low", p_ic.mass < 10), ("high", p_ic.mass >= 10)]:
            ic_out[side] = {y: M.fit(p_ic[mask], y, BASE, min_arm=10) for y in ("Q", "E")}
        results["isolated_cores"] = ic_out
    # The same CG satellites against isolated hosts minus against all ordinary hosts.
    results["isolated_shift"] = {
        key: {
            y: H._interval(H._difference(_diff(isolated[a], y, COMBINED), _diff(t[b], y, COMBINED)))
            for y in ["Q", "E"]
        }
        for key, a, b in [
            ("low", isolated.mass < 10, t.mass < 10),
            ("high", isolated.mass >= 10, t.mass >= 10),
        ]
    }
    return results, shared


def _fixed_aperture_flags(pc_frame, frac_r200, tol=HK.TOLERANCE):
    """Test whether any other concordant galaxy within 3 - tol mag lies inside frac_r200 * r200c
    of the central quartet's enclosing-circle centre."""
    lim = lim_catalogue()
    lim_tree = HK._lim_tree()
    logl_lim = lim.set_index("objid").logL
    cols = ["objid", "host", "RA", "Dec", "z", "rmag", "Lum", "r200", "Yang_z_CMB_group"]
    elig_q = pc_frame[pc_frame.eligible].sort_values(["host", "r", "objid"]).groupby("host").head(4)
    by_host = {h: q for h, q in pc_frame[cols].groupby("host")}
    gal = pc_frame[cols].set_index("objid")
    iso_map = {}
    for host, g in elig_q.groupby("host"):
        m = gal.loc[g.objid.to_numpy()]
        rb = float(m.rmag.min())
        brightest = m.rmag.idxmin()
        cz = C_KMS * m.z.to_numpy()
        vmed = float(np.median(cz))
        ra0, dec0 = float(m.RA.mean()), float(m.Dec.mean())
        p = HK.tangent(m.RA, m.Dec, ra0, dec0)
        centre, _ = HK.smallest_circle(p)
        z_grp = float(m.Yang_z_CMB_group.iloc[0])
        r200 = float(m.r200.iloc[0])
        da_kpc = COSMO.angular_diameter_distance(z_grp).to_value("kpc")
        ap_arcsec = float(np.rad2deg(frac_r200 * r200 / da_kpc) * 3600.0)
        q = by_host[host]
        q = q[~q.objid.isin(g.objid) & (np.abs(C_KMS * q.z - vmed) <= HK.DV_MAX)]
        dq = np.linalg.norm(HK.tangent(q.RA, q.Dec, ra0, dec0) - centre, axis=1)
        bad_host = bool(np.any((dq <= ap_arcsec) & ((q.rmag.to_numpy() - rb) <= HK.RANGE - tol)))
        c_ra, c_dec = HK._centre_sky(centre, ra0, dec0)
        chord = 2 * np.sin(np.deg2rad(ap_arcsec / 3600.0) / 2) * 1.0001
        idx = lim_tree.query_ball_point(HK._unit(c_ra, c_dec), chord)
        o = lim.iloc[idx]
        o = o[(o.limgroup != host) & (np.abs(C_KMS * o.z - vmed) <= HK.DV_MAX)]
        do = np.linalg.norm(HK.tangent(o.RA, o.Dec, ra0, dec0) - centre, axis=1)
        lb = float(logl_lim.get(brightest, np.log10(m.Lum.max()) - 0.32))
        bad_ext = bool(np.any((do <= ap_arcsec) & ((-2.5 * (o.logL.to_numpy() - lb)) <= HK.RANGE - tol)))
        iso_map[host] = not (bad_host or bad_ext)
    return pd.Series(iso_map)


def _fixed_aperture_isolation(P, extra, t, sp_scaled, fracs=(0.72, 1.0)):
    """Isolate ordinary hosts using a fixed virial-radius aperture (matching CGs' 0.72 r200c)."""
    out = {}
    ordinary = t.host[t.cg == 0]
    frames = [frame[frame.host.isin(ordinary)] for frame in (P.pc, extra)]
    for frac in fracs:
        key = f"r{int(round(100 * frac)):03d}"
        fa = pd.concat([_fixed_aperture_flags(frame, frac) for frame in frames])
        sub = t[(t.cg == 1) | t.host.map(fa).eq(True)]
        ord_sub = sub[sub.cg == 0]
        res = _contrasts(sub, COMBINED)
        res["ord_hosts"] = int(ord_sub.host.nunique())
        res["ord_main_hosts"] = int(ord_sub[ord_sub.extra == 0].host.nunique())
        res["ord_ext_hosts"] = int(ord_sub[ord_sub.extra == 1].host.nunique())
        res["ord_sats"] = int(len(ord_sub))
        res["shift"] = {
            side: {
                y: H._interval(H._difference(_diff(sub[a], y, COMBINED), _diff(t[b], y, COMBINED)))
                for y in ["Q", "E"]
            }
            for side, a, b in [
                ("low", sub.mass < 10, t.mass < 10),
                ("high", sub.mass >= 10, t.mass >= 10),
            ]
        }
        res["continuous"] = M.mass_interaction(_spline_terms(sub), "Q", sp_scaled, split=10.0)
        out[key] = res
    return out


def _morphology(a):
    low = a[a.mass < 10].dropna(subset=["E", "Q", *H.SCALED])
    shared_all = a.dropna(subset=["E", "Q", "DS", "sersic", *H.SCALED])
    shared = shared_all[shared_all.mass < 10]
    shared_high = shared_all[shared_all.mass >= 10]
    scores = {y: _diff(shared, y, H.SCALED) for y in ["E", "Q", "DS", "sersic"]}
    scores_high = {y: _diff(shared_high, y, H.SCALED) for y in ["E", "Q", "DS", "sersic"]}
    cases = low[(low.cg == 1) & (low.E == 1) & (low.Q == 0)].sort_values("unit")
    result = dict(
        n=int((shared.cg == 1).sum()),
        controls=int((shared.cg == 0).sum()),
        n_high=int((shared_high.cg == 1).sum()),
        controls_high=int((shared_high.cg == 0).sum()),
        cases=len(cases),
        small_ng=int((cases.ng < 2).sum()),
        early=int(low[low.cg == 1].E.sum()),
        sersic_minus_E=H._interval(H._difference(scores["sersic"], scores["E"])),
        Q_at_sersic=M.fit(shared, "Q", H.SCALED + ["sersic"]),
        active=M.fit(low[low.Q == 0], "lssfr", H.SCALED),
        shared_high={y: H._interval(s) for y, s in scores_high.items()},
        shared_change={
            y: H._interval(H._difference(scores_high[y], scores[y])) for y in ["E", "Q", "DS", "sersic"]
        },
        **{y: H._interval(s) for y, s in scores.items()}
    )
    return (
        result,
        cases[
            [
                "unit",
                "host",
                "objid",
                "RA",
                "Dec",
                "z",
                "mass",
                "lssfr",
                "p_E",
                "p_S",
                "ng",
                "TType",
                "ew_ha",
                "dn4000",
                "petroR50_r",
            ]
        ],
    )


def _spirals(low):
    out = {}
    for k, name in [(0, "S"), (1, "E")]:
        v = low[low.E == k]
        a, b = v[v.cg == 1], v[v.cg == 0]
        x = b[COMBINED]

        def mat(frame):
            return np.column_stack([np.ones(len(frame)), (frame[COMBINED] - x.mean()) / x.std()])

        beta = M.glm(mat(b), b.Q.to_numpy(), np.ones(len(b)))
        out[name] = dict(
            n=len(a),
            events=int(a.Q.sum()),
            expected=float(expit(mat(a) @ beta).sum()),
            contrast=M.fit(v, "Q", COMBINED, min_arm=10),
        )
    out["Q_at_E"] = M.fit(low, "Q", COMBINED + ["E"])
    return out


def _spline(m, controls):
    """Nonlinear terms of a restricted cubic spline in log Mstar, with knots from ordinary satellites."""
    a, b, c, d, e = controls.mass.quantile(KNOTS)

    def curve(k):
        return (
            np.maximum(m - k, 0) ** 3
            - (e - k) / (e - d) * np.maximum(m - d, 0) ** 3
            + (d - k) / (e - d) * np.maximum(m - e, 0) ** 3
        ) / (e - a) ** 2

    return curve(a), curve(b), curve(c)


def _spline_terms(frame, controls=None):
    """Restricted cubic spline in log Mstar (ordinary knots) and mass-by-environment terms."""
    controls = frame[frame.cg == 0] if controls is None else controls
    m = frame.mass.to_numpy()
    out = frame.copy()
    out["sp1"], out["sp2"], out["sp3"] = _spline(m, controls)
    out["m_logx"] = (m - 10.0) * out.log_x.to_numpy()
    out["m_logr"] = (m - 10.0) * out.log_r.to_numpy()
    out["m_halo"] = (m - 10.0) * (out.halo.to_numpy() - 13.2)
    out["m_mstar_host"] = (m - 10.0) * (out.logMstar_host.to_numpy() - 11.2)
    out["m_extra"] = (m - 10.0) * out.extra.to_numpy()
    return out


def _curvature(frame, cols):
    """Test a quadratic CG x (log Mstar - 10)^2 term and the joint 2-dof mass interaction."""
    from scipy.stats import chi2, norm

    d = M.Design(frame.assign(mass_offset=frame.mass - 10.0), "Q", cols, slope="mass_offset")
    X2 = np.column_stack([d.X, ((d.v.mass - 10.0) ** 2 * d.v.cg).to_numpy()])
    b = M.glm(X2, d.yv, d.w, True)
    cov = M.robust_cov(X2, d.yv, d.w, b, d.hosts, True)
    se = float(np.sqrt(cov[-1, -1]))
    se_lin = float(np.sqrt(cov[-2, -2]))
    wald = float(b[-2:] @ np.linalg.solve(cov[-2:, -2:], b[-2:]))
    return dict(
        beta=float(b[-1]),
        se=se,
        beta_low=float(b[-1] - M.Z95 * se),
        beta_high=float(b[-1] + M.Z95 * se),
        p=float(2 * norm.sf(abs(b[-1] / se))),
        beta_lin=float(b[-2]),
        se_lin=se_lin,
        beta_lin_low=float(b[-2] - M.Z95 * se_lin),
        beta_lin_high=float(b[-2] + M.Z95 * se_lin),
        chi2_joint=wald,
        p_joint=float(chi2.sf(wald, 2)),
    )


def _surface_brightness_check(P, gal, t, available, log_ml, log_ml_p84):
    """Test sensitivity of the low-mass deficit to the HMCG surface-brightness cut mu <= 26.33
    at fixed enclosing-circle geometry, subtracting individual or collective low-mass flux."""
    h = hmcg_members()
    h["flux"] = 10.0 ** (-0.4 * h.r0)
    h["frac"] = h.flux / h.groupby("cg").flux.transform("sum")
    orig = hmcg_table()
    h["mu"] = h.cg.map(orig.mu)
    h["mu_no_self"] = h.mu - 2.5 * np.log10(1.0 - h.frac)
    members = pd.concat([P.cg[["unit", "objid"]], gal[["unit", "objid"]]])
    members = members.merge(h, left_on=["unit", "objid"], right_on=["cg", "objid"], validate="1:1")
    by_id = members.set_index("objid")
    low = t[t.mass < 10].copy()
    low["pass_self"] = low.objid.map(by_id.mu_no_self) <= HK.MU_MAX
    small = available[(available.cg == 1) & (available.mass < 10)]
    fsmall = by_id.loc[small.objid].groupby("unit").frac.sum()
    mu_coll = orig.mu - 2.5 * np.log10(1.0 - fsmall)
    low["pass_coll"] = low.objid.map(by_id.unit).map(mu_coll) <= HK.MU_MAX
    out = {}
    for key, ml in [("all", None), ("visible", log_ml), ("visible_p84", log_ml_p84)]:
        z = low if ml is None else low[low.mass >= (4.68 - low.M_BGG - DELTA_MAG) / 2.5 + ml]
        out[key] = {
            "individual": M.fit(z[(z.cg == 0) | z.pass_self], "Q", COMBINED, min_arm=8),
            "collective": M.fit(z[(z.cg == 0) | z.pass_coll], "Q", COMBINED, min_arm=8),
        }
    # Quenched early types above the division, without the satellites whose light their group needs.
    high = t[t.mass >= 10].assign(joint=lambda v: v.Q * v.E)
    keep = high.cg.eq(0) | high.objid.map(by_id.mu_no_self).le(HK.MU_MAX)
    out["high"] = dict(n=int(high.cg[keep].sum()), removed=int((~keep).sum()), **H._interval(_diff(high[keep], "joint", COMBINED)))
    return out


def _multiplicity_check(P, gal, t, ts, sp_scaled):
    """Compare CG quartets (N=4) and richer CGs (N>=5) at low and high stellar mass."""
    cg_n = {}
    for h, grp in P.cg.groupby("host"):
        cg_n[h] = int(grp.n.iloc[0])
    for h, grp in gal.groupby("host"):
        cg_n[h] = int(len(grp))
    tm = t.assign(cg_n=t.host.map(cg_n))
    tsm = ts.assign(cg_n=ts.host.map(cg_n))
    out = {}
    for name, df, cols in [("main", tm[tm.extra == 0], H.SCALED), ("extension", tm[tm.extra == 1], H.SCALED), ("combined", tm, COMBINED)]:
        block = {}
        for side, mask in [("low", df.mass < 10), ("high", df.mass >= 10)]:
            sub = df[mask]
            block[side] = {}
            for mkey, cond in [("quartets", sub.cg_n == 4), ("richer", sub.cg_n >= 5)]:
                u = sub[(sub.cg == 0) | ((sub.cg == 1) & cond)]
                block[side][mkey] = M.fit(u, "Q", cols, min_arm=5)
        out[name] = block
    # Direct 3-arm difference at low mass in the combined sample (N=4 minus N>=5), for the satellites of the
    # quartets: the arm with code 0 sets the covariates of the standardisation.
    sub = tm[tm.mass < 10]
    codes = np.where(sub.cg == 0, 2, np.where(sub.cg_n == 4, 0, 1))
    out["combined_low_diff"] = H._interval(H._difference(*H._predictions(sub, "Q", COMBINED, codes)[:2]))
    out["continuous"] = {
        "quartets": M.mass_interaction(tsm[(tsm.cg == 0) | (tsm.cg_n == 4)], "Q", sp_scaled, split=10.0),
        "richer": M.mass_interaction(tsm[(tsm.cg == 0) | (tsm.cg_n >= 5)], "Q", sp_scaled, split=10.0),
    }
    return out


# Regressors at fixed projected radius in kpc, for CGs without a common halo mass.
KPC = ["mass", "m2", "zbg", "log_r", "bend_r", "extra"]


def unflagged_hmcgs(reg, sdss, hmcgs=None):
    """Members of the unflagged HMCGs, with DR16 measurements and projected radii from the apparent brightest one.

    ``hmcgs`` lists the HMCGs in the redshift range, by default those with a group redshift inside it.
    Also return their rows of the registry.
    """
    hm = hmcg_members()
    htab = hmcg_table()
    h0 = reg[reg.flag.eq(0)].copy()
    h0["zz"] = h0.cg.map(htab.zz)
    h0["m1"] = h0.cg.map(htab.m1)
    h0["M1_h"] = h0.m1 - COSMO.distmod(h0.zz.to_numpy()).value
    h0_z = h0[h0.zz.between(0.005, 0.045236) if hmcgs is None else h0.cg.isin(hmcgs)].copy()
    g = hm[hm.cg.isin(h0_z.cg)].copy().sort_values(["cg", "r0", "objid"])
    g["rk"] = g.groupby("cg").cumcount() + 1
    bgg = g[g.rk == 1].set_index("cg")
    g["zbg"] = g.cg.map(bgg.z0)
    g["r"] = projected_kpc(g.ra0, g.dec0, g.cg.map(bgg.ra0), g.cg.map(bgg.dec0), g.zbg)
    g = _sdss(g, sdss)
    g["M1_h"] = g.cg.map(h0_z.set_index("cg").M1_h)
    g["log_sigma"] = np.log10(g.cg.map(htab.sig))
    g["extra"] = (g.M1_h >= M_LIM).astype(int)
    g["host"] = -g.cg
    g["cg"] = 1
    g["sat"] = (g.rk > 1).astype(int)
    g["m2"] = (g.mass - 10.5) ** 2
    g["log_r"] = np.log10(g.r.where(g.r > 0))
    g["bend_r"] = (g.log_r - 2.2).clip(lower=0)
    return g, h0_z


def _unselected_hmcg_check(P, reg, gal, uniform, sdss, hmcgs=None):
    """Physical-radius (kpc) quenching contrasts adding multi-host HMCGs and those with incomplete matches.

    ``left_out`` holds every HMCG that the main comparison does not use, and ``selected_minus_left_out`` sets
    both groups of HMCGs against the same ordinary satellites.
    """
    htab = hmcg_table()
    g, h0_z = unflagged_hmcgs(reg, sdss, hmcgs)
    main_cgs = set(reg.loc[reg.final, "cg"])
    ext_cgs = set(gal.unit.unique())
    sel_cgs = main_cgs | ext_cgs
    left_out = set(h0_z.cg) - sel_cgs
    dropped_cgs = set(h0_z[~h0_z.all_found].cg)
    multi_cgs = set(h0_z[h0_z.all_found & h0_z.nlim.gt(1)].cg)
    diff_bgg_cgs = set(h0_z[h0_z.all_found & h0_z.nlim.eq(1) & ~h0_z.cg.isin(sel_cgs)].cg)

    ord_u = uniform[uniform.cg == 0].copy()
    cols_kpc = KPC
    cg_sat = g[(g.rk > 1) & (g.r > 0)].dropna(subset=["Q", "E", "mass", "zbg", "log_r"])
    out = dict(
        n_total_clean=int(len(h0_z)),
        n_selected=int(h0_z.cg.isin(sel_cgs).sum()),
        n_left_out=int(len(left_out)),
        n_dropped=int(len(dropped_cgs)),
        n_multi=int(len(multi_cgs)),
        n_diff_bgg=int(len(diff_bgg_cgs)),
        med_sigma_selected=float(htab.loc[sorted(sel_cgs), "sig"].median()),
        med_sigma_dropped=float(htab.loc[sorted(dropped_cgs), "sig"].median()),
        med_sigma_left_out=float(htab.loc[sorted(left_out), "sig"].median()),
    )
    for key, keep in [
        ("selected", sel_cgs),
        ("plus_multi", sel_cgs | multi_cgs),
        ("plus_dropped", sel_cgs | dropped_cgs),
        ("all_excl_diff_bgg", set(h0_z.cg) - diff_bgg_cgs),
        ("all_257", set(h0_z.cg)),
        ("left_out", left_out),
        ("only_multi", multi_cgs),
        ("not_multi", left_out - multi_cgs),
        ("only_dropped", dropped_cgs),
    ]:
        c_sub = cg_sat[cg_sat.host.isin({-x for x in keep})]
        comb = pd.concat(
            [c_sub[["host", "cg", "sat", "Q", "E", *cols_kpc]], ord_u[["host", "cg", "sat", "Q", "E", *cols_kpc]]],
            ignore_index=True,
        )
        out[key] = _contrasts(comb, cols_kpc)

    # Selected minus left-out CGs, at the covariates of the selected ones.
    both = pd.concat([cg_sat, ord_u], ignore_index=True).dropna(subset=["Q", "E", *cols_kpc])
    both["code"] = np.where(both.cg == 0, 2, both.host.isin({-x for x in left_out}))

    def gap(v, y, cols):
        return H._interval(H._difference(*H._predictions(v, y, cols, v.code)[:2]))

    low = both[both.mass < 10]
    out["selected_minus_left_out"] = {
        key: {y: gap(v, y, cols_kpc) for y in ("Q", "E")} for key, v in [("low", low), ("high", both[both.mass >= 10])]
    }
    # The same between CG satellites alone, without and with the HMCG velocity dispersion held fixed.
    out["same_dispersion"] = {
        key: gap(low[low.cg == 1], "Q", cols_kpc + extra) for key, extra in [("free", []), ("fixed", ["log_sigma"])]
    }
    # Main-volume 24 multi-host HMCGs (108 -> 84) raw counts.
    multi24 = set(reg[reg.volume & ~reg.single].cg)
    m24 = g[(g.host.isin({-x for x in multi24})) & (g.rk > 1) & (g.mass < 10) & g.Q.notna()]
    m24_e = m24[m24.E.notna()]
    out["multi_main_24"] = dict(
        cgs=len(multi24),
        low_n_q=int(len(m24)),
        low_q=int(m24.Q.sum()),
        low_n_qe=int(len(m24_e)),
        low_q_qe=int(m24_e.Q.sum()),
    )
    return out


def _radial_profile(t):
    """Direct radial profiles f_Q(x) for CGs and ordinary satellites, plus continuous model curve."""
    cg_edges = [0.0, *H.CG_RADIAL_EDGES, np.inf]
    ord_edges = [0.0, 0.15, 0.30, 0.50, 0.80, 1.20, np.inf]
    grid_x = np.geomspace(0.05, 1.8, 60)
    rows_prof = []
    dist_frames = []
    summary = {}
    for side, mask in [("low", t.mass < 10), ("high", t.mass >= 10)]:
        sub = t[mask].copy()
        sub["x"] = sub.r / sub.r200
        a = sub[sub.cg == 1].reset_index(drop=True)
        b = sub[sub.cg == 0].reset_index(drop=True)
        dist_frames.append(sub[["cg", "x"]].assign(mass_bin=side))
        summary[side] = dict(
            cg_med_x=float(a.x.median()),
            cg_q25_x=float(a.x.quantile(0.25)),
            cg_q75_x=float(a.x.quantile(0.75)),
            ord_med_x=float(b.x.median()),
            ord_q25_x=float(b.x.quantile(0.25)),
            ord_q75_x=float(b.x.quantile(0.75)),
        )
        # 1) For each CG bin also predict the ordinary fraction at the actual
        # radii and covariates in that bin. The continuous curve below instead
        # fixes the mix of satellites across radii. Both use the same fit.
        xc_b = b[COMBINED].to_numpy(float)
        mu_c, sd_c = xc_b.mean(0), xc_b.std(0)
        Xc = np.column_stack([np.ones(len(b)), (xc_b - mu_c) / sd_c])
        obs_b = b.Q.to_numpy(float)
        beta_c = M.glm(Xc, obs_b, np.ones(len(b)), True)
        cov_c = M.robust_cov(Xc, obs_b, np.ones(len(b)), beta_c, b.host.to_numpy(), True)

        def average_prediction(frame):
            design = np.column_stack([np.ones(len(frame)), (frame[COMBINED].to_numpy(float) - mu_c) / sd_c])
            p = expit(design @ beta_c)
            avg = 100 * p.mean()
            grad = 100 * (p * (1 - p)) @ design / len(frame)
            half = M.Z95 * np.sqrt(grad @ cov_c @ grad)
            return avg, max(0., avg - half), min(100., avg + half)

        for k, (lo, hi) in enumerate(zip(cg_edges[:-1], cg_edges[1:])):
            sc = a[(a.x >= lo) & (a.x < hi)]
            ci_lo, ci_hi = _fraction_interval(sc.Q, sc.host)
            local, local_lo, local_hi = average_prediction(sc)
            rows_prof.append(
                dict(
                    mass_bin=side, kind="cg_bin", idx=k, x=float(sc.x.median()),
                    n=int(len(sc)), events=int(sc.Q.sum()),
                    frac=float(100 * sc.Q.mean()), lo=float(ci_lo), hi=float(ci_hi),
                    local=local, local_lo=local_lo, local_hi=local_hi,
                )
            )
        # 2) Ordinary radial bins standardised to the CG covariate mix (mass, m2, zbg, halo, extra).
        bin_idx = np.clip(np.digitize(b.x, ord_edges[1:-1]), 0, len(ord_edges) - 2)
        cov_cols = ["mass", "m2", "zbg", "halo", "extra"]
        xm_b = b[cov_cols].to_numpy(float)
        mu, sd = xm_b.mean(0), xm_b.std(0)
        xb_std = (xm_b - mu) / sd
        xa_std = (a[cov_cols].to_numpy(float) - mu) / sd
        k_bins = len(ord_edges) - 1
        des_b = np.column_stack([np.eye(k_bins)[bin_idx], xb_std])
        beta_b = M.glm(des_b, obs_b, np.ones(len(b)), True)
        cov_b = M.robust_cov(des_b, obs_b, np.ones(len(b)), beta_b, b.host.to_numpy(), True)
        for k, (lo, hi) in enumerate(zip(ord_edges[:-1], ord_edges[1:])):
            so = b[bin_idx == k]
            mat_k = np.column_stack([np.tile(np.eye(k_bins)[k], (len(xa_std), 1)), xa_std])
            pk = expit(mat_k @ beta_b)
            est = float(100 * pk.mean())
            grad = 100 * (pk * (1 - pk)) @ mat_k / len(xa_std)
            half = float(M.Z95 * np.sqrt(grad @ cov_b @ grad))
            rows_prof.append(
                dict(
                    mass_bin=side, kind="ord_bin", idx=k, x=float(so.x.median()),
                    n=int(len(so)), events=int(so.Q.sum()),
                    frac=est, lo=max(0.0, est - half), hi=min(100.0, est + half),
                )
            )
        # 3) Continuous ordinary halo-model curve evaluated across grid_x at CG covariates.
        for k, xg in enumerate(grid_x):
            lx = np.log10(xg)
            bx = max(0.0, lx + 0.5)
            ag = a.copy()
            ag["log_x"] = lx
            ag["bend_x"] = bx
            ag["cross_x"] = (ag.halo - 13.2) * (lx + 0.5)
            est, lower, upper = average_prediction(ag)
            rows_prof.append(
                dict(
                    mass_bin=side, kind="ord_curve", idx=k, x=float(xg),
                    n=int(len(b)), events=int(obs_b.sum()),
                    frac=est, lo=lower, hi=upper,
                )
            )
    return summary, pd.DataFrame(rows_prof), pd.concat(dist_frames, ignore_index=True)


def _referee_checks(P, parent, extra, b_ext, t, uniform, ts, sp_scaled, sdss):
    """Targeted robustness checks: M_BGG, fibre aperture, close pairs, missing sSFR,
    host M* slope, BGG conformity, richness, DR12/DR16 agreement, GZ1 attrition, bootstrap."""
    from astropy.coordinates import angular_separation
    from .environment import neighbour_distances

    main_low = parent[parent.mass < 10].dropna(subset=["Q", "E", *H.SCALED]).copy()
    bgg = P.pc[P.pc.rank_M == 1].set_index("host")
    ang_bgg = (
        np.rad2deg(
            angular_separation(
                np.deg2rad(main_low.RA),
                np.deg2rad(main_low.Dec),
                np.deg2rad(main_low.host.map(bgg.RA)),
                np.deg2rad(main_low.host.map(bgg.Dec)),
            )
        )
        * 3600.0
    )
    far_bgg = main_low[ang_bgg >= 55.0]
    # Extension <55 arcsec from BGG check.
    bgg_ext_pos = extra.sort_values(["host", "M_r", "objid"]).drop_duplicates("host").set_index("host")
    ext_low = t[(t.extra == 1) & (t.mass < 10)].merge(extra[["objid", "RA", "Dec"]], on="objid", how="left")
    ang_ext = (
        np.rad2deg(
            angular_separation(
                np.deg2rad(ext_low.RA),
                np.deg2rad(ext_low.Dec),
                np.deg2rad(ext_low.host.map(bgg_ext_pos.RA)),
                np.deg2rad(ext_low.host.map(bgg_ext_pos.Dec)),
            )
        )
        * 3600.0
    )
    ext_far_bgg = ext_low[ang_ext >= 55.0]
    # Partial slope on logMstar_host in the main low-mass host_mass_kpc fit.
    d_hm = M.Design(main_low, "Q", H.HOST_MASS_KPC)
    b_hm = M.glm(d_hm.X, d_hm.yv, d_hm.w, True)
    cov_hm = M.robust_cov(d_hm.X, d_hm.yv, d_hm.w, b_hm, d_hm.hosts, True)
    idx_hm = 2 + d_hm.cols.index("logMstar_host")
    se_hm = float(np.sqrt(cov_hm[idx_hm, idx_hm]))
    # Missing sSFR rates among low-mass satellites with a valid stellar mass.
    miss = {}
    for label, frame in [("main", parent), ("extension", b_ext)]:
        sub = frame[frame.mass < 10]
        for pop, arm in [(1, "cg"), (0, "ordinary")]:
            s = sub[sub.cg == pop]
            miss[f"{label}_{arm}"] = dict(
                n=int(len(s)), missing=int(s.Q.isna().sum()), frac=float(100 * s.Q.isna().mean())
            )
    # BGG galactic conformity and combined host richness / velocity dispersion checks.
    bgg_main = P.pc[P.pc.rank_M == 1][["host", "objid", "mass", "Q", "E"]].copy()
    bgg_ext = _sdss(
        extra.sort_values(["host", "M_r", "objid"]).drop_duplicates("host")[["host", "objid"]].copy(), sdss
    )[["host", "objid", "mass", "Q", "E"]]
    bgg_all = pd.concat([bgg_main, bgg_ext], ignore_index=True).set_index("host", verify_integrity=True)
    tc = t.assign(Q_bgg=t.host.map(bgg_all.Q), mass_bgg=t.host.map(bgg_all.mass))
    bgg_hosts = (
        tc.groupby("host")
        .agg(cg=("cg", "first"), extra=("extra", "first"), has_low=("mass", lambda s: (s < 10).any()))
        .join(bgg_all[["mass", "Q"]])
    )
    elig_all = pd.concat([P.pc[P.pc.eligible][["host", "z"]], extra[extra.eligible][["host", "z"]]])
    host_sig = elig_all.groupby("host")[["z"]].apply(V_disp_gapper)
    tc["log_sig_host"] = np.log10(tc.host.map(host_sig).clip(lower=20.0))
    low_tc = tc[tc.mass < 10]
    bh_low = bgg_hosts[bgg_hosts.has_low]
    # Effect of both BGG properties on one set of satellites, with paired host influences.
    with_bgg = COMBINED + ["Q_bgg", "mass_bgg"]
    known = low_tc.dropna(subset=["Q", *with_bgg])
    massive = tc[tc.mass >= 10].assign(joint=lambda v: v.Q * v.E).dropna(subset=["joint", *with_bgg])
    bgg_conf = dict(
        change_high=dict(n=int(massive.cg.sum()), controls=int((massive.cg == 0).sum()), **H._interval(H._difference(
            _diff(massive, "joint", with_bgg), _diff(massive, "joint", COMBINED)))),
        change=dict(n=int(known.cg.sum()), controls=int((known.cg == 0).sum()),
                    **H._interval(H._difference(_diff(known, "Q", with_bgg), _diff(known, "Q", COMBINED)))),
        low_hosts_cg_q=float(100 * bh_low.loc[bh_low.cg == 1, "Q"].mean()),
        low_hosts_ord_q=float(100 * bh_low.loc[bh_low.cg == 0, "Q"].mean()),
        all_hosts_cg_q=float(100 * bgg_hosts.loc[bgg_hosts.cg == 1, "Q"].mean()),
        all_hosts_ord_q=float(100 * bgg_hosts.loc[bgg_hosts.cg == 0, "Q"].mean()),
        low_hosts_cg_mass=float(bh_low.loc[bh_low.cg == 1, "mass"].median()),
        low_hosts_ord_mass=float(bh_low.loc[bh_low.cg == 0, "mass"].median()),
        with_Q_bgg=M.fit(low_tc, "Q", COMBINED + ["Q_bgg"]),
        with_mass_bgg=M.fit(low_tc, "Q", COMBINED + ["mass_bgg"]),
        with_both_bgg=M.fit(low_tc, "Q", with_bgg),
        only_quenched_bgg=M.fit(low_tc[low_tc.Q_bgg == 1], "Q", COMBINED),
        with_richness_low=M.fit(low_tc, "Q", COMBINED + ["logN"]),
        with_richness_high=M.fit(tc[tc.mass >= 10], "Q", COMBINED + ["logN"]),
        with_richness_continuous=M.mass_interaction(ts, "Q", sp_scaled + ["logN"], split=10.0),
        with_host_sigma=M.fit(low_tc, "Q", COMBINED + ["log_sig_host"]),
    )
    # DR12 vs DR16 agreement on main sample + uniform DR16 continuous interaction.
    t_main = t[(t.extra == 0) & (t.host > 0)]  # restored CGs have DR16 values only
    t_main_u = _sdss(t_main, sdss)
    both_q = t_main.Q.notna() & t_main_u.Q.notna()
    cg_m = both_q & (t_main.cg == 1)
    cg_ml = cg_m & (t_main.mass < 10)
    dr_agree = dict(
        all_agree=int((t_main.Q[both_q] == t_main_u.Q[both_q]).sum()),
        all_n=int(both_q.sum()),
        cg_agree=int((t_main.Q[cg_m] == t_main_u.Q[cg_m]).sum()),
        cg_n=int(cg_m.sum()),
        cg_low_agree=int((t_main.Q[cg_ml] == t_main_u.Q[cg_ml]).sum()),
        cg_low_n=int(cg_ml.sum()),
        uniform_continuous=M.mass_interaction(_spline_terms(uniform), "Q", sp_scaled, split=10.0),
    )
    # GZ1 attrition cause (no GZ1 votes vs uncertain p_E<=0.5 and p_S<=0.5).
    gz1_attr = {}
    for key, df in [("cg", P.cg[(P.cg.sat == 1) & P.cg.mass.notna()]), ("cores", P.cores[(P.cores.sat == 1) & P.cores.mass.notna()])]:
        no_v = df.p_E.isna() | df.p_S.isna()
        unc = (~no_v) & (df.p_E <= 0.5) & (df.p_S <= 0.5)
        gz1_attr[key] = dict(total=int(len(df)), missing=int(df.E.isna().sum()), no_votes=int(no_v.sum()), uncertain=int(unc.sum()))
    # GMM sSFR boundary numerical values.
    f_cut = _ssfr_boundary()
    gmm_cut = {f"{lm:.1f}": float(f_cut(lm)) for lm in (9.0, 9.5, 9.7, 10.0, 10.5, 11.0)}
    # Distant (>= 1.5 Mpc) vs nearby (< 1.5 Mpc) CGs in the combined low-mass sample.
    groups_dat = pd.read_csv(DATA / "SDSS(L) group.dat", sep=r"\s+", skiprows=11, header=None,
                             usecols=[0, 2, 3, 4, 5, 6], names=["host", "ra", "dec", "z", "mh", "nt"]).set_index("host")
    groups_dat = pd.concat([groups_dat, *getattr(P, "centres", [])])
    d4 = neighbour_distances(groups_dat, set(t.host), own=getattr(P, "own_groups", None))
    tf = t.assign(far15=t.host.map(d4.D4) >= 1.5)
    distant_split = {
        lbl: M.fit(tf[(tf.mass < 10) & ((tf.cg == 0) | (tf.far15 == fl))], "Q", COMBINED, min_arm=8)
        for lbl, fl in [("far", True), ("near", False)]
    }
    # High-mass velocity check.
    hi_v = t[t.mass >= 10].copy()
    v200_h = 10 * COSMO.H(hi_v.zbg.to_numpy()).value / 1000 * hi_v.r200
    hi_v["speed"] = C_KMS * (hi_v.z - hi_v.zbg).abs() / (1 + hi_v.zbg) / v200_h
    cut_h = float(hi_v.speed[hi_v.cg == 1].median())
    high_vel = dict(
        cut=cut_h,
        speed=M.fit(hi_v, "speed", COMBINED),
        slow=M.fit(hi_v[hi_v.speed <= cut_h], "Q", COMBINED),
        fast=M.fit(hi_v[hi_v.speed > cut_h], "Q", COMBINED),
    )
    # Host-cluster exponential bootstrap check for low-mass contrasts.
    rng = np.random.default_rng(20261220)
    boot_low = {}
    for lbl, df, cols in [
        ("main", t[(t.extra == 0) & (t.mass < 10)], H.SCALED),
        ("extension", t[(t.extra == 1) & (t.mass < 10)], H.SCALED),
        ("combined", t[t.mass < 10], COMBINED),
    ]:
        d = M.Design(df, "Q", cols)
        b0 = M.glm(d.X, d.yv, d.w, True)
        est0 = float(d.contrast(b0)[0])
        hosts_u, h_idx = np.unique(d.hosts, return_inverse=True)
        draws = []
        for _ in range(999):
            wh = rng.exponential(size=len(hosts_u))
            try:
                b = M.glm(d.X, d.yv, d.w * wh[h_idx], True, b=b0)
                draws.append(float(d.contrast(b)[0]))
            except (M.Unestimable, np.linalg.LinAlgError):
                pass
        draws = np.array(draws)
        lo_b, hi_b = np.quantile(draws, [0.025, 0.975])
        boot_low[lbl] = dict(estimate=est0, low=float(lo_b), high=float(hi_b), draws=int(len(draws)))
    # Covariate summary (median and IQR) and Main vs Extension per stellar-mass bin.
    cov_sum = {}
    for side, mask in [("low", t.mass < 10), ("high", t.mass >= 10)]:
        sub = t[mask].assign(x=lambda df: df.r / df.r200)
        cov_sum[side] = {}
        for pop_k, pv in [("cg", 1), ("ordinary", 0)]:
            s = sub[sub.cg == pv]
            cov_sum[side][pop_k] = {
                col: [float(s[col].quantile(q)) for q in (0.25, 0.5, 0.75)]
                for col in ("mass", "x", "r", "halo", "zbg", "Nelig")
            }
    bin_by_cat = []
    for b_lbl, lo, hi in zip(LABELS, EDGES[:-1], EDGES[1:]):
        sub = t[(t.cg == 1) & (t.mass >= lo) & (t.mass < hi)]
        m_s, e_s = sub[sub.extra == 0], sub[sub.extra == 1]
        bin_by_cat.append(
            dict(
                bin=b_lbl,
                n=int(len(sub)),
                cg=float(100 * sub.Q.mean()),
                main_n=int(len(m_s)),
                main_q=int(m_s.Q.sum()),
                main_frac=float(100 * m_s.Q.mean()) if len(m_s) else None,
                ext_n=int(len(e_s)),
                ext_q=int(e_s.Q.sum()),
                ext_frac=float(100 * e_s.Q.mean()) if len(e_s) else None,
            )
        )
    return dict(
        main_M_BGG=M.fit(main_low, "Q", H.SCALED + ["M_BGG"]),
        combined_M_BGG=M.fit(t[t.mass < 10], "Q", COMBINED + ["M_BGG"]),
        main_aperture=M.fit(main_low, "Q", H.SCALED + ["ap"]),
        main_no_close_bgg=M.fit(far_bgg, "Q", H.SCALED),
        extension_no_close_bgg=M.fit(ext_far_bgg, "Q", H.SCALED),
        host_mass_slope=dict(
            beta=float(b_hm[idx_hm]),
            se=se_hm,
            low=float(b_hm[idx_hm] - M.Z95 * se_hm),
            high=float(b_hm[idx_hm] + M.Z95 * se_hm),
        ),
        missing_low_ssfr=miss,
        bgg_conformity=bgg_conf,
        dr12_dr16=dr_agree,
        gz1_attrition=gz1_attr,
        gmm_boundary=gmm_cut,
        distant_split=distant_split,
        high_velocity=high_vel,
        bootstrap_low=boot_low,
        covariates=cov_sum,
        bin_by_catalogue=bin_by_cat,
    )


def _singletons(sdss, lim):
    single = lim[lim.groupby("limgroup").objid.transform("size").eq(1) & lim.z.between(0.005, 0.0455)]
    return _sdss(single, sdss).dropna(subset=["Q", "E"]).reset_index(drop=True)


def _design(sample, controls):
    # Restricted cubic spline of log Mstar, knots chosen only from ordinary satellites.
    m = sample.mass.to_numpy()
    x = np.column_stack(
        [
            m,
            *_spline(m, controls),
            sample.zbg,
            sample.halo,
            sample.log_x,
            sample.bend_x,
            sample.cross_x,
            sample.extra,
            (m - 10) * sample.log_x,
            (m - 10) * (sample.halo - 13.2),
            (m - 10) * sample.extra,
        ]
    )
    z = x[sample.cg == 0]
    return np.column_stack([np.ones(len(m)), (x - z.mean(0)) / z.std(0)])


def _fraction_interval(y, hosts):
    """Wilson 95% bounds, in percent, for the effective number of satellites."""
    n, p = len(y), y.mean()
    k = y.groupby(hosts).agg(["sum", "size"])
    var = ((k["sum"] - p * k["size"]) ** 2).sum() / n**2 * len(k) / (len(k) - 1)
    # If every satellite is in the same class, assume perfect correlation within hosts.
    effective = min(n, p * (1 - p) / var) if 0 < p < 1 else n**2 / (k["size"] ** 2).sum()
    z2 = M.Z95**2 / effective
    half = np.sqrt(z2 * (p * (1 - p) + z2 / 4))
    return [100 * (p + z2 / 2 + s * half) / (1 + z2) for s in (-1, 1)]


def field_bins(sample, tag, first, sing, lim, log_ml=0.29, log_ml_p84=0.36, candidates=CANDIDATES):
    """Quenched, early-type and joint fractions in bins of stellar mass, against ordinary groups and the field.

    Keep the original two catalogues identifiable in the comparison to the field.
    """
    sample, sing = [frame.assign(joint=frame.Q * frame.E) for frame in (sample, sing)]
    tree = cKDTree(np.column_stack([sing.mass / 0.1, sing.z / 0.004]))
    assert not sample.objid.isin(sing.objid).any()
    a = sample[sample.cg == 1].reset_index(drop=True)
    b = sample[sample.cg == 0].reset_index(drop=True)
    X = _design(sample, b)
    Z = X[sample.cg == 1]
    X = X[sample.cg == 0]
    minimum = a.host.map(first.objid).map(lim.set_index("objid").logL).to_numpy() - DELTA_MAG / 2.5
    ii = tree.query(np.column_stack([a.mass / 0.1, a.zbg / 0.004]), k=candidates)[1]
    sel = sing.logL.to_numpy()[ii] >= minimum[:, None]
    sel = sel & (sel.cumsum(axis=1) <= N_FIELD)
    assert sel.sum(1).min() == N_FIELD
    I, J = np.nonzero(sel)
    idx = ii[I, J]
    matches = sel.sum(1)
    out = []
    summary = dict(
        n_field=len(sing),
        distinct=len(np.unique(idx)),
        per_target=N_FIELD,
        candidates=candidates,
        knots=KNOTS,
        below97=int((a.mass < 9.7).sum()),
        mass_p95=np.quantile(abs(a.mass.to_numpy()[I] - sing.mass.to_numpy()[idx]), 0.95),
        redshift_p95=np.quantile(abs(a.zbg.to_numpy()[I] - sing.z.to_numpy()[idx]), 0.95),
    )
    influences = {}
    for y in ["Q", "E", "joint"]:
        model, influences[y] = within_cg.ordinary_prediction(X, Z, b, y)
        a["p" + y] = model
        contrasts = {}
        field_scores = {}
        separate = {"main": {}, "extension": {}}
        cov = influences[y].T @ influences[y]
        field = sing[y].to_numpy()
        matched = np.bincount(I, weights=field[idx]) / matches
        broad = [("low", -np.inf, 10.0), ("high", 10.0, np.inf)]
        ranges = [(label, l, r, None) for label, l, r in [*zip(LABELS, EDGES, EDGES[1:]), *broad]]
        for label, l, r, sub in ranges + [(label, l, r, k) for k in separate for label, l, r in broad]:
            v = ((a.mass >= l) & (a.mass < r)).to_numpy()
            if sub is not None:
                v &= a.extra.to_numpy() == int(sub == "extension")
            n = v.sum()
            w = v.astype(float) / n
            obs = a[y].to_numpy()

            # Cluster contributions of CG hosts, accounting for their covariate mix.
            def score_cg(z):
                hh = pd.Series(w[v] * (z[v] - w @ z), index=a.host[v]).groupby(level=0).sum()
                return hh * np.sqrt(len(hh) / (len(hh) - 1))

            grad = (w * model * (1 - model)) @ Z
            # Repeated one-member controls receive the sum of their weights, with matches fixed.
            residual = np.bincount(
                idx, weights=w[I] * (field[idx] - matched[I]) / matches[I], minlength=len(sing)
            )
            f_cg = score_cg(obs - matched)
            if sub is not None:
                delta = 100 * w @ (obs - matched)
                half = 100 * M.Z95 * np.sqrt(f_cg @ f_cg + residual @ residual)
                separate[sub][label] = dict(
                    n=n,
                    cg=100 * w @ obs,
                    field=100 * w @ matched,
                    estimate=delta,
                    low=delta - half,
                    high=delta + half,
                )
                continue
            if label in ("low", "high"):
                field_scores[label] = (f_cg, residual)
            row = dict(
                sample=tag,
                outcome=y,
                bin=label,
                n=n,
                hosts=a.host[v].nunique(),
                events=int(obs[v].sum()),
                med_mass=a.mass[v].median(),
                cg=100 * w @ obs,
                ordinary=100 * w @ model,
                field=100 * w @ matched,
            )
            row["cg_lo"], row["cg_hi"] = _fraction_interval(a.loc[v, y], a.host[v])
            for name, z, extra_var in [
                ("ordinary", model, grad @ cov @ grad),
                ("field", matched, residual @ residual),
            ]:
                delta = 100 * w @ (obs - z)
                s = score_cg(obs - z)
                half = 100 * M.Z95 * np.sqrt(s @ s + extra_var)
                if name == "ordinary":
                    contrasts[label] = (delta, s, grad)
                row[name + "_d"] = delta
                row[name + "_lo"] = delta - half
                row[name + "_hi"] = delta + half
                # Uncertainty of the reference alone, shown as shading in the figure.
                band = 100 * M.Z95 * np.sqrt(extra_var)
                row[name + "_fit_lo"] = row[name] - band
                row[name + "_fit_hi"] = row[name] + band
            out.append(row)
        summary[y] = {
            row["bin"]: row for row in out if row["outcome"] == y and row["bin"] in ["low", "high"]
        }
        summary[y]["by_catalogue"] = separate
        # CG vs field in the 9.5-10 sub-range and in the visibility-complete subsets (Q only).
        if y == "Q":
            sub_f = {}
            for skey, mask in [
                ("mid_95_10", ((a.mass >= 9.5) & (a.mass < 10.0)).to_numpy()),
                ("visible", ((a.mass < 10.0) & (a.mass >= (4.68 - a.M_BGG - DELTA_MAG) / 2.5 + log_ml)).to_numpy()),
                ("visible_p84", ((a.mass < 10.0) & (a.mass >= (4.68 - a.M_BGG - DELTA_MAG) / 2.5 + log_ml_p84)).to_numpy()),
            ]:
                ns = int(mask.sum())
                ws = mask.astype(float) / ns
                obs_s = a[y].to_numpy()
                ds_cg = pd.Series(
                    ws[mask] * ((obs_s - matched)[mask] - ws @ (obs_s - matched)), index=a.host[mask]
                ).groupby(level=0).sum()
                ds_cg = ds_cg * np.sqrt(len(ds_cg) / (len(ds_cg) - 1))
                res_s = np.bincount(
                    idx, weights=ws[I] * (field[idx] - matched[I]) / matches[I], minlength=len(sing)
                )
                dl = float(100 * ws @ (obs_s - matched))
                hl = float(100 * M.Z95 * np.sqrt(ds_cg @ ds_cg + res_s @ res_s))
                sub_f[skey] = dict(
                    n=ns, cg=float(100 * ws @ obs_s), field=float(100 * ws @ matched),
                    estimate=dl, low=dl - hl, high=dl + hl,
                )
            summary["field_subranges"] = sub_f
        # A CG host or a field match can contribute to both mass ranges.
        upper_cg, upper_ref = field_scores["high"]
        lower_cg, lower_ref = field_scores["low"]
        ds = upper_cg.subtract(lower_cg, fill_value=0)
        dr = upper_ref - lower_ref
        diff = summary[y]["high"]["field_d"] - summary[y]["low"]["field_d"]
        half = 100 * M.Z95 * np.sqrt(ds @ ds + dr @ dr)
        summary[y]["field_change"] = dict(estimate=diff, low=diff - half, high=diff + half)
        for upper, lower in [("high", "low"), (LABELS[2], LABELS[1])]:
            dh, sh, gh = contrasts[upper]
            dl, sl, gl = contrasts[lower]
            ss = sh.subtract(sl, fill_value=0)
            grad = gh - gl
            margin = 100 * M.Z95 * np.sqrt(ss @ ss + grad @ cov @ grad)
            summary[y]["change" if upper == "high" else "adjacent"] = dict(
                estimate=dh - dl, low=dh - dl - margin, high=dh - dl + margin
            )
    return summary, pd.DataFrame(out), (a, Z, influences)


def _low_subbins(t, fit):
    """Subdivide the low-mass range at 10^9.5 Msun using the smooth ordinary prediction."""
    a, Z, influences = fit
    b = t[t.cg == 0]
    cov = influences["Q"].T @ influences["Q"]
    obs = a.Q.to_numpy()
    model = a.pQ.to_numpy()
    out = {}
    for key, lo, hi in [("below", -np.inf, 9.5), ("mid", 9.5, 10.0)]:
        v = ((a.mass >= lo) & (a.mass < hi)).to_numpy()
        n = int(v.sum())
        w = v.astype(float) / n
        delta = float(100 * w @ (obs - model))
        z = obs - model
        hh = pd.Series(w[v] * (z[v] - w @ z), index=a.host[v]).groupby(level=0).sum()
        s = hh * np.sqrt(len(hh) / (len(hh) - 1))
        grad = (w * model * (1 - model)) @ Z
        se = float(100 * np.sqrt(s @ s + grad @ cov @ grad))
        ord_sub = b[(b.mass >= lo) & (b.mass < hi)]
        out[key] = dict(
            n=n,
            hosts=int(a.host[v].nunique()),
            events=int(obs[v].sum()),
            cg=float(100 * w @ obs),
            ordinary=float(100 * w @ model),
            ord_n=int(len(ord_sub)),
            ord_events=int(ord_sub.Q.sum()),
            ord_raw=float(100 * ord_sub.Q.mean()),
            contrast=dict(estimate=delta, low=delta - M.Z95 * se, high=delta + M.Z95 * se, se=se),
        )
    return out


def mass_comparison(P, reg, extra, quartets, log_ml, log_ml_p84=0.36, hick=None, *, sing=None, lum=None,
                    candidates=CANDIDATES, hmcgs=None):
    """All halo comparisons of one CG sample. ``completed.py`` passes the sample with the restored CGs,
    its field galaxies ``sing``, the luminosities ``lum`` of BGGs that Lim et al. lack and the unflagged
    ``hmcgs`` whose BGG lies in the redshift range."""

    sdss = dr16()
    meta, gal, t, uniform, first, parent, available, b_ext = _catalogues(P, reg, extra, sdss)
    out = {"selection": meta, "log_ml": log_ml, "log_ml_p84": log_ml_p84}
    for key, v, cols in [
        ("main", t[t.extra == 0], H.SCALED),
        ("extension", t[t.extra == 1], H.SCALED),
        ("combined", t, COMBINED),
        ("uniform", uniform, COMBINED),
    ]:
        out[key] = _contrasts(v, cols)
        visible = v[(v.mass < 10) & (v.mass >= (4.68 - v.M_BGG - DELTA_MAG) / 2.5 + log_ml)]
        out[key]["visible"] = M.fit(visible, "Q", cols, min_arm=8)
        visible_84 = v[(v.mass < 10) & (v.mass >= (4.68 - v.M_BGG - DELTA_MAG) / 2.5 + log_ml_p84)]
        out[key]["visible_p84"] = M.fit(visible_84, "Q", cols, min_arm=8)
    ts = _spline_terms(t)
    out["continuous"] = M.mass_interaction(ts, "Q", SPLINE_HALO, split=10.0)
    out["continuous_no_radius"] = M.mass_interaction(ts, "Q", SPLINE_FLAT, split=10.0)
    out["continuous_main"] = M.mass_interaction(_spline_terms(t[t.extra == 0]), "Q", SPLINE_SINGLE, split=10.0)
    out["continuous_extension"] = M.mass_interaction(_spline_terms(t[t.extra == 1]), "Q", SPLINE_SINGLE, split=10.0)
    out["continuous_curvature"] = _curvature(ts, SPLINE_HALO)
    out["no_halo_kpc"] = {
        "low": M.fit(t[t.mass < 10], "Q", H.NO_HALO_KPC + ["extra"]),
        "continuous": M.mass_interaction(ts, "Q", SPLINE_KPC, split=10.0),
    }
    out["host_mass_kpc"] = {
        "low": M.fit(t[t.mass < 10], "Q", H.HOST_MASS_KPC + ["extra"]),
        "continuous": M.mass_interaction(ts, "Q", SPLINE_HOST_MASS, split=10.0),
    }
    out["referee_checks"] = _referee_checks(P, parent, extra, b_ext, t, uniform, ts, SPLINE_HALO, sdss)
    out["surface_brightness"] = _surface_brightness_check(P, gal, t, available, log_ml, log_ml_p84)
    out["multiplicity"] = _multiplicity_check(P, gal, t, ts, SPLINE_HALO)
    out["unselected_hmcg"] = _unselected_hmcg_check(P, reg, gal, uniform, sdss, hmcgs)
    out["radial_profile"], radial_prof_df, radial_dist_df = _radial_profile(t)
    out["cuts"] = {str(cut): M.fit(t[t.mass < cut], "Q", COMBINED) for cut in (9.8, 10.2)}
    out["radius"] = _radius(t)
    out["velocity"] = _velocities(t)
    out["isolation"], shared = _ordinary_isolation(
        t, quartets, P=P, extra=extra, hick=hick, ts=ts, sp_scaled=SPLINE_HALO
    )
    out["morphology"], cases = _morphology(parent)
    out["classes"] = _spirals(t[t.mass < 10])
    lim = lim_catalogue() if lum is None else lum
    sing = _singletons(sdss, lim) if sing is None else sing
    near = dict(log_ml=log_ml, log_ml_p84=log_ml_p84, candidates=candidates)
    out["field"], cells, fit = field_bins(t, "both", first, sing, lim, **near)
    out["low_subbins"] = _low_subbins(t, fit)
    out["within_cg"], targets = within_cg.comparisons(*fit)
    targets["matched_isolated"] = targets.objid.isin(shared)
    hosts = host_membership.classify_hosts(P.cg, gal)
    out["membership"] = host_membership.comparison(hosts, fit)
    out["membership"]["different_bgg"] = host_membership.different_bgg(P.pc, reg)
    targets["other_members"] = targets.host.map(hosts.other_members)
    out["field_uniform"], check, _ = field_bins(uniform, "same_SDSS", first, sing, lim, **near)
    # Restrict the ordinary fit to hosts represented on both sides of the split.
    ordinary = t[t.cg == 0]
    mixed = ordinary.mass.ge(10).groupby(ordinary.host).transform("nunique").eq(2)
    both = ordinary[mixed]
    a = fit[0].copy()
    mat = _design(pd.concat([a, both]), both)
    z, x = mat[: len(a)], mat[len(a) :]
    influences = {}
    for y in ("Q", "E"):
        a["p" + y], influences[y] = within_cg.ordinary_prediction(x, z, both, y)
    out["within_cg"]["mixed_reference"] = within_cg.comparisons(a, z, influences)[0]["paired"]
    # Reclassify on the original sSFR measurements. Dropping the GZ1 requirement
    # instead changes the eligible population and only supports the Q comparison.
    assert np.array_equal(t.Q, t.lssfr <= _ssfr_boundary()(t.mass))
    out["fixed_ssfr"] = _contrasts(t.assign(Q=t.lssfr.le(-11).astype(float)), COMBINED)
    out["available_ssfr"] = {}
    qs = []
    for side, frame in [("low", available[available.mass < 10]), ("high", available[available.mass >= 10])]:
        qs.append(_diff(frame, "Q", COMBINED))
        out["available_ssfr"][side] = dict(n=int(frame.cg.sum()), **H._interval(qs[-1]))
    out["available_ssfr"]["change"] = H._interval(H._difference(qs[1], qs[0]))
    keep = ["unit", "host", "objid", "sat", "M_BGG", "M_r", "z", "mass", "Q", "E", "halo", "r", "r200"]
    return out, pd.concat([cells, check], ignore_index=True), gal[keep], cases, targets, radial_prof_df, radial_dist_df
