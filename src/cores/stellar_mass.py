"""Stellar-mass dependence in the main CG sample and a disjoint, fainter extension.

The two selections are never merged for the matched-core analysis. Ordinary
satellites for the projected-halo model exclude all catalogue HMCG hosts.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit
from . import halo as H, models as M, host_membership, within_cg
from .common import COSMO, DATA, DELTA_MAG, M_LIM, hmcg_members, _ssfr_boundary
from .hickson import C_KMS, lim_catalogue

COMBINED = H.SCALED + ["extra"]
EDGES = [-np.inf, 9.7, 10.0, 10.3, 10.6, np.inf]
LABELS = ["<9.7", "9.7–10.0", "10.0–10.3", "10.3–10.6", "≥10.6"]
KNOTS = [0.05, 0.275, 0.5, 0.725, 0.95]
N_FIELD, CANDIDATES = 60, 600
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


def _catalogues(P, reg, extra, sdss):
    selected, gal = extension_members(reg, extra)
    first = pd.concat(
        [P.pc[P.pc.rank_M == 1], extra.sort_values(["host", "M_r", "objid"]).drop_duplicates("host")],
        ignore_index=True,
    ).set_index("host", verify_integrity=True)
    spec = ["objid", "host", "M_BGG", "r", "r200", "halo", "mass", "Q", "E", "Nelig", "cg", "sat", "z", "zbg", "lssfr"]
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
    all_sat = pd.concat([a[spec].assign(extra=0), b[spec].assign(extra=1)], ignore_index=True)
    assert all_sat.objid.is_unique and all_sat.groupby("host").cg.nunique().max() == 1
    assert (all_sat.r > 0).all() and (all_sat.r200 > 0).all()
    all_sat["m2"] = (all_sat.mass - 10.5) ** 2
    all_sat["logN"] = np.log10(all_sat.Nelig)
    all_sat["log_x"] = np.log10(all_sat.r / all_sat.r200)
    all_sat["bend_x"] = (all_sat.log_x + 0.5).clip(lower=0)
    all_sat["cross_x"] = (all_sat.halo - 13.2) * (all_sat.log_x + 0.5)
    all_sat["log_r"] = np.log10(all_sat.r)
    all_sat["bend_r"] = (all_sat.log_r - 2.2).clip(lower=0)
    extra_m = extra.assign(mass=extra.objid.map(sdss.lgm.where(sdss.lgm.between(8, 12.5))))
    elig_m = pd.concat([P.pc[P.pc.eligible][["host", "mass"]], extra_m[extra_m.eligible][["host", "mass"]]])
    mstar_host = elig_m.dropna(subset=["mass"]).groupby("host").mass.apply(lambda s: np.log10(np.sum(10.0 ** s)))
    all_sat["logMstar_host"] = all_sat.host.map(mstar_host)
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


def _diff(t, y, cols):
    return H._difference(*H._predictions(t, y, cols, 1 - t.cg))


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
    """Quenching with and without the radial terms of the pooled halo model."""
    flat = [c for c in COMBINED if c not in ("log_x", "bend_x", "cross_x")]
    return {
        key: {
            name: M.fit(t[(t.mass >= low) & (t.mass < high)], "Q", cols)
            for name, cols in [("without", flat), ("with", COMBINED)]
        }
        for key, (low, high) in PUBLISHED.items()
    }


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


def _ordinary_isolation(t, quartets, dn4000):
    flags = pd.concat(
        [x[["objid", "host", "ld", "isolated", "compact", "far", "bend", "u"]] for x in quartets]
    )
    iso = flags.groupby("host").isolated.first()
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
    assert t.host.isin(iso.index).all()
    isolated = t[(t.cg == 1) | t.host.map(iso)]
    results["isolated_hosts"] = _contrasts(isolated, COMBINED)
    results["direct"], shared = _direct_support(t, iso)
    strict = pd.concat(quartets).groupby("host").isolated_strict.first()
    results["strict_rich"] = _contrasts(t[(t.cg == 1) | t.host.map(strict)], COMBINED + ["logN"])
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
    # Massive quenched satellites; Dn4000 is available for the main catalogue only.
    results["dn4000"] = {
        key: M.fit(v[(v.mass >= 10) & (v.Q == 1)].assign(dn4000=v.objid.map(dn4000)), "dn4000", H.SCALED)
        for key, v in [("all", t), ("isolated", isolated)]
    }
    return results, shared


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


def _spline_terms(frame, controls=None):
    """Restricted cubic spline in log Mstar (ordinary knots) and mass-by-environment terms."""
    controls = frame[frame.cg == 0] if controls is None else controls
    m = frame.mass.to_numpy()
    a, b, c, d, e = controls.mass.quantile(KNOTS)

    def curve(k):
        return (
            np.maximum(m - k, 0) ** 3
            - (e - k) / (e - d) * np.maximum(m - d, 0) ** 3
            + (d - k) / (e - d) * np.maximum(m - e, 0) ** 3
        ) / (e - a) ** 2

    out = frame.copy()
    out["sp1"], out["sp2"], out["sp3"] = curve(a), curve(b), curve(c)
    out["m_logx"] = (m - 10.0) * out.log_x.to_numpy()
    out["m_logr"] = (m - 10.0) * out.log_r.to_numpy()
    out["m_halo"] = (m - 10.0) * (out.halo.to_numpy() - 13.2)
    out["m_mstar_host"] = (m - 10.0) * (out.logMstar_host.to_numpy() - 11.2)
    out["m_extra"] = (m - 10.0) * out.extra.to_numpy()
    return out


def _curvature(frame, cols):
    """Test a quadratic CG x (log Mstar - 10)^2 term on top of the linear mass interaction."""
    from scipy.stats import norm

    d = M.Design(frame.assign(mass_offset=frame.mass - 10.0), "Q", cols, slope="mass_offset")
    X2 = np.column_stack([d.X, ((d.v.mass - 10.0) ** 2 * d.v.cg).to_numpy()])
    b = M.glm(X2, d.yv, d.w, True)
    cov = M.robust_cov(X2, d.yv, d.w, b, d.hosts, True)
    se = float(np.sqrt(cov[-1, -1]))
    return dict(
        beta=float(b[-1]),
        se=se,
        beta_low=float(b[-1] - M.Z95 * se),
        beta_high=float(b[-1] + M.Z95 * se),
        p=float(2 * norm.sf(abs(b[-1] / se))),
    )


def _referee_checks(P, parent, b_ext, t):
    """Targeted robustness checks: M_BGG, fibre aperture, close pairs, missing sSFR, host M* slope."""
    from astropy.coordinates import angular_separation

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
    return dict(
        main_M_BGG=M.fit(main_low, "Q", H.SCALED + ["M_BGG"]),
        combined_M_BGG=M.fit(t[t.mass < 10], "Q", COMBINED + ["M_BGG"]),
        main_aperture=M.fit(main_low, "Q", H.SCALED + ["ap"]),
        main_no_close_bgg=M.fit(far_bgg, "Q", H.SCALED),
        host_mass_slope=dict(
            beta=float(b_hm[idx_hm]),
            se=se_hm,
            low=float(b_hm[idx_hm] - M.Z95 * se_hm),
            high=float(b_hm[idx_hm] + M.Z95 * se_hm),
        ),
        missing_low_ssfr=miss,
    )


def _singletons(sdss, lim):
    single = lim[lim.groupby("limgroup").objid.transform("size").eq(1) & lim.z.between(0.005, 0.0455)]
    return _sdss(single, sdss).dropna(subset=["Q", "E"]).reset_index(drop=True)


def _design(sample, controls):
    # Restricted cubic spline of log Mstar, knots chosen only from ordinary satellites.
    m = sample.mass.to_numpy()
    a, b, c, d, e = controls.mass.quantile(KNOTS)

    def curve(k):
        return (
            np.maximum(m - k, 0) ** 3
            - (e - k) / (e - d) * np.maximum(m - d, 0) ** 3
            + (d - k) / (e - d) * np.maximum(m - e, 0) ** 3
        ) / (e - a) ** 2

    x = np.column_stack(
        [
            m,
            curve(a),
            curve(b),
            curve(c),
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


def field_bins(sample, tag, first, sing, lim):
    """Keep the original two catalogues identifiable in the comparison to the field."""
    tree = cKDTree(np.column_stack([sing.mass / 0.1, sing.z / 0.004]))
    assert not sample.objid.isin(sing.objid).any()
    a = sample[sample.cg == 1].reset_index(drop=True)
    b = sample[sample.cg == 0].reset_index(drop=True)
    X = _design(sample, b)
    Z = X[sample.cg == 1]
    X = X[sample.cg == 0]
    minimum = a.host.map(first.objid).map(lim.set_index("objid").logL).to_numpy() - DELTA_MAG / 2.5
    ii = tree.query(np.column_stack([a.mass / 0.1, a.zbg / 0.004]), k=CANDIDATES)[1]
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
        candidates=CANDIDATES,
        knots=KNOTS,
        below97=int((a.mass < 9.7).sum()),
        mass_p95=np.quantile(abs(a.mass.to_numpy()[I] - sing.mass.to_numpy()[idx]), 0.95),
        redshift_p95=np.quantile(abs(a.zbg.to_numpy()[I] - sing.z.to_numpy()[idx]), 0.95),
    )
    influences = {}
    for y in ["Q", "E"]:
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


def mass_comparison(P, reg, extra, quartets, log_ml, log_ml_p84=0.36):
    sdss = pd.read_pickle(DATA / "processed_sample.pkl")["SDSS_withAGN"].set_index(
        "objid", verify_integrity=True
    )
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
    sp_base = ["mass", "sp1", "sp2", "sp3", "zbg"]
    sp_scaled = sp_base + ["halo", "log_x", "bend_x", "cross_x", "extra", "m_logx", "m_halo", "m_extra"]
    sp_flat = sp_base + ["halo", "extra", "m_halo", "m_extra"]
    sp_no_halo = sp_base + ["log_r", "bend_r", "extra", "m_logr", "m_extra"]
    sp_host_mass = sp_base + ["logMstar_host", "log_r", "bend_r", "extra", "m_logr", "m_mstar_host", "m_extra"]
    sp_single = sp_base + ["halo", "log_x", "bend_x", "cross_x", "m_logx", "m_halo"]
    out["continuous"] = M.mass_interaction(ts, "Q", sp_scaled, split=10.0)
    out["continuous_no_radius"] = M.mass_interaction(ts, "Q", sp_flat, split=10.0)
    out["continuous_main"] = M.mass_interaction(_spline_terms(t[t.extra == 0]), "Q", sp_single, split=10.0)
    out["continuous_extension"] = M.mass_interaction(_spline_terms(t[t.extra == 1]), "Q", sp_single, split=10.0)
    out["continuous_curvature"] = _curvature(ts, sp_scaled)
    out["no_halo_kpc"] = {
        "low": M.fit(t[t.mass < 10], "Q", H.NO_HALO_KPC + ["extra"]),
        "continuous": M.mass_interaction(ts, "Q", sp_no_halo, split=10.0),
    }
    out["host_mass_kpc"] = {
        "low": M.fit(t[t.mass < 10], "Q", H.HOST_MASS_KPC + ["extra"]),
        "continuous": M.mass_interaction(ts, "Q", sp_host_mass, split=10.0),
    }
    out["referee_checks"] = _referee_checks(P, parent, b_ext, t)
    out["cuts"] = {str(cut): M.fit(t[t.mass < cut], "Q", COMBINED) for cut in (9.8, 10.2)}
    out["radius"] = _radius(t)
    out["velocity"] = _velocities(t)
    out["isolation"], shared = _ordinary_isolation(t, quartets, parent.set_index("objid").dn4000)
    out["morphology"], cases = _morphology(parent)
    out["classes"] = _spirals(t[t.mass < 10])
    lim = lim_catalogue()
    sing = _singletons(sdss, lim)
    out["field"], cells, fit = field_bins(t, "both", first, sing, lim)
    out["low_subbins"] = _low_subbins(t, fit)
    out["within_cg"], targets = within_cg.comparisons(*fit)
    targets["matched_isolated"] = targets.objid.isin(shared)
    hosts = host_membership.classify_hosts(P.cg, gal)
    out["membership"] = host_membership.comparison(hosts, fit)
    out["membership"]["different_bgg"] = host_membership.different_bgg(P.pc, reg)
    targets["other_members"] = targets.host.map(hosts.other_members)
    out["field_uniform"], check, _ = field_bins(uniform, "same_SDSS", first, sing, lim)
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
    # Share of the low-mass CG satellites that would have to be projected field
    # galaxies, beyond those in ordinary groups, to produce the whole deficit.
    low = out["field"]["Q"]["low"]
    out["velocity"]["interlopers"] = (low["ordinary"] - low["cg"]) / (low["ordinary"] - low["field"])
    keep = ["unit", "host", "objid", "sat", "M_BGG", "M_r", "z", "mass", "Q", "E", "halo", "r", "r200"]
    return out, pd.concat([cells, check], ignore_index=True), gal[keep], cases, targets
