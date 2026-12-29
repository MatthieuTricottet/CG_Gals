"""Proper projected distances, matching and joint satellite classifications for Paper II."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit

from . import group_weights, halo, hickson as hk, host_contrasts, stellar_mass as sm
from .common import COSMO, DATA, halpha_width, measured_spectra, parent_catalogue, spectral_break

COLUMNS = host_contrasts.SAT_TERMS
TOLERANCE = 0.20  # largest difference in log D of a direct match
TOLERANCES = (0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
INNER, OUTER = halo.CG_RADIAL_EDGES[0], halo.CG_RADIAL_EDGES[-1]
FAR = 500.0  # kpc
ADDED_INDEX = "galspecindx_dr12_quenched_early.csv"
YOUNG = 1.55  # 4000 A break dividing young from old galaxies in Kauffmann et al. (2003, MNRAS, 341, 54)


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
    return _match(u, width, within)[0]


def _match(u, width, within):
    """Return match weights and counts of distinct admissible hosts, capped at ten."""
    cuts = dict(halo.CALIPERS)
    if width:
        cuts["ld"] = width
    if within:
        # A binary change of catalogue must fall outside the unit search box.
        cuts["extra"] = 0.5
    return nearest_hosts(u[u.cg == 1], u[u.cg == 0], cuts)


def nearest_hosts(a, b, cuts):
    """Match each row of ``a`` to the nearest satellite of up to ten hosts of ``b`` within the tolerances ``cuts``.

    Targets with fewer than three admissible hosts have zero weights. Also return the number of hosts.
    """
    x, z = [f[list(cuts)].to_numpy() / list(cuts.values()) for f in (a, b)]
    choices = cKDTree(z).query_ball_point(x, 1, p=np.inf)
    result = np.zeros((len(a), len(b)))
    counts = np.zeros(len(a), dtype=int)
    hosts = b.host.to_numpy()
    for i, ids in enumerate(choices):
        chosen = {}
        for j in sorted(ids, key=lambda j: np.sum((x[i] - z[j]) ** 2)):
            chosen.setdefault(hosts[j], j)
            if len(chosen) == 10:
                break
        counts[i] = len(chosen)
        if counts[i] >= 3:
            result[i, list(chosen.values())] = 1 / len(chosen)
    return result, counts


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


def _tolerances(t, base):
    """Repeat the direct match with other tolerances on log D. The set of matched targets changes with them.

    The weights ``base`` of the match without D give the adopted tolerance the same host draws as ``direct``.
    """
    a, b = t[t.cg == 1], t[t.cg == 0]
    rows = []
    for width in TOLERANCES:
        weights, counts = _match(t, width, within=True)
        kept = counts >= 3
        row = dict(width=width, n=int(kept.sum()),
                   offset=float(a.ld[kept].mean() - weights[kept].mean(axis=0) @ b.ld.to_numpy()))
        for y in ("Q", "joint"):
            p = paired_ci(a[kept], b, base[kept], weights[kept], outcome=y)
            row[y] = dict(estimate=p["matched_after"], low=p["matched_after_lo"], high=p["matched_after_hi"])
        rows.append(row)
    return rows


def _unmatched_by_radius(a, b, kept):
    """Targets without a direct match inside and outside x = 0.15, with the ordinary prediction including D."""
    x = a.r / a.r200
    out = {}
    for name, zone in (("inner", x < INNER), ("outer", x >= INNER)):
        lost = a[zone & ~kept]
        score = sm._diff(pd.concat([lost, b]), "Q", COLUMNS)
        out[name] = dict(n=len(lost), events=int(lost.Q.sum()), expected=float(lost.Q.sum() - len(lost) * score[0] / 100),
                         contrast=halo._interval(score), median_d=float((10**lost.ld).median()),
                         median_d_matched=float((10**a.ld[zone & kept]).median()))
    return out


def _far_ordinary(b):
    """Does the ordinary model hold at intermediate radii when the nearest bright neighbour is distant?

    Residuals of a fit to all ordinary satellites, with host-clustered errors at fixed coefficients.
    """
    x = b[COLUMNS].to_numpy(float)
    x = np.column_stack([np.ones(len(b)), (x - x.mean(0)) / x.std(0)])
    p = expit(x @ halo.M.glm(x, b.Q.to_numpy(float), np.ones(len(b))))
    ratio = b.r / b.r200
    here = (ratio >= INNER) & (ratio < OUTER) & (b.ld > np.log10(FAR))
    residual = (b.Q - p)[here]
    half = halo.M.Z95 * np.sqrt((residual.groupby(b.host[here]).sum() ** 2).sum()) / len(residual)
    return dict(n=int(here.sum()), hosts=int(b.host[here].nunique()), observed=float(100 * b.Q[here].mean()),
                predicted=float(100 * p[here.to_numpy()].mean()), half_width=float(100 * half))


def _support(a, b, weights, counts):
    """Coverage and mean balance for the five-caliper match in the combined sample.

    Controls share each target's unit weight in the balance calculation. In
    the restricted *regression* each distinct control satellite enters once,
    irrespective of the number of targets for which it served as a match.
    """
    kept = counts >= 3
    used = (weights > 0).any(axis=0)
    chosen = b[used]
    # Use the same half-open radial bins as stellar_mass._radial_profile.
    bins = np.digitize(a.r / a.r200, halo.CG_RADIAL_EDGES)
    radial = [
        dict(n=int((bins == i).sum()), matched=int(((bins == i) & kept).sum()))
        for i in range(len(halo.CG_RADIAL_EDGES) + 1)
    ]
    columns = [*halo.CALIPERS, "ld", "r"]
    target = a.loc[kept, columns].mean()
    control = weights[kept].mean(axis=0) @ b[columns]
    difference = target - control
    # Fix the scale at the pooled pre-match standard deviation.
    scale = np.sqrt((a[columns].var() + b[columns].var()) / 2)
    balance = {
        c: dict(
            target=target[c], control=control[c], difference=difference[c],
            standardized=difference[c] / scale[c] if scale[c] > 0 else None,
        )
        for c in columns
    }

    def models(targets, controls):
        frame = pd.concat([targets, controls])
        return {
            outcome: {
                name: halo._interval(sm._diff(frame, outcome, cols))
                for name, cols in (("radial", sm.COMBINED), ("distance", COLUMNS))
            }
            for outcome in ("Q", "E", "joint")
        }

    return dict(
        host_counts=np.bincount(np.minimum(counts, 3), minlength=4).tolist(),
        radial=radial,
        controls=len(chosen),
        control_hosts=chosen.host.nunique(),
        balance=balance,
        matched=models(a[kept], b),
        unmatched=models(a[~kept], b),
        restricted=models(a[kept], chosen),
        unmatched_by_radius=_unmatched_by_radius(a, b, kept),
        far_ordinary=_far_ordinary(b),
    )


def direct(t, *, support=False):
    """Hold the targets fixed and require the same BGG luminosity range."""
    before = pairs(t, None, within=True)
    after, counts = _match(t, TOLERANCE, within=True)
    kept = counts >= 3
    a, b = t[t.cg == 1], t[t.cg == 0]
    assert (before[kept].sum(axis=1) > 0).all()
    result = dict(
        n=int(kept.sum()),
        n_base=int((before.sum(axis=1) > 0).sum()),
        median_r=a[kept].r.median(),
        median_r_lost=a[~kept].r.median(),
    )
    if support:
        result["radial_controls"] = int((before[kept] > 0).any(axis=0).sum())
        result["support"] = _support(a, b, after, counts)
        result["model"] = result["support"]["matched"]["Q"]["distance"]
        result["model_unmatched"] = result["support"]["unmatched"]["Q"]["distance"]
        result["tolerances"] = _tolerances(t, before)
    else:
        for k, v in [("model", a[kept]), ("model_unmatched", a[~kept])]:
            result[k] = halo._interval(sm._diff(pd.concat([v, b]), "Q", COLUMNS))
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


def summarize(v, *, support=False):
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
        row["direct"] = direct(p, support=support)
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


def _quenched_early_types(high):
    """Excess of massive quenched early types in the main volume with other morphologies.

    The automated classes cover the CGs matched in full only.
    """
    known = parent_catalogue().set_index("objid")
    terms = halo.SCALED + ["ld", "ld2"]
    names = ["DS", "sersic", "ell", "s0"]
    v = high[high.host > 0].join(known[names], on="objid").dropna(subset=names)
    scores = {y: sm._diff(v.assign(**{y: v[y] * v.Q}), y, terms) for y in ["E", *names]}
    return dict(n=int(v.cg.sum()), controls=int((v.cg == 0).sum()),
                **{y: halo._interval(score) for y, score in scores.items()},
                s0_minus_ell=halo._interval(halo._difference(scores["s0"], scores["ell"])))


def _spectral_ages(high, sdss):
    """4000 A break of massive quenched early types, defined by a low sSFR and then by weak Halpha (``halpha``).

    The second definition matters because the MPA-JHU rates of galaxies with weak lines rely on this break.
    The index of the Paper I quartets comes first. ``ADDED_INDEX`` holds the other quenched early types that the main
    query measures and nothing else, so it cannot serve to compare classes of galaxies. ``measured_spectra`` completes it.
    ``young`` counts the galaxies with a break below ``YOUNG``, where recent quenching would leave them.
    """
    early = high[high.E == 1]
    spectrum = early.objid.map(sdss.specObjID.astype("Int64"))
    index = early.objid.map(parent_catalogue().set_index("objid").dn4000)
    others = spectral_break(ADDED_INDEX).combine_first(measured_spectra().astype({"specobjid": "int64"}).set_index("specobjid").dn4000)
    early = early.assign(dn4000=index.fillna(spectrum.map(others).astype(float)))
    weak = early.objid.map(halpha_width(sdss)) > -3

    def fit(v):
        return dict(halo.M.fit(v, "dn4000", COLUMNS), of_cg=int(v.cg.sum()), of_ordinary=int((v.cg == 0).sum()))

    known = early[early.Q == 1].dropna(subset=["dn4000"])
    young = {key: dict(n=len(v), events=int((v.dn4000 < YOUNG).sum()))
             for key, v in (("cg", known[known.cg == 1]), ("ordinary", known[known.cg == 0]))}
    return dict(fit(early[early.Q == 1]), halpha=fit(early[weak]), young=dict(limit=YOUNG, **young))


def _ordinary_trend(high, quartiles):
    """Quenched early types in ordinary groups alone at the ``quartiles`` of D, all else as in the full model.

    The second fit also holds the richness of the host.
    """
    v = high[high.cg == 0]
    y, w = v.joint.to_numpy(float), np.ones(len(v))
    out = dict(kpc=list(quartiles), n=len(v))
    for key, cols in (("fixed", COLUMNS), ("richness", COLUMNS + ["logN"])):
        mean, sd = v[cols].mean(), v[cols].std(ddof=0)

        def design(frame):
            return np.column_stack([w, (frame[cols] - mean) / sd])

        x = design(v)
        beta = halo.M.glm(x, y, w)
        cov = halo.M.robust_cov(x, y, w, beta, v.host.to_numpy(), True)
        fractions, gradients = [], []
        for d in np.log10(quartiles):
            at = design(v.assign(ld=d, ld2=d**2))
            p = expit(at @ beta)
            fractions.append(100 * p.mean())
            gradients.append(100 * (p * (1 - p)) @ at / len(v))
        gradient = gradients[1] - gradients[0]
        change, half = fractions[1] - fractions[0], halo.M.Z95 * np.sqrt(gradient @ cov @ gradient)
        out[key] = dict(near=fractions[0], far=fractions[1], estimate=change, low=change - half, high=change + half)
    return out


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
    out = {k: summarize(p, support=k == "pooled") for k, p in arms.items()}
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
    # The medians in ``groups`` count each host once, these ones each satellite.
    out["medians"] = {
        side: {arm: float((10**p.ld[p.cg == flag]).median()) for arm, flag in (("cg", 1), ("ordinary", 0))}
        for side, p in (("low", v[v.mass < 10]), ("high", v[v.mass >= 10]))
    }
    # An ordinary satellite can be the nearest bright galaxy itself. Use the next one for those.
    is_target = v.objid.eq(v.near)
    assert not is_target[v.cg == 1].any()
    leave = v.ld.where(~is_target, np.log10(v.second))
    others = v.assign(ld=leave, ld2=leave**2)
    for key, side, outcome in (("", v.mass < 10, "Q"), ("_high", v.mass >= 10, "joint")):
        out["self_count" + key] = int(is_target[side].sum())
        out["leave" + key] = halo._interval(sm._diff(others[side], outcome, COLUMNS))
    external = catalogue[catalogue.mass < 10]
    ld = np.log10(external.other)
    out["outside"] = halo._interval(
        sm._diff(external.assign(ld=ld, ld2=ld**2), "Q", COLUMNS)
    )
    out["central"] = sm._contrasts(catalogue[catalogue.agrees], COLUMNS)
    high = v[v.mass >= 10]
    out["auto"] = _quenched_early_types(high[high.extra == 0])
    out["dn4000"] = _spectral_ages(high, sdss)
    out["ordinary_trend"] = _ordinary_trend(high, [out["groups"]["ordinary"][q] for q in ("q25", "q75")])
    # Rich groups weigh more when each satellite counts once. Hold the host richness fixed, then weigh groups equally.
    out["richness"] = {key: halo._interval(sm._diff(high, "joint", cols + ["logN"]))
                       for key, cols in (("radial", sm.COMBINED), ("distance", COLUMNS))}
    out["weights"] = group_weights.compare(v, sm.COMBINED, COLUMNS)
    # The models of the parent sample have no halo mass. See what that changes here when groups count equally.
    out["weights_kpc"] = halo._interval(
        sm._diff(high, "joint", sm.KPC + ["ld", "ld2"], weights=group_weights.per_group(high)))
    return out, h[["d", "near", "internal", "second"]].rename(
        columns={"d": "distance_kpc", "near": "neighbour_objid", "second": "second_kpc"}
    )
