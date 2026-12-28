"""Companions of every unflagged HMCG at fixed projected radius and neighbour distance, both in kpc.

``stellar_mass._unselected_hmcg_check`` compares the HMCGs inside and outside the sample at fixed projected radius.
Here the distance from each BGG to the nearest bright galaxy outside its CG enters as well, as in the main comparison.
The outcomes are the quenched fraction at low mass and the fraction of quenched early types at high mass. The HMCGs
are also divided by whether every member has a Lim--Tempel match, inside and outside the sample.

Radii and neighbours start from the apparent brightest member. The HMCGs have no common halo mass.
"""

import numpy as np
import pandas as pd

from . import group_weights, halo as H, joint, models, neighbourhood as N
from . import parent_coverage, parent_density, parent_matching, parent_missing, parent_trend, stellar_mass as SM

DISTANCE = parent_missing.TERMS
OUTCOMES = {"low": "Q", "high": "joint"}
# Largest differences allowed between a massive CG satellite and its direct matches.
CALIPERS = dict(mass=H.CALIPERS["mass"], zbg=H.CALIPERS["zbg"], log_r=H.CALIPERS["log_x"],
                ld=N.TOLERANCE, M_BGG=0.5)
COLUMNS = ["objid", "host", "cg", "Q", "E", "M_BGG", *SM.KPC]


def satellites(galaxies, uniform, kpc, magnitudes, sky, *, include_missing=False):
    """CG companions and ordinary satellites, optionally before measurement cuts.

    ``galaxies`` comes from ``stellar_mass.unflagged_hmcgs``. ``kpc`` holds the distances of the ordinary hosts
    and ``magnitudes`` the absolute magnitudes of the CG members.
    """
    first = galaxies[galaxies.rk == 1].set_index("host", verify_integrity=True)
    bgg = pd.DataFrame(dict(RA=first.ra0, Dec=first.dec0, z=first.z0,
                            M_BGG=first.objid.map(magnitudes).fillna(first.M1_h)))
    near = N.distances(bgg, galaxies.groupby("host").objid.agg(set), sky).d
    cg = galaxies[(galaxies.rk > 1) & (galaxies.r > 0)]
    cg = cg.assign(M_BGG=cg.host.map(bgg.M_BGG))
    ordinary = uniform[uniform.cg == 0]
    t = pd.concat([cg[COLUMNS], ordinary[COLUMNS]], ignore_index=True)
    assert not near.index.isin(ordinary.host).any()
    ld = np.log10(t.host.map(pd.concat([kpc[kpc.index.isin(ordinary.host)], near])))
    measured = t[["Q", "E", *SM.KPC]].notna().all(axis=1)
    assert np.isfinite(ld[measured | t.cg.eq(1)]).all() and t.M_BGG.notna().all()
    t = t.assign(ld=ld, ld2=ld**2, joint=t.Q * t.E, classified=measured)
    return t if include_missing else t[measured]


def _side(t, side):
    return t[t.mass < 10] if side == "low" else t[t.mass >= 10]


def _contrasts(t, hosts):
    """Contrasts of the CGs ``hosts`` with all ordinary satellites, and host influences with the distance."""
    v = t[(t.cg == 0) | t.host.isin(hosts)]
    out, scores = dict(cgs=len(hosts)), {}
    for side, y in OUTCOMES.items():
        w = _side(v, side)
        a = w[w.cg == 1]
        scores[side] = SM._diff(w, y, DISTANCE)
        out[side] = dict(n=len(a), events=int(a[y].sum()), hosts=int(a.host.nunique()),
                         without=H._interval(SM._diff(w, y, H.MASS_Z + ["extra"])),
                         radial=H._interval(SM._diff(w, y, SM.KPC)), distance=H._interval(scores[side]))
    return out, scores


def _same_composition(t, incomplete, separation):
    """Incomplete minus complete matches among CG satellites alone, without and with the properties of the CG.

    Missing spectra depend on brightness and angular separation, so the second fit holds fixed the BGG magnitude and
    the smallest separation between members. Both average over the satellites of complete matches.
    """
    v = _side(t[t.cg == 1], "high").assign(separation=lambda x: np.log10(x.host.map(separation)))
    assert np.isfinite(v.separation).all()
    lost = v.host.isin(incomplete)
    return dict(free=_among_cgs(v, lost, "joint", DISTANCE),
                fixed=_among_cgs(v, lost, "joint", DISTANCE + ["M_BGG", "separation"]))


def _among_cgs(v, incomplete, outcome, cols):
    """Incomplete minus complete matches without ordinary controls, at the covariates of the complete ones."""
    complete, other = H._predictions(v, outcome, cols, incomplete.astype(int))
    return H._interval(H._difference(other, complete))


def _measured_differently(cg):
    """Could the way we measure star formation make the two sets of CGs differ?

    First compare massive companions of the same colour, then define quenching by weak Halpha emission.
    ``changed`` counts the companions that enter or leave the class of quenched early types with that definition.
    """
    cg = cg.assign(colour2=(cg.colour - 0.7) ** 2, weak=(cg.ew_halpha > -3) * cg.E)
    assert cg[["colour", "ew_halpha"]].notna().all().all()
    return dict(n=len(cg), changed=int(cg.weak.ne(cg.joint).sum()),
                colour=_among_cgs(cg, ~cg.complete, "joint", DISTANCE + ["colour", "colour2"]),
                halpha=_among_cgs(cg, ~cg.complete, "weak", DISTANCE))


def _by_surface_brightness(raw):
    """High-mass contrast of the CGs brighter and fainter than their median group surface brightness."""
    mu = raw[raw.cg == 1].groupby("host").mu.first()
    median = mu.median()
    high = _side(raw[raw.classified], "high")
    out, scores = dict(median=median), {}
    for key, hosts in (("bright", mu.index[mu <= median]), ("faint", mu.index[mu > median])):
        row, scores[key] = _massive(high[(high.cg == 0) | high.host.isin(hosts)])
        out[key] = dict(row, groups=len(hosts))
    return dict(out, difference=H._interval(H._difference(scores["bright"], scores["faint"])))


def _next_neighbour(t):
    """Repeat both contrasts when an ordinary satellite never counts as its own neighbour."""
    ld = np.log10(t.next_kpc)
    v = t.assign(ld=ld, ld2=ld**2)
    out = {}
    for side, outcome in OUTCOMES.items():
        w = _side(v, side)
        own = w.next_kpc.ne(w.distance_kpc)
        assert not own[w.cg == 1].any()
        out[side] = dict(own=int(own.sum()), controls=int((w.cg == 0).sum()), **H._interval(SM._diff(w, outcome, DISTANCE)))
    return out


def _massive(t, outcome="joint"):
    """Contrast and host scores for one mass cut, outcome and set of controls."""
    a = t[t.cg == 1]
    score = SM._diff(t, outcome, DISTANCE)
    return dict(n=len(a), events=int(a[outcome].sum()), hosts=a.host.nunique(),
                controls=len(t) - len(a), **H._interval(score)), score


def _by_match(high, groups, complete, outcome="joint"):
    """Refit both arms against the same controls, keeping their covariance in the difference."""
    out, scores = {}, {}
    for key, hosts in (("complete", groups & complete), ("incomplete", groups - complete)):
        v = high[(high.cg == 0) | high.host.isin(hosts)]
        out[key], scores[key] = _massive(v, outcome)
        out[key]["groups"] = len(hosts)  # includes CGs without a classified massive companion
    out["difference"] = H._interval(H._difference(scores["incomplete"], scores["complete"]))
    return out


def sensitivity(raw):
    """Separate catalogue membership from the availability of DR16 properties.

    Construct every group-level filter on all companions, including those without
    a stellar mass. Only then select the classified, massive companions. A missing
    brightest member refers to the same apparent-r centre as R and D.
    """
    a = raw[raw.cg == 1]
    complete = set(a.host[a.complete])
    groups = set(a.host)
    t = raw[raw.classified]
    high = _side(t, "high")
    cg = high[high.cg == 1]

    def every(mask):
        flags = mask.groupby(a.host).all()
        return set(flags.index[flags])

    only_centre = every(a.in_lim & ~a.centre_in_lim)
    assert only_centre.isdisjoint(complete)
    restrictions = dict(
        centre_only=complete | only_centre,
        all_q=every(a.Q.notna()),
        all_classes=every(a.classified),
        single=every(a.nlim == 1),
        split=every(a.nlim > 1),
        same_centre=every(a.same_centre),
    )
    checks = {name: _by_match(high, members, complete) for name, members in restrictions.items()}
    # Excluding designated centrals leaves some companions without any Lim ID.
    # A separate, stricter check requires a known non-central on each side.
    for key, mask in (("exclude_central", ~high.central), ("noncentral", high.in_lim & ~high.central)):
        v = high[mask]
        checks[key] = _by_match(v, groups, complete)
        checks[key]["all"] = _massive(v)[0]
    checks["central"] = dict(cg=int(cg.central.sum()), ordinary=int(high.central[high.cg == 0].sum()),
                             unknown=int((~cg.in_lim).sum()), changed=a.host[~a.same_centre].nunique())
    checks["cuts"] = {str(cut): _massive(t[t.mass >= cut])[0] for cut in (9.8, 10.2)}
    checks["measurement"] = _measured_differently(cg)
    for y in ("Q", "E"):
        checks[y] = _by_match(high, groups, complete, y)
        checks[y]["all"] = _massive(high, y)[0]
    return checks


def diagnostics(t, cgs, selected, complete, separation):
    """Compare the CGs of the sample with the others, and complete with incomplete Lim--Tempel matches.

    ``cgs`` lists all the CGs, ``selected`` those of the sample and ``complete`` those with a match for every member,
    by their negative HMCG numbers. ``separation`` is the smallest angle between two members of each CG.
    """
    cgs, selected, complete = set(cgs), set(selected), set(complete)
    assert selected <= cgs and complete <= cgs and set(t.host[t.cg == 1]) <= cgs
    left_out, incomplete = cgs - selected, cgs - complete
    sets = dict(all=cgs, selected=selected, left_out=left_out, complete=complete, incomplete=incomplete)
    for name, group in (("selected", selected), ("left_out", left_out)):
        sets[name + "_complete"], sets[name + "_incomplete"] = group & complete, group & incomplete
    out, scores = {}, {}
    for name, hosts in sets.items():
        out[name], scores[name] = _contrasts(t, hosts)

    def difference(a, b):
        return {side: H._interval(H._difference(scores[a][side], scores[b][side])) for side in OUTCOMES}

    out["selected_minus_left_out"] = difference("selected", "left_out")
    out["incomplete_minus_complete"] = difference("incomplete", "complete")
    for name in ("selected", "left_out"):
        out[name + "_incomplete_minus_complete"] = difference(name + "_incomplete", name + "_complete")
    out["same_composition"] = _same_composition(t, incomplete, separation)
    return out


def compare(raw):
    """Compare the parent sample, using HMCG and Tempel for the auxiliary selection checks."""
    a = raw[raw.cg == 1]
    complete = set(a.host[a.complete])
    t = raw[raw.classified]
    out = diagnostics(t, a.host.unique(), a.host[a.selected].unique(), complete, a.groupby("host").sep_arcsec.first())
    out["calipers"] = CALIPERS
    out["checks"] = sensitivity(raw)
    # Every row is a satellite or a companion. No BGG enters.
    high = _side(t, "high").assign(sat=1)
    out["classes"], out["spiral_difference"] = joint._multinomial(high, DISTANCE)
    out["early_types"] = joint.early_types(high, radial=SM.KPC, distance=DISTANCE)
    # Like the 4000 A break, the colour reddens with stellar age. It is known for every galaxy here.
    out["colour"] = models.fit(high[high.joint == 1], "colour", DISTANCE)
    out["weights"] = group_weights.compare(t, SM.KPC, DISTANCE)
    out["weight_checks"] = group_weights.parent_checks(raw, calipers=CALIPERS)
    out["density"] = parent_density.diagnostics(raw)
    out["surface_brightness"] = _by_surface_brightness(raw)
    out["next_neighbour"] = _next_neighbour(t)
    out["direct"] = parent_matching.diagnostics(t, complete, CALIPERS, t.in_lim & ~t.central)
    out["missing"] = parent_missing.diagnostics(raw, complete)
    out["trend"], bins = parent_trend.diagnostics(raw)
    out["trend"]["bins"] = bins.to_dict("records")
    companions = t[t.cg == 1]
    out["factorial"] = parent_coverage.factorial(companions)
    out["trend"]["slopes"]["conditional"] = parent_coverage.conditional_slope(companions)
    return out
