"""Symmetric neighbour searches around compact and ordinary groups.

Use Tempel positions, magnitudes and redshifts on both sides, including for the
neighbours. No measurement of star formation enters these searches.

``fixed_distance`` adjusts for projected distance from each BGG to the nearest
bright neighbour. ``compare`` applies one isolation cut to compact and ordinary
central quartets, where only the three satellites of each quartet can contribute.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import hickson as hk
from . import halo, neighbourhood
from . import stellar_mass as sm
from .common import COSMO, INPUTS

APERTURES = {"r072": 0.72, "r100": 1.0}
SEARCH = 6.0  # largest distance searched for a neighbour, in r200c
DISTANCE = ["log_d", "log_d2"]


def _sky():
    return pd.read_csv(INPUTS / "tempel_lowz.csv.gz", dtype={"objid": "int64"}).drop_duplicates("objid")


def nearest_neighbour(bgg, core, sky, *, gap=hk.RANGE, window=hk.DV_MAX):
    """Projected distance (r200c) from each BGG to the nearest bright galaxy outside the group core.

    ``bgg`` is indexed by host, and ``core`` maps each host to the galaxies that do not count.
    A neighbour lies within ``gap`` magnitudes and ``window`` km/s of the BGG.
    Infinity means none within SEARCH.
    """
    kpc = COSMO.angular_diameter_distance(bgg.z.to_numpy()).to_value("kpc")
    centre = hk._unit(bgg.RA.to_numpy(), bgg.Dec.to_numpy()).T
    tree = cKDTree(hk._unit(sky.raj2000, sky.dej2000).T)
    found = tree.query_ball_point(centre, 2 * np.sin(SEARCH * bgg.r200.to_numpy() / kpc / 2))
    out = {}
    for b, da, u, i in zip(bgg.itertuples(), kpc, centre, found):
        n = sky.iloc[i]
        n = n[~n.objid.isin(core[b.Index]) & (n.absmag_r <= b.M_BGG + gap)
              & ((n.zcmb - b.z).abs() * hk.C_KMS / (1 + b.z) <= window)]
        chord = np.linalg.norm(hk._unit(n.raj2000.to_numpy(), n.dej2000.to_numpy()).T - u, axis=1)
        out[b.Index] = (2 * np.arcsin(chord / 2)).min(initial=np.inf) * da / b.r200
    return pd.Series(out)


def _with_distance(t, distance):
    x = np.log10(t.host.map(distance).clip(upper=SEARCH))
    assert x.notna().all()
    return t.assign(log_d=x, log_d2=x**2)


def fixed_distance(cg_members, quartets, first, t, sdss):
    """CG minus ordinary contrasts at the same distance to the nearest bright neighbour.

    The core of an ordinary group is its BGG with the three nearest eligible satellites. That of a CG
    is the CG. All eligible satellites enter, as in the comparison without this distance.
    """
    ordinary = pd.concat(quartets, ignore_index=True)
    ordinary = ordinary[ordinary.host.isin(t.loc[t.cg == 0, "host"])]
    cols = ["objid", "RA", "Dec", "z", "M_BGG", "r200", "halo"]
    bgg = pd.concat([cg_members[cg_members.sat == 0].set_index("host")[cols],
                     first.loc[ordinary.host.unique(), cols]]).rename_axis("host")
    assert bgg.index.is_unique
    core = pd.concat([u[["host", "objid"]] for u in (cg_members, ordinary, bgg.reset_index())])
    core = core.groupby("host").objid.agg(set)
    sky = _sky()
    proper, measured = neighbourhood.physical(t, bgg, core, ordinary, sky, sdss)
    # Retain the former capped, halo-scaled metric for the sensitivity checks.
    distance = nearest_neighbour(bgg, core, sky)
    np.testing.assert_allclose((measured.distance_kpc / bgg.r200.reindex(measured.index)).clip(upper=SEARCH),
                               distance.reindex(measured.index).clip(upper=SEARCH),rtol=1.e-7)
    sides = {"low": t.mass < 10, "high": t.mass >= 10}

    def quenching(frame, extra=DISTANCE):
        return {k: halo._interval(sm._diff(frame[m.reindex(frame.index)], "Q", sm.COMBINED + extra))
                for k, m in sides.items()}

    u = _with_distance(t, distance)
    central = u[u.objid.isin(cg_members.objid) | u.objid.isin(ordinary.objid)]
    beyond = t[t.host.map(distance) > 1]
    out = dict(
        search=SEARCH,
        fixed=sm._contrasts(u, sm.COMBINED + DISTANCE),
        shift={k: {y: halo._interval(halo._difference(
            sm._diff(u[m], y, sm.COMBINED + DISTANCE), sm._diff(u[m], y, sm.COMBINED))) for y in ("Q", "E")}
            for k, m in sides.items()},
        # The same cut on both sides, no neighbour inside r200c.
        beyond_r200=dict(sm._contrasts(beyond, sm.COMBINED),
                         ordinary_hosts=int(beyond[beyond.cg == 0].host.nunique())),
        variants=dict(
            linear=quenching(u, DISTANCE[:1]),
            two_magnitudes=quenching(_with_distance(t, nearest_neighbour(bgg, core, sky, gap=2.0))),
            window_500=quenching(_with_distance(t, nearest_neighbour(bgg, core, sky, window=500.0))),
            central_satellites=quenching(central),
        ),
    )
    groups = t.drop_duplicates("host").set_index("host").cg.astype(int).to_frame()
    groups = groups.join(distance.rename("distance")).join(ordinary.groupby("host").isolated.first())
    passing = groups.isolated.eq(True)
    out["groups"] = {
        key: dict(zip(("q25", "median", "q75"), v.quantile([0.25, 0.5, 0.75])), n=len(v), none=int(np.isinf(v).sum()))
        for key, v in [("cg", groups.distance[groups.cg == 1]), ("ordinary", groups.distance[groups.cg == 0]),
                       ("isolated_quartet", groups.distance[passing])]
    }
    out["satellites"] = {k: u[m].assign(d=u.host.map(distance)).groupby("cg").d.median().rename({0: "ordinary", 1: "cg"}).to_dict()
                         for k, m in sides.items()}
    return out, groups.join(measured).rename_axis("host").reset_index(), proper


def neighbour_table(members, sky):
    """Enclosing radius and distance to the nearest vetoing neighbour in r200c.

    The search reaches the largest tested aperture. Infinity means no veto
    within that range. The redshift window and flux cuts apply to both arms.
    """
    galaxies = sky.set_index("objid", verify_integrity=True)
    tree = cKDTree(hk._unit(sky.raj2000, sky.dej2000).T)
    rows = []
    for host, g in members.groupby("host"):
        if len(g) != 4 or g.objid.nunique() != 4:
            raise ValueError(f"Invalid quartet in host {host}")
        if not g.objid.isin(galaxies.index).all():
            continue
        q = galaxies.loc[g.objid]
        z, rb = q.zcmb.median(), q.mag_r.min()
        if rb > hk.RB_MAX or q.mag_r.max() - rb > hk.RANGE or (q.zcmb - z).abs().max() * hk.C_KMS > hk.DV_MAX:
            continue
        ra, dec = q.raj2000.mean(), q.dej2000.mean()
        centre, radius = hk.smallest_circle(hk.tangent(q.raj2000, q.dej2000, ra, dec))
        direction = hk._unit(*hk._centre_sky(centre, ra, dec))
        da = COSMO.angular_diameter_distance(q.zcmb.mean()).to_value("kpc")
        theta = np.rad2deg(g.r200.iloc[0] / da) * 3600
        search = max(3 * radius, max(APERTURES.values()) * theta)
        near = sky.iloc[tree.query_ball_point(direction, np.deg2rad(search / 3600) * 1.0001)]
        other = near[~near.objid.isin(g.objid) & ((near.zcmb - z).abs() * hk.C_KMS <= hk.DV_MAX)]
        distance = np.linalg.norm(hk.tangent(other.raj2000, other.dej2000, ra, dec) - centre, axis=1)
        gap = other.mag_r.to_numpy() - rb
        rows.append(dict(host=host, radius=radius / theta,
                         strict=distance[gap <= hk.RANGE].min(initial=np.inf) / theta,
                         relaxed=distance[gap <= hk.RANGE - hk.TOLERANCE].min(initial=np.inf) / theta))
    return pd.DataFrame(rows).set_index("host")


def _massive_early_types(selected):
    """Quenched early types above the mass division, without and with the neighbour distance, then matched directly."""
    v = selected[selected.mass >= 10]
    v = v.assign(joint=v.Q * v.E)
    fits = {key: halo._interval(sm._diff(v, "joint", cols))
            for key, cols in (("radial", sm.COMBINED), ("distance", neighbourhood.COLUMNS))}
    # The matching compares E and Q. Let the joint class take the place of E.
    return dict(events=int(v.joint[v.cg == 1].sum()), **fits, direct=halo._matching(v.assign(E=v.joint))["E"])


def compare(cg_members, quartets, first, t, kpc):
    """Refit the paper's two mass ranges for each common aperture.

    ``kpc`` holds the distance from each BGG to the nearest bright galaxy outside the core.
    """
    cg = cg_members[cg_members.groupby("host").objid.transform("size") == 4]
    ordinary = pd.concat(quartets, ignore_index=True)
    ordinary = ordinary[ordinary.host.isin(t.loc[t.cg == 0, "host"])]
    bg = first.loc[ordinary.host.unique()].reset_index()
    members = pd.concat([u[["host", "objid", "r200"]] for u in (cg, bg, ordinary)], ignore_index=True)
    flags = neighbour_table(members, _sky())
    sample = t[t.objid.isin(members.objid) & t.host.isin(flags.index)].join(flags, on="host")
    sample = sample.assign(ld=np.log10(sample.host.map(kpc)), ld2=lambda x: x.ld**2)
    result = {}
    for veto in ("strict", "relaxed"):
        result[veto] = {}
        for key, aperture in {"angular": 3 * sample.radius, **APERTURES}.items():
            # Compare exactly the same CG satellites before and after the
            # ordinary veto, also requiring the aperture to enclose the quartet.
            inside = sample.radius <= aperture
            isolated = sample[veto] > aperture
            selected = sample[inside & isolated]
            broad = sample[inside & (isolated | sample.cg.eq(0))]
            row = sm._contrasts(selected, sm.COMBINED)
            row["before"] = sm._contrasts(broad, sm.COMBINED)
            for side, high in (("low", False), ("high", True)):
                a, b = [df[df.mass.ge(10) == high] for df in (selected, broad)]
                row[side]["shift"] = halo._interval(halo._difference(
                    sm._diff(a, "Q", sm.COMBINED), sm._diff(b, "Q", sm.COMBINED)))
                row[side]["direct_targets"] = len(halo._match_indices(a[a.cg == 1], a[a.cg == 0])[0])
            row["high"]["joint"] = _massive_early_types(selected)
            row["cg_hosts"] = selected.loc[selected.cg == 1, "host"].nunique()
            row["ordinary_hosts"] = selected.loc[selected.cg == 0, "host"].nunique()
            for label, code in (("cg", 1), ("ordinary", 0)):
                radii = selected.loc[selected.cg == code].drop_duplicates("host").radius
                row[label + "_median_aperture"] = 3 * radii.median() if key == "angular" else aperture
            result[veto][key] = row
    # Fix the compact galaxies when changing the outer search radius.
    # For the model-free comparison require the very same targets to have
    # direct neighbours in at least three ordinary hosts in each reference.
    low = sample[sample.mass < 10]
    angular = low.strict > 3 * low.radius
    fixed = (low.radius <= APERTURES["r072"]) & (low.strict > APERTURES["r072"])
    targets = low[low.cg.eq(1) & angular & fixed]
    refs = {k: low[low.cg.eq(0) & ok] for k, ok in (("angular", angular), ("r072", fixed))}
    supported = [set(halo._match_indices(targets, ref)[0]) for ref in refs.values()]
    common = targets.iloc[sorted(set.intersection(*supported))]
    result["common_low"] = dict(n=len(targets), events=int(targets.Q.sum()), direct_targets=len(common))
    pairs = {}
    for key, ref in refs.items():
        frame = pd.concat([targets, ref], ignore_index=True)
        pairs[key] = sm._diff(frame, "Q", sm.COMBINED)
        result["common_low"][key] = dict(
            fit=halo._interval(pairs[key]),
            direct=halo._matching(pd.concat([common, ref], ignore_index=True)),
        )
    result["common_low"]["shift"] = halo._interval(halo._difference(pairs["angular"], pairs["r072"]))
    flags["cg"] = flags.index.isin(cg.host)
    return result, flags.reset_index()
