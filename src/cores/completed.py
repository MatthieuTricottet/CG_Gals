"""The halo analysis including CGs with an incomplete Lim--Tempel match.

The match to the Lim--Tempel catalogue needs every HMCG member. Lim et al. (2017) use SDSS DR13
redshifts, so galaxies without an SDSS spectrum, often bright ones, are absent from their groups
even when another survey measured the redshift. An HMCG with such a member is lost at the match,
and when the member is the BGG the group finder can scatter its companions over several hosts.

Some matches fail despite all members appearing in Lim individually. Reconstruct the HMCG
using its redshifts and Tempel et al. (2017) magnitudes where available.
A lost HMCG is *recovered* when it then meets the criteria of the main selection:

* the BGG lies in the redshift window and every member within three magnitudes of it;
* the membership rule of Lim et al. (2017, their eqs. 4--8) puts all members in one host;
* no brighter Tempel galaxy lies within 500 kpc and 1000 km/s of the BGG.

The same gap gives some ordinary hosts the wrong BGG, so hosts with a brighter neighbour that
Lim et al. lack are removed from the reference. No satellite property enters any of these steps.

``run.py`` stores the results under ``completed`` in ``output/cores/results.json``, with the key
structure of ``stellar_mass``, and leaves the published-sample blocks untouched.
"""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import expit, logit
from scipy.stats import norm

from . import halo as H
from . import hickson as HK
from . import models as M
from . import parent_trend
from . import stellar_mass as SM
from . import completeness, joint, neighbourhood, one_criterion, other_spectra, parent_missing, parent_sample
from . import primary_checks, quartet_control, radial_effect
from .within_cg import ordinary_prediction
from .host_membership import classify_hosts
from .common import (
    BASE, COSMO, DATA, DELTA_MAG, INPUTS, M_LIM, SEED, Z_MAX, Z_MIN, configuration_frame, dr16, halpha_width,
    hmcg_members, hmcg_table, projected_kpc,
)
from ..sample_construction import _c_lcdm, lmass_200, r_200_kpc

RESTORED = DATA / "hmcg_restored.csv"
BACKGROUND = 10.0  # P_B of Lim et al. (2017)
NEAR = (500.0, 1000.0)  # kpc, km/s
LIM_OFFSET = 0.32  # log10 L_r of Tempel minus Lim (h^-2 units), as in hickson.measure
PERMUTATIONS = 9999
TWIN_ARCSEC = 1.0
BRIGHT, FIBRE = 14.5, 55.0  # r magnitude above which SDSS rarely takes a spectrum, fibre collision limit (arcsec)
CLOSE_KPC = 60.0


# ---------------------------------------------------------------------------
# Galaxies that Lim et al. lack
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def tempel() -> pd.DataFrame:
    """Tempel et al. (2017) galaxies at z < 0.065 and whether Lim et al. (2017) have them."""

    t = pd.read_csv(INPUTS / "tempel_lowz.csv.gz", dtype={"objid": "int64", "specobjid": "int64"})
    t = t.drop_duplicates("objid").rename(columns=dict(raj2000="ra", dej2000="dec", zcmb="z", absmag_r="M"))
    t["in_lim"] = t.objid.isin(HK.lim_catalogue().objid)
    return t.set_index("objid")[["specobjid", "ra", "dec", "z", "M", "in_lim"]]


def brighter_neighbours(centres: pd.DataFrame, among: pd.DataFrame, near=NEAR) -> np.ndarray:
    """Number of galaxies of ``among`` brighter than each centre inside the window ``near``."""

    tree = cKDTree(HK._unit(among.ra.to_numpy(), among.dec.to_numpy()).T)
    ids, z, mag = among.index.to_numpy(), among.z.to_numpy(), among.M.to_numpy()
    da = COSMO.angular_diameter_distance(centres.z.to_numpy()).to_value("kpc")
    found = tree.query_ball_point(HK._unit(centres.ra.to_numpy(), centres.dec.to_numpy()).T, 2 * np.sin(near[0] / da / 2))
    out = []
    for c, idx in zip(centres.itertuples(), found):
        idx = np.asarray(idx, dtype=int)
        dv = HK.C_KMS * np.abs(z[idx] - c.z) / (1 + c.z)
        out.append(int(((ids[idx] != c.objid) & (dv < near[1]) & (mag[idx] < c.M)).sum()))
    return np.array(out)


def wrong_bgg(centres: pd.DataFrame, near=NEAR) -> np.ndarray:
    """Centres with a brighter neighbour that Lim et al. lack."""

    t = tempel()
    return brighter_neighbours(centres, t[~t.in_lim], near) > 0


# ---------------------------------------------------------------------------
# Membership rule of Lim et al. (2017)
# ---------------------------------------------------------------------------


def _mass_terms(M1, gap):
    a, b = np.asarray(M1, float) + 21.5, np.asarray(gap, float) - 1.5
    return np.column_stack([np.ones_like(a), a, b, a * a, a * b, b * b])


@lru_cache(maxsize=1)
def mass_calibration() -> dict:
    """Lim halo mass from the BGG magnitude and the gap to a satellite.

    Lim et al. (2017) take the gap to the fourth satellite, or to the faintest of a smaller group.
    A quadratic is fitted to their own masses, for hosts with three and with at least four satellites.
    """

    q = HK.lim_catalogue()[["objid", "limgroup", "z"]]
    q = q[(q.z > Z_MIN) & (q.z < Z_MAX)].assign(M=lambda x: x.objid.map(tempel().M)).dropna(subset=["M"])
    q = q.sort_values(["limgroup", "M", "objid"])
    q["k"] = q.groupby("limgroup").cumcount()
    top = q[q.k <= 4].pivot(index="limgroup", columns="k", values="M")
    mass = _lim_groups().mh.reindex(top.index)
    out = {}
    for n, keep in [(3, top[3].notna() & top[4].isna()), (4, top[4].notna())]:
        gap = top[n] - top[0]
        keep &= (top[0] < -20) & (gap <= DELTA_MAG)
        x, y = _mass_terms(top[0][keep], gap[keep]), mass[keep].to_numpy()
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        out[n] = dict(n=int(keep.sum()), coefficients=beta, scatter=float((y - x @ beta).std()))
    return out


@lru_cache(maxsize=1)
def _lim_groups():
    return pd.read_csv(DATA / "SDSS(L) group.dat", sep=r"\s+", skiprows=11, header=None,
                       usecols=[0, 5], names=["host", "mh"]).set_index("host", verify_integrity=True)


def halo_mass(magnitudes) -> float:
    """Predicted log M_180m (h^-1 Msun) of a group from the magnitudes of its members."""

    m = np.sort(np.asarray(magnitudes, float))
    n = min(len(m) - 1, 4)
    if n < 3:
        raise ValueError("The mass calibration needs at least three satellites")
    return float((_mass_terms([m[0]], [m[n] - m[0]]) @ mass_calibration()[n]["coefficients"])[0])


def density_contrast(R, dz, lm180: float, z: float) -> np.ndarray:
    """P_M of Lim et al. (2017, eqs. 4--8) at projected distance R (kpc) and redshift offset dz.

    The NFW concentration follows the mass conversion of Paper I instead of Zhao et al. (2009).
    """

    h, mass = COSMO.h, 10 ** (lm180 - 14)
    r180 = 1330.0 / h * mass ** (1 / 3) / (1 + z)
    sigma = 418.0 * mass**0.3367 * (1 + z)
    m200 = lmass_200(lm180 - np.log10(h), z)
    rs = r_200_kpc(m200, z) / _c_lcdm(10**m200, z)
    c = r180 / rs
    # A finite floor avoids the logarithmic divergence of the surface density at the centre.
    x = np.maximum(np.atleast_1d(np.asarray(R, float)) / rs, 1e-3)
    f = np.full(x.shape, 1 / 3)
    low, high = x < 1 - 1e-6, x > 1 + 1e-6
    s = np.sqrt(1 - x[low] ** 2)
    f[low] = (1 - np.log((1 + s) / x[low]) / s) / (x[low] ** 2 - 1)
    s = np.sqrt(x[high] ** 2 - 1)
    f[high] = (1 - np.arctan(s) / s) / (x[high] ** 2 - 1)
    surface = 2 * rs * 60 * c**3 / (np.log(1 + c) - c / (1 + c)) * f / 1000  # Mpc, over the mean density
    velocity = HK.C_KMS / (np.sqrt(2 * np.pi) * sigma) * np.exp(-0.5 * (HK.C_KMS * np.asarray(dz) / sigma) ** 2)
    return COSMO.H0.value / HK.C_KMS * surface * velocity


def _centre(q: pd.DataFrame):
    """Luminosity-weighted position and redshift, the group centre of Lim et al. without stellar masses."""

    w = 10 ** (-0.4 * (q.M - q.M.min()))
    return tuple(np.average(q[c], weights=w) for c in ("ra", "dec", "z"))


def _contrast(q: pd.DataFrame, centre, lm180: float) -> np.ndarray:
    ra, dec, z = centre
    return density_contrast(projected_kpc(q.ra, q.dec, ra, dec, z), q.z.to_numpy() - z, lm180, z)


# ---------------------------------------------------------------------------
# Restored compact groups
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def members() -> pd.DataFrame:
    """Every HMCG member, brightest first, with the HMCG photometry where Tempel lack the galaxy."""

    d = hmcg_members().rename(columns=dict(ra0="ra", dec0="dec", z0="z"))
    d["M"] = d.objid.map(tempel().M)
    d["in_tempel"] = d.M.notna()
    own = d.r0 - COSMO.distmod(d.z.clip(lower=0.003).to_numpy()).value
    d["M"] = d.M.fillna(own + (d.M - own).median())
    d["in_lim"] = d.objid.isin(HK.lim_catalogue().objid)
    d = _drop_duplicates(d).sort_values(["cg", "M", "objid"]).reset_index(drop=True)
    d["sat"] = d.duplicated("cg").astype(int)
    # Magnitude gap to the BGG, both galaxies in the same photometry.
    b = d[d.sat == 0].set_index("cg")
    same = d.in_tempel & d.cg.map(b.in_tempel)
    d["gap"] = np.where(same, d.M - d.cg.map(b.M), d.r0 - d.cg.map(b.r0))
    return d[["cg", "objid", "ra", "dec", "z", "r0", "M", "gap", "in_tempel", "in_lim", "sat"]]


def _drop_duplicates(d: pd.DataFrame) -> pd.DataFrame:
    """Drop the second entry of a galaxy listed twice under two SDSS identifiers.

    HMCG 181 has its BGG twice, 0.06 arcsec apart. The next closest pair of members is at 3.2 arcsec.
    """

    d = d.sort_values(["cg", "in_tempel", "objid"], ascending=[True, False, True]).reset_index(drop=True)
    u = HK._unit(d.ra.to_numpy(), d.dec.to_numpy()).T
    pairs = cKDTree(u).query_pairs(2 * np.sin(np.deg2rad(TWIN_ARCSEC / 3600) / 2))
    return d.drop(index=[max(i, j) for i, j in pairs if d.cg[i] == d.cg[j]])


def nearest_member(d: pd.DataFrame) -> pd.Series:
    """Angular distance (arcsec) of each galaxy to the nearest other member of its CG."""

    out = pd.Series(np.nan, index=d.index)
    for _, q in d.groupby("cg"):
        chord = cKDTree(HK._unit(q.ra.to_numpy(), q.dec.to_numpy()).T)
        out[q.index] = np.rad2deg(2 * np.arcsin(chord.query(chord.data, k=2)[0][:, 1] / 2)) * 3600
    return out


def restore(reg: pd.DataFrame, *, mass_shift: float = 0.0, near=NEAR) -> pd.DataFrame:
    """Apply the group finder rule to each unflagged HMCG in the volume, missing members included."""

    r = reg.set_index("cg")
    d = members()
    first = d[d.sat == 0].set_index("cg")
    keep = first.index[r.flag.reindex(first.index).eq(0) & (first.z > Z_MIN) & (first.z < Z_MAX)]
    first = first.loc[keep]
    t, rows = tempel(), []
    tree = cKDTree(HK._unit(t.ra.to_numpy(), t.dec.to_numpy()).T)
    for cg, q in d[d.cg.isin(keep)].groupby("cg"):
        lm180 = halo_mass(q.M) + mass_shift
        centre = _centre(q)
        # Other Tempel galaxies that the rule would put in the same halo, for the host richness.
        reach = 1330.0 / COSMO.h * 10 ** ((lm180 - 14) / 3)
        angle = reach / COSMO.angular_diameter_distance(centre[2]).to_value("kpc")
        o = t.iloc[tree.query_ball_point(HK._unit(*centre[:2]), 2 * np.sin(angle / 2))]
        o = o[~o.index.isin(q.objid)]
        o = o.M[_contrast(o, centre, lm180) >= BACKGROUND] if len(o) else o.M
        others = int((o <= q.M.iloc[0] + DELTA_MAG).sum())
        rows.append(dict(
            cg=cg, n=len(q), bgg=q.objid.iloc[0], z1=q.z.iloc[0], M1=q.M.iloc[0], dmag=q.gap.max(),
            missing=int((~q.in_lim).sum()), bgg_missing=not q.in_lim.iloc[0], lm180=lm180,
            contrast=_contrast(q, centre, lm180).min(), Nelig=int((q.gap <= DELTA_MAG).sum()) + others,
            Ntot=len(q) + len(o), ra=centre[0], dec=centre[1], z=centre[2],
        ))
    out = pd.DataFrame(rows).set_index("cg")
    out["brighter"] = brighter_neighbours(first.loc[out.index], t, near)
    out["lost"] = ~r.all_found.reindex(out.index)
    # Hosts over which Lim et al. spread the members they have. The registry leaves this blank for lost CGs.
    lim_host = d.objid.map(HK.lim_catalogue().drop_duplicates("objid").set_index("objid").limgroup)
    out["nlim"] = lim_host.groupby(d.cg).nunique().reindex(out.index)
    # The HMCG redshift is that of the group. Two CGs of the main sample exceed the window with it.
    out["group_window"] = hmcg_table().zz.reindex(out.index).between(Z_MIN, Z_MAX)
    return out


def meets_criteria(s: pd.DataFrame, *, background=BACKGROUND, dmag=DELTA_MAG, central=True) -> pd.Series:
    """One host, all members eligible and, unless told otherwise, no brighter neighbour."""

    return (s.contrast >= background) & (s.dmag <= dmag) & ((s.brighter == 0) | (not central))


def load_restored(reg: pd.DataFrame, rebuild: bool = False) -> pd.DataFrame:
    """Read the committed table of restored groups, rebuilding it from the catalogues on request."""

    if rebuild or not RESTORED.exists():
        s = restore(reg)
        s["recovered"] = s.lost & meets_criteria(s)
        s.reset_index().to_csv(RESTORED, index=False, float_format="%.10g")
    return pd.read_csv(RESTORED, dtype={"bgg": "int64"}).set_index("cg")


def restored_members(units, s: pd.DataFrame, sdss: pd.DataFrame) -> pd.DataFrame:
    """Members of restored CGs in the layout of the Lim--Tempel catalogue.

    Their hosts have the negative HMCG number, since those of Lim et al. are positive.
    """

    d = members()
    d = d[d.cg.isin(set(units))]
    first = d[d.sat == 0].set_index("cg")
    zmean = d.groupby("cg").z.mean()
    halo = pd.Series({c: lmass_200(s.lm180[c] - np.log10(COSMO.h), z) for c, z in zmean.items()})
    r200 = pd.Series({c: r_200_kpc(halo[c], z) for c, z in zmean.items()})
    out = pd.DataFrame(dict(
        objid=d.objid, host=-d.cg, unit=d.cg, sat=d.sat, RA=d.ra, Dec=d.dec, z=d.z, M_r=d.M, rmag=d.r0,
        Lum=10 ** ((4.68 - d.M) / 2.5), M_BGG=d.cg.map(s.M1), zbg=d.cg.map(first.z), Yang_z_CMB_group=d.cg.map(zmean),
        halo=d.cg.map(halo), r200=d.cg.map(r200), Nelig=d.cg.map(s.Nelig), Ntot=d.cg.map(s.Ntot),
        r=projected_kpc(d.ra, d.dec, d.cg.map(first.ra), d.cg.map(first.dec), d.cg.map(zmean)),
        rank_M=d.groupby("cg").cumcount() + 1, eligible=True, touch_hmcg=True, hmcg=d.cg.astype(float),
    ))
    out["logN"] = np.log10(out.Nelig)
    return SM._sdss(out, sdss).assign(p_E=d.objid.map(sdss.p_E), p_S=d.objid.map(sdss.p_S))


def restored_satellites(units, s: pd.DataFrame, sdss: pd.DataFrame) -> pd.DataFrame:
    """Satellites of restored CGs with every column of the halo models."""

    d = restored_members(units, s, sdss)
    d = SM.halo_terms(d[d.sat == 1].assign(cg=1, extra=lambda x: (x.M_BGG >= M_LIM).astype(int)))
    assert d.objid.is_unique and (d.r > 0).all()
    return d.assign(logMstar_host=np.nan)


# Measurements that exist for the Paper I catalogue only.
PAPER1_ONLY = ["dn4000", "ap", "ng", "sersic", "TType", "DS", "ew_ha", "petroR50_r"]


def completed_inputs(P, reg, extra, s, units, bad, sdss):
    """Populations, registry and fainter hosts with the restored CGs in and the hosts ``bad`` out.

    These have the layout that ``stellar_mass.mass_comparison`` and ``halo.halo_comparison`` expect,
    so the completed sample goes through the same code as the CGs matched in full.
    """

    new = restored_members(units, s, sdss).join(P.pc.set_index("objid")[PAPER1_ONLY], on="objid")
    main = new[new.M_BGG < M_LIM]
    pc = P.pc[~P.pc.objid.isin(new.objid)]
    fainter = extra[~extra.objid.isin(new.objid) & ~extra.host.isin(bad)]
    cg = configuration_frame(main.drop(columns=["sat"]))
    centres = s.loc[units, ["ra", "dec", "z"]].set_index(-units.to_numpy()).assign(nt=0).rename_axis("host")
    lim_host = HK.lim_catalogue().drop_duplicates("objid").set_index("objid").limgroup
    Q = SimpleNamespace(
        pc=pd.concat([pc, main], ignore_index=True), cg=pd.concat([P.cg, cg], ignore_index=True),
        pool=P.pool[~P.pool.host.isin(bad)], cores=P.cores, centres=[centres],
        own_groups=new.objid.map(lim_host).dropna().astype(int).groupby(new.host).agg(set).to_dict(),
    )
    r = reg.set_index("cg")
    g = s.loc[units]
    is_main = (g.M1 < M_LIM).to_numpy()
    for column, value in dict(
        n=g.n, all_found=True, identified=True, nlim=1, host=-g.index.to_numpy(), bgg=g.bgg, z1=g.z1, M1=g.M1,
        ntot=g.Ntot, nelig=g.Nelig, all_eligible=True, volume=is_main, single=is_main, aligned=is_main,
        centred=is_main, final=is_main,
    ).items():
        r.loc[units, column] = value
    columns = [c for c in extra.columns if c in new]
    fainter = pd.concat([fainter, new.loc[new.M_BGG >= M_LIM, columns]], ignore_index=True)
    return Q, r.reset_index(), fainter


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------


def headline(t: pd.DataFrame, cols=SM.COMBINED, spline=SM.SPLINE_HALO) -> dict:
    """Two mass ranges, their difference and the threshold-free trend."""

    out = SM._contrasts(t, cols)
    x = M.mass_interaction(SM._spline_terms(t), "Q", spline, split=10.0)
    out["continuous"] = {k: x[k] for k in ("beta", "beta_low", "beta_high", "p", "low", "high", "change")}
    out["cg_hosts"] = int(t[t.cg == 1].host.nunique())
    return out


def _complete(*frames) -> pd.DataFrame:
    t = pd.concat(frames, ignore_index=True).dropna(subset=["Q", "E", *SM.COMBINED])
    assert t.objid.is_unique and t.groupby("host").cg.nunique().max() == 1
    return t


def _offset_fit(a: pd.DataFrame, flag: np.ndarray, reference=None):
    """Difference in slope between flagged and other CG satellites, and its host-clustered error.

    The ordinary-only prediction enters as an offset, so the terms describe the CG minus ordinary log odds ratio.
    """

    offset, y, m = logit(a.pQ.to_numpy()), a.Q.to_numpy(float), a.mass.to_numpy() - 10
    x = np.column_stack([np.ones(len(a)), m, flag, flag * m])
    b = np.zeros(4)
    for _ in range(60):
        p = expit(offset + x @ b)
        step = np.linalg.solve((x.T * (p * (1 - p))) @ x, x.T @ (y - p))
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    else:
        raise np.linalg.LinAlgError("Offset fit did not converge")
    # The coefficient of the offset is fixed, not a fifth fitted parameter.
    cov = M.robust_cov(x, y, np.ones(len(a)), b, a.host.to_numpy(), True, offset=offset)
    if reference is not None:
        # Implicit derivative of the CG coefficients with respect to the
        # ordinary fit. Both CG samples share the same ordinary reference.
        z, influence = reference
        p = expit(offset + x @ b)
        xtw = x.T * (p * (1 - p))
        jacobian = -np.linalg.solve(xtw @ x, xtw @ z)
        propagated = influence @ jacobian.T
        cov += propagated.T @ propagated
    return b, cov


def _slope_difference(a, flag):
    b, cov = _offset_fit(a, flag)
    return float(b[3]), float(np.sqrt(cov[3, 3]))


def _shared_slopes(a: pd.DataFrame, recovered, t) -> dict:
    """Slopes of the recovered and the other CGs against one ordinary prediction, and their difference.

    The intervals include the uncertainty of that prediction.
    """

    ordinary = t[t.cg == 0]
    target = t[t.cg == 1].set_index("objid").loc[a.objid]
    mat = SM._design(pd.concat([target, ordinary], ignore_index=True), ordinary)
    z, x = mat[:len(a)], mat[len(a):]
    pred, influence = ordinary_prediction(x, z, ordinary, "Q")
    np.testing.assert_allclose(pred, a.pQ, atol=1e-10)
    params, cov = _offset_fit(a, a.host.isin(recovered).to_numpy(float), (z, influence))

    def interval(*weights):
        weights = np.array(weights)
        value = float(params @ weights)
        half = M.Z95 * np.sqrt(weights @ cov @ weights)
        return dict(estimate=value, low=value - half, high=value + half)

    return dict(**interval(0, 0, 0, 1), matched=interval(0, 1, 0, 0), recovered=interval(0, 1, 0, 1))


def _slopes(t: pd.DataFrame, recovered) -> dict:
    """The same slopes for another table of satellites, with its own ordinary prediction."""

    a, ordinary = t[t.cg == 1], t[t.cg == 0]
    mat = SM._design(pd.concat([a, ordinary], ignore_index=True), ordinary)
    pred, _ = ordinary_prediction(mat[len(a):], mat[:len(a)], ordinary, "Q")
    return _shared_slopes(a.assign(pQ=pred), recovered, t)


def _heterogeneity(a: pd.DataFrame, recovered, t) -> dict:
    """Do recovered CGs follow the same trend as the CGs matched in full?

    The permutation test exchanges whole CGs between the two sets. The last entries give the smallest
    absolute difference and the largest p-value when any one CG is left out.
    """

    hosts, k = np.unique(a.host, return_inverse=True)
    label = np.isin(hosts, list(recovered))
    # Conditional on the fixed ordinary prediction in all permutations.
    b, se = _slope_difference(a, label[k].astype(float))
    rng, seen = np.random.default_rng(SEED), 0
    for _ in range(PERMUTATIONS):
        try:
            c, sc = _slope_difference(a, rng.permutation(label)[k].astype(float))
        except np.linalg.LinAlgError:
            seen += 1  # A separated draw is at least as extreme as the data.
            continue
        seen += abs(c / sc) >= abs(b / se)
    without = [_slope_difference(a[k != i], label[k[k != i]].astype(float)) for i in range(len(hosts))]
    return dict(**_shared_slopes(a, recovered, t),
                conditional_se=se,
                p_permutation=(seen + 1) / (PERMUTATIONS + 1), draws=PERMUTATIONS,
                without_one=dict(smallest=min((c for c, _ in without), key=abs),
                                 p_max=max(float(2 * norm.sf(abs(c / sc))) for c, sc in without)))


def _missing_neighbours(eligible: pd.DataFrame, first: pd.DataFrame) -> pd.Series:
    """Flag ordinary hosts with a Tempel neighbour absent from Lim, before either classification cut.

    The cylinder within r200 and 1000 km/s of the BGG does not establish membership.
    """

    r200 = eligible[eligible.cg == 0].groupby("host").r200.first()
    c = first.loc[r200.index]
    lacking = tempel()
    lacking = lacking[~lacking.in_lim]
    tree = cKDTree(HK._unit(lacking.ra.to_numpy(), lacking.dec.to_numpy()).T)
    radius = 2 * np.sin(r200.to_numpy() / COSMO.angular_diameter_distance(c.z.to_numpy()).to_value("kpc") / 2)
    found = tree.query_ball_point(HK._unit(c.RA.to_numpy(), c.Dec.to_numpy()).T, radius)
    flag = {}
    for h, z, mag, i in zip(c.index, c.z, c.M_r, found):
        g = lacking.iloc[i]
        flag[h] = ((HK.C_KMS * (g.z - z).abs() / (1 + z) < NEAR[1]) & (g.M <= mag + DELTA_MAG)).any()
    return pd.Series(flag)


def _incomplete_hosts(t: pd.DataFrame, flag: pd.Series) -> dict:
    """Original check using the primary sample's ordinary satellites and the spline halo model."""

    o = t[t.cg == 0]
    v = o.assign(cg=o.host.map(flag).astype(int))
    x = M.mass_interaction(SM._spline_terms(v), "Q", SM.SPLINE_HALO, split=10.0)
    return dict(hosts=int(v.host[v.cg == 1].nunique()), satellites=int(v.cg.sum()), estimate=x["beta"], low=x["beta_low"],
                high=x["beta_high"], p=x["p"])


def _ordinary_slope(parent: pd.DataFrame, flag: pd.Series) -> dict:
    """Repeat the parent CG slope fit on classified DR16 ordinary satellites, with minus without a neighbour."""

    v = parent[(parent.cg == 0) & parent.classified]
    missing = v.host.map(flag)
    assert missing.notna().all()
    fit = parent_trend._slope(v.assign(complete=~missing))
    return dict(hosts=int(v.host[missing].nunique()), satellites=int(missing.sum()),
                total_hosts=fit.pop("cgs"), total_satellites=fit.pop("n"), **fit)


def _to_close(row: dict) -> int:
    """Additional quenched satellites that would erase a low-mass deficit at a fixed ordinary expectation."""

    rate = row["expected"] / 100
    return int(np.ceil((rate * row["n"] - row["events"]) / (1 - rate)))


def _interlopers(row: dict, field: float) -> dict:
    """Shares of projected field galaxies that would produce a low-mass deficit at a fixed ordinary expectation.

    They come in addition to those among ordinary satellites. ``field`` is the quenched fraction of field galaxies
    in per cent. ``none_quenched`` is the share needed if none of the interlopers were quenched.
    """

    gap = row["expected"] - row["observed"]
    return dict(field=gap / (row["expected"] - field), none_quenched=gap / row["expected"])


def _unmeasured(cg: pd.DataFrame, row: dict) -> dict:
    """Low-mass contrast if the CG satellites without an sSFR were all star-forming or all quenched.

    Retain existing masses and use a luminosity fit only for missing masses. These scenarios fix the
    ordinary expectation at the observed sample value and are not bounds on the full-sample contrast.
    """

    known = cg.mass.notna() & cg.Q.notna()
    b = np.polyfit(cg.M_r[known], cg.mass[known], 1)
    masses = cg.mass.where(cg.mass.notna(), np.polyval(b, cg.M_r))
    n = int((masses[~known] < 10).sum())
    edge = {k: 100 * (row["events"] + q * n) / (row["n"] + n) - row["expected"] for k, q in [("active", 0), ("quenched", 1)]}
    return dict(satellites=int((~known).sum()), missing_mass=int(cg.mass.isna().sum()), to_close=_to_close(row),
                low_mass=n, scatter=float((cg.mass - np.polyval(b, cg.M_r))[known].std()), **edge)


def beyond_limit(s: pd.DataFrame, reg: pd.DataFrame) -> pd.Index:
    """Unflagged HMCGs dropped only because a member is more than three magnitudes fainter than the BGG."""

    r = reg.set_index("cg").reindex(s.index)
    lost = s.lost & (s.contrast >= BACKGROUND) & (s.brighter == 0)
    whole = ~s.lost & r.nlim.eq(1) & r.bgg_is_host_bgg.eq(True) & r.all_eligible.eq(False)
    return s.index[(s.dmag > DELTA_MAG) & (lost | whole)]


def _magnitude_limit(t, kpc, magnitudes, s, reg, sdss) -> dict:
    """Effect of dropping a CG whole when one member lies just beyond the magnitude limit.

    The CGs put back get the halo masses and measurements of the recovered CGs.
    """

    cut = beyond_limit(s, reg)
    d = members()
    d = d[d.cg.isin(cut)].assign(host=lambda x: -x.cg)
    bgg = d[d.sat == 0].set_index("host").rename(columns=dict(ra="RA", dec="Dec", M="M_BGG"))
    near = neighbourhood.distances(bgg, d.groupby("host").objid.agg(set), quartet_control._sky())
    new = restored_satellites(cut, s, sdss).dropna(subset=["Q", "E", *SM.COMBINED])
    # The satellites of CGs have the photometry of the selection, the ordinary ones that of the catalogue.
    m = members().set_index("objid", verify_integrity=True)
    ordinary = t[t.cg == 0].set_index("objid")
    gap = pd.concat([m.gap, magnitudes.reindex(ordinary.index) - ordinary.M_BGG])
    out = completeness.magnitude_limit(t, new, pd.concat([kpc, near.d]), gap, m.r0 - m.groupby("cg").r0.transform("min"))
    excess = s.dmag[cut] - DELTA_MAG
    return dict(cgs=len(cut), units=sorted(cut), recovered_type=int(s.lost[cut].sum()), smallest_host=int(s.Nelig[cut].min()),
                excess=[float(excess.min()), float(excess.max())], **out)


def _parent_sample(reg, s, sdss, eligible, near, selected):
    """Keep the census before any mass or classification cut for the parent comparison.

    ``near`` gives the two nearest bright galaxies outside the core of each ordinary host.
    """
    galaxies, _ = SM.unflagged_hmcgs(reg, sdss, s.index)
    d = members()
    d = d[d.cg.isin(s.index)]
    sky = quartet_control._sky()
    sky_ids = sky.set_index("objid", verify_integrity=True)
    m = d.set_index("objid", verify_integrity=True)
    # Keep both IDs of the duplicate HMCG 181 source out of the neighbour search.
    # The second entry has no measurements and is excluded from the census.
    raw = parent_sample.satellites(galaxies, SM._sdss(eligible, sdss), near.distance_kpc, m.M, sky, include_missing=True)
    raw = raw[(raw.cg == 0) | raw.objid.isin(m.index)].copy()
    first = galaxies[galaxies.rk == 1].set_index("host", verify_integrity=True).objid
    assert first.isin(m.index).all() and raw.objid.is_unique
    assert raw.cg.sum() == len(d) - len(s)
    sep = nearest_member(d).groupby(-d.cg).min()
    # Compare 64-bit identifiers as integers. Neighbours of a CG are never its own members.
    own = raw.cg.eq(0) & raw.objid.eq(raw.host.map(near.neighbour_objid.astype("Int64"))).fillna(False).astype(bool)
    mu = hmcg_table().mu
    raw = raw.assign(
        centre_objid=raw.host.map(first.astype("Int64")), log_ssfr=raw.objid.map(sdss.sSFR.where(sdss.sSFR.between(-25, -5))),
        radius_kpc=10**raw.log_r, distance_kpc=10**raw.ld,
        selected=raw.host.isin(selected), complete=raw.host.isin(-s.index[~s.lost]),
        in_lim=raw.objid.isin(HK.lim_catalogue().objid), central=raw.objid.isin(neighbourhood.central_galaxies().dropna()),
        centre_in_lim=raw.host.isin(first.index[first.map(m.in_lim)]),
        same_centre=raw.host.isin(first.index[first.map(m.sat) == 0]),
        nlim=(-raw.host).map(s.nlim).astype("Int64"), sep_arcsec=raw.host.map(sep),
        M_r=raw.objid.map(sky_ids.absmag_r), colour=raw.objid.map(sky_ids.mag_g - sky_ids.mag_r),
        ew_halpha=raw.objid.map(halpha_width(sdss)), mu=(-raw.host).map(mu).where(raw.cg == 1),
        next_kpc=(10**raw.ld).where(~own, raw.host.map(near.second_kpc)),
        **other_spectra.additions(raw.objid),
    )
    assert raw.host[raw.cg == 1].nunique() == len(s)
    return parent_sample.compare(raw), raw


def _other_spectra(eligible, kpc, parent):
    """Effect of the measurements that the main DR16 query leaves out, on both samples."""
    sky = quartet_control._sky().set_index("objid", verify_integrity=True)
    ld = np.log10(eligible.host.map(kpc))
    paper1 = eligible.extra.eq(0) & eligible.host.gt(0)
    primary = eligible.assign(ld=ld, ld2=ld**2, M_r=eligible.objid.map(sky.absmag_r),
                              colour=eligible.objid.map(sky.mag_g - sky.mag_r), **other_spectra.additions(eligible.objid, paper1))
    cg = dict(all=lambda v: v.cg.eq(1))
    match = dict(complete=lambda v: v.cg.eq(1) & v.complete.eq(True), incomplete=lambda v: v.cg.eq(1) & v.complete.eq(False))
    return dict(primary=other_spectra.compare(primary, SM.COMBINED, neighbourhood.COLUMNS, sets=cg),
                parent=other_spectra.compare(parent, SM.KPC, parent_missing.TERMS, sets=cg | match))


def _primary_overlap(satellites, parent):
    """Reconcile the classified CG galaxies in Tables 2 and B.6 by SDSS identifier."""
    a = satellites[satellites.cg == 1].set_index("objid", verify_integrity=True)
    rows = parent[parent.cg.eq(1) & parent.selected]
    b = rows[rows.classified].set_index("objid", verify_integrity=True)
    common, removed, added = a.index.intersection(b.index), a.index.difference(b.index), b.index.difference(a.index)
    # Keep the explanation in the table note conditional on these checks.
    assert removed.isin(rows.centre_objid.unique()).all() and not b.loc[added, "same_centre"].any()
    assert a.loc[common, "mass"].ge(10).equals(b.loc[common, "mass"].ge(10))
    return dict(shared=len(common), became_centre=len(removed), became_companion=len(added))


def _colour(satellites, recovered, whole) -> dict:
    """The slopes of both CG sets when satellites without spectra get a class from their colour.

    ``whole`` holds the recovered CGs with every satellite in Lim. Some of these satellites lack an sSFR too.
    """

    table, summary = completeness.with_colour_classes(satellites, quartet_control._sky())
    without = satellites[satellites.host.isin(recovered) & ~satellites.objid.isin(table.objid)]
    part = satellites[satellites.host.isin(whole)]
    summary["no_colour"] = dict(n=len(without), close=int((without.r < CLOSE_KPC).sum()))
    summary["satellites_in_lim"] = dict(
        n=len(part), unmeasured=int((part.mass.isna() | part.Q.isna()).sum()),
        slope=_slopes(table[~table.host.isin(recovered - whole)], whole))
    known = SM.halo_terms(satellites.dropna(subset=["mass", "Q"]))
    high = table[table.mass >= 10]
    contrast = {k: H._interval(SM._diff(high[(high.cg == 0) | m], "Q", SM.COMBINED))
                for k, m in [("matched", high.host > 0), ("recovered", high.host < 0)]}
    return dict(summary, spectra=_slopes(known, recovered), slope=_slopes(table, recovered), high=contrast)


def _reference(P, extra, first, published):
    """Ordinary hosts of both catalogues and those with a brighter neighbour that Lim et al. lack."""

    ordinary = pd.Index(pd.concat([P.pool.host, extra.loc[~extra.touch_hmcg, "host"]]).unique())
    centres = first.loc[ordinary.union(published), ["objid", "RA", "Dec", "z", "M_r"]]
    centres = centres.rename(columns=dict(RA="ra", Dec="dec", M_r="M"))
    bad = centres.index[wrong_bgg(centres)]
    assert not published.isin(bad).any()
    return ordinary, bad


def _field(sdss, groups):
    """Single galaxies outside every HMCG, without a brighter neighbour that Lim et al. lack.

    Also the BGG luminosities that set the depth of the field matches, on the scale of Lim et al.
    """

    lim = HK.lim_catalogue()
    sing = SM._singletons(sdss, lim)
    mag = sing.objid.map(tempel().M).fillna(4.68 - 2.5 * (sing.logL + LIM_OFFSET))
    alone = pd.DataFrame(dict(objid=sing.objid, ra=sing.RA, dec=sing.Dec, z=sing.z, M=mag))
    clean = sing[~sing.objid.isin(hmcg_members().objid) & ~wrong_bgg(alone)].reset_index(drop=True)
    lum = pd.concat([lim[["objid", "logL"]], pd.DataFrame(dict(
        objid=groups.bgg, logL=(4.68 - groups.M1) / 2.5 - LIM_OFFSET))]).drop_duplicates("objid")
    return len(sing), clean, lum


def host_members(s: pd.DataFrame) -> pd.Series:
    """Other members of the host according to the membership rule, with the classes of ``host_membership``."""

    return pd.Series(np.select([s.n == s.Ntot, s.n == s.Nelig], ["none", "fainter_only"], "eligible"), index=s.index)


def _selection(s, units, published, ordinary, bad, paper, hosts):
    """How the sample was completed, and how well the membership rule reproduces Lim et al."""

    lost, full, new = s[s.lost], s[~s.lost], s.loc[units]
    gone = members()
    gone = gone[gone.cg.isin(lost.index)].assign(separation=nearest_member)
    gone = gone[~gone.in_lim]
    bright, close = gone.r0 < BRIGHT, gone.separation < FIBRE
    known = gone.objid.isin(tempel().index)
    split = lost.contrast < BACKGROUND
    hosts_in = paper[paper.cg == 0].host
    return dict(
        lost=len(lost), recovered=len(units), published=len(published), total=len(published) + len(units),
        absent_lim=int((lost.missing > 0).sum()), recovered_complete_lim=int((new.missing == 0).sum()),
        recovered_split=int((new.nlim > 1).sum()),
        recovered_main=int((new.M1 < M_LIM).sum()), recovered_extension=int((new.M1 >= M_LIM).sum()),
        recovered_by_n=new.n.value_counts().sort_index().to_dict(),
        recovered_bgg_missing=int(new.bgg_missing.sum()),
        missing_members=len(gone), missing_bgg=int((gone.sat == 0).sum()), missing_in_tempel=int(known.sum()),
        missing_without_spectrum=int(gone[known].objid.map(tempel().specobjid).eq(0).sum()),
        split=int(lost.nlim.gt(1).sum()), split_one_host=int((lost.nlim.gt(1) & ~split).sum()),
        failed=dict(split=int(split.sum()), brighter=int((lost.brighter > 0).sum()), range=int((lost.dmag > DELTA_MAG).sum())),
        missing_bright=int(bright.sum()), missing_close=int(close.sum()), missing_either=int((bright | close).sum()),
        validation=dict(n=len(full), agree=int(((full.contrast >= BACKGROUND) == (full.nlim == 1)).sum())),
        membership=dict(n=len(hosts), agree=int((hosts.other_members == host_members(s).loc[hosts.index]).sum())),
        calibration={str(n): dict(c, coefficients=c["coefficients"].tolist()) for n, c in mass_calibration().items()},
        ordinary_hosts=len(ordinary), wrong_bgg_hosts=int(ordinary.isin(bad).sum()),
        measured_hosts=int(hosts_in.nunique()), wrong_bgg_measured=int(hosts_in[hosts_in.isin(bad)].nunique()),
        published_wrong_bgg=int(published.host.isin(bad).sum()),
    )


def _matched_cores(cg, cores):
    """Repeat the matched-core comparison with other sets of CGs or cores."""

    u = M.panel(cg, cores)
    return {side: {y: M.fit(u[m], y, BASE) for y in ("E", "Q")}
            for side, m in [("all", u.mass.notna()), ("low", u.mass < 10), ("high", u.mass >= 10)]}


def _distance_checks(t, kpc, cg_members, quartets, reconstructed, overlap):
    """Keep the original distances fixed when restricting the populations or changing the radial law.

    ``overlap`` lists the reconstructed hosts whose members once shared a Lim host with another CG.
    """
    ld = np.log10(t.host.map(kpc))
    assert np.isfinite(ld).all()
    u = t.assign(ld=ld, ld2=ld**2, joint=t.Q * t.E)
    terms = neighbourhood.COLUMNS

    def contrasts(frame, cols=terms):
        return {key: dict(n=int(v.cg.sum()), controls=int((v.cg == 0).sum()),
                          **H._interval(SM._diff(v, y, cols)))
                for key, v, y in (("low", frame[frame.mass < 10], "Q"),
                                  ("high", frame[frame.mass >= 10], "joint"))}

    # Define a quartet before the satellite measurement cuts. Keep the three nearest
    # eligible ordinary companions of the BGG, irrespective of the angular veto.
    fours = cg_members.groupby("host").size()
    central = pd.concat(quartets, ignore_index=True).objid
    keep = np.where(u.cg == 1, u.host.isin(fours.index[fours == 4]), u.objid.isin(central))
    # The extension uses the Tempel bright limit for catalogue hosts. Check the
    # reconstructed BGGs against it wherever the same photometry is available.
    sky = quartet_control._sky().set_index("objid")
    fainter = reconstructed[reconstructed.M1 >= M_LIM]
    r = fainter.bgg.map(sky.mag_r)
    excluded = r.index[r > HK.RB_MAX]
    straight = [name for name in terms if name != "bend_x"]
    return dict(
        quartets=contrasts(u[keep]),
        linear_radius=contrasts(u, straight),
        quadratic_radius=contrasts(u.assign(log_x2=u.log_x**2), straight + ["log_x2"]),
        no_overlap=contrasts(u[~u.host.isin(overlap)]),
        flux=dict(units=sorted(excluded), available=int(r.notna().sum()), n=len(r),
                  limit=HK.RB_MAX, **contrasts(u[~u.host.isin(-excluded)])),
    )


def completed_comparison(P, reg, extra, quartets, log_ml, log_ml_p84, hick=None, rebuild=False):
    """The halo analysis with the recovered CGs and an ordinary reference free of wrong BGGs."""

    sdss = dr16()
    _, gal, paper, _, first, *_ = SM._catalogues(P, reg, extra, sdss)
    s = load_restored(reg, rebuild)
    units = s.index[s.recovered]
    published = pd.concat([P.cg[["unit", "host", "n"]], gal.assign(n=gal.groupby("unit").objid.transform("size"))[["unit", "host", "n"]]])
    published = published.drop_duplicates("unit").set_index("unit")
    assert not set(units) & set(published.index)
    ordinary, bad = _reference(P, extra, first, pd.Index(published.host))
    Q, reg2, extra2 = completed_inputs(P, reg, extra, s, units, bad, sdss)
    n_field, clean, lum = _field(sdss, s.loc[units])

    # One luminous satellite of low mass needs more field candidates than the published sample.
    setup = dict(sing=clean, lum=lum, candidates=1200, hmcgs=s.index)
    out, cells, _, _, targets, profile, distribution = SM.mass_comparison(
        Q, reg2, extra2, quartets, log_ml, log_ml_p84, hick, **setup)
    out["halo"], grid = H.halo_comparison(Q)
    _, gal2, t, uniform, first2, parent2, ssfr, fainter2 = SM._catalogues(Q, reg2, extra2, sdss)
    new = restored_satellites(units, s, sdss)
    out["selection"].update(
        _selection(s, units, published, ordinary, bad, paper, classify_hosts(P.cg, gal).set_index("unit")),
        field=n_field, field_clean=len(clean), pool_hosts=int(Q.pool.host.nunique()), recovered_satellites=len(new),
        recovered_measured=len(new.dropna(subset=["Q", "E"])), main_satellites=int((Q.cg.sat == 1).sum()),
        counts={key: dict(hosts=int(v.host.nunique()), satellites=len(v), low=int((k.mass < 10).sum()), high=int((k.mass >= 10).sum()))
                for key, v in [("main", new[new.extra == 0]), ("extension", new[new.extra == 1])]
                for k in [v.dropna(subset=["Q", "E"])]})
    everyone = pd.concat([Q.cg[Q.cg.sat == 1], gal2[gal2.sat == 1]], ignore_index=True)
    out["unmeasured"] = _unmeasured(everyone, out["combined"]["low"])
    out["active_low"] = M.fit(t[(t.mass < 10) & (t.Q == 0)], "lssfr", SM.COMBINED)
    out["inner_low"] = M.fit(t[(t.mass < 10) & (t.r < 0.5 * t.r200)], "Q", SM.COMBINED)
    cg_members = pd.concat([Q.cg, gal2], ignore_index=True)
    out["neighbours"], distances, out["physical"] = quartet_control.fixed_distance(cg_members, quartets, first2, t, sdss)
    near = distances.set_index("host")
    kpc = near.distance_kpc
    low = out["physical"]["pooled"]["low"]
    out["unmeasured"]["to_close_distance"] = _to_close(low)
    out["velocity"]["interlopers"] = _interlopers(low, out["field"]["Q"]["low"]["field"])
    eligible = SM.eligible_satellites(parent2, fainter2)
    out["parent_sample"], parent_rows = _parent_sample(reg2, s, sdss, eligible, near, set(-units) | set(-published.index))
    out["parent_sample"]["primary_overlap"] = _primary_overlap(t, parent_rows)
    out["radial_effect"] = radial_effect.compare(t, kpc, parent_rows)
    out["selection"]["audit"] = completeness.selection_audit(s, published, meets_criteria(s))
    # A recovered system can still share an original Lim assignment with
    # another CG. Check the effect of excluding all such recovered systems.
    overlap = [h for h, ids in Q.own_groups.items() if not ids.isdisjoint(published.host)]
    out["distance_checks"] = _distance_checks(t, kpc, cg_members, quartets, s.loc[units], overlap)
    # Among the 97 exclusions, distinguish a different BGG from photometric cuts.
    excluded = reg[reg.cg.isin(s.index.difference(units).difference(published.index)) & reg.nlim.eq(1)]
    out["selection"]["different_bgg"] = int(excluded.bgg_is_host_bgg.eq(False).sum())
    out["selection"]["same_bgg_excluded"] = int(excluded.bgg_is_host_bgg.eq(True).sum())
    magnitudes = pd.concat([Q.pc, extra2]).drop_duplicates("objid").set_index("objid").M_r
    out["magnitude_limit"] = _magnitude_limit(t, kpc, magnitudes, s, reg, sdss)
    whole = s.index[s.recovered & (s.missing == s.bgg_missing)]
    out["colour"] = _colour(eligible, set(-units), set(-whole))
    out["common_quartets"], vetoes = quartet_control.compare(cg_members, quartets, first2, t, kpc)
    ld = np.log10(t.host.map(kpc))
    unit = pd.Series(published.index, index=published.host).to_dict() | {-c: c for c in units}
    out["one_criterion"] = one_criterion.compare(t.assign(ld=ld, ld2=ld**2), quartets, parent_rows, unit)
    out["other_spectra"] = _other_spectra(eligible, kpc, parent_rows)
    for key, v in [("main", t[t.extra == 0]), ("extension", t[t.extra == 1]), ("combined", t)]:
        out[key]["hosts"] = int(v[v.cg == 0].host.nunique())
    ha = t.objid.map(halpha_width(sdss))
    out["weak_halpha"] = SM._contrasts(t.assign(Q=(ha > -3).astype(float))[ha.notna()], SM.COMBINED)
    out["matched"] = {k: H._matching(t[m]) for k, m in [("low", t.mass < 10), ("high", t.mass >= 10)]}
    out["matched_cores"] = _matched_cores(Q.cg, P.cores)
    # The other change to that comparison: matched cores whose host has a wrong BGG left out, CGs unchanged.
    sound = P.cores[~P.cores.host.isin(bad)]
    out["sound_cores"] = dict(_matched_cores(P.cg, sound), removed=int(P.cores.host.nunique() - sound.host.nunique()))

    # What the recovered CGs change, and how far they depend on the recipe.
    recovered = t.host.isin(-units)
    out["low_spirals"] = {}
    for label, mask in (("matched", ~recovered), ("recovered", recovered)):
        spirals = t[mask & (t.cg == 1) & (t.mass < 10) & (t.E == 0)]
        out["low_spirals"][label] = dict(n=len(spirals), events=int(spirals.Q.sum()))
    out["original_host_overlap"] = dict(omitted=sorted(-h for h in overlap),
                                        **headline(t[~t.host.isin(overlap)]))
    # Retain only recoveries with a genuinely absent member and no
    # disagreement between the host IDs of the members that Lim does list.
    ambiguous = s.index[s.recovered & ((s.nlim > 1) | (s.missing == 0))]
    out["joint"] = joint.diagnostics(t, uniform, ssfr, kpc, ambiguous)
    ld = np.log10(t.host.map(kpc))
    out["thresholds"] = dict(
        primary=joint.threshold_checks(t.assign(ld=ld, ld2=ld**2, joint=t.Q * t.E), neighbourhood.COLUMNS, "lssfr"),
        parent=joint.threshold_checks(parent_rows[parent_rows.classified], parent_sample.DISTANCE, "log_ssfr"),
    )
    out["conservative_recovery"] = dict(omitted=sorted(ambiguous),
                                        **headline(t[~t.host.isin(-ambiguous)]))
    window = t.host.isin(published.host[published.index.isin(s.index[s.group_window])])
    out["samples"] = dict(
        published=headline(paper), published_clean=headline(t[~recovered]),
        recovered=headline(t[(t.cg == 0) | recovered]), group_window=headline(t[(t.cg == 0) | recovered | window]),
        completed=headline(t), completed_all_hosts=headline(_complete(paper, new)),
    )
    codes = np.where(t.cg == 0, 2, np.where(recovered, 0, 1))
    flag = _missing_neighbours(eligible, first2)
    out["parent_sample"]["trend"]["ordinary"] = _ordinary_slope(parent_rows, flag)
    out["heterogeneity"] = dict(slope=_heterogeneity(targets, set(-units), t), incomplete_hosts=_incomplete_hosts(t, flag), **{
        k: H._interval(H._difference(*H._predictions(t[m], "Q", SM.COMBINED, codes[m])[:2]))
        for k, m in [("low", t.mass < 10), ("high", t.mass >= 10)]})
    # The same slopes for the recovered CGs that lost no satellite, and for those of the stricter check.
    for key, kept in [("satellites_in_lim", whole), ("conservative", units.difference(ambiguous))]:
        left_out = -units.difference(kept)
        out["heterogeneity"][key] = dict(
            cgs=len(kept), bgg_missing=int(s.bgg_missing[kept].sum()),
            **_shared_slopes(targets[~targets.host.isin(left_out)], set(-kept), t[~t.host.isin(left_out)]))
    # Both sets in the stellar-mass bins, against the same ordinary-only prediction.
    out["origin"] = {}
    for tag, v in [("matched", t[~recovered]), ("recovered", t[(t.cg == 0) | recovered])]:
        summary, rows, _ = SM.field_bins(v, tag, first2, clean, lum, candidates=1200)
        out["origin"][tag] = {y: {k: summary[y][k] for k in ("low", "high", "change")} for y in ("Q", "E")}
        cells = pd.concat([cells, rows], ignore_index=True)
    out["variants"] = _variants(reg, s, paper, bad, sdss, headline(t))

    groups = s.loc[units].assign(sample="recovered", host=-units.to_numpy())
    info = pd.concat([published.assign(sample=np.where(published.index.isin(P.cg.unit), "main", "extension")),
                      groups[["n", "host", "sample", "z1", "M1", "lm180", "missing", "bgg_missing", "nlim", "contrast", "Nelig", "Ntot"]]])
    members_of_hosts = primary_checks.host_members(P, gal, extra, first, sdss)
    out["primary_checks"] = primary_checks.compare(t, unit, members_of_hosts, quartets)
    keep = ["unit", "host", "objid", "extra", "mass", "Q", "E", "lssfr", "halo", "r", "r200", "zbg", "M_BGG"]
    sat = t[t.cg == 1].assign(unit=lambda x: x.host.map(unit))[keep].merge(
        targets[["objid", "pQ", "pE", "mixed", "matched_isolated", "other_members"]], on="objid", validate="1:1")
    tables = dict(groups=info.rename_axis("cg").reset_index(), satellites=sat, parent=parent_rows,
                  mass_field=cells, neighbours=distances,
                  quartet_vetoes=vetoes, radial_profile=profile, radial_distribution=distribution, halo_cells=grid,
                  ordinary_quartets=pd.concat(quartets)[["host", "objid", "mu", "compact", "isolated", "isolated_strict"]],
                  host_satellites=members_of_hosts[["host", "objid", "inside", "extra", "mass", "Q", "E", "r", "r200", "halo", "zbg"]])
    return out, tables, t


def _variants(reg, s, paper, bad, sdss, default) -> dict:
    """Headline numbers when each choice of the recovery changes, the published CGs being kept."""

    def row(units, frame, result=None):
        x = result or headline(frame)
        return dict(recovered=len(units), low=x["low"]["Q"], change=x["change"]["Q"],
                    beta=x["continuous"]["beta"], beta_low=x["continuous"]["beta_low"],
                    beta_high=x["continuous"]["beta_high"], p=x["continuous"]["p"])

    ordinary = paper[~paper.host.isin(bad)]

    def recipe(table, **criteria):
        units = table.index[table.lost & meets_criteria(table, **criteria)]
        return row(units, _complete(ordinary, restored_satellites(units, table, sdss)))

    out = dict(default=row(s.index[s.recovered], None, default))
    for key, criteria in [("background_5", dict(background=5.0)), ("background_20", dict(background=20.0)),
                          ("range_3.1", dict(dmag=3.1)), ("no_centrality", dict(central=False))]:
        out[key] = recipe(s, **criteria)
    out["wide_centrality"] = recipe(restore(reg, near=(1000.0, 1000.0)))
    for key, shift in [("mass_minus_0.2", -0.2), ("mass_plus_0.2", 0.2)]:
        out[key] = recipe(restore(reg, mass_shift=shift))
    # The same rule for every HMCG, whether or not Lim et al. have all its members, with one mass proxy.
    units = s.index[meets_criteria(s)]
    out["same_rule_for_all"] = row(units, _complete(ordinary[ordinary.cg == 0], restored_satellites(units, s, sdss)))
    return out
