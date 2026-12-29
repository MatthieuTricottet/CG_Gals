"""Constants, inputs and the galaxy-level catalogue of the Paper II cores revision.

Every galaxy property used by the revision is attached here to the parent
catalogue of Paper I (``data/PC_Gals.csv``), so that compact groups, cores and
the other comparison populations read identical values.  Binary outcomes are
coded 1/0 and are missing (NaN) when the measurement is unavailable.
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import angular_separation
from astropy.cosmology import FlatLambdaCDM
from scipy.interpolate import interp1d

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import gz1_recovery  # noqa: E402
from agn_environment import _classify  # noqa: E402
from utils.stats_utils import V_disp_gapper  # noqa: E402

DATA = ROOT / "data"
INPUTS = ROOT / "results" / "referee_tests_20261117" / "inputs"
OUT = ROOT / "output" / "cores"
# SDSS spectra and Galaxy Zoo votes of galaxies with a gap in the main tables (other_spectra.py).
OTHER_SPECTRA, GZ1_VOTES = DATA / "sdss_dr16_other_spectra.csv", DATA / "sdss_dr16_gz1_votes.csv"
FIGURES = OUT / "figures"

# Cosmology of Paper I (Planck 2015 parameters).
COSMO = FlatLambdaCDM(H0=67.8, Om0=0.308, Tcmb0=2.7255, Neff=3.15)

# Machine limits of the Paper I volume: the optimum of its 200-step geometric
# redshift grid and the corresponding absolute-magnitude limit for r = 17.77
# (14.77 - distance modulus).  The rounded values 0.0452 and -21.81 keep the
# same compact groups but remove four parent hosts.
Z_MIN = 0.005
Z_MAX = 0.04523611624766476
M_LIM = -21.80843402307318
DELTA_MAG = 3.0
EXCLUDED_HOSTS = (3688,)

# Mean-separation bins (kpc), closed on the left.
SIZE_BINS = (100.0, 150.0, 200.0)
MULTIPLICITIES = (4, 5, 6)
SEED = 20261213
CLOSE_ARCSEC = 55.0

BASE = ["mass", "z", "logL", "sigma"]
CONTEXT = ["logN", "halo"]


def m_lim(z):
    """Absolute r magnitude at the SDSS spectroscopic limit r = 17.77."""

    return 14.77 - COSMO.distmod(np.asarray(z, dtype=float)).value


def projected_kpc(ra1, dec1, ra2, dec2, z):
    """Projected physical separation (kpc) at the angular-diameter distance of z."""

    ang = angular_separation(*[np.deg2rad(np.asarray(x, dtype=float)) for x in (ra1, dec1, ra2, dec2)])
    return np.asarray(ang) * COSMO.angular_diameter_distance(np.asarray(z, dtype=float)).to_value("kpc")


def hmcg_table() -> pd.DataFrame:
    """Table D.1 of Diaz-Gimenez et al. (2018): one row per HMCG."""

    return pd.read_csv(
        INPUTS / "EugeTableD1.dat",
        sep=r"\s+",
        header=None,
        names="cg n ra dec zz diam mu sig m1 flag".split(),
    ).set_index("cg")


def hmcg_members() -> pd.DataFrame:
    """HMCG members with their SDSS object identifiers (64-bit integers)."""

    return pd.read_csv(
        INPUTS / "gal_in_SDSSCG18_ObjID.dat",
        sep=r"\s+",
        header=None,
        names="cg orig ra0 dec0 z0 r0 g0 objid".split(),
        dtype={"objid": "int64"},
    )


def _ssfr_boundary():
    boundary = json.loads((ROOT / "output" / "results_build.json").read_text())["sSFR_interp"]
    return interp1d(boundary["x"], boundary["y"], bounds_error=False, fill_value=boundary["fill_value"])


def _binary(test, valid):
    return pd.Series(np.where(valid, np.asarray(test, dtype=float), np.nan), index=test.index)


def ds18_subset(objids=None) -> pd.DataFrame:
    """DS18 T-type and P_S0 for the parent catalogue, cached in data/ds18_subset.csv.

    The subset is cut once from the Dominguez Sanchez et al. (2018) catalogue
    through the DR8-DR7 bridge validated in the statistical audit
    (``~/.cache/cg_gals_audit``).  DR7 identifiers are kept as exact integers.
    """

    path = DATA / "ds18_subset.csv"
    if path.exists():
        return pd.read_csv(path, dtype={"objid": "int64", "dr7objid": "int64"})
    if objids is None:
        raise FileNotFoundError(path)
    audit = Path(os.environ.get("CG_GALS_AUDIT_CACHE", Path.home() / ".cache" / "cg_gals_audit"))
    bridge = pd.read_csv(audit / "photoobjdr7_map.csv", dtype={"dr7objid": "int64", "dr8objid": "int64"})
    bridge = bridge[bridge.dr8objid.isin(set(objids))].drop_duplicates()
    wanted = set(bridge.dr7objid)
    rows = []
    with gzip.open(audit / "ds18" / "catalog.dat.gz", "rb") as handle:
        for line in handle:
            key = int(line[:19])
            if key in wanted:
                rows.append([key, float(line[111:119]), float(line[120:131])])
    ds = pd.DataFrame(rows, columns=["dr7objid", "TType", "P_S0"]).drop_duplicates("dr7objid")
    out = bridge.rename(columns={"dr8objid": "objid"}).merge(ds, on="dr7objid", how="inner")
    out = out[["objid", "dr7objid", "TType", "P_S0"]].sort_values("objid")
    out.to_csv(path, index=False)
    return out


def spectral_break(name: str) -> pd.Series:
    """D_n4000 of a galSpecIndx extract by spectrum identifier, missing where SDSS gives no uncertainty."""

    index = pd.read_csv(DATA / name, dtype={"specobjid": "int64"}).set_index("specobjid", verify_integrity=True)
    return index.d4000_n.where((index.d4000_n > -9000) & (index.d4000_n_err > 0))


def usable(mass, ssfr):
    """Galaxies with an MPA-JHU stellar mass and sSFR. The mass range excludes failed fits."""

    return mass.between(8, 12.5) & ssfr.between(-25, -5)


@lru_cache(maxsize=1)
def measured_spectra() -> pd.DataFrame:
    """The MPA-JHU spectra of ``OTHER_SPECTRA`` with a usable mass and sSFR. A galaxy can have several."""

    s = pd.read_csv(OTHER_SPECTRA, dtype={"objid": "int64", "specobjid": "string"})
    s = s[s.sep_arcsec.lt(3) & usable(s.lgm, s.ssfr)]
    return s.assign(specobjid=s.specobjid.astype("Int64"), dn4000=s.d4000_n.where((s.d4000_n > -9000) & (s.d4000_n_err > 0)))


@lru_cache(maxsize=1)
def recovered_spectra() -> pd.DataFrame:
    """One spectrum per galaxy: the primary one if MPA-JHU measured it, or that with the highest signal-to-noise ratio."""

    s = measured_spectra().sort_values(["objid", "science_primary", "sn"], ascending=[True, False, False])
    return s.drop_duplicates("objid").set_index("objid")


@lru_cache(maxsize=1)
def recovered_votes() -> pd.DataFrame:
    """Galaxy Zoo 1 fractions by photometric identifier, raw for the galaxies without debiased ones."""

    v = pd.read_csv(GZ1_VOTES, dtype={"objid": "int64"}).set_index("objid", verify_integrity=True)
    debiased = v.p_el_debiased.notna()
    return v.assign(debiased=debiased, p_E=v.p_el_debiased.where(debiased, v.p_el), p_S=v.p_cs_debiased.where(debiased, v.p_cs))


@lru_cache(maxsize=2)
def dr16(complete=True) -> pd.DataFrame:
    """MPA-JHU values and Galaxy Zoo 1 votes in SDSS DR16, by photometric identifier.

    The main query (``data_loader.load_SDSS``) needs a primary spectrum at z <= 0.0452 with MPA-JHU values and votes of
    its own. With ``complete``, the galaxies of the analysis that it leaves out get the values of ``recovered_spectra``
    and ``recovered_votes``. Existing values never change. ``new_spectrum`` and ``new_votes`` flag the additions.
    """

    t = pd.read_pickle(DATA / "processed_sample.pkl")["SDSS_withAGN"].set_index("objid", verify_integrity=True)
    t = t.astype({"specObjID": "Int64"})
    if not complete:
        return t
    s = recovered_spectra().rename(columns=dict(specobjid="specObjID", sfr="SFR", ssfr="sSFR"))
    v = recovered_votes()
    t = t.reindex(t.index.union(s.index).union(v.index))
    t["new_spectrum"] = ~usable(t.lgm, t.sSFR) & t.index.isin(s.index)
    t["new_votes"] = (t.p_E.isna() | t.p_S.isna()) & t.index.isin(v.index)
    for flag, source, columns in [("new_spectrum", s, ["specObjID", "lgm", "SFR", "sSFR", "h_alpha_eqw"]),
                                  ("new_votes", v, ["p_E", "p_S"])]:
        t.loc[t[flag], columns] = source.loc[t.index[t[flag]], columns]
    return t


@lru_cache(maxsize=2)
def parent_catalogue(complete=True) -> pd.DataFrame:
    """Paper I parent catalogue (764 hosts) with every galaxy property used here.

    With ``complete``, galaxies without a mass, an sSFR or votes in that catalogue get those of ``dr16``.
    """

    pc = pd.read_csv(DATA / "PC_Gals.csv", dtype={"objid": "int64", "specobjid": "int64"})
    pc = pc[~pc.Group.isin(EXCLUDED_HOSTS)].rename(columns={"Group": "host"}).copy()
    assert pc.objid.is_unique and pc.host.nunique() == 764
    groups = pd.read_csv(DATA / "PC_Groups.csv").set_index("Group")
    pc["halo"] = pc.host.map(groups.lMass_200)
    pc["r200"] = pc.host.map(groups.r_200_kpc)
    pc["eligible"] = pc.M_r <= pc.M_BGG + DELTA_MAG
    pc["r"] = projected_kpc(pc.RA, pc.Dec, pc.RA_BGG, pc.Dec_BGG, pc.Yang_z_CMB_group)
    gh = pc.groupby("host")
    pc["Ntot"] = gh.objid.transform("size")
    pc["Nelig"] = gh.eligible.transform("sum").astype(int)
    pc["logN"] = np.log10(pc.Nelig)
    pc["logNtot"] = np.log10(pc.Ntot)
    # Summed r-band luminosity of the eligible host members (volume-complete).
    pc["logLhost"] = np.log10(pc.Lum.where(pc.eligible, 0.0).groupby(pc.host).transform("sum"))
    pc["lum1"] = (4.68 - pc.M_BGG) / 2.5
    pc["new_spectrum"] = pc["new_votes"] = False
    if complete:
        new = dr16().reindex(pc.objid).set_axis(pc.index)
        pc["new_spectrum"] = gap = ~usable(pc.lgm_tot_p50, pc.sSFR) & usable(new.lgm, new.sSFR)
        # Paper I takes the difference of the two medians for the sSFR.
        for column, value in dict(lgm_tot_p50=new.lgm, sSFR=new.SFR - new.lgm, specobjid=new.specObjID).items():
            pc.loc[gap, column] = value[gap].astype(pc[column].dtype)
    # Same range as the DR16 masses (stellar_mass._sdss). The 13 DR12 values
    # below 10^8 imply r-band mass-to-light ratios under 0.1 (failed fits).
    pc["mass"] = pc.lgm_tot_p50.where(pc.lgm_tot_p50.between(8, 12.5))
    pc["m2"] = (pc.mass - 10.5) ** 2

    # HMCG membership (any of the 462 catalogue systems, flagged or not).
    members = hmcg_members()
    pc["hmcg"] = pc.objid.map(members.set_index("objid").cg)
    pc["touch_hmcg"] = pc.hmcg.notna().groupby(pc.host).transform("any")

    # Galaxy Zoo 1: DR16 votes, recovered through the DR7 archive when missing, then by photometric identifier.
    votes = dr16(complete=False)[["p_E", "p_S"]].reset_index()
    pc = gz1_recovery.recover_frame(pc.merge(votes, on="objid", how="left", validate="1:1"))
    if complete:
        new = recovered_votes().reindex(pc.objid).set_axis(pc.index)
        pc["new_votes"] = gap = (pc.p_E.isna() | pc.p_S.isna()) & new.p_E.notna()
        pc.loc[gap, ["p_E", "p_S"]] = new.loc[gap, ["p_E", "p_S"]]
        pc.loc[gap, "gz1_source"] = "DR16 by photometric identifier"
    pc["gz1"] = gz1_recovery._vote_class(pc.p_E, pc.p_S)
    pc["E"] = pc.gz1.map({"E": 1.0, "S": 0.0})
    pc["pE_cont"] = pc.p_E.where(pc.p_E.notna() & pc.p_S.notna())

    # Quenched class: the GMM boundary of Paper II in the log M*-log sSFR plane.
    limit = _ssfr_boundary()
    valid_ssfr = pc.sSFR.between(-25, -5) & pc.mass.notna()
    pc["Q"] = np.where(valid_ssfr, (pc.sSFR <= limit(pc.mass)).astype(float), np.nan)
    pc["lssfr"] = pc.sSFR.where(valid_ssfr)

    # Spectra: galSpecLine and galSpecIndx are joined on the stored spectrum.
    lines = pd.read_csv(DATA / "galspecline_dr16.csv", dtype={"specobjid": "int64"}).set_index("specobjid")
    breaks = spectral_break("galspecindx_dr12.csv")
    if complete:
        new = recovered_spectra()
        new = new[new.index.isin(pc.objid[pc.new_spectrum])].astype({"specobjid": "int64"}).set_index("specobjid")
        lines, breaks = lines.combine_first(new[new.columns.intersection(lines.columns)]), breaks.combine_first(new.dn4000)
    spec = pc.specobjid
    ew = spec.map(lines.h_alpha_eqw)
    pc["ew_ha"] = ew
    pc["ha"] = _binary(ew <= -3, ew > -9000)
    pc["dn4000"] = pd.to_numeric(spec.map(breaks), errors="coerce")

    def flux(name):
        f = pd.to_numeric(spec.map(lines[name + "_flux"]), errors="coerce")
        return f.where(f > 0)

    bpt = _classify(
        pd.DataFrame(
            dict(
                log_NII_Ha=np.log10(flux("nii_6584") / flux("h_alpha")),
                log_OIII_Hb=np.log10(flux("oiii_5007") / flux("h_beta")),
            )
        )
    )
    pc["agn"] = bpt.agn_like.to_numpy()
    pc["bpt"] = bpt.bpt_class.to_numpy()
    # Joint endpoint among galaxies with both a BPT class and an EW.
    pc["agn_strong"] = pc.agn * pc.ha
    pc["bpt_sn3"] = True
    for line in ("h_alpha", "nii_6584", "h_beta", "oiii_5007"):
        error = spec.map(lines[line + "_flux_err"])
        pc["bpt_sn3"] &= (error > 0) & (flux(line) >= 3 * error)

    # Sizes: Simard et al. (2011) pure-Sersic fits through the DR7 bridge, and
    # SDSS Petrosian radii; physical sizes use the cosmology of the separations.
    sizes = pd.read_csv(DATA / "sdss_size_columns.csv", dtype={"dr7objid": "string"}).set_index("objid")
    simard = pd.read_csv(DATA / "simard2011_subset.csv", dtype={"dr7objid": "string"}).set_index("dr7objid")
    pc["dr7"] = pc.objid.map(sizes.dr7objid).replace("0", pd.NA)
    for col in ["petroR50_r", "petroR50Err_r", "petroR90_r"]:
        pc[col] = pc.objid.map(sizes[col])
    scale = COSMO.kpc_proper_per_arcmin(pc.z.to_numpy()).value / 60
    phot = pc.petroR50_r.gt(0) & pc.petroR90_r.gt(pc.petroR50_r) & pc.petroR50Err_r.gt(0)
    pc["ap"] = np.log10(1.5 / pc.petroR50_r.where(pc.petroR50_r > 0))
    pc["conc"] = (pc.petroR90_r / pc.petroR50_r).where(phot)
    rp = pc.petroR50_r * scale
    pc["petro"] = np.log10(rp.where(phot & rp.between(0.1, 50)))
    simz = pc.dr7.map(simard.z)
    good = (simz - pc.z).abs().le(0.005)
    re = pc.dr7.map(simard.Rchl_r) / pc.dr7.map(simard.Scale) * scale
    ng = pc.dr7.map(simard.ng).where(good)
    pc["ng"] = ng
    pc["sim"] = np.log10(re.where(good & re.between(0.1, 50) & ~(ng.le(0.55) | ng.ge(7.9))))
    pc["sersic"] = _binary(ng > 2.5, ng.notna())

    # Deep-learning morphologies of Dominguez Sanchez et al. (2018).
    ds = ds18_subset(pc.objid).drop_duplicates("objid").set_index("objid")
    pc["TType"] = pc.objid.map(ds.TType)
    pc["P_S0"] = pc.objid.map(ds.P_S0)
    pc["DS"] = _binary(pc.TType <= 0, pc.TType.notna())
    # DS18 split of the early types: P_S0 is the probability of being S0
    # rather than E, defined for T <= 0 only.
    known = pc.TType.notna() & (pc.TType.gt(0) | pc.P_S0.notna())
    pc["ell"] = _binary(pc.TType.le(0) & pc.P_S0.lt(0.5), known)
    pc["s0"] = _binary(pc.TType.le(0) & pc.P_S0.ge(0.5), known)

    pc["missE"] = pc.E.isna().astype(float)
    pc["missQ"] = pc.Q.isna().astype(float)
    return pc.reset_index(drop=True)


def halpha_width(sdss):
    """Halpha equivalent width per galaxy, negative in emission.

    ``SDSS_withAGN`` leaves some of them out. The line table of the Paper I catalogue has the same values and fills the gaps.
    """
    stored, lines = sdss.h_alpha_eqw, parent_catalogue().drop_duplicates("objid").set_index("objid").ew_ha
    return stored.where(stored > -9000).combine_first(lines.where(lines > -9000)).dropna()


def configuration_frame(members: pd.DataFrame, unit: str = "unit") -> pd.DataFrame:
    """Attach configuration-level quantities to the galaxies of each configuration.

    A configuration is a compact group, a core, a whole group or a disc.  Its
    BGG is its brightest member.  The size is the arithmetic mean of the
    N(N-1)/2 projected pair separations at the mean redshift of the members;
    ``rmax`` is the largest projected distance to the BGG at the same
    distance.  Luminosity and gapper velocity dispersion use every member,
    before any restriction to measured satellites.
    """

    q = members.sort_values([unit, "M_r", "objid"]).reset_index(drop=True).copy()
    g = q.groupby(unit)
    assert g.host.nunique().max() == 1, "a configuration must lie in a single host"
    q["rk"] = g.cumcount() + 1
    q["sat"] = (q.rk > 1).astype(float)
    q["n"] = g.objid.transform("size")
    q["logL"] = np.log10(g.Lum.transform("sum"))
    q["sigma"] = q[unit].map(g.z.apply(lambda z: V_disp_gapper(pd.DataFrame({"z": z}))))
    zmean = g.z.transform("mean").to_numpy()
    da = COSMO.angular_diameter_distance(zmean).to_value("kpc")
    ra, dec = np.deg2rad(q[["RA", "Dec"]].to_numpy(dtype=float).T)
    vals = np.full((len(q), 5), np.nan)
    for _, idx in g.indices.items():
        a, b = ra[idx], dec[idx]
        m = angular_separation(a[:, None], b[:, None], a[None, :], b[None, :])
        iu = np.triu_indices(len(idx), 1)
        pairs = m[iu] * da[idx[0]]
        R = m[:, 0] * da[idx[0]]
        np.fill_diagonal(m, np.inf)
        nearest = np.rad2deg(m.min(axis=1)) * 3600 if len(idx) > 1 else np.full(len(idx), np.inf)
        vals[idx] = np.column_stack(
            [
                R,
                nearest,
                np.full(len(idx), pairs.mean() if len(pairs) else np.nan),
                np.full(len(idx), np.median(pairs) if len(pairs) else np.nan),
                np.full(len(idx), R.max()),
            ]
        )
    q[["R", "nn_arcsec", "dm", "dmed", "rmax"]] = vals
    q["close"] = (q.nn_arcsec < CLOSE_ARCSEC).astype(float)
    q["ld"] = np.log10(q.dm / 150.0)
    q["lR"] = np.log10(q.R.where(q.R > 0) / 150.0)
    q["lr"] = np.log10(q.r.where(q.r > 0) / 150.0)
    # Whole configurations: no other eligible member in the host (fainter ones
    # allowed, since the volume is complete only within three magnitudes of the
    # BGG); ``iso_tot`` is the stricter definition with no other member at all.
    q["iso"] = q.n.eq(q.Nelig)
    q["iso_tot"] = q.n.eq(q.Ntot)
    return q


def size_bin(d, bins=SIZE_BINS):
    """Index of the mean-separation bin (closed on the left)."""

    return np.searchsorted(bins, np.asarray(d, dtype=float), side="right")
