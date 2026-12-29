"""MPA-JHU values and Galaxy Zoo 1 votes that the main DR16 query leaves out, and what they change.

MPA-JHU values and debiased votes belong to a spectrum. ``processed_sample.pkl`` holds the galaxies whose primary
spectrum has both. It has no row for the others, whether the values belong to a repeat spectrum, the votes to another
one, or the galaxy has a BOSS spectrum or none. Two extracts of DR16 cover all galaxies of our catalogues:

* ``OTHER_SPECTRA`` lists every spectrum within 3 arcsec of each galaxy without a mass or an sSFR in the main query.
* ``GZ1_VOTES`` gives the votes by photometric identifier. Galaxies without debiased votes have raw ones only.

``common.dr16`` and ``common.parent_catalogue`` fill the gaps with them, so all samples include these galaxies.
``compare`` repeats the main contrasts without them. It then adds the galaxies with votes but no usable sSFR. Those
without a measured mass get one from the photometry, and early types the quenched fraction of ordinary early types of
the same colour and mass. CG and ordinary satellites are treated alike.

``python -m src.cores.other_spectra`` queries SDSS again and rewrites the two files.
"""

from concurrent.futures import ThreadPoolExecutor
from io import StringIO

import numpy as np
import pandas as pd
from scipy.special import expit

from . import completeness, halo as H, models as M, stellar_mass as SM
from .common import GZ1_VOTES, OTHER_SPECTRA, dr16, parent_catalogue, recovered_votes, usable

URL = "https://skyserver.sdss.org/dr16/SkyServerWS/SearchTools/SqlSearch"
CHUNK, CONNECTIONS = 110, 4
LINES = ", ".join(f"l.{line}_flux, l.{line}_flux_err" for line in ("h_alpha", "nii_6584", "h_beta", "oiii_5007"))
QUERIES = dict(
    spectra=f"""SELECT p.objID AS objid, n.specObjID AS specobjid, 60 * n.distance AS sep_arcsec, s.survey, s.z,
    s.sciencePrimary AS science_primary, g.lgm_tot_p50 AS lgm, g.sfr_tot_p50 AS sfr, g.specsfr_tot_p50 AS ssfr,
    i.sn_median AS sn, x.d4000_n, x.d4000_n_err, l.h_alpha_eqw, {LINES}
    FROM PhotoObjAll AS p OUTER APPLY dbo.fGetNearbySpecObjAllEq(p.ra, p.dec, 0.05) AS n
    LEFT JOIN SpecObjAll AS s ON s.specObjID = n.specObjID
    LEFT JOIN galSpecExtra AS g ON g.specObjID = n.specObjID
    LEFT JOIN galSpecInfo AS i ON i.specObjID = n.specObjID
    LEFT JOIN galSpecIndx AS x ON x.specObjID = n.specObjID
    LEFT JOIN galSpecLine AS l ON l.specObjID = n.specObjID WHERE p.objID IN ({{ids}})""",
    votes="""SELECT objid, nvote, p_el, p_cs, p_el_debiased, p_cs_debiased FROM zooSpec WHERE objid IN ({ids})""",
    raw_votes="""SELECT objid, nvote, p_el, p_cs FROM zooNoSpec WHERE objid IN ({ids})""",
)


# ---------------------------------------------------------------------------
# SDSS extracts
# ---------------------------------------------------------------------------


def _query(name, ids):
    """Run one of ``QUERIES`` on SkyServer. Identifiers need all their 64 bits, so never let them become floats."""
    import requests

    def chunk(start):
        sql = " ".join(QUERIES[name].format(ids=",".join(map(str, ids[start:start + CHUNK]))).split())
        for _ in range(5):
            answer = requests.get(URL, params=dict(cmd=sql, format="csv"), timeout=300)
            if answer.ok and answer.text.startswith("#"):
                return pd.read_csv(StringIO(answer.text), comment="#", dtype={"objid": "int64", "specobjid": "string"})
        raise RuntimeError(f"SkyServer: {answer.text[:300]}")

    with ThreadPoolExecutor(CONNECTIONS) as pool:
        return pd.concat(list(pool.map(chunk, range(0, len(ids), CHUNK))), ignore_index=True).drop_duplicates()


def fetch(everyone, unmeasured):
    """Write the votes of the galaxies ``everyone`` and the spectra of those ``unmeasured`` by the main query."""
    s = _query("spectra", sorted(unmeasured))
    assert set(s.objid) == set(unmeasured)
    s.sort_values(["objid", "sep_arcsec", "specobjid"]).to_csv(OTHER_SPECTRA, index=False, float_format="%.7g")
    v = pd.concat([_query("votes", sorted(everyone)), _query("raw_votes", sorted(everyone))], ignore_index=True)
    # Some galaxies have two entries, under two DR7 identifiers. Prefer debiased votes, then the larger number of votes.
    v = v.assign(raw=v.p_el_debiased.isna()).sort_values(["objid", "raw", "nvote"], ascending=[True, True, False])
    v.drop(columns="raw").drop_duplicates("objid").to_csv(GZ1_VOTES, index=False, float_format="%.4g")


def surveys():
    """Does each galaxy of ``OTHER_SPECTRA`` have a BOSS spectrum (``boss``), or no SDSS spectrum at all (``none``)?"""
    s = pd.read_csv(OTHER_SPECTRA, usecols=["objid", "survey"], dtype={"objid": "int64"}).groupby("objid").survey
    return pd.DataFrame(dict(boss=s.agg(lambda v: v.isin(["boss", "eboss"]).any()), none=s.agg(lambda v: v.isna().all())))


def additions(objid, paper1=None):
    """Which galaxies get their mass and sSFR (``new_spectrum``) or their class (``new_votes``) from the two extracts?

    ``paper1`` marks the galaxies that take their other values from the Paper I catalogue, not from DR16.
    """
    def flags(table):
        return table[["new_spectrum", "new_votes"]].reindex(objid).eq(True).set_axis(objid.index)

    out = flags(dr16())
    return out if paper1 is None else flags(parent_catalogue().set_index("objid")).where(paper1, out)


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------


def _predicted(t):
    """Add the galaxies that have a Galaxy Zoo class but no sSFR, using ordinary satellites for both calibrations.

    Measured masses are kept. The others follow the quadratic in luminosity and colour of ``parent_missing``. The
    quenched fraction of early types is logistic in colour and mass. A spiral is never a quenched early type.
    """
    usable = t.colour.between(*completeness.COLOURS) & np.isfinite(t.M_r)
    a, b = t.M_r + 21, (t.colour - 0.7) / 0.1
    design = np.column_stack([np.ones(len(t)), a, b, a * a, b * b, a * b])
    ordinary = usable & t.cg.eq(0) & t.mass.notna() & t.Q.notna()
    mass = t.mass.fillna(pd.Series(design @ np.linalg.lstsq(design[ordinary], t.mass[ordinary], rcond=None)[0], index=t.index))

    def terms(colour, mass):
        return np.column_stack([np.ones(len(colour)), (colour - 0.75) / 0.1, mass - 10.5])

    early = t[ordinary & t.mass.ge(10) & t.E.eq(1)]
    beta = M.glm(terms(early.colour, early.mass), early.Q.to_numpy(float), np.ones(len(early)))
    add = usable & t.Q.isna() & t.E.notna() & (mass >= 10)
    new = t[add].assign(mass=mass[add], m2=(mass[add] - 10.5) ** 2)
    new["joint"] = new.E * expit(terms(new.colour, new.mass) @ beta)
    check = t[usable & t.cg.eq(1) & t.mass.ge(10) & t.E.eq(1) & t.Q.notna()]
    return new, dict(early=len(early), early_quenched=float(100 * early.Q.mean()),
                     cg=dict(n=len(check), observed=float(100 * check.Q.mean()),
                             predicted=float(100 * expit(terms(check.colour, check.mass) @ beta).mean())))


def _contrasts(v, radial, distance, sets):
    """Massive quenched early types in each set of CGs, all against the same ordinary satellites."""
    out, scores = {}, {}
    for key, keep in sets.items():
        frame = v[v.cg.eq(0) | keep(v)]
        a = frame[frame.cg == 1]
        scores[key] = {name: SM._diff(frame, "joint", cols) for name, cols in (("radial", radial), ("distance", distance))}
        out[key] = dict(n=len(a), hosts=int(a.host.nunique()), **{name: H._interval(s) for name, s in scores[key].items()})
    out["controls"] = int(v.cg.eq(0).sum())
    if "incomplete" in sets:
        out["difference"] = {name: H._interval(H._difference(scores["incomplete"][name], scores["complete"][name]))
                             for name in ("radial", "distance")}
    return out


def _agreement(objid):
    """How often do raw and debiased votes give a galaxy the same class?"""
    def early(e, spiral):
        return np.where(e > 0.5, 1.0, np.where(spiral > 0.5, 0.0, np.nan))

    v = recovered_votes().reindex(objid)
    v = v[v.debiased.eq(True)]
    raw, debiased = early(v.p_el, v.p_cs), early(v.p_el_debiased, v.p_cs_debiased)
    both = np.isfinite(raw) & np.isfinite(debiased)
    return dict(n=int(both.sum()), agree=int((raw == debiased)[both].sum()))


def compare(t, radial, distance, *, sets):
    """Repeat the contrasts of massive quenched early types without the additions, then with predicted classes.

    ``t`` holds every companion or satellite, measured or not, with the flags of ``additions`` and a neighbour distance
    ``ld`` where we have one. ``sets`` maps the name of each set of CGs to a function that selects its galaxies.
    """
    t = t[np.isfinite(t.ld)].assign(added=lambda v: v.new_spectrum | v.new_votes, joint=lambda v: v.Q * v.E)
    known = t[["mass", "Q", "E"]].notna().all(axis=1)
    high = t[known & t.mass.ge(10)]
    predicted, calibration = _predicted(t)
    more = pd.concat([high, predicted], ignore_index=True)
    out = dict(main_query=_contrasts(high[~high.added], radial, distance, sets),
               predicted=_contrasts(more, radial, distance, sets), calibration=calibration, agreement=_agreement(high.objid))
    kind, raw = surveys(), recovered_votes().debiased.eq(False)

    def census(keep):
        a, b = keep(t), keep(predicted)
        lacking = t.Q.isna() & a
        why = kind.reindex(t.objid[lacking])
        return dict(n=int(a.sum()), found=int((t.new_spectrum & a).sum()), lacking=int(lacking.sum()), boss=int(why.boss.eq(True).sum()),
                    no_spectrum=int(why.none.eq(True).sum()), classified=int((known & a).sum()),
                    added=int((known & t.added & a).sum()), added_high=int((high.added & keep(high)).sum()),
                    predicted=int(b.sum()), predicted_early=int(predicted.E[b].sum()), unclassified=int((~known & a).sum() - b.sum()),
                    predicted_from_raw_votes=int(raw.reindex(predicted.objid[b], fill_value=False).sum()))

    out["census"] = {key: census(keep) for key, keep in dict(sets, ordinary=lambda v: v.cg.eq(0)).items()}
    if "incomplete" in sets:
        # The largest effect of the predicted quenched fraction: every added early type of these CGs is quenched.
        quenched = more.assign(joint=np.where(more.Q.isna() & sets["incomplete"](more), more.E, more.joint))
        out["all_quenched"] = _contrasts(quenched, radial, distance, sets)["difference"]
    return out


def main():
    """Query SDSS for the galaxies of the Paper I catalogue, of the fainter hosts and of the 257 CGs."""
    from .completed import load_restored, members
    from .environment import SUPPLEMENT
    from .registry import load_registry

    m = members()
    ids = set(m.objid[m.cg.isin(load_restored(load_registry()).index)]) | set(parent_catalogue(complete=False).objid)
    ids |= set(pd.read_csv(SUPPLEMENT, usecols=["objid"], dtype="int64").objid)
    x = dr16(complete=False).reindex(sorted(ids))
    unmeasured = x.index[~usable(x.lgm, x.sSFR)]
    fetch(ids, unmeasured)
    print(len(ids), "galaxies,", len(unmeasured), "without a mass or an sSFR in the main query")


if __name__ == "__main__":
    main()
