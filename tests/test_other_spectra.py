"""SDSS measurements that the main DR16 query leaves out: which galaxies gain values, and what the samples owe to them."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from src.cores import common, other_spectra as os_, parent_missing, stellar_mass as sm
from src.cores.common import OUT
from tests.test_radial_effect import _check, _difference, _fit, sample  # noqa: F401

KPC = ["mass", "m2", "zbg", "extra", "log_r", "bend_r"]
SCALED = ["mass", "m2", "zbg", "halo", "extra", "log_x", "bend_x", "cross_x"]
SETS = dict(all=lambda v: v.cg.eq(1), complete=lambda v: v.cg.eq(1) & v.complete.eq(True),
            incomplete=lambda v: v.cg.eq(1) & v.complete.eq(False))
CACHED = (common.measured_spectra, common.recovered_spectra, common.recovered_votes)


@pytest.fixture(scope="module")
def stored():
    return json.loads((OUT / "results.json").read_text())["completed"]["other_spectra"]


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(OUT / "completed_parent.csv", float_precision="round_trip", dtype={"centre_objid": "Int64"})


@pytest.fixture(scope="module")
def spectra():
    return pd.read_csv(common.OTHER_SPECTRA, dtype={"objid": "int64", "specobjid": "string"})


@pytest.fixture(scope="module")
def votes():
    return pd.read_csv(common.GZ1_VOTES, dtype={"objid": "int64"}).set_index("objid", verify_integrity=True)


def _same(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            _same(a[key], b[key], f"{path}.{key}")
    else:
        assert a == pytest.approx(b, abs=1e-6), path


def test_queries_cover_every_galaxy_without_measurements(raw, spectra, votes):
    """The spectra are those of the galaxies that the main query leaves without a mass or an sSFR, and of no other."""
    main = common.dr16(complete=False)
    lacking = ~(main.lgm.between(8, 12.5) & main.sSFR.between(-25, -5))
    catalogue = common.parent_catalogue(complete=False).objid
    supplement = pd.read_csv(common.DATA / "supplementary_hosts.csv.gz", usecols=["objid"], dtype="int64").objid
    centres = raw.centre_objid[raw.cg == 1].dropna().astype("int64")
    galaxies = pd.Index(pd.concat([raw.objid, catalogue, supplement, centres]).unique())
    unmeasured = set(galaxies[lacking.reindex(galaxies, fill_value=True)])
    assert len(unmeasured) > 1500 and unmeasured <= set(spectra.objid)
    # The queries also covered the CG members that serve neither as satellites nor as centres.
    members = common.hmcg_members()
    everyone = set(galaxies) | set(members.objid[members.cg.isin(raw.host[raw.cg == 1].abs())])
    assert set(spectra.objid) | set(votes.index) <= everyone
    assert lacking.reindex(spectra.objid.unique(), fill_value=True).all()
    assert not spectra.duplicated(["objid", "specobjid"]).any() and spectra.sep_arcsec.dropna().between(0, 3).all()
    fractions = votes[["p_el", "p_cs", "p_el_debiased", "p_cs_debiased"]]
    assert fractions.stack().between(0, 1).all() and votes.p_el.notna().all()


def test_new_spectra_belong_to_the_same_galaxies(raw, spectra):
    """Their redshifts lie within the velocity range of the groups, and nearly all lie at the very centre."""
    chosen = common.recovered_spectra().loc[raw.objid[raw.new_spectrum]]
    zbg = raw.set_index("objid").zbg[chosen.index]
    assert len(chosen) == raw.new_spectrum.sum() > 100
    assert ((chosen.z - zbg).abs() / (1 + zbg) * 299792.458).max() < 2000
    assert chosen.sep_arcsec.quantile(0.9) < 1 and chosen.science_primary.mean() > 0.9
    # Several spectra of one galaxy give the same quenched class, up to a couple of borderline cases.
    several = common.measured_spectra().groupby("objid").filter(lambda v: len(v) > 1)
    quenched = several.ssfr <= common._ssfr_boundary()(several.lgm)
    assert several.objid.nunique() > 200 and quenched.groupby(several.objid).nunique().gt(1).sum() <= 2


def test_votes_by_photometric_identifier_repeat_those_of_the_main_query(votes):
    """Paper II takes the votes of the primary spectrum where the main query has them, else those of the photometric object."""
    main = common.dr16(complete=False)[["p_E", "p_S"]].dropna()
    new = votes.dropna(subset=["p_el_debiased"])
    both = main.index.intersection(new.index)
    a, b = main.loc[both].to_numpy(), new.loc[both, ["p_el_debiased", "p_cs_debiased"]].to_numpy()
    # A few galaxies have two entries in Galaxy Zoo. Their fractions can differ, but no class does.
    assert len(both) > 12000 and (np.abs(a - b).max(axis=1) > 2e-3).sum() <= 10
    assert np.array_equal(a > 0.5, b > 0.5)
    # The votes recovered through the DR7 archive are the same ones.
    old = common.parent_catalogue(complete=False)
    old = old[old.gz1_source.astype(str).str.contains("DR7")].set_index("objid")[["p_E", "p_S"]].dropna()
    assert len(old) == 195 and np.allclose(old, new.loc[old.index, ["p_el_debiased", "p_cs_debiased"]], atol=2e-3)


@pytest.fixture
def small_extracts(tmp_path, monkeypatch):
    """Two short tables in place of the SDSS extracts."""
    (tmp_path / "spectra.csv").write_text("""objid,specobjid,sep_arcsec,survey,z,science_primary,lgm,sfr,ssfr,sn,d4000_n,d4000_n_err
1,10,0.1,sdss,0.03,0,10.5,-1.5,-12.0,5,1.8,0.1
1,11,0.2,sdss,0.03,0,10.6,1.1,-9.5,20,1.2,0
1,12,0.3,sdss,0.03,1,-9999,-9999,-9999,40,1.9,0.1
2,20,0.1,boss,0.03,1,,,,,,
3,,,,,,,,,,,
4,40,3.5,sdss,0.03,1,10.0,-2.0,-12.0,10,1.8,0.1
5,50,0.1,sdss,0.03,1,10.1,-1.9,-12.0,6,1.7,0.1
5,51,0.0,sdss,0.03,0,10.3,1.0,-9.3,60,1.1,0.1
""")
    (tmp_path / "votes.csv").write_text("""objid,nvote,p_el,p_cs,p_el_debiased,p_cs_debiased
1,30,0.8,0.1,0.4,0.55
2,30,0.7,0.2,,
6,30,0.4,0.4,0.45,0.45
""")
    monkeypatch.setattr(common, "OTHER_SPECTRA", tmp_path / "spectra.csv")
    monkeypatch.setattr(common, "GZ1_VOTES", tmp_path / "votes.csv")
    monkeypatch.setattr(os_, "OTHER_SPECTRA", tmp_path / "spectra.csv")
    for function in CACHED:
        function.cache_clear()
    yield
    for function in CACHED:
        function.cache_clear()


def test_choice_of_spectrum_and_votes(small_extracts):
    s, v = common.recovered_spectra(), common.recovered_votes()
    # MPA-JHU did not measure the primary spectrum of the first galaxy. Its deepest measured one is used.
    # The fifth galaxy keeps its primary spectrum, although another one is deeper and nearer.
    assert s.index.tolist() == [1, 5] and s.specobjid.tolist() == [11, 50]
    assert s.lgm.tolist() == [10.6, 10.1] and s.ssfr.tolist() == [-9.5, -12.0]
    assert np.isnan(s.dn4000[1]) and s.dn4000[5] == 1.7
    kind = os_.surveys()
    assert kind.boss.tolist() == [False, True, False, False, False] and kind.none.tolist() == [False, False, True, False, False]
    # Debiased votes come first, and raw ones serve only where they are missing.
    assert v.p_E.tolist() == [0.4, 0.7, 0.45] and v.p_S.tolist() == [0.55, 0.2, 0.45] and v.debiased.tolist() == [True, False, True]


def test_existing_values_never_change():
    """The two extracts fill gaps and nothing else, in DR16 and in the Paper I catalogue."""
    before, after = common.dr16(complete=False), common.dr16()
    assert after.index.is_unique and before.index.isin(after.index).all()
    known = before.index[common.usable(before.lgm, before.sSFR)]
    columns = ["lgm", "SFR", "sSFR", "specObjID", "h_alpha_eqw"]
    pd.testing.assert_frame_equal(after.loc[known, columns], before.loc[known, columns])
    classed = before.index[before.p_E.notna() & before.p_S.notna()]
    pd.testing.assert_frame_equal(after.loc[classed, ["p_E", "p_S"]], before.loc[classed, ["p_E", "p_S"]])
    assert not after.new_spectrum[known].any() and not after.new_votes[classed].any()

    before, after = (common.parent_catalogue(complete=c).set_index("objid") for c in (False, True))
    assert before.index.equals(after.index) and not before[["new_spectrum", "new_votes"]].any().any()
    for columns, flag in ((["mass", "sSFR", "Q", "specobjid", "ew_ha", "dn4000"], "new_spectrum"), (["p_E", "p_S", "E", "gz1_source"], "new_votes")):
        same = ~after[flag]
        pd.testing.assert_frame_equal(after.loc[same, columns], before.loc[same, columns])
        assert before.loc[~same, columns[0]].isna().all() and after.loc[~same, columns[0]].notna().all()
    # The sSFR of Paper I is the difference between the two medians. In the luminosity range of the samples, every
    # addition comes from the other spectra. The main DR16 query also fills gaps of Paper I, but only for fainter galaxies.
    new = after[after.new_spectrum]
    s = common.dr16().loc[new.index]
    assert new.sSFR.to_numpy() == pytest.approx((s.SFR - s.lgm).to_numpy()) and new.mass.to_numpy() == pytest.approx(s.lgm.to_numpy())
    chosen = common.recovered_spectra().reindex(new.index[new.eligible])
    assert len(chosen) == 4 and np.array_equal(chosen.specobjid, new.specobjid[new.eligible])


def test_additions_follow_the_catalogue_of_each_galaxy(raw):
    """The parent sample uses DR16 throughout. In the primary one, Paper I supplies the main volume."""
    flags = os_.additions(raw.objid)
    assert flags.eq(raw[["new_spectrum", "new_votes"]]).all().all()
    paper1 = pd.Series([True, False], index=[7, 8])
    objid = pd.Series(raw.objid[raw.new_votes & raw.objid.isin(common.parent_catalogue().query("~new_votes").objid)].iloc[[0, 0]].to_numpy(), index=[7, 8])
    assert os_.additions(objid, paper1).new_votes.to_dict() == {7: False, 8: True}


def test_predictions_rest_on_ordinary_satellites_alone(raw):
    first, calibration = os_._predicted(raw)
    changed, cg = raw.copy(), raw.cg.eq(1) & raw.Q.notna()
    changed.loc[cg, "Q"] = 1 - changed.Q[cg]
    changed.loc[cg, "mass"] += 0.3
    second, other = os_._predicted(changed)
    pd.testing.assert_frame_equal(first[["objid", "mass", "joint"]], second[["objid", "mass", "joint"]])
    assert calibration["early_quenched"] == other["early_quenched"] and calibration["cg"] != other["cg"]
    assert first.mass.ge(10).all() and first.Q.isna().all() and first.joint[first.E == 0].eq(0).all()
    assert first.joint[first.E == 1].between(0, 1, inclusive="neither").all()


def test_measured_masses_are_kept(raw, votes, stored):
    """Only the galaxies without a mass need one from the photometry. Most of the added classes rest on raw votes."""
    added, _ = os_._predicted(raw)
    measured = raw.mass[added.index]
    assert measured.notna().sum() > 20 and added.mass[measured.notna()].equals(measured.dropna())
    # A measured mass below the limit keeps its galaxy out, whatever the photometry says.
    assert not added.index.intersection(raw.index[raw.mass < 10]).size
    row = stored["parent"]["census"]["all"]
    cg = added[added.cg.eq(1) & added.ld.notna()]
    assert row["predicted"] == len(cg)
    assert row["predicted_from_raw_votes"] == votes.p_el_debiased.reindex(cg.objid).isna().sum() > 0.9 * len(cg)


def test_predicted_fractions_recover_a_known_relation():
    """Hide a tenth of the rates. Mass and quenched fraction follow from the photometry, up to sampling errors."""
    rng = np.random.default_rng(5)
    n = 20000
    t = pd.DataFrame(dict(cg=0, M_r=rng.uniform(-22.5, -20, n), colour=rng.uniform(0.55, 0.95, n), E=rng.integers(2, size=n).astype(float)))
    t["mass"] = 10.8 - 0.4 * (t.M_r + 21) + 0.05 * (t.colour - 0.7) / 0.1
    truth = expit(1.2 + 0.8 * (t.colour - 0.75) / 0.1 + 0.5 * (t.mass - 10.5))
    t["Q"] = np.where(rng.random(n) < 0.1, np.nan, (rng.random(n) < truth).astype(float))
    t.loc[:9, "cg"] = 1
    added, _ = os_._predicted(t)
    hidden = t.Q.isna() & t.mass.ge(10)
    assert set(added.index) == set(t.index[hidden]) and np.allclose(added.mass, t.mass[added.index], atol=1e-9)
    early = added[added.E == 1]
    assert np.abs(early.joint - truth[early.index]).max() < 0.05


def test_parent_contrasts_without_the_additions(raw, stored):
    out = os_.compare(raw, sm.KPC, parent_missing.TERMS, sets=SETS)
    _same(json.loads(json.dumps(out, default=float)), stored["parent"])
    v = raw[raw[["mass", "Q", "E", "ld"]].notna().all(axis=1) & raw.mass.ge(10) & ~raw.new_spectrum & ~raw.new_votes]
    for model, columns in (("radial", KPC), ("distance", KPC + ["ld", "ld2"])):
        fits = {}
        for key, complete in (("all", None), ("complete", True), ("incomplete", False)):
            u = v if complete is None else v[v.cg.eq(0) | v.complete.eq(complete)]
            fits[key] = _fit(u, columns, u.Q * u.E)
            assert stored["parent"]["main_query"][key]["n"] == u.cg.sum()
            _check(stored["parent"]["main_query"][key][model], *fits[key])
        _check(stored["parent"]["main_query"]["difference"][model], *_difference(fits["incomplete"], fits["complete"]))


def test_primary_contrasts_without_the_additions(sample, stored):  # noqa: F811
    primary, _, _ = sample
    v = primary[primary.mass >= 10]
    added = os_.additions(v.objid, v.extra.eq(0) & v.host.gt(0)).any(axis=1)
    row, u = stored["primary"], v[~added & v.ld.notna()]
    assert (row["census"]["all"]["added_high"], row["census"]["ordinary"]["added_high"]) == (added[v.cg == 1].sum(), added[v.cg == 0].sum())
    assert row["main_query"]["all"]["n"] == u.cg.sum() and row["main_query"]["controls"] == u.cg.eq(0).sum()
    for model, columns in (("radial", SCALED), ("distance", SCALED + ["ld", "ld2"])):
        _check(row["main_query"]["all"][model], *_fit(u, columns, u.Q * u.E))


def test_census_of_the_additions(raw, spectra, votes, stored):
    """Count again from the two extracts, without the flags of the table."""
    survey = spectra.groupby("objid").survey
    boss, none = survey.agg(lambda v: v.isin(["boss", "eboss"]).any()), survey.agg(lambda v: v.isna().all())
    main = common.dr16(complete=False).reindex(raw.objid).set_axis(raw.index)
    measured = main.lgm.between(8, 12.5) & main.sSFR.between(-25, -5)
    voted = main.p_E.notna() & main.p_S.notna()
    for key, keep in dict(SETS, ordinary=lambda v: v.cg.eq(0)).items():
        row, use = stored["parent"]["census"][key], keep(raw) & raw.ld.notna()
        lacking = raw.objid[use & raw.Q.isna()]
        assert (row["n"], row["lacking"]) == (use.sum(), len(lacking))
        assert row["found"] == (use & ~measured & raw.Q.notna()).sum()
        assert (row["boss"], row["no_spectrum"]) == (boss.reindex(lacking).eq(True).sum(), none.reindex(lacking).eq(True).sum())
        added = use & raw.classified & ~(measured & voted)
        assert (row["added"], row["added_high"]) == (added.sum(), (added & raw.mass.ge(10)).sum())
        assert row["classified"] == (use & raw.classified).sum()
        assert row["classified"] + row["predicted"] + row["unclassified"] == row["n"]
    # Raw and debiased votes give the same class to nearly all massive galaxies.
    high = votes.loc[votes.index.intersection(raw.objid[raw.classified & raw.mass.ge(10) & raw.ld.notna()])]

    def early(elliptical, spiral):
        return pd.Series(np.select([elliptical > 0.5, spiral > 0.5], [1.0, 0.0], np.nan), index=elliptical.index)

    classes = pd.DataFrame(dict(raw=early(high.p_el, high.p_cs), debiased=early(high.p_el_debiased, high.p_cs_debiased))).dropna()
    assert stored["parent"]["agreement"] == dict(n=len(classes), agree=int(classes.raw.eq(classes.debiased).sum()))
    assert classes.raw.eq(classes.debiased).mean() > 0.98
