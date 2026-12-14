"""Invariants of the Paper II cores revision (src/cores).

The reference numbers are those of the December 2026 exploration
(docs/PAPER_II_EXPLORATION_COEURS_20261213.md); the selection fingerprint is
stored in data/cores_reference_20261213.json.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from src.cores import models as M  # noqa: E402
from src.cores import selection as S  # noqa: E402
from src.cores.analysis import Populations, measured_pairs, radial_overlap  # noqa: E402
from src.cores.common import BASE, CONTEXT, SIZE_BINS, parent_catalogue, size_bin  # noqa: E402
from src.cores.registry import funnel, identity_test, load_registry  # noqa: E402

RESULTS = os.path.join(ROOT, "output", "cores", "results.json")


@pytest.fixture(scope="module")
def reg():
    return load_registry()


@pytest.fixture(scope="module")
def pops(reg):
    return Populations(parent_catalogue(), reg)


def test_funnel_reproduces_the_hmcg_selection(reg):
    f = funnel(reg)
    assert [f["total"][k] for k in ["catalogue", "flag0", "identified", "volume", "single", "aligned", "final"]] == [
        462, 406, 294, 108, 84, 77, 75,
    ]
    assert f["galaxies"]["volume"] == 474 and f["galaxies"]["single"] == 362
    assert f["galaxies"]["final_satellites"] == 250
    assert f["hosts_single"] == 82 and f["hosts_final"] == 75
    by_n = {n: (f["by_n"][n]["volume"], f["by_n"][n]["single"], f["by_n"][n]["aligned"], f["by_n"][n]["final"]) for n in ["4", "5", "6", "7+"]}
    assert by_n == {"4": (78, 62, 56, 54), "5": (21, 18, 17, 17), "6": (7, 4, 4, 4), "7+": (2, 0, 0, 0)}


def test_identity_of_compact_groups_with_proximity_cores(reg):
    rows = [(r["cg"], r["proximity"], r["luminosity"]) for r in identity_test(reg)]
    assert rows == [(75, 63, 20), (66, 54, 11), (57, 54, 11)]
    assert identity_test(reg[reg.final])[1]["cg"] == rows[-1][0]
    assert set(reg.loc[reg.single & reg.aligned & reg.all_eligible.eq(True) & (reg.nelig > reg.n), "cg"]) == set(
        reg.loc[reg.final & (reg.nelig > reg.n), "cg"]
    )


def test_selection_is_the_reference_selection(pops):
    ref = pops.verify_reference()
    assert ref["cg_identical"] and ref["cores_identical"] and ref["fingerprint_matches"]
    cfg = pops.core_configs
    assert len(cfg) == 138 and cfg.host.is_unique
    assert dict(cfg.n.value_counts()) == {4: 100, 5: 31, 6: 7}
    assert int((pops.cores.sat == 1).sum()) == 459


def test_cores_respect_caps_quotas_and_exclusions(pops):
    cfg, tg = pops.core_configs, pops.targets
    assert (cfg.dm <= pops.caps["dm"]).all() and (cfg.rmax <= pops.caps["rmax"]).all()
    # No compact-group galaxy, and no host touching any HMCG, on the control side.
    assert not set(pops.cores.objid) & set(pops.cg.objid)
    assert not pops.pc.loc[pops.pc.host.isin(cfg.host), "touch_hmcg"].any()
    assert pops.pool.host.nunique() == 622
    # Each N x size cell within one unit of its proportional share.
    k = len(S.MULTIPLICITIES)
    cell = lambda df: np.bincount(k * size_bin(df.dm, SIZE_BINS) + df.n.to_numpy() - 4, minlength=k * (len(SIZE_BINS) + 1))
    share = cell(tg) * len(cfg) / len(tg)
    assert np.all(np.abs(cell(cfg) - share) < 1)


def test_reference_morphology_contrasts(pops):
    """The four models of the exploration note (satellite E class, points)."""

    cg, cores, broad = pops.cg, pops.cores, pops.broad
    expected = [
        (broad, BASE, 12.43),
        (cores, BASE, 1.46),
        (broad, BASE + CONTEXT, 12.30),
        (cores, BASE + CONTEXT, 7.49),
    ]
    for ctrl, cols, value in expected:
        fit = M.fit(M.panel(cg, ctrl), "E", cols)
        assert fit["estimate"] == pytest.approx(value, abs=0.01)


def test_wholeness_definitions(pops):
    """Whole = no other eligible host member (adopted); stricter = no other member."""

    counts = {
        key: [w["cg_whole"].unit.nunique(), w["cg_other"].unit.nunique(), w["rg"].unit.nunique(), w["disjoint"].unit.nunique()]
        for key, w in pops.wholeness.items()
    }
    assert counts == {"elig": [18, 57, 370, 105], "tot": [9, 66, 102, 126]}
    for w in pops.wholeness.values():
        hosts = [set(w[k].host) for k in ["cg_whole", "cg_other", "rg", "disjoint"]]
        assert all(not (a & b) for i, a in enumerate(hosts) for b in hosts[i + 1 :])
    w = pops.wholeness["elig"]
    assert (w["cg_whole"].n == w["cg_whole"].Nelig).all() and (w["cg_other"].n < w["cg_other"].Nelig).all()
    assert w["rg"].Nelig.between(4, 6).all() and (w["rg"].n == w["rg"].Nelig).all()


def test_multiplicity_classes_are_matched_separately(pops):
    """Quartets and quintets/sextets get their own core selections."""

    tg, cap = pops.targets, pops.capped
    q4 = S.QuotaSelector(cap[cap.n == 4], tg[tg.n == 4], "T").select()
    q56 = S.QuotaSelector(cap[cap.n.isin([5, 6])], tg[tg.n > 4], "NT").select()
    assert len(q4) == 138 and (q4.n == 4).all() and q4.host.is_unique
    assert dict(q56.n.value_counts()) == {5: 63, 6: 15} and q56.host.is_unique
    assert (q4.dm <= pops.caps["dm"]).all() and (q56.rmax <= pops.caps["rmax"]).all()
    crossed = S.QuotaSelector(cap[cap.n.isin([5, 6])], tg[tg.n > 4], "NTX").select()
    assert len(set(q4.host) & set(q56.host)) == 74
    assert len(crossed) == 76 and crossed.host.is_unique
    assert set(size_bin(crossed.loc[crossed.n == 6, "dm"])) == {2}


@pytest.mark.parametrize("a,b,expected", [
    ([2, 4], [6], False),
    ([2, 4], [1], False),
    ([2, 4], [3], True),
    ([2, 4], [4, 5], True),
    ([], [3], False),
])
def test_radial_overlap_is_symmetric(a, b, expected):
    assert radial_overlap(a, b) is expected
    assert radial_overlap(b, a) is expected


def test_within_host_model_uses_eligible_satellites_only(pops):
    from src.cores.analysis import within_host

    wh = within_host(pops)
    assert wh["hosts"] == pops.cg_other.host.nunique() == 57
    assert wh["mass_rank"]["n"] == wh["mass_rank_logr"]["n"]
    assert wh["mass_rank"]["members"] < 4 * wh["hosts"]  # no BGG among the members
    assert wh["hosts_with_both_memberships"] == 51
    assert wh["hosts_with_both_memberships_and_classes"] == 48
    assert wh["hosts_with_radial_overlap"] == 1


def test_measured_pairs_drop_both_sides_of_an_incomplete_pair():
    pairs = pd.DataFrame({"whole": [1, 2, 3], "partial": [4, 5, 6]})
    left = pd.DataFrame(dict(host=[1, 2, 3], mass=[9., 10., np.nan], E=1., sat=1))
    right = pd.DataFrame(dict(host=[4, 5, 6], mass=10., E=[0., np.nan, 1.], sat=1))
    a, b, keep = measured_pairs(left, right, pairs)
    assert a.host.tolist() == [1] and b.host.tolist() == [4]
    assert keep.values.tolist() == [[1, 4]]


@pytest.mark.skipif(not os.path.exists(RESULTS), reason="cores analysis not run")
@pytest.mark.parametrize("tol,count,whole,richer,poorer,cross", [(0, 52, 9, 0, 0, 0), (1, 68, 16, 26, 2, 9)])
def test_direct_richness_matching(pops, tol, count, whole, richer, poorer, cross):
    result = json.load(open(RESULTS))["sensitivity"]["richness_pairs"][str(tol)]
    matching = S.pair_configurations(pops.targets, pops.capped, extras={"Nelig": tol})
    assert len(matching) == result["matched"] == result["pairs"] == count
    assert matching.whole.is_unique and matching.partial.is_unique
    assert np.all(np.abs(np.log10(matching.dm_whole / matching.dm_partial)) <= 0.08)
    selected = pd.DataFrame(result["host_pairs"])
    assert selected.cg_host.tolist() == matching.whole.tolist()
    assert selected.core_host.tolist() == matching.partial.tolist()
    a = pops.targets.set_index("host").loc[selected.cg_host]
    b = pops.capped.set_index(["host", "n"]).loc[list(zip(selected.core_host, selected.n))].reset_index()
    assert np.array_equal(a.n.to_numpy(), selected.n.to_numpy())
    assert np.all(np.abs(a.Nelig.to_numpy() - b.Nelig.to_numpy()) <= tol)
    assert int(a.n.eq(a.Nelig).sum()) == result["whole_cg"] == whole
    assert int((b.Nelig.to_numpy() > a.Nelig.to_numpy()).sum()) == result["core_richer"] == richer
    assert int((b.Nelig.to_numpy() < a.Nelig.to_numpy()).sum()) == result["cg_richer"] == poorer
    assert int(((a.n.to_numpy() == a.Nelig.to_numpy()) & (b.n.to_numpy() < b.Nelig.to_numpy())).sum()) == result["whole_cg_to_embedded_core"] == cross


@pytest.mark.skipif(not os.path.exists(RESULTS), reason="cores analysis not run")
def test_results_file_is_a_full_run():
    res = json.load(open(RESULTS))
    assert not res["meta"]["quick"] and res["meta"]["n_boot"] == 3999
    assert res["selection"]["reference"]["fingerprint_matches"]
    assert res["coverage"]["cg"]["satellites"]["with_es"] == 226
    assert res["coverage"]["cores"]["satellites"]["with_es"] == 377
    assert res["isolation"]["table"]["cg_whole"]["hosts"] == 18
    iso = res["isolation"]
    assert (iso["rg_pairs"]["matched"], iso["rg_pairs"]["pairs"]) == (206, 205)
    for key in ["rg_pairs", "cg_pairs"]:
        arm = iso[key]
        assert arm["n_whole"] == arm["adjusted_mass_z"]["n_cg"]
        assert arm["n_partial"] == arm["adjusted_mass_z"]["n_ctrl"]
    mu = res["multiplicity"]
    assert mu["n_boot"] == 19999
    for key in ["richer_minus_quartets", "richer_crossed_minus_quartets", "crossed_minus_margins"]:
        assert mu[key]["draws"] == mu["n_boot"]
    boot = res["ladder"]["bootstrap"]
    assert boot["broad_to_same_hosts_4"]["estimate"] + boot["same_hosts_4_to_cores"]["estimate"] == pytest.approx(
        boot["broad_to_cores"]["estimate"]
    )
    assert boot["same_hosts_4_to_cores"]["estimate"] == pytest.approx(-0.29, abs=0.01)
    assert res["multiplicity"]["quartets"]["selection"]["hosts"] == 138
    assert set(res["sensitivity"]["richness_capped"]) == {"8", "12"}
