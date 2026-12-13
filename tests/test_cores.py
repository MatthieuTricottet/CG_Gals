"""Invariants of the Paper II cores revision (src/cores).

The reference numbers are those of the December 2026 exploration
(docs/PAPER_II_EXPLORATION_COEURS_20261213.md); the selection fingerprint is
stored in data/cores_reference_20261213.json.
"""

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from src.cores import models as M  # noqa: E402
from src.cores import selection as S  # noqa: E402
from src.cores.analysis import Populations  # noqa: E402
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


def test_within_host_model_uses_eligible_satellites_only(pops):
    from src.cores.analysis import within_host

    wh = within_host(pops)
    assert wh["hosts"] == pops.cg_other.host.nunique() == 57
    assert wh["mass_rank"]["n"] == wh["mass_rank_logr"]["n"]
    assert wh["mass_rank"]["members"] < 4 * wh["hosts"]  # no BGG among the members
    assert wh["hosts_with_radial_overlap"] <= 5


@pytest.mark.skipif(not os.path.exists(RESULTS), reason="cores analysis not run")
def test_results_file_is_a_full_run():
    res = json.load(open(RESULTS))
    assert not res["meta"]["quick"] and res["meta"]["n_boot"] == 3999
    assert res["selection"]["reference"]["fingerprint_matches"]
    assert res["coverage"]["cg"]["satellites"]["with_es"] == 226
    assert res["coverage"]["cores"]["satellites"]["with_es"] == 377
    assert res["isolation"]["table"]["cg_whole"]["hosts"] == 18
    assert res["multiplicity"]["quartets"]["selection"]["hosts"] == 138
    assert set(res["sensitivity"]["richness_capped"]) == {"8", "12"}
