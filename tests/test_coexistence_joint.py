"""Coexistence of satellite classes, reconstruction and the magnitude cut."""

from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest

from src.cores import completed as C, completeness as K, within_cg
from src.cores.common import DATA, OUT
from src.cores.registry import load_registry


def _comparisons(satellites):
    # Coexistence uses observed labels alone, independently of the ordinary fit.
    design = np.ones((len(satellites), 1))
    influences = {y: np.zeros((1, 1)) for y in ("Q", "E")}
    return within_cg.comparisons(satellites, design, influences)[0]


def test_joint_coexistence_by_exhaustive_reassignment():
    # In host 1 the massive Q and E labels belong to two different galaxies.
    # Only host 2 contributes to the observed joint count in the main sample.
    low, high = [1, 1, 2, 3, 3], [1, 1, 2, 2, 3]
    main = pd.DataFrame(dict(
        host=low + high, extra=0, mass=[9.7]*5 + [10.0]*5,
        Q=[0, 1, 0, 1, 1, 1, 0, 1, 1, 1], E=[0, 0, 1, 0, 0, 0, 1, 1, 0, 1],
    ))
    # Both hosts in the extension always contribute. Pooling before
    # reassignment would instead mix the populations and alter the moments.
    extension = pd.DataFrame(dict(host=[4, 4, 5, 5], extra=1, mass=[9, 10, 9, 10], Q=[0, 1, 0, 1], E=1))
    sample = pd.concat([main, extension], ignore_index=True)
    out = _comparisons(sample.assign(objid=sample.index, pQ=0.5, pE=0.5))
    counts = [len(set(a) & set(b)) for a, b in product(combinations(low, 2), combinations(high, 2))]
    assert out["main"]["coexist"] == 2
    assert out["main"]["joint"] == pytest.approx(dict(coexist=1, expected=np.mean(counts), variance=np.var(counts)))
    assert out["extension"]["joint"] == dict(coexist=2, expected=2, variance=0)
    assert out["paired"]["joint"] == pytest.approx(dict(coexist=3, expected=np.mean(counts) + 2, sd=np.std(counts)))


def test_joint_coexistence_in_the_combined_sample():
    sat = pd.read_csv(OUT / "completed_satellites.csv")
    active = set(sat.loc[(sat.mass < 10) & (sat.Q == 0), "host"])
    massive = sat[(sat.mass >= 10) & (sat.Q == 1)]
    paired = _comparisons(sat)["paired"]
    assert paired["hosts"] == 84
    assert paired["coexist"] == len(active.intersection(massive.host)) == 55
    joint = paired["joint"]
    assert joint["coexist"] == len(active.intersection(massive.loc[massive.E == 1, "host"])) == 50
    assert joint["expected"] == pytest.approx(47.085406, abs=1e-6)
    assert joint["sd"] == pytest.approx(2.894746, abs=1e-6)


def test_full_reconstruction_rule_on_catalogue_matches():
    s = C.load_restored(load_registry())
    groups = pd.read_csv(OUT / "completed_groups.csv").set_index("cg")
    published = groups[groups.host > 0]
    audit = K.selection_audit(s, published, C.meets_criteria(s))
    assert audit["n"] == (~s.lost).sum() == 177
    assert audit["matched"] == dict(n=110, accepted=107, rejected=3)
    assert audit["excluded"] == dict(n=67, accepted=17, rejected=50)
    assert audit["failed"] == dict(n=30, split=21)
    assert audit["failed"]["split"] == (s.lost & ~s.recovered & (s.nlim > 1)).sum()


def test_magnitude_limit_counts_only_the_satellites_retained(monkeypatch):
    reg = load_registry()
    s = C.load_restored(reg)
    sdss = pd.read_pickle(DATA / "processed_sample.pkl")["SDSS_withAGN"].set_index("objid")
    added = C.restored_satellites(C.beyond_limit(s, reg), s, sdss).dropna(subset=["Q", "E"])
    members = C.members().set_index("objid")
    gap = members.gap
    # Isolate the census from the halo fits. The mock records actual counts
    # after each cut, so that the published additions can be checked against them.
    def counts(frame, cols):
        return {key: dict(n=len(v), events=int(v.Q.sum()), Q=None)
                for key, v in [("low", frame[frame.mass < 10]), ("high", frame[frame.mass >= 10])]}

    monkeypatch.setattr(K.SM, "_contrasts", counts)
    monkeypatch.setattr(K.SM, "_diff", lambda *args: None)
    monkeypatch.setattr(K.H, "_interval", lambda x: x)
    distances = pd.Series(300.0, index=added.host.unique())
    out = K.magnitude_limit(added.iloc[:0], added, distances, gap, members.r0)
    assert out["added"]["events"] == 10 and out["added"]["n"] == 13
    assert out["retained"]["3.0"] == dict(n=5, events=4, hosts=4)
    assert out["retained"]["2.7"] == dict(n=4, events=3, hosts=3)
    for k in K.LIMITS:
        for field in ("events", "n"):
            assert out["retained"][k][field] == out["completed"][k]["low"][field]
