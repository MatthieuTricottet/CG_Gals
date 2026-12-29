"""Appendix C. Check the registry split, the ordinary reference and the BGG exclusions."""

import json

import numpy as np
import pandas as pd
import pytest

from src.cores import host_membership as hm, models as M
from src.cores.common import OUT
from src.cores.registry import load_registry


@pytest.fixture(scope="module")
def membership():
    return json.loads((OUT / "results.json").read_text())["stellar_mass"]["membership"]


def test_membership_precedes_measurement_cuts(membership):
    main = pd.read_csv(OUT / "galaxies.csv").query('population == "CG"')
    extra = pd.read_csv(OUT / "extension.csv")
    members = pd.concat([main, extra])
    groups = load_registry().set_index("cg").loc[members.unit.unique()]
    assert len(groups) == membership["hosts"] == 110
    assert groups.host.nunique() == len(groups)
    assert groups.all_eligible.all()
    assert groups.set_index("host").n.sort_index().eq(members.groupby("host").size()).all()
    # Independently build the input of classify_hosts from the registry.
    for frame in (main, extra):
        frame["Nelig"] = frame.unit.map(groups.nelig)
        frame["Ntot"] = frame.unit.map(groups.ntot)
    hosts = hm.classify_hosts(main, extra)
    assert hosts.other_members.value_counts().to_dict() == {"none": 22, "fainter_only": 15, "eligible": 73}
    t = pd.read_csv(OUT / "within_cg.csv")
    assert t.host.nunique() == membership["measured"] == 109
    assert t.host.map(hosts.other_members).equals(t.other_members)
    for key, row in membership["rows"].items():
        v = hosts[hosts.other_members == key]
        assert len(v) == row["hosts"]
        assert groups.loc[v.unit, "z1"].median() == pytest.approx(row["median_z"])
        assert v.sigma.median() == pytest.approx(row["median_sigma"], abs=0.1)  # rounded CSV redshifts
        assert (v.Ntot.ge(v.Nelig)).all()
    assert membership["rows"]["fainter_only"]["low"] == dict(n=17, hosts=10, Q=0, E=0)


def test_satellite_weighted_residuals(membership):
    t = pd.read_csv(OUT / "within_cg.csv")
    low = t[(t.mass < 10) & (t.other_members != "fainter_only")]
    row = membership["low"]
    assert row["n"] == len(low) == 100 and row["quenched"] == low.Q.sum() == 19
    assert row["expected"] == pytest.approx(low.pQ.sum())
    q = 100 * (low.Q - low.pQ)
    means = q.groupby(low.other_members).mean()
    assert row["combined"]["estimate"] == pytest.approx(q.mean())
    assert [row["combined"][k] for k in ("low", "high")] == pytest.approx([-21.345694, -6.569337])
    for key in ("none", "eligible"):
        assert row[key]["estimate"] == pytest.approx(means[key])
    assert row["difference"]["estimate"] == pytest.approx(means.eligible - means.none)
    high = t[t.mass >= 10]
    for key, mask in [("any", high.other_members != "none"), ("eligible", high.other_members == "eligible")]:
        row = membership["high"][key]
        assert row["n_with"] == mask.sum() and row["n_without"] == (~mask).sum()
        for y in ("Q", "E"):
            d = 100 * (high[y] - high["p" + y])
            assert row[y]["estimate"] == pytest.approx(d[mask].mean() - d[~mask].mean())


def test_identical_predictors_cancel_the_shared_reference_variance():
    a = pd.DataFrame(dict(host=[1, 2, 3, 4], pQ=[0.5] * 4, Q=[0, 1, 0, 0]))
    fit = a, np.ones((4, 1)), {"Q": np.array([[2.0], [-2.0]])}
    left = hm._residual(fit, a.host <= 2, "Q")
    right = hm._residual(fit, a.host > 2, "Q")
    diff = hm._difference(left, right)
    # Only the two hosts with different outcomes in the first subset contribute.
    assert diff["estimate"] == 50
    assert diff["high"] - 50 == pytest.approx(50 * M.Z95)


def test_different_bgg_excludes_both_bggs_and_never_reuses_a_control(membership):
    reg = load_registry()
    groups = reg[reg.single & ~reg.aligned]
    row = membership["different_bgg"]
    assert row["groups"] == groups.host.nunique() == len(groups) == 7
    assert row["all_eligible"] == groups.all_eligible.sum() == 2
    assert (row["targets"], row["low_targets"], row["pairs"], row["low_pairs"]) == (14, 1, 11, 1)
    # Two targets compete for a single control. A member of another CG cannot be used.
    groups = pd.DataFrame(dict(single=[True], aligned=[False], host=[1], cg=[10], bgg=[2], all_eligible=[True]))
    pc = pd.DataFrame(dict(host=1, eligible=True, objid=range(1, 8), rank_M=range(1, 8),
                           hmcg=[None, 10, 10, 10, None, 11, None], Q=0, E=0, mass=9.7,
                           r=[10, 10, 10, 10, 10, 10, 100]))
    result = hm.different_bgg(pc, groups)
    assert result["targets"] == 2 and result["pairs"] == 1
