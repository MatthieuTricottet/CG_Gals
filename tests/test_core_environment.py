"""Independent checks for the exploratory crossed comparison in Paper II."""

import json

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.cores import environment as env, selection as S
from src.cores.analysis import Populations
from src.cores.common import BASE, COSMO, EXCLUDED_HOSTS, OUT, parent_catalogue
from src.cores.registry import load_registry


@pytest.fixture(scope="module")
def result():
    return json.loads((OUT / "results.json").read_text())


def test_neighbour_is_another_group_in_the_velocity_window():
    # The target, a pair, and an out-of-window group are closer on the sky.
    # A true nearest neighbour lies across RA = 0.
    g = pd.DataFrame({
        "ra": [359.98, 359.99, 359.97, .02, 359.5], "dec": [0.] * 5,
        "z": [.03, .03, .04, .032, .031], "nt": [5, 2, 7, 4, 6],
    }, index=pd.Index([91, 28, 17, 44, 80], name="host"))
    v = env.neighbour_distances(g, [91]).loc[91]
    assert v.neighbour == 44
    assert v.D4 == pytest.approx(COSMO.angular_diameter_distance(.03).value * np.deg2rad(.04))
    assert env.neighbour_distances(g, [91], dv=500).loc[91, "neighbour"] == 80
    with pytest.raises(ValueError, match="No qualifying"):
        env.neighbour_distances(g.iloc[:3], [91])


def test_environment_cells_and_support(result):
    info = result["environment"]
    groups = pd.read_csv(OUT / "environment.csv")
    assert groups.host.is_unique and (groups.host != groups.neighbour).all()
    assert groups.D4.min() >= env.DISTANCE_MPC
    assert groups.abs_dv.max() <= 1000
    assert groups[groups.arm.str.startswith("extended")].dm.between(*env.EXTENDED_KPC).all()
    assert groups.groupby("arm").size().reindex(env.ARMS).tolist() == [59, 67, 27, 91]
    assert info["groups"]["core"]["poor"] == 6
    for arm, t in groups.groupby("arm"):
        assert t.isolation_kpc.median() == pytest.approx(info["groups"][arm]["isolation_kpc"])
        assert t.isolation_scaled.median() == pytest.approx(info["groups"][arm]["isolation_scaled"])
        assert (~t.isolated & ~t.internal_veto).sum() == info["groups"][arm]["external_only"]
    assert info["groups"]["extended_other"]["external_only"] == 91
    assert groups[groups.arm == "core"].internal_veto.sum() == 65
    assert info["selection"]["distant_failed"] == 73
    assert info["checks"]["excluding_like"]["hosts"] == 117
    assert info["checks"]["nonisolated"]["hosts"] == 107
    for key, counts in [("E", [(88, 174), (101, 184), (25, 83), (109, 318)]),
                        ("low_Q", [(8, 52), (21, 47), (6, 40), (26, 110)])]:
        obs = info[key]["base"]["observed"]
        assert [(obs[k]["events"], obs[k]["n"]) for k in env.ARMS] == counts


def test_alternative_four_arm_parameterisation(result):
    # Rebuild members from the deposited selection. Fit a separate design
    # (dummy reference and unscaled slopes) to check the delta-method CIs.
    p = Populations(parent_catalogue(), load_registry())
    table = pd.read_csv(OUT / "environment.csv").set_index("host")
    core = S.members_of(p.pool, table[table.arm == "core"].reset_index())
    # For ordinary groups that supply a core, only the chosen prefix belongs.
    s = pd.concat([p.cg[p.cg.sat == 1], core[core.sat == 1],
                   p.rg[(p.rg.sat == 1) & p.rg.host.isin(table.index[table.arm.str.startswith("extended")])]])
    s = s[s.host.isin(table.index)].copy()
    assert s.objid.is_unique
    s["arm"] = s.host.map(table.arm).map(dict(zip(env.ARMS, range(4))))
    joint = s.dropna(subset=["E", "Q", *BASE])
    for label, sub in [("low", joint[joint.mass < 10]), ("high", joint[joint.mass >= 10])]:
        observed = result["environment"]["paired"][label]["observed"]
        for i, t in sub.groupby("arm"):
            assert observed[env.ARMS[i]] == dict(n=len(t), hosts=t.host.nunique(),
                                                E=t.E.sum(), Q=t.Q.sum())
    for key, y, data in [("E", "E", s), ("low_Q", "Q", s[s.mass < 10])]:
        v = data.dropna(subset=[y, *BASE])
        X = np.column_stack([np.ones(len(v)), pd.get_dummies(v.arm, drop_first=True), v[BASE]]).astype(float)
        fit = sm.GLM(v[y].to_numpy(), X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": v.host.to_numpy()})
        est, gradients = [], []
        for j in range(4):
            mat = X[v.arm == 0].copy()
            mat[:, 1:4] = np.eye(4)[j, 1:]
            prob = fit.predict(mat)
            est.append(100 * prob.mean())
            gradients.append(100 * (prob * (1 - prob)) @ mat / len(mat))
        for name, weights in [("cg_core", [1, -1, 0, 0]), ("cg_extended_iso", [1, 0, -1, 0]),
                              ("interaction", [1, -1, -1, 1])]:
            r = result["environment"][key]["base"]["contrasts"][name]
            grad = np.dot(weights, gradients)
            margin = 1.959964 * np.sqrt(grad @ fit.cov_params() @ grad)
            assert r["estimate"] == pytest.approx(np.dot(weights, est), abs=1.e-6)
            assert r["high"] - r["estimate"] == pytest.approx(margin, abs=1.e-4)


def test_quartet_check_is_disjoint_and_separate(result):
    pc = parent_catalogue()
    extra = env.supplementary_hosts(pc)
    assert extra.objid.is_unique and not extra.objid.isin(pc.objid).any()
    assert not extra.host.isin(EXCLUDED_HOSTS).any() and not extra.host.isin(pc.host).any()
    d = result["environment"]["quartets"]
    assert d["additional"]["hosts"] == extra.host.nunique() == 436
    assert (d["ordinary"]["hosts"], d["additional"]["n"]) == (622, 688)
    assert d["additional"]["isolated"]["estimate"] == pytest.approx(-8.949, abs=.01)
    assert d["additional"]["far"]["low"] < 0 < d["additional"]["far"]["high"]
    assert d["visible"]["n"] == result["environment"]["visibility"]["additional"]["visible"]
    neighbours = result["environment"]["neighbours"]
    c = neighbours["additional"]["classes"]
    counts = [c["isolated_hosts"], *(c[k]["hosts"] for k in ("internal_only", "external_only", "both"))]
    assert counts == [115, 52, 113, 83]
    assert sum(counts) == c["measured_hosts"]
    for catalogue in ("parent", "additional"):
        m = neighbours[catalogue]["ordinary_halo"]
        assert m["far"]["low"] < 0 < m["far"]["high"]
    assert neighbours["additional"]["ordinary_halo"]["isolated"]["high"] < 0
    assert neighbours["parent"]["ordinary_halo"]["isolated"]["high"] > 0


def test_ha_events_use_common_denominators(result):
    split = result["bpt"]["strong_high"]
    assert split["unclassified"] == 0
    for arm, n, counts in [("cg", 157, [27, 6, 2]), ("ctrl", 254, [43, 32, 8])]:
        assert all(row["n_" + arm] == n for row in split.values() if isinstance(row, dict))
        assert [split[k]["pos_" + arm] for k in ("starforming", "composite", "AGN_like")] == counts
        assert sum(counts) == result["mass_split"]["high"]["ha_E_ap"]["pos_" + arm]
    assert split["composite_sn3"]["high"] < 0
    assert result["mass_split"]["active_low"]["estimate"] == pytest.approx(.024, abs=.001)
