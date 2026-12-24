"""Optional audit against the archived Paper I table. Run with PYTHONPATH=.:src."""

import os

import numpy as np
import pandas as pd

from src.cores import analysis, completed, registry
from src.cores import hickson as HK
from src.cores import stellar_mass as SM
from src.cores.common import (
    COSMO, DATA, DELTA_MAG, INPUTS, M_LIM, Z_MAX, Z_MIN, hmcg_members, parent_catalogue, projected_kpc,
)
from src.cores.completed import _lim_groups, wrong_bgg
from src.cores.environment import environment
from src.cores.quartet_control import neighbour_table
from src.sample_construction import lmass_200, r_200_kpc


def tempel_sky():
    return pd.read_csv(INPUTS / "tempel_lowz.csv.gz", dtype={"objid": "int64"}).drop_duplicates("objid")


def partial_hosts(sdss, lt):
    """Ordinary Lim groups excluded if even one galaxy lacked a Tempel counterpart."""
    raw = HK.lim_catalogue().rename(columns={"limgroup": "host"})
    sky = tempel_sky()
    t = sky.set_index("objid")
    missing = raw[~raw.host.isin(lt.Group)]
    # Avoid a redshift-truncation artefact at the edge of the Tempel extract.
    excluded = set(raw.loc[raw.objid.isin(hmcg_members().objid) | (raw.z >= 0.06), "host"])
    d = raw[raw.host.isin(set(missing.host) - excluded)].copy()
    d["unknown"] = ~d.objid.isin(t.index)
    uncertain = d[d.unknown].groupby("host").logL.max()
    d = d[~d.unknown & d.host.isin(uncertain.index)].copy()
    d["M"] = d.objid.map(t.absmag_r)
    d["z"] = d.objid.map(t.zcmb)
    d["rmag"] = d.objid.map(t.mag_r)
    d = d.sort_values(["host", "M", "objid"])
    b = d.drop_duplicates("host").set_index("host")
    d = d[d.M <= d.host.map(b.M) + DELTA_MAG].copy()
    b = b[(b.z > Z_MIN) & (b.z < Z_MAX) & ((b.M < M_LIM) | (b.rmag <= HK.RB_MAX))
          & (d.groupby("host").size().reindex(b.index) >= 4) & (b.logL > uncertain.reindex(b.index))]
    b = b[~wrong_bgg(b.rename(columns={"RA":"ra", "Dec":"dec"}))]
    d = d[d.host.isin(b.index)].copy()
    d["Nelig"] = d.groupby("host").host.transform("size")
    z = raw[raw.host.isin(b.index)].groupby("host").z.mean()
    mass = _lim_groups().mh
    halo = {h: lmass_200(mass[h] - np.log10(COSMO.h), zz) for h, zz in z.items()}
    d["halo"] = d.host.map(halo)
    d["r200"] = d.host.map({h: r_200_kpc(halo[h], zz) for h, zz in z.items()})
    d["zbg"] = d.host.map(b.z)
    d["extra"] = (d.host.map(b.M) >= M_LIM).astype(int)
    d = d[d.objid != d.host.map(b.objid)].copy()
    d["r"] = projected_kpc(d.RA, d.Dec, d.host.map(b.RA), d.host.map(b.Dec), d.host.map(z))
    return SM.halo_terms(SM._sdss(d.assign(cg=0, sat=1),sdss)).dropna(subset=["Q","E",*SM.COMBINED])


def report_delta(label, frame):
    low = frame[frame.mass < 10]
    fit = SM._contrasts(frame, SM.COMBINED)["low"]
    d = fit["Q"]
    print(f"{label}: {fit['events']}/{fit['n']}, {low.cg.eq(0).sum()} controls, "
          f"{d['estimate']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]")


def main():
    path = os.environ.get("LIM_TEMPEL") or registry.LT_DEFAULT
    lt = pd.read_csv(path, dtype={"objid": "int64"})
    assert lt.objid.is_unique
    print("Lim–Tempel galaxies and hosts", len(lt), lt.Group.nunique())
    reg = registry.load_registry()
    check = registry.build_registry(path)
    for col in ("n_found", "all_found", "final"):
        assert check.set_index("cg")[col].equals(reg.set_index("cg")[col])
    s = completed.load_restored(reg)
    six = s.index[s.lost & (s.missing == 0)]
    members = completed.members()
    lost = members[members.cg.isin(six)]
    assert lost.in_tempel.all()
    lim = HK.lim_catalogue()
    omitted = lim[lim.objid.isin(lost.objid) & ~lim.objid.isin(lt.objid)].limgroup.unique()
    assert not lt.Group.isin(omitted).any()
    print("Incomplete despite individual matches", sorted(six), "missing hosts", sorted(map(int, omitted)))
    sdss = pd.read_pickle(DATA / "processed_sample.pkl")["SDSS_withAGN"].set_index("objid")
    parent = analysis.Populations(parent_catalogue(), reg)
    _, hick = analysis.hickson_criteria(parent)
    _, _, extra, quartets = environment(parent, hick)
    _, gal, _, _, first, *_ = SM._catalogues(parent, reg, extra, sdss)
    published = pd.Index(pd.concat([parent.cg.host, gal.host]).unique())
    _, bad = completed._reference(parent, extra, first, published)
    q, restored, faint = completed.completed_inputs(parent, reg, extra, s, s.index[s.recovered], bad, sdss)
    _, gal, t, uniform, first, *_ = SM._catalogues(q, restored, faint, sdss)
    other = partial_hosts(sdss, lt)
    assert not other.objid.isin(lt.objid).any()
    expanded = pd.concat([uniform, other], ignore_index=True)
    assert expanded.objid.is_unique and not other.host.isin(uniform.host).any()
    print("Additional ordinary hosts, satellites", other.host.nunique(), len(other))
    report_delta("Uniform DR16", uniform)
    report_delta("With partially observed ordinary groups", expanded)

    # Sensitivity to galaxies in Paper I missing from the low-z Tempel extract.
    sky = tempel_sky()
    absent = lt[(lt.z < .065) & ~lt.objid.isin(sky.objid)].rename(
        columns={"z": "zcmb", "RA": "raj2000", "Dec": "dej2000", "rmag": "mag_r"})
    print("Additional galaxies for the veto", len(absent), "max z", absent.zcmb.max())
    cg = pd.concat([q.cg, gal], ignore_index=True)
    cg = cg[cg.groupby("host").objid.transform("size") == 4]
    ordinary = pd.concat(quartets, ignore_index=True)
    ordinary = ordinary[ordinary.host.isin(t.loc[t.cg == 0, "host"])]
    bg = first.loc[ordinary.host.unique()].reset_index()
    all_members = pd.concat([u[["host", "objid", "r200"]] for u in (cg, bg, ordinary)], ignore_index=True)
    cols = ["objid", "raj2000", "dej2000", "zcmb", "mag_r"]
    for label, sources in [("Tempel extract", [sky]), ("Plus Paper I", [sky, absent])]:
        flags = neighbour_table(all_members, pd.concat([u[cols] for u in sources], ignore_index=True))
        panel = t[t.objid.isin(all_members.objid) & t.host.isin(flags.index)].join(flags, on="host")
        isolated = panel.strict > 3 * panel.radius
        report_delta(label + ", before ordinary veto", panel[isolated | panel.cg.eq(0)])
        report_delta(label + ", after ordinary veto", panel[isolated])


if __name__ == "__main__":
    main()
