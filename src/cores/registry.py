"""From the 462 HMCG of Diaz-Gimenez et al. (2018) to the 75 compact groups.

The registry needs the complete Lim--Tempel catalogue to decide whether every
member of an HMCG is a Lim--Tempel galaxy and whether all members share one
host.  The catalogue is large and lives outside the repository; its path is
read from the ``LIM_TEMPEL`` environment variable (default
``../CG_Gals_old/data/Lim-Tempel_Gals.csv``).  The registry is written once to
``data/hmcg_registry.csv`` and later runs read that file, so that the analysis
is reproducible from the repository alone.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    DATA,
    DELTA_MAG,
    EXCLUDED_HOSTS,
    M_LIM,
    ROOT,
    Z_MAX,
    Z_MIN,
    hmcg_members,
    hmcg_table,
    projected_kpc,
)

REGISTRY = DATA / "hmcg_registry.csv"
LT_DEFAULT = ROOT.parent / "CG_Gals_old" / "data" / "Lim-Tempel_Gals.csv"


def build_registry(lt_path: Path | str | None = None) -> pd.DataFrame:
    """One row per HMCG with every selection flag of the revision."""

    lt_path = Path(lt_path or os.environ.get("LIM_TEMPEL", LT_DEFAULT))
    h = hmcg_table()
    d = hmcg_members()
    lt = pd.read_csv(lt_path, dtype={"objid": "int64"}).rename(columns={"Group": "host"})
    assert len(h) == 462 and h.flag.eq(0).sum() == 406 and len(d) == 2070
    assert lt.objid.is_unique

    # Host-level quantities of the complete catalogue, BGG = brightest member.
    lt = lt.sort_values(["host", "M_r", "objid"]).reset_index(drop=True)
    gh = lt.groupby("host")
    lt["hrank"] = gh.cumcount() + 1
    lt["M1h"] = gh.M_r.transform("first")
    lt["elig"] = lt.M_r.le(lt.M1h + DELTA_MAG)
    lt["ntot"] = gh.objid.transform("size")
    lt["nelig"] = gh.elig.transform("sum")
    lt["hbg"] = gh.objid.transform("first")
    lt["ra1"] = gh.RA.transform("first")
    lt["dec1"] = gh.Dec.transform("first")
    lt["R"] = projected_kpc(lt.RA, lt.Dec, lt.ra1, lt.dec1, lt.Yang_z_CMB_group)
    hm = lt.set_index("objid")

    d["found"] = d.objid.isin(lt.objid)
    reg = h[["n", "flag"]].copy()
    reg["n_found"] = d.groupby("cg").found.sum()
    reg["all_found"] = reg.n_found.eq(reg.n)
    reg["identified"] = reg.flag.eq(0) & reg.all_found

    members = (
        d[d.cg.isin(reg.index[reg.identified])]
        .merge(lt, on="objid", how="left", validate="m:1")
        .sort_values(["cg", "M_r", "objid"])
    )
    g = members.groupby("cg")
    # Aggregate inside the member frame so 64-bit identifiers stay exact.
    agg = g.agg(
        nlim=("host", "nunique"),
        host=("host", "first"),
        bgg=("objid", "first"),
        z1=("z", "first"),
        M1=("M_r", "first"),
        Mfaint=("M_r", "max"),
        ntot=("ntot", "first"),
        nelig=("nelig", "first"),
        hbg=("hbg", "first"),
        all_eligible=("elig", "all"),
    )
    agg["bgg_is_host_bgg"] = agg.bgg.eq(agg.hbg)
    agg = agg.astype({"bgg": "Int64", "host": "Int64", "ntot": "Int64", "nelig": "Int64"})
    reg = reg.join(agg.drop(columns="hbg"))
    reg["threshold"] = np.maximum(reg.M1, reg.Mfaint - DELTA_MAG)
    reg["volume"] = reg.identified & (reg.z1 > Z_MIN) & (reg.z1 < Z_MAX) & (reg.threshold < M_LIM)
    reg["single"] = reg.volume & reg.nlim.eq(1)
    reg["aligned"] = reg.single & reg.bgg_is_host_bgg.astype("boolean").fillna(False).astype(bool)
    reg["centred"] = reg.aligned & ~reg.host.isin(EXCLUDED_HOSTS) & reg.nelig.ge(4)
    reg["final"] = reg.centred & reg.all_eligible.astype("boolean").fillna(False).astype(bool)
    reg["isolated"] = reg.single & reg.n.eq(reg.ntot)

    # Member identity: proximity (BGG + N-1 nearest eligible) and luminosity
    # (N brightest eligible), before any exclusion of control hosts.
    reg["same_proximity"] = False
    reg["same_luminosity"] = False
    single_hosts = set(reg.loc[reg.single, "host"])
    eligible = {k: q for k, q in lt[lt.host.isin(single_hosts) & lt.elig].groupby("host")}
    for k, q in members.groupby("cg"):
        if not reg.loc[k, "single"]:
            continue
        pool = eligible[reg.loc[k, "host"]]
        n = len(q)
        reg.loc[k, "same_proximity"] = set(q.objid) == set(pool.sort_values(["R", "objid"]).objid.iloc[:n])
        reg.loc[k, "same_luminosity"] = set(q.objid) == set(pool.objid.iloc[:n])
    bools = ["all_found", "identified", "volume", "single", "aligned", "centred", "final", "isolated"]
    reg[bools] = reg[bools].fillna(False).astype(bool)
    # Retain this rank check also outside the volume cut, where "aligned" is always False.
    reg["bgg_is_host_bgg"] = reg.bgg_is_host_bgg.astype("boolean").where(reg.nlim.eq(1))
    return reg.reset_index()


def load_registry(rebuild: bool = False) -> pd.DataFrame:
    """Read the committed registry, rebuilding it from Lim--Tempel on request."""

    if rebuild or not REGISTRY.exists():
        reg = build_registry()
        reg.to_csv(REGISTRY, index=False, float_format="%.12g")
    return pd.read_csv(REGISTRY, dtype={"bgg": "Int64", "host": "Int64", "bgg_is_host_bgg": "boolean"})


def funnel(reg: pd.DataFrame) -> dict:
    """Counts of the selection steps, overall and by catalogue multiplicity."""

    steps = [
        ("catalogue", reg.index == reg.index),
        ("flag0", reg.flag.eq(0)),
        ("identified", reg.identified),
        ("volume", reg.volume),
        ("single", reg.single),
        ("aligned", reg.aligned),
        ("final", reg.final),
    ]
    out = {"total": {}, "galaxies": {}, "by_n": {}}
    for key, mask in steps:
        sub = reg[mask]
        out["total"][key] = int(len(sub))
        out["galaxies"][key] = int(sub.n.sum())
    out["galaxies"]["final_satellites"] = int((reg.loc[reg.final, "n"] - 1).sum())
    out["hosts_single"] = int(reg.loc[reg.single, "host"].nunique())
    out["hosts_final"] = int(reg.loc[reg.final, "host"].nunique())
    for n, sub in reg.groupby(reg.n.clip(upper=7)):
        label = str(int(n)) if n < 7 else "7+"
        out["by_n"][label] = {key: int(mask[sub.index].sum()) for key, mask in steps}
        out["by_n"][label]["final_satellites"] = int((sub.loc[sub.final, "n"] - 1).sum())
    ident = reg[reg.flag.eq(0)]
    out["identified_fraction_by_n"] = {
        str(int(n)): float(s.identified.mean()) for n, s in ident.groupby(ident.n.clip(upper=7)) if n <= 6
    }
    return out


def identity_test(reg: pd.DataFrame) -> list[dict]:
    """How often the CG equals the proximity or the luminosity configuration."""

    ns = reg[reg.single]
    a = ns[ns.ntot > ns.n]
    b = a[a.nelig > a.n]
    c = b[b.aligned & b.all_eligible.astype("boolean").fillna(False).astype(bool)]
    rows = []
    for key, sub in [("host_larger", a), ("more_eligible", b), ("aligned_eligible", c)]:
        rows.append(
            dict(
                step=key,
                cg=int(len(sub)),
                proximity=int(sub.same_proximity.sum()),
                luminosity=int(sub.same_luminosity.sum()),
            )
        )
    return rows
