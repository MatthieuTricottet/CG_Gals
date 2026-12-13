"""All analyses of the Paper II cores revision.

The functions return JSON-ready dictionaries.  ``run.py`` calls them in order
and writes ``output/cores/results.json``.  Main analysis, sensitivity checks
and post hoc explorations are kept in separate blocks of the output.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from . import models as M
from . import selection as S
from .common import BASE, CONTEXT, DATA, MULTIPLICITIES, SEED, configuration_frame, size_bin

warnings.filterwarnings("ignore", category=RuntimeWarning)


def _r(x, nd=6):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


def satellite_counts(df: pd.DataFrame) -> dict:
    """Denominators of the morphology analysis (satellites with a stellar mass)."""

    sat = df[df.sat == 1]
    mass = sat[sat.mass.notna()]
    es = mass[mass.E.notna()]
    return dict(
        hosts=int(sat.host.nunique()),
        satellites=int(len(sat)),
        with_mass=int(len(mass)),
        with_es=int(len(es)),
        hosts_es=int(es.host.nunique()),
        n_E=int(es.E.sum()),
        frac_E=float(es.E.mean()),
        missing_class=int(mass.E.isna().sum()),
    )


# ---------------------------------------------------------------------------
# Populations
# ---------------------------------------------------------------------------


class Populations:
    """Builds every comparison population once."""

    def __init__(self, pc, reg):
        self.pc, self.reg = pc, reg
        self.cg = S.compact_groups(pc, reg)
        self.targets = S.geometry_targets(self.cg)
        self.pool = S.control_pool(pc)
        self.prefixes = S.prefixes(self.pool, nmin=2)
        p4 = self.prefixes[self.prefixes.n >= 4]
        self.caps = dict(dm=float(self.targets.dm.max()), rmax=float(self.targets.rmax.max()))
        self.capped = p4[(p4.rmax <= self.caps["rmax"]) & (p4.dm <= self.caps["dm"])].reset_index(drop=True)
        self.ntx = S.QuotaSelector(self.capped, self.targets, "NTX")
        self.core_configs = self.ntx.select()
        self.cores = S.members_of(self.pool, self.core_configs)
        self.broad = S.members_of(self.pool, pd.DataFrame({"host": self.pool.host.unique(), "n": 4}))
        self.cg_iso = self.cg[self.cg.iso]
        self.cg_other = self.cg[~self.cg.iso]
        # Whole ordinary groups of 4-6 members, all within three magnitudes.
        whole = self.pool[self.pool.Ntot.between(4, 6) & self.pool.Ntot.eq(self.pool.Nelig)].copy()
        whole["unit"] = whole.host
        self.rg = configuration_frame(whole)
        self.disjoint = self.cores[~self.cores.host.isin(self.rg.host)]

    def verify_reference(self) -> dict:
        ref = S.reference_selection()
        refh = {int(h): int(n) for n, hs in ref["core_hosts"].items() for h in hs}
        mine = dict(zip(self.core_configs.host.astype(int), self.core_configs.n.astype(int)))
        cg_ref = {int(c): int(n) for n, cs in ref["cg_ids"].items() for c in cs}
        cg_mine = self.targets.set_index("unit").n.astype(int).to_dict()
        return dict(
            cores_identical=mine == refh,
            cg_identical=cg_mine == cg_ref,
            fingerprint=S.fingerprint(self.cg, self.cores),
            fingerprint_matches=S.fingerprint(self.cg, self.cores) == ref["fingerprint"],
        )


# ---------------------------------------------------------------------------
# Selection summaries
# ---------------------------------------------------------------------------


def selection_summary(P: Populations) -> dict:
    tg = P.targets
    pr4 = P.prefixes[P.prefixes.n >= 4]
    out = dict(
        caps=P.caps,
        parent_hosts=int(P.pc.host.nunique()) + 1,
        parent_hosts_without_3688=int(P.pc.host.nunique()),
        control_hosts=int(P.pool.host.nunique()),
        hosts_touching_hmcg=int(P.pc.loc[P.pc.touch_hmcg, "host"].nunique()),
        configs_all=int(len(pr4)),
        configs_capped=int(len(P.capped)),
        configs_capped_n46=int((P.capped.n <= 6).sum()),
        hosts_capped=int(P.capped.host.nunique()),
        cg=dict(
            n_groups=int(len(tg)),
            by_n={str(n): int((tg.n == n).sum()) for n in MULTIPLICITIES},
            median_size=float(tg.dm.median()),
            median_dmed=float(tg.dmed.median()),
            min_size=float(tg.dm.min()),
            median_rmax=float(tg.rmax.median()),
            median_Nelig=float(tg.Nelig.median()),
            median_Ntot=float(tg.Ntot.median()),
            median_halo=float(tg.halo.median()),
            below_200=int((tg.dm < 200).sum()),
            isolated=int((tg.n == tg.Ntot).sum()),
            cells=S.cell_table(tg),
        ),
        cores=S.describe_selection(P.core_configs, tg) | dict(cells=S.cell_table(P.core_configs)),
        broad=dict(
            hosts=int(P.broad.host.nunique()),
            median_size=float(P.broad.groupby("unit").dm.first().median()),
            median_Nelig=float(P.broad.groupby("unit").Nelig.first().median()),
        ),
        reference=P.verify_reference(),
    )
    # Sigma and luminosity of the configurations.
    for key, df in [("cg", P.cg), ("cores", P.cores), ("broad", P.broad)]:
        g = df.groupby("unit").first()
        out[key]["median_sigma"] = float(g.sigma.median())
        out[key]["median_logL"] = float(g.logL.median())
    # Host richness support (eligible members of the whole host).
    cgN = tg.Nelig.to_numpy()
    coN = P.core_configs.Nelig.to_numpy()
    out["richness_support"] = dict(
        cg_range=[int(cgN.min()), int(cgN.max())],
        cores_range=[int(coN.min()), int(coN.max())],
        cg_within_core_range=float(np.mean((cgN >= coN.min()) & (cgN <= coN.max()))),
        cores_within_cg_range=float(np.mean((coN >= cgN.min()) & (coN <= cgN.max()))),
        cg_le6=int((cgN <= 6).sum()),
        cores_le6=int((coN <= 6).sum()),
    )
    return out


def selection_rules(P: Populations) -> list[dict]:
    """Largest number of hosts under each rule (Sect. 2 and Appendix B)."""

    rows = []
    tg = P.targets
    pr = P.prefixes
    p4 = pr[pr.n >= 4]
    free = S.QuotaSelector(p4, tg, "N")
    for label, sel, exact in [
        ("N_free_exact", free, True),
        ("N_free_rounded", free, False),
        ("N_capped_exact", S.QuotaSelector(P.capped, tg, "N"), True),
        ("N_capped_rounded", S.QuotaSelector(P.capped, tg, "N"), False),
        ("T_capped", S.QuotaSelector(P.capped, tg, "T"), False),
        ("NT_capped", S.QuotaSelector(P.capped, tg, "NT"), False),
        ("NTX_capped", P.ntx, False),
    ]:
        rows.append(dict(rule=label, hosts=int(sel.maximum(exact))))
    for nmin in (3, 2):
        q = pr[pr.n >= nmin]
        q = q[(q.rmax <= P.caps["rmax"]) & (q.dm <= P.caps["dm"])]
        rows.append(dict(rule=f"T_capped_nmin{nmin}", hosts=int(S.QuotaSelector(q, tg, "T").maximum())))
    disk = P.pool[(P.pool.r > 0) & (P.pool.r <= 200)]
    rows.append(dict(rule="disc_200", hosts=int(disk.host.nunique()), satellites=int(len(disk))))
    return rows


# ---------------------------------------------------------------------------
# Main morphology contrast and the ladder of comparisons
# ---------------------------------------------------------------------------


def alternative_selections(P: Populations) -> dict:
    """The five capped selections of the exploration, each at its maximum."""

    tg = P.targets
    out = {}
    for label, mode, m in [("N179", "N", None), ("N150", "N", "exact"), ("T147", "T", None), ("NT147", "NT", None), ("NTX138", "NTX", None)]:
        sel = P.ntx if mode == "NTX" else S.QuotaSelector(P.capped, tg, mode)
        mm = sel.maximum(exact=(m == "exact"))
        out[label] = sel.select(mm)
    return out


def morphology_ladder(P: Populations, freeze: dict | None, boot: M.CommonBootstrap) -> dict:
    """E-class contrasts at fixed compact groups, from broad cores to tight cores."""

    cg, cores, broad = P.cg, P.cores, P.broad
    cg54 = cg[cg.n == 4]
    rows = {}

    def add(key, a, b, cols=BASE, **kw):
        rows[key] = M.fit(M.panel(a, b), "E", cols, **kw) | dict(key=key)

    add("cg54_broad", cg54, broad)
    add("cg75_broad", cg, broad)
    add("cg75_cores", cg, cores)
    add("cg75_broad_context", cg, broad, BASE + CONTEXT)
    add("cg75_cores_context", cg, cores, BASE + CONTEXT)

    # Same 622 hosts, N drawn with the compact-group proportions, free size.
    rng = np.random.default_rng(SEED)
    nq = S.allocate(np.array([int((P.targets.n == n).sum()) for n in MULTIPLICITIES]), P.pool.host.nunique())
    quotas = dict(zip(MULTIPLICITIES, nq))
    ests = []
    for _ in range(250):
        alloc = S.random_allocation(P.pool, quotas, rng)
        ests.append(M.fit(M.panel(cg, S.members_of(P.pool, alloc)), "E", BASE)["estimate"])
    ests = np.array(ests)
    nfree = dict(
        quotas={str(k): int(v) for k, v in quotas.items()},
        median=float(np.median(ests)),
        p05=float(np.quantile(ests, 0.05)),
        p95=float(np.quantile(ests, 0.95)),
        change_from_broad=float(np.median(ests) - rows["cg75_broad"]["estimate"]),
    )

    hist = {}
    if freeze:
        comp = freeze.get("compactness", {})
        for key in ["full", "window_no_separation", "separate_slopes"]:
            m = comp.get(key, {})
            if m:
                hist[key] = dict(estimate=m["difference"], low=m["low"], high=m["high"])
        hist["window_kpc"] = comp.get("window_kpc")
        hist["centre_kpc"] = comp.get("centre_kpc")

    # Paired differences on common host resamples (CG reference fixed).
    d = {}
    draws = {
        "broad": boot.draws(M.panel(cg, broad)),
        "cores": boot.draws(M.panel(cg, cores)),
        "broad_ctx": boot.draws(M.panel(cg, broad), cols=BASE + CONTEXT),
        "cores_ctx": boot.draws(M.panel(cg, cores), cols=BASE + CONTEXT),
        "cg54_broad": boot.draws(M.panel(cg54, broad)),
        "cg54_cores": boot.draws(M.panel(cg54, cores)),
        "cg4_vs_4": boot.draws(M.panel(cg54, cores[cores.n == 4])),
        "cgplus_vs_plus": boot.draws(M.panel(cg[cg.n > 4], cores[cores.n > 4])),
    }
    for key, x in draws.items():
        d[key] = M.CommonBootstrap.summary(x)
    for key, (a, b) in {
        "broad_to_cores": ("cores", "broad"),
        "broad_to_cores_context": ("cores_ctx", "broad_ctx"),
        "context_inclusion_cores": ("cores_ctx", "cores"),
        "adding_rich_cg_broad": ("broad", "cg54_broad"),
        "adding_rich_cg_cores": ("cores", "cg54_cores"),
        "richer_minus_quartets": ("cgplus_vs_plus", "cg4_vs_4"),
    }.items():
        d[key] = M.CommonBootstrap.summary(draws[a] - draws[b])
    return dict(models=rows, n_free=nfree, historical=hist, bootstrap=d, n_boot=boot.n)


def host_context(P: Populations) -> dict:
    """Composition of the hosts and models with host richness and halo mass."""

    cg, cores = P.cg, P.cores
    out = {}
    for key, cols in [
        ("base", BASE),
        ("halo", BASE + ["halo"]),
        ("richness", BASE + ["logN"]),
        ("context", BASE + CONTEXT),
        ("full", BASE + CONTEXT + ["ld", "n", "lr"]),
        ("total_richness", BASE + ["logNtot"]),
    ]:
        out[key] = M.fit(M.panel(cg, cores), "E", cols)
    groups = {}
    for key, df in [("cg", cg), ("cores", cores), ("broad", P.broad)]:
        g = df.groupby("unit").first()
        groups[key] = dict(
            median_Nelig=float(g.Nelig.median()),
            median_Ntot=float(g.Ntot.median()),
            median_halo=float(g.halo.median()),
            median_sigma=float(g.sigma.median()),
            q25_Nelig=float(g.Nelig.quantile(0.25)),
            q75_Nelig=float(g.Nelig.quantile(0.75)),
        )
    for key, df in [("cg", cg), ("cores", cores)]:
        g = df.groupby("unit").first()
        for n_lab, sub in [("4", g[g.n == 4]), ("5_6", g[g.n > 4])]:
            groups[key][f"median_Nelig_{n_lab}"] = float(sub.Nelig.median())
    return dict(models=out, groups=groups)


def sensitivity(P: Populations, alternatives: dict) -> dict:
    cg, cores = P.cg, P.cores
    u = M.panel(cg, cores)
    out = {}
    # Alternative selections under the caps.
    out["alternatives"] = {}
    for key, v in alternatives.items():
        m = S.members_of(P.pool, v)
        r = M.fit(M.panel(cg, m), "E", BASE)
        r_ctx = M.fit(M.panel(cg, m), "E", BASE + CONTEXT)
        r_q = M.fit(M.panel(cg, m), "Q", BASE + ["E"])
        out["alternatives"][key] = dict(
            hosts=int(len(v)),
            satellites_es=int(r["n_ctrl"]),
            E=r,
            E_context=r_ctx["estimate"],
            Q_given_E=r_q["estimate"],
            median_size=float(v.dm.median()),
            w1=float(S.describe_selection(v, P.targets)["w1"]),
        )
    # 150 random-priority selections with the same crossed quotas.
    rng = np.random.default_rng(SEED)
    ests, ests_ctx, p_int = [], [], []
    m = len(P.core_configs)
    for _ in range(150):
        sel = P.ntx.q.iloc[P.ntx.solve(m, rng.random(len(P.ntx.q)))]
        mm = S.members_of(P.pool, sel)
        uu = M.panel(cg, mm).assign(plus=lambda x: (x.n > 4).astype(float))
        ests.append(M.fit(uu, "E", BASE)["estimate"])
        ests_ctx.append(M.fit(uu, "E", BASE + CONTEXT)["estimate"])
        try:
            p_int.append(M.fit(uu, "E", BASE + ["plus"], slope="plus")["p_interaction"])
        except M.Unestimable:
            p_int.append(np.nan)
    out["random_selections"] = dict(
        n=150,
        median=float(np.median(ests)),
        p05=float(np.quantile(ests, 0.05)),
        p95=float(np.quantile(ests, 0.95)),
        median_context=float(np.median(ests_ctx)),
        median_p_interaction=float(np.nanmedian(p_int)),
    )
    # Weights, crowding, whole groups.
    cells = size_bin(P.targets.dm) * 3 + P.targets.n.to_numpy() - 4
    share_cg = np.bincount(cells, minlength=12) / len(P.targets)
    cc = size_bin(P.core_configs.dm) * 3 + P.core_configs.n.to_numpy() - 4
    share_co = np.bincount(cc, minlength=12) / len(P.core_configs)
    w_host = pd.Series(np.where(share_co[cc] > 0, share_cg[cc] / share_co[cc], 0), index=P.core_configs.host.to_numpy())
    uw = u.assign(weight=np.where(u.cg == 1, 1.0, u.host.map(w_host).fillna(1.0)))
    out["cell_weights"] = M.fit(uw, "E", BASE, weights="weight")
    out["host_weights"] = M.fit(u, "E", BASE, weights="host")
    out["no_close"] = M.fit(u[u.close == 0], "E", BASE)
    out["n_close_removed"] = dict(cg=int(((u.close == 1) & (u.cg == 1)).sum()), ctrl=int(((u.close == 1) & (u.cg == 0)).sum()))
    out["non_split_84"] = M.fit(M.panel(S.non_split_groups(P.pc, P.reg), cores), "E", BASE)
    out["without_whole_groups"] = M.fit(M.panel(cg, P.disjoint), "E", BASE)
    # Multiplicity classes.
    out["quartets"] = M.fit(M.panel(cg[cg.n == 4], cores[cores.n == 4]), "E", BASE)
    out["quartets_context"] = M.fit(M.panel(cg[cg.n == 4], cores[cores.n == 4]), "E", BASE + CONTEXT)
    out["richer"] = M.fit(M.panel(cg[cg.n > 4], cores[cores.n > 4]), "E", BASE)
    out["richer_context"] = M.fit(M.panel(cg[cg.n > 4], cores[cores.n > 4]), "E", BASE + CONTEXT)
    up = u.assign(plus=(u.n > 4).astype(float))
    out["interaction"] = M.fit(up, "E", BASE + ["plus"], slope="plus")
    out["interaction_context"] = M.fit(up, "E", BASE + CONTEXT + ["plus"], slope="plus")
    for y in ["DS", "sersic"]:
        out[f"interaction_{y}"] = M.fit(up, y, BASE + ["plus"], slope="plus")
    # Missing morphology: extreme assignments.
    bounds = {}
    for key, (vc, vt) in {"low": (0.0, 1.0), "high": (1.0, 0.0)}.items():
        x = u[u.mass.notna()].copy()
        miss = x.E.isna()
        x.loc[miss & (x.cg == 1), "E"] = vc
        x.loc[miss & (x.cg == 0), "E"] = vt
        bounds[key] = M.fit(x, "E", BASE)["estimate"]
    out["missing_class_bounds"] = bounds
    # Leave one host out.
    loo = []
    for h in u.host.unique():
        try:
            loo.append(M.fit(u[u.host != h], "E", BASE)["estimate"])
        except M.Unestimable:
            pass
    out["leave_one_host_out"] = dict(min=float(min(loo)), max=float(max(loo)), n=len(loo))
    return out


def radial_models(P: Populations) -> dict:
    """Satellites selected at fixed radius: discs of 200 kpc around the BGG."""

    cols = ["mass", "z", "lum1", "halo", "lr"]
    cg, cores = P.cg, P.cores
    out = {"covariates": "+".join(cols)}
    out["cores"] = M.fit(M.panel(cg, cores), "E", cols)
    tg = P.targets
    q2 = P.prefixes[(P.prefixes.rmax <= P.caps["rmax"]) & (P.prefixes.dm <= P.caps["dm"])]
    sel = S.QuotaSelector(q2, tg, "T")
    v = sel.select(sel.maximum())
    out["size_only_nmin2"] = M.fit(M.panel(cg, S.members_of(P.pool, v)), "E", cols) | dict(hosts=int(len(v)))
    for R in (150, 200, 250):
        a = cg[cg.r <= R]
        b = P.pool[P.pool.r <= R].copy()
        b["unit"] = b.host
        b = configuration_frame(b)
        r = M.fit(M.panel(a, b), "E", cols)
        r.update(sat_cg=int(((a.sat == 1)).sum()), sat_ctrl=int((b.sat == 1).sum()))
        out[f"disc_{R}"] = r
    return out


# ---------------------------------------------------------------------------
# Galaxy properties
# ---------------------------------------------------------------------------

PROPERTY_MODELS = [
    # key, outcome, extra covariates, populations
    ("E", "E", [], ("sat", "BGG", "all")),
    ("DS", "DS", [], ("sat", "BGG", "all")),
    ("sersic", "sersic", [], ("sat", "BGG", "all")),
    ("Q", "Q", [], ("sat", "BGG", "all")),
    ("Q_E", "Q", ["E"], ("sat", "BGG", "all")),
    ("ha_E_ap", "ha", ["E", "ap"], ("sat", "BGG", "all")),
    ("agn", "agn", [], ("sat", "all")),
    ("lssfr", "lssfr", [], ("sat", "BGG", "all")),
    ("dn4000", "dn4000", [], ("sat", "BGG", "all")),
    ("sim", "sim", ["m2"], ("sat", "BGG", "all")),
    ("petro", "petro", ["m2"], ("sat", "BGG", "all")),
    ("conc", "conc", ["m2"], ("sat", "all")),
]


def historical_samples(pc) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 62 CG4 and 703 Control4C quartets of the first Paper II draft."""

    sample = pd.read_pickle(DATA / "processed_sample.pkl")
    out = []
    for name in ["CG4", "Control4C"]:
        a = sample[name + "_Gals"][["objid", "Group"]].rename(columns={"Group": "unit"})
        a = a.merge(pc, on="objid", how="inner", validate="1:1")
        out.append(configuration_frame(a))
    return tuple(out)


def property_battery(P: Populations, historical) -> dict:
    rows = []
    comparisons = {"cores": (P.cg, P.cores), "broad": (P.cg, P.broad)}
    if historical is not None:
        comparisons["historical"] = historical
    for comp, (a, b) in comparisons.items():
        for key, y, extra, pops in PROPERTY_MODELS:
            for pop in pops:
                cols = BASE + extra
                try:
                    r = M.fit(M.panel(a, b, pop), y, cols, min_arm=15)
                    r.update(comparison=comp, key=key, pop=pop, status="ok")
                except (M.Unestimable, np.linalg.LinAlgError) as err:
                    r = dict(comparison=comp, key=key, pop=pop, status=f"unestimable: {err}")
                rows.append(r)
    tab = pd.DataFrame(rows)
    # Benjamini-Hochberg family: every secondary contrast against the cores
    # (all outcomes except the satellite E class, all three populations).
    fam = (tab.comparison == "cores") & (tab.status == "ok") & ~((tab.key == "E") & (tab["pop"] == "sat"))
    tab.loc[fam, "q_bh"] = multipletests(tab.loc[fam, "p"], method="fdr_bh")[1]
    return dict(
        rows=tab.replace({np.nan: None}).to_dict("records"),
        bh=dict(n_tests=int(fam.sum()), min_q=float(tab.loc[fam, "q_bh"].min()), n_below_005=int((tab.loc[fam, "q_bh"] < 0.05).sum())),
    )


def coverage(P: Populations) -> dict:
    out = {}
    for key, df in [("cg", P.cg), ("cores", P.cores), ("broad", P.broad), ("rg", P.rg)]:
        sat = df[df.sat == 1]
        mass = sat[sat.mass.notna()]
        bgg = df[df.sat == 0]
        out[key] = dict(
            satellites=satellite_counts(df),
            bgg=dict(n=int(len(bgg)), with_es=int(bgg.dropna(subset=["mass", "E"]).shape[0]), n_E=int(bgg.dropna(subset=["mass", "E"]).E.sum())),
            measured={c: int(mass[c].notna().sum()) for c in ["E", "DS", "sersic", "Q", "ha", "sim", "petro", "agn", "dn4000"]},
            galaxies=int(len(df)),
        )
    return out


# ---------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------


def _arms(a, b, c, d):
    parts = []
    for i, w in enumerate([a, b, c, d]):
        v = w[w.sat == 1].copy()
        v["arm"] = i
        parts.append(v)
    u = pd.concat(parts, ignore_index=True)
    assert u.groupby("host").arm.nunique().max() == 1 and u.objid.is_unique
    return u


def isolation(P: Populations) -> dict:
    cg, rg, disj = P.cg, P.rg, P.disjoint
    u = _arms(P.cg_iso, P.cg_other, rg, disj)
    table = {}
    for i, (key, df) in enumerate(zip(M.ARMS, [P.cg_iso, P.cg_other, rg, disj])):
        g = df.groupby("unit").first()
        sat = df[(df.sat == 1)].dropna(subset=["mass", "E"])
        table[key] = dict(
            hosts=int(g.host.nunique()),
            by_n={str(n): int((g.n == n).sum()) for n in MULTIPLICITIES},
            satellites=int((df.sat == 1).sum()),
            n_es=int(len(sat)),
            n_E=int(sat.E.sum()),
            frac_E=float(sat.E.mean()),
            median_size=float(g.dm.median()),
            min_size=float(g.dm.min()),
            max_size=float(g.dm.max()),
            median_halo=float(g.halo.median()),
            median_Nelig=float(g.Nelig.median()),
        )
    out = dict(table=table)
    out["raw"] = M.four_arm_bootstrap(u, "E")
    out["adjusted"] = {
        "mass_z": M.four_arm_adjusted(u, ["mass", "z"], "E"),
        "base": M.four_arm_adjusted(u, BASE, "E"),
        "mass_z_halo": M.four_arm_adjusted(u, ["mass", "z", "halo"], "E"),
    }
    out["other_outcomes"] = {y: M.four_arm_bootstrap(u, y)["satellites"] for y in ["DS", "Q", "sersic"]}
    out["other_outcomes_adjusted"] = {y: M.four_arm_adjusted(u, ["mass", "z"], y)["contrasts"]["interaction"] for y in ["DS", "Q", "sersic"]}

    # Multiplicity mix: reweight whole ordinary groups to the 6/2/1 mix of the isolated CGs.
    iso_mix = P.cg_iso.groupby("unit").n.first().value_counts()
    rgs = rg[(rg.sat == 1)].dropna(subset=["mass", "E"])
    gmix = rg.groupby("unit").n.first().value_counts()
    w = rgs.n.map(lambda n: iso_mix.get(n, 0) / len(P.cg_iso.unit.unique()) / (gmix[n] / gmix.sum()))
    out["rg_reweighted_frac_E"] = float(np.average(rgs.E, weights=w))
    lo, hi = table["cg_whole"]["min_size"], table["cg_whole"]["max_size"]
    gsz = rg.groupby("unit").dm.first()
    out["size_support"] = dict(cg_iso_range=[lo, hi], rg_in_range=int(gsz.between(lo, hi).sum()), rg_below_200=int((gsz < 200).sum()), rg4_below_200=int(((gsz < 200) & (rg.groupby("unit").n.first() == 4)).sum()))

    # Pairs: each whole ordinary group with a configuration of the same N
    # in another, non-whole host (|log size difference| <= 0.08 dex).
    pr = P.prefixes[(P.prefixes.n >= 4) & (P.prefixes.n <= 6)]
    partial = pr[~pr.host.isin(rg.host) & (pr.n < pr.Ntot)]
    whole = rg.groupby("unit").agg(host=("host", "first"), n=("n", "first"), dm=("dm", "first")).reset_index(drop=True)
    pairs = S.pair_configurations(whole, partial, 0.08)
    right = S.members_of(P.pool, pairs.rename(columns={"partial": "host"})[["host", "n"]])
    res, _ = M.paired_fraction_difference(rg, right, pairs)
    res["median_size_whole"] = float(pairs.dm_whole.median())
    res["median_size_partial"] = float(pairs.dm_partial.median())
    res["adjusted_mass_z"] = M.fit(M.panel(rg[rg.host.isin(pairs.whole)], right), "E", ["mass", "z"])
    out["rg_pairs"] = res
    cgw = P.cg_iso.groupby("unit").agg(host=("host", "first"), n=("n", "first"), dm=("dm", "first")).reset_index(drop=True)
    cgo = P.cg_other.groupby("unit").agg(host=("host", "first"), n=("n", "first"), dm=("dm", "first")).reset_index(drop=True)
    cpairs = S.pair_configurations(cgw, cgo, 0.08)
    res_cg, _ = M.paired_fraction_difference(P.cg_iso, P.cg_other, cpairs)
    out["cg_pairs"] = res_cg

    # Fixed-radius discs (200 kpc), with and without fainter extra members.
    cols = ["mass", "z", "lr", "lum1", "halo"]
    b = P.pool[P.pool.r <= 200].copy()
    b["unit"] = b.host
    b = configuration_frame(b)
    a = cg[cg.r <= 200]
    ud = _arms(a[a.iso], a[~a.iso], b[b.host.isin(rg.host)], b[~b.host.isin(rg.host)])
    out["disc_200"] = dict(raw=M.four_arm_bootstrap(ud, "E")["satellites"]["contrasts"]["interaction"], adjusted=M.four_arm_adjusted(ud, cols, "E")["contrasts"]["interaction"], n_iso=int(ud[ud.arm == 0].dropna(subset=["mass", "E"]).shape[0]))
    # Whole if every eligible member of the host belongs to the configuration.
    iso3 = a.n.eq(a.Nelig)
    rg3 = P.pool[P.pool.Nelig.between(4, 6)].host.unique()
    ud3 = _arms(a[iso3], a[~iso3], b[b.host.isin(rg3)], b[~b.host.isin(rg3)])
    out["disc_200_fainter_allowed"] = dict(
        n_cg_whole=int(cg.groupby("unit").apply(lambda x: x.n.iloc[0] == x.Nelig.iloc[0], include_groups=False).sum()),
        adjusted=M.four_arm_adjusted(ud3, cols, "E")["contrasts"]["interaction"],
    )
    return out


def within_host(P: Populations) -> dict:
    """Conditional logit of E on CG membership within the non-isolated hosts."""

    from statsmodels.discrete.conditional_models import ConditionalLogit

    hosts = P.cg_other.host.unique()
    m = P.pc[P.pc.host.isin(hosts)].copy()
    m["member"] = m.objid.isin(P.cg.objid).astype(float)
    out = {}
    # Projected distance to the host BGG in kpc, as in the first Paper II draft.
    for key, cols in [("mass_rank", ["mass", "rank_M"]), ("mass_rank_radius", ["mass", "rank_M", "r"])]:
        w = m.dropna(subset=["E", *cols])
        keep = w.groupby("host").E.transform("nunique") > 1
        w = w[keep]
        X = w[["member", *cols]].astype(float).copy()
        for c in cols:
            X[c] = (X[c] - X[c].mean()) / X[c].std(ddof=0)
        res = ConditionalLogit(w.E.to_numpy(float), X.to_numpy(), groups=w.host.to_numpy()).fit(method="bfgs", disp=False, maxiter=500)
        b, se = res.params[0], res.bse[0]
        out[key] = dict(odds_ratio=float(np.exp(b)), low=float(np.exp(b - M.Z95 * se)), high=float(np.exp(b + M.Z95 * se)), p=float(res.pvalues[0]), n=int(len(w)), hosts=int(w.host.nunique()))
    # Radial overlap between members and non-members among classified eligible satellites.
    sat = m[(m.rank_M > 1) & m.eligible & m.E.notna() & m.mass.notna()]
    overlap = 0
    for _, q in sat.groupby("host"):
        a, b = q[q.member == 1].r, q[q.member == 0].r
        if len(a) and len(b) and a.max() >= b.min():
            overlap += 1
    out["hosts_with_radial_overlap"] = overlap
    out["hosts"] = int(len(hosts))
    return out


def internal_trends(P: Populations) -> dict:
    """E against group size and individual distance inside the compact groups."""

    v = P.cg[(P.cg.sat == 1)].dropna(subset=["mass", "E"]).copy()
    out = {}
    for key in ["ld", "lR"]:
        w = v.dropna(subset=[key])
        X = np.column_stack([np.ones(len(w)), *[(w[c] - w[c].mean()) / w[c].std(ddof=0) for c in ["mass", "z", key]]])
        b = M.glm(X, w.E.to_numpy(float), np.ones(len(w)))
        cov = M.robust_cov(X, w.E.to_numpy(float), np.ones(len(w)), b, w.host.to_numpy(), True)
        se = np.sqrt(cov[-1, -1])
        from scipy.stats import norm

        out[key] = dict(odds_ratio_per_sd=float(np.exp(b[-1])), low=float(np.exp(b[-1] - M.Z95 * se)), high=float(np.exp(b[-1] + M.Z95 * se)), p=float(2 * norm.sf(abs(b[-1] / se))), n=int(len(w)))
    small = {}
    for key, df in [("cg", P.cg), ("cores", P.cores)]:
        s = df[(df.sat == 1) & (df.dm < 100)].dropna(subset=["mass", "E"])
        small[key] = dict(n=int(len(s)), n_E=int(s.E.sum()), hosts=int(s.host.nunique()))
    out["below_100kpc"] = small
    return out


def bgg_contrasts(P: Populations) -> dict:
    out = {}
    for y, extra in [("E", []), ("Q", ["E"]), ("ha", ["E", "ap"]), ("sim", ["m2"])]:
        try:
            out[y] = M.fit(M.panel(P.cg, P.cores, "BGG"), y, BASE + extra, min_arm=15)
        except (M.Unestimable, np.linalg.LinAlgError) as err:
            out[y] = dict(status=str(err))
    return out
