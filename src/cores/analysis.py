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

from . import hickson as H
from . import models as M
from . import selection as S
from .common import BASE, CLOSE_ARCSEC, CONTEXT, DATA, MULTIPLICITIES, SEED, configuration_frame, hmcg_members, hmcg_table, size_bin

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
        # Isolation populations.  Adopted definition ("elig"): a configuration is
        # whole when its host has no other eligible member; whole ordinary groups
        # are the pool groups with four to six eligible members.  The stricter
        # definition ("tot") also forbids fainter members, whose detection
        # depends on distance in the flux-limited SDSS.
        self.wholeness = {}
        for key, flag, rg_mask in [
            ("elig", "iso", self.pool.Nelig.between(4, 6)),
            ("tot", "iso_tot", self.pool.Ntot.between(4, 6) & self.pool.Ntot.eq(self.pool.Nelig)),
        ]:
            whole = self.pool[rg_mask].copy()
            whole["unit"] = whole.host
            rg = configuration_frame(whole)
            self.wholeness[key] = dict(
                cg_whole=self.cg[self.cg[flag]],
                cg_other=self.cg[~self.cg[flag]],
                rg=rg,
                disjoint=self.cores[~self.cores.host.isin(rg.host)],
            )
        w = self.wholeness["elig"]
        self.cg_iso, self.cg_other, self.rg, self.disjoint = w["cg_whole"], w["cg_other"], w["rg"], w["disjoint"]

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
        median_Nelig_capped=float(P.capped.drop_duplicates("host").Nelig.median()),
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
            whole_elig=int((tg.n == tg.Nelig).sum()),
            whole_tot=int((tg.n == tg.Ntot).sum()),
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
    # What the Lim halo mass measures: correlations over the parent hosts.
    h = P.pc.groupby("host").agg(halo=("halo", "first"), MB=("M_BGG", "first"), logN=("logN", "first"), logLhost=("logLhost", "first"))
    out["halo_proxy"] = dict(
        hosts=int(len(h)),
        corr_M_BGG=float(h.halo.corr(h.MB)),
        corr_logN=float(h.halo.corr(h.logN)),
        corr_logLhost=float(h.halo.corr(h.logLhost)),
    )
    for key, df in [("cg", P.cg), ("cores", P.cores)]:
        g = df.groupby("unit").first()
        out["halo_proxy"][key] = dict(median_M_BGG=float(g.M_BGG.median()), median_logLhost=float(g.logLhost.median()))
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
    # Keep exactly the final hosts, taking the BGG and three neighbours
    # before allowing the fourth and fifth satellites of the selected cores.
    same_hosts = broad[broad.host.isin(cores.host)]
    add("cg75_same_hosts_4", cg, same_hosts)
    add("cg75_same_hosts_4_context", cg, same_hosts, BASE + CONTEXT)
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
        "same_hosts_4": boot.draws(M.panel(cg, same_hosts)),
        "cores": boot.draws(M.panel(cg, cores)),
        "broad_ctx": boot.draws(M.panel(cg, broad), cols=BASE + CONTEXT),
        "cores_ctx": boot.draws(M.panel(cg, cores), cols=BASE + CONTEXT),
        "cg54_broad": boot.draws(M.panel(cg54, broad)),
        "cg54_cores": boot.draws(M.panel(cg54, cores)),
    }
    for key, x in draws.items():
        d[key] = M.CommonBootstrap.summary(x)
    for key, (a, b) in {
        "broad_to_cores": ("cores", "broad"),
        "broad_to_same_hosts_4": ("same_hosts_4", "broad"),
        "same_hosts_4_to_cores": ("cores", "same_hosts_4"),
        "broad_to_cores_context": ("cores_ctx", "broad_ctx"),
        "context_inclusion_cores": ("cores_ctx", "cores"),
        "adding_rich_cg_broad": ("broad", "cg54_broad"),
        "adding_rich_cg_cores": ("cores", "cg54_cores"),
    }.items():
        d[key] = M.CommonBootstrap.summary(draws[a] - draws[b])
    return dict(models=rows, n_free=nfree, historical=hist, bootstrap=d, n_boot=boot.n)


def multiplicity(P: Populations, boot: M.CommonBootstrap) -> dict:
    """E-class contrast by multiplicity, with the cores matched separately.

    A host can contribute to both class-specific comparisons. Use the same
    bootstrap weight for it in each model.
    """

    cg, pool, tg = P.cg, P.pool, P.targets
    out = dict(n_boot=boot.n)
    draws = {}
    hosts = {}
    for key, ns, mode in [
        ("quartets", (4,), "T"),
        ("richer", (5, 6), "NT"),
    ]:
        sel = S.QuotaSelector(P.capped[P.capped.n.isin(ns)], tg[tg.n.isin(ns)], mode).select()
        hosts[key] = set(sel.host)
        a, b = cg[cg.n.isin(ns)], S.members_of(pool, sel)
        u = M.panel(a, b)
        out[key] = dict(
            selection=S.describe_selection(sel, tg[tg.n.isin(ns)]) | dict(cells=S.cell_table(sel)),
            cg=int(a.unit.nunique()),
            E=M.fit(u, "E", BASE),
            E_context=M.fit(u, "E", BASE + CONTEXT),
            DS=M.try_fit(u, "DS", BASE),
            sersic=M.try_fit(u, "sersic", BASE),
        )
        draws[key] = (boot.draws(u), boot.draws(u, cols=BASE + CONTEXT))
    out["richer"]["shared_hosts"] = len(hosts["richer"] & hosts["quartets"])
    for i, suffix in enumerate(("", "_context")):
        out["richer_minus_quartets" + suffix] = boot.summary(draws["richer"][i] - draws["quartets"][i])

    # For comparison, split the original selection after assigning hosts.
    cores = P.cores
    up = M.panel(cg, cores).assign(plus=lambda x: (x.n > 4).astype(float))
    fours, richer = up[up.n == 4], up[up.n > 4]
    out["split_138"] = dict(
        quartets=M.fit(fours, "E", BASE),
        richer=M.fit(richer, "E", BASE),
        richer_minus_quartets=boot.summary(boot.draws(richer) - boot.draws(fours)),
        p_interaction=M.fit(up, "E", BASE + ["plus"], slope="plus")["p_interaction"],
    )
    # Host composition: the quartet core (BGG + 3 nearest) of the hosts that
    # the matched selection assigned to N = 4 or to N >= 5.
    comp = {}
    cfg = P.core_configs
    for key, hosts in [("assigned_4", cfg[cfg.n == 4].host), ("assigned_5_6", cfg[cfg.n > 4].host)]:
        q = S.members_of(pool, pd.DataFrame({"host": hosts.to_numpy(), "n": 4}))
        s = q[(q.sat == 1)].dropna(subset=["mass", "E"])
        comp[key] = dict(hosts=int(len(hosts)), n_E=int(s.E.sum()), n_es=int(len(s)), frac_E=float(s.E.mean()), median_Nelig=float(q.groupby("unit").Nelig.first().median()))
    out["split_138"]["host_quartets"] = comp
    return out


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
        # Summed luminosity of the eligible host members instead of halo mass.
        ("host_luminosity", BASE + ["logLhost"]),
        ("richness_host_luminosity", BASE + ["logN", "logLhost"]),
    ]:
        out[key] = M.fit(M.panel(cg, cores), "E", cols)
    groups = {}
    for key, df in [("cg", cg), ("cores", cores), ("broad", P.broad)]:
        g = df.groupby("unit").first()
        groups[key] = dict(
            median_Nelig=float(g.Nelig.median()),
            median_Ntot=float(g.Ntot.median()),
            median_halo=float(g.halo.median()),
            median_logLhost=float(g.logLhost.median()),
            median_sigma=float(g.sigma.median()),
            q25_Nelig=float(g.Nelig.quantile(0.25)),
            q75_Nelig=float(g.Nelig.quantile(0.75)),
        )
    for key, df in [("cg", cg), ("cores", cores)]:
        g = df.groupby("unit").first()
        for n_lab, sub in [("4", g[g.n == 4]), ("5_6", g[g.n > 4])]:
            groups[key][f"median_Nelig_{n_lab}"] = float(sub.Nelig.median())
    dispersion = {}
    for key, cols in [("base", BASE), ("richness", BASE + ["logN"])]:
        d = M.Design(M.panel(cg, cores), "E", cols)
        b = M.glm(d.X, d.yv, d.w, d.binary)
        cov = M.robust_cov(d.X, d.yv, d.w, b, d.hosts, d.binary)
        i = 2 + d.cols.index("sigma")
        dispersion[key] = dict(beta=b[i], se=np.sqrt(cov[i, i]))
    return dict(models=out, groups=groups, dispersion=dispersion)


def measured_pairs(left, right, pairs):
    """Keep both hosts only if each has a satellite with mass and GZ1 class.

    Matching precedes this restriction. Never reassign an incomplete pair
    based on the availability or value of the outcome.
    """
    keep = pairs.whole.isin(M.measured(left).host) & pairs.partial.isin(M.measured(right).host)
    complete = pairs.loc[keep].copy()
    return left[left.host.isin(complete.whole)], right[right.host.isin(complete.partial)], complete


def richness_pairs(P: Populations, tolerance: int) -> dict:
    """Match CGs to capped configurations, using each ordinary host once."""
    pairs = S.pair_configurations(P.targets, P.capped, caliper=0.08, extras={"Nelig": tolerance})
    configs = pairs.rename(columns={"partial": "host"})[["host", "n"]]
    comparison = S.members_of(P.pool, configs)
    a, b, complete = measured_pairs(P.cg, comparison, pairs)
    u = M.panel(a, b)
    # Keep the same subset of CGs to compare modelling and direct matching.
    original = M.panel(a, P.cores)
    cg_meta = P.targets.set_index("host").loc[complete.whole]
    co_meta = P.capped.set_index(["host", "n"]).loc[list(zip(complete.partial, complete.n))].reset_index()
    cg_n, cg_nelig = cg_meta.n.to_numpy(), cg_meta.Nelig.to_numpy()
    co_n, co_nelig = co_meta.n.to_numpy(), co_meta.Nelig.to_numpy()
    return dict(
        tolerance=tolerance, matched=len(pairs), pairs=len(complete),
        whole_cg=int(a.loc[a.iso, "host"].nunique()),
        core_richer=int((co_nelig > cg_nelig).sum()),
        cg_richer=int((co_nelig < cg_nelig).sum()),
        whole_cg_to_embedded_core=int(((cg_n == cg_nelig) & (co_n < co_nelig)).sum()),
        median_size_cg=float(complete.dm_whole.median()),
        median_size_core=float(complete.dm_partial.median()),
        E=M.fit(u, "E", BASE), E_context=M.fit(u, "E", BASE + CONTEXT),
        original_E=M.fit(original, "E", BASE),
        original_E_context=M.fit(original, "E", BASE + CONTEXT),
        mass_split=activity_split(u),
        host_pairs=complete[["whole", "partial", "n"]].rename(columns={"whole": "cg_host", "partial": "core_host"}),
    )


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
    ests, ests_ctx, activity = [], [], []
    m = len(P.core_configs)
    for _ in range(150):
        sel = P.ntx.q.iloc[P.ntx.solve(m, rng.random(len(P.ntx.q)))]
        uu = M.panel(cg, S.members_of(P.pool, sel))
        ests.append(M.fit(uu, "E", BASE)["estimate"])
        ests_ctx.append(M.fit(uu, "E", BASE + CONTEXT)["estimate"])
        activity.append(activity_split(uu))
    out["random_selections"] = dict(
        n=150,
        median=float(np.median(ests)),
        p05=float(np.quantile(ests, 0.05)),
        p95=float(np.quantile(ests, 0.95)),
        median_context=float(np.median(ests_ctx)),
        activity={key: dict(
            reversal=sum(r[key]["low"] > 0 > r[key]["high"] for r in activity),
            **{part: np.quantile([r[key][part] for r in activity], [.05, .5, .95]).tolist()
               for part in ("low", "high")},
        ) for key in activity[0]},
    )
    # Cores restricted to hosts no richer than a cap, same NTX rule: 8 is the
    # upper quartile of the CG host richness, 12 about its 90th percentile.
    out["richness_capped"] = {}
    for cap in (8, 12):
        sel = S.QuotaSelector(P.capped[P.capped.Nelig <= cap], P.targets, "NTX").select()
        uu = M.panel(cg, S.members_of(P.pool, sel))
        out["richness_capped"][str(cap)] = dict(
            cap=cap,
            cg_above=int((P.targets.Nelig > cap).sum()),
            hosts=int(len(sel)),
            median_Nelig=float(sel.Nelig.median()),
            median_size=float(sel.dm.median()),
            E=M.fit(uu, "E", BASE),
            E_context=M.fit(uu, "E", BASE + CONTEXT),
        )
    out["cg_Nelig_quantiles"] = {str(q): float(P.targets.Nelig.quantile(q)) for q in (0.5, 0.75, 0.9)}
    out["richness_pairs"] = {str(tol): richness_pairs(P, tol) for tol in (0, 1)}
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
    # Missing morphology: who the unclassified satellites are, then the
    # adjusted contrast under extreme assignments.
    out["missing_class"] = {}
    for key, df in [("cg", cg), ("cores", cores)]:
        s = df[(df.sat == 1) & df.mass.notna()]
        miss = s[s.E.isna()]
        out["missing_class"][key] = dict(
            n=int(len(miss)),
            of=int(len(s)),
            frac=float(len(miss) / len(s)),
            n_Q=int(miss.Q.notna().sum()),
            frac_Q=float(miss.Q.mean()),
            n_DS=int(miss.DS.notna().sum()),
            frac_DS=float(miss.DS.mean()),
            n_DS_known=int(s.loc[s.E.notna(), "DS"].count()),
            frac_DS_known=float(s.loc[s.E.notna(), "DS"].mean()),
        )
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
    ("ell", "ell", [], ("sat", "BGG", "all")),
    ("s0", "s0", [], ("sat", "BGG", "all")),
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
            bgg=dict(
                n=int(len(bgg)),
                with_es=int(bgg.dropna(subset=["mass", "E"]).shape[0]),
                n_E=int(bgg.dropna(subset=["mass", "E"]).E.sum()),
                measured={c: int(bgg.loc[bgg.mass.notna(), c].count()) for c in ("E", "Q", "sim")},
            ),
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


def _arm_table(arms) -> dict:
    table = {}
    for key, df in zip(M.ARMS, arms):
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
            median_z=float(g.z.median()),
        )
    return table


def _isolation_pairs(left, right, pairs):
    a, b, complete = measured_pairs(left, right, pairs)
    res, _ = M.paired_fraction_difference(a, b, complete)
    res.update(
        matched=len(pairs),
        median_size_whole=float(complete.dm_whole.median()),
        median_size_partial=float(complete.dm_partial.median()),
        adjusted_mass_z=M.fit(M.panel(a, b), "E", ["mass", "z"]),
    )
    return a, b, res


def isolation(P: Populations) -> dict:
    """Whole groups against embedded configurations, compact and ordinary.

    The adopted definition counts eligible members only (``P.wholeness['elig']``);
    the stricter one (no other member at all) is reported as a sensitivity test.
    """

    W = P.wholeness["elig"]
    arms = [W["cg_whole"], W["cg_other"], W["rg"], W["disjoint"]]
    cg, rg = P.cg, W["rg"]
    u = _arms(*arms)
    table = _arm_table(arms)
    out = dict(definition="no other eligible member", table=table)
    out["raw"] = M.four_arm_bootstrap(u, "E")
    out["adjusted"] = {
        "mass_z": M.four_arm_adjusted(u, ["mass", "z"], "E"),
        "base": M.four_arm_adjusted(u, BASE, "E"),
        "mass_z_halo": M.four_arm_adjusted(u, ["mass", "z", "halo"], "E"),
    }
    out["other_outcomes"] = {y: M.four_arm_bootstrap(u, y)["satellites"] for y in ["DS", "Q", "sersic"]}
    out["other_outcomes_adjusted"] = {y: M.four_arm_adjusted(u, ["mass", "z"], y)["contrasts"]["interaction"] for y in ["DS", "Q", "sersic"]}

    # Stricter definition: no other member of any luminosity in the host.
    T = P.wholeness["tot"]
    arms_t = [T["cg_whole"], T["cg_other"], T["rg"], T["disjoint"]]
    ut = _arms(*arms_t)
    out["strict"] = dict(
        definition="no other member",
        table=_arm_table(arms_t),
        raw=M.four_arm_bootstrap(ut, "E")["satellites"]["contrasts"],
        adjusted=M.four_arm_adjusted(ut, ["mass", "z"], "E")["contrasts"],
    )
    # The three regimes of compact groups and the two of whole ordinary groups.
    regimes = {}
    cgu = cg.groupby("unit").first()
    for key, mask in [
        ("cg_no_other_member", cgu.n.eq(cgu.Ntot)),
        ("cg_fainter_members_only", cgu.n.eq(cgu.Nelig) & cgu.n.lt(cgu.Ntot)),
        ("cg_other_eligible_members", cgu.n.lt(cgu.Nelig)),
    ]:
        units = cgu.index[mask]
        s = cg[cg.unit.isin(units) & (cg.sat == 1)].dropna(subset=["mass", "E"])
        regimes[key] = dict(groups=int(mask.sum()), n_E=int(s.E.sum()), n_es=int(len(s)), frac_E=float(s.E.mean()), median_z=float(cgu.z[mask].median()), median_halo=float(cgu.halo[mask].median()))
    rgu = rg.groupby("unit").first()
    for key, mask in [("rg_no_other_member", rgu.Ntot.eq(rgu.Nelig)), ("rg_fainter_members", rgu.Ntot.gt(rgu.Nelig))]:
        units = rgu.index[mask]
        s = rg[rg.unit.isin(units) & (rg.sat == 1)].dropna(subset=["mass", "E"])
        regimes[key] = dict(groups=int(mask.sum()), n_E=int(s.E.sum()), n_es=int(len(s)), frac_E=float(s.E.mean()), median_z=float(rgu.z[mask].median()), median_halo=float(rgu.halo[mask].median()))
    out["regimes"] = regimes

    # Multiplicity mix: reweight whole ordinary groups to the mix of the whole CGs.
    cg_iso = W["cg_whole"]
    iso_mix = cg_iso.groupby("unit").n.first().value_counts()
    rgs = rg[(rg.sat == 1)].dropna(subset=["mass", "E"])
    gmix = rg.groupby("unit").n.first().value_counts()
    w = rgs.n.map(lambda n: iso_mix.get(n, 0) / cg_iso.unit.nunique() / (gmix[n] / gmix.sum()))
    out["rg_reweighted_frac_E"] = float(np.average(rgs.E, weights=w))
    lo, hi = table["cg_whole"]["min_size"], table["cg_whole"]["max_size"]
    gsz = rg.groupby("unit").dm.first()
    out["size_support"] = dict(cg_iso_range=[lo, hi], rg_in_range=int(gsz.between(lo, hi).sum()), rg_below_200=int((gsz < 200).sum()), rg4_below_200=int(((gsz < 200) & (rg.groupby("unit").n.first() == 4)).sum()))

    # Match as many whole groups as possible, without replacement.
    pr = P.prefixes[(P.prefixes.n >= 4) & (P.prefixes.n <= 6)]
    partial = pr[~pr.host.isin(rg.host) & (pr.n < pr.Nelig)]
    whole = rg.groupby("unit").agg(host=("host", "first"), n=("n", "first"), dm=("dm", "first")).reset_index(drop=True)
    pairs = S.pair_configurations(whole, partial, 0.08)
    right = S.members_of(P.pool, pairs.rename(columns={"partial": "host"})[["host", "n"]])
    ordinary, embedded, out["rg_pairs"] = _isolation_pairs(rg, right, pairs)
    out["rg_pairs"]["candidate_hosts"] = int(partial.host.nunique())
    cgw = cg_iso.groupby("unit").agg(host=("host", "first"), n=("n", "first"), dm=("dm", "first")).reset_index(drop=True)
    cgo = W["cg_other"].groupby("unit").agg(host=("host", "first"), n=("n", "first"), dm=("dm", "first")).reset_index(drop=True)
    cpairs = S.pair_configurations(cgw, cgo, 0.08)
    compact, other, out["cg_pairs"] = _isolation_pairs(cg_iso, W["cg_other"], cpairs)
    out["paired_adjusted"] = M.four_arm_adjusted(_arms(compact, other, ordinary, embedded), ["mass", "z"])

    # Fixed-radius discs (200 kpc) under both definitions.
    cols = ["mass", "z", "lr", "lum1", "halo"]
    b = P.pool[P.pool.r <= 200].copy()
    b["unit"] = b.host
    b = configuration_frame(b)
    a = cg[cg.r <= 200]
    for key, flag, defn in [("disc_200", "iso", W), ("disc_200_strict", "iso_tot", T)]:
        hosts = defn["rg"].host.unique()
        ud = _arms(a[a[flag]], a[~a[flag]], b[b.host.isin(hosts)], b[~b.host.isin(hosts)])
        out[key] = dict(
            raw=M.four_arm_bootstrap(ud, "E")["satellites"]["contrasts"]["interaction"],
            adjusted=M.four_arm_adjusted(ud, cols, "E")["contrasts"]["interaction"],
            n_iso=int(ud[ud.arm == 0].dropna(subset=["mass", "E"]).shape[0]),
        )
    return out


def radial_overlap(a, b):
    """Do the closed intervals spanned by two sets of measured radii intersect?"""
    return bool(len(a) and len(b) and max(min(a), min(b)) <= min(max(a), max(b)))


def within_host(P: Populations) -> dict:
    """Conditional logit of E on CG membership among the eligible satellites of
    the hosts of embedded CGs (BGGs and fainter members excluded)."""

    from statsmodels.discrete.conditional_models import ConditionalLogit

    hosts = P.cg_other.host.unique()
    m = P.pc[P.pc.host.isin(hosts) & P.pc.eligible & (P.pc.rank_M > 1)].copy()
    m["member"] = m.objid.isin(P.cg.objid).astype(float)
    m["logr"] = np.log10(m.r)
    out = {}
    for key, cols in [("mass_rank", ["mass", "rank_M"]), ("mass_rank_logr", ["mass", "rank_M", "logr"]), ("mass_rank_r", ["mass", "rank_M", "r"])]:
        w = m.dropna(subset=["E", *cols])
        w = w[w.groupby("host").E.transform("nunique") > 1]
        X = w[["member", *cols]].astype(float).copy()
        for c in cols:
            X[c] = (X[c] - X[c].mean()) / X[c].std(ddof=0)
        res = ConditionalLogit(w.E.to_numpy(float), X.to_numpy(), groups=w.host.to_numpy()).fit(method="bfgs", disp=False, maxiter=500)
        b, se = res.params[0], res.bse[0]
        out[key] = dict(odds_ratio=float(np.exp(b)), low=float(np.exp(b - M.Z95 * se)), high=float(np.exp(b + M.Z95 * se)), p=float(res.pvalues[0]), n=int(len(w)), members=int(w.member.sum()), hosts=int(w.host.nunique()))
    # Distinguish hosts with both membership states from those with both
    # morphological classes. Only the latter inform the conditional fit.
    # Count satellites classified in both Q and E, as in the paper.
    sat = m.dropna(subset=["Q", "E", "mass", "rank_M", "r", "logr"])
    both = informative = overlap = 0
    for _, q in sat.groupby("host"):
        a, b = q[q.member == 1].r, q[q.member == 0].r
        if len(a) and len(b):
            both += 1
            informative += int(q.E.nunique() > 1)
            overlap += int(radial_overlap(a, b))
    out["hosts_with_both_memberships"] = both
    out["hosts_with_both_memberships_and_classes"] = informative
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


# ---------------------------------------------------------------------------
# HMCG criteria and post hoc checks
# ---------------------------------------------------------------------------

HICKSON_FLAGS = ["compact", "isolated", "isolated_strict", "isolated_host", "concordant", "bright", "hmcg_like"]


def _hickson_counts(t: pd.DataFrame) -> dict:
    out = {k: int(t[k].sum()) for k in HICKSON_FLAGS} | dict(n=int(len(t)))
    ratio = t.ratio_tol.replace(np.inf, np.nan).dropna()
    out["ratio_quantiles"] = {str(q): float(ratio.quantile(q)) for q in (0.25, 0.5, 0.75)} if len(ratio) else {}
    return out


def hickson_criteria(P: Populations) -> tuple[dict, dict]:
    """The four HMCG criteria applied to the compact groups and to the cores.

    The compact groups validate the implementation.  The cores show how many
    dense ordinary-group cores a Hickson-like search would keep, and the
    matched selection is repeated among the isolated configurations.
    """

    pc = P.pc
    out = dict(range=H.RANGE, tolerance=H.TOLERANCE, mu_max=H.MU_MAX, dv_max=H.DV_MAX, rb_max=H.RB_MAX)
    tables = {}
    for key, df in [("cg_whole", P.cg_iso), ("cg_embedded", P.cg_other), ("cores", P.cores)]:
        tables[key] = H.measure(df, pc)
        out[key] = _hickson_counts(tables[key])
    t = tables["cores"].merge(P.core_configs[["host", "Nelig", "dm"]], on="host", validate="1:1")
    out["cores"] |= dict(
        median_Nelig_isolated=float(t.loc[t.isolated, "Nelig"].median()),
        median_Nelig_not_isolated=float(t.loc[~t.isolated, "Nelig"].median()),
        failing_from_other_groups=int((t.isolated_host & ~t.isolated).sum()),
        hmcg_like_without_tolerance=int((t.hmcg_like & t.isolated_strict).sum()),
    )
    # Embedded CGs that differ from the proximity core of their multiplicity:
    # the core galaxies that are not CG members.
    exceptions = []
    for unit, g in P.cg_other.groupby("unit"):
        q = pc[(pc.host == g.host.iloc[0]) & pc.eligible].sort_values(["r", "objid"])
        extra = q.iloc[: len(g)]
        extra = extra[~extra.objid.isin(g.objid)]
        if extra.empty:
            continue
        m = pc.set_index("objid").loc[g.objid.to_numpy()]
        ra0, dec0 = float(m.RA.mean()), float(m.Dec.mean())
        centre, rg = H.smallest_circle(H.tangent(m.RA, m.Dec, ra0, dec0))
        for x in extra.itertuples():
            d = float(np.linalg.norm(H.tangent([x.RA], [x.Dec], ra0, dec0)[0] - centre))
            exceptions.append(dict(unit=int(unit), dr=float(x.rmag - m.rmag.min()), r_kpc=float(x.r), d_over_rg=d / rg))
    out["identity_exceptions"] = sorted(exceptions, key=lambda e: e["dr"])
    lim = H.lim_catalogue().set_index("objid").logL
    diff = pc.objid.map(lim) - np.log10(pc.Lum)
    out["lim_logL_scatter"] = float(diff.std())
    # Every capped configuration with four to six members.
    cap = P.capped[P.capped.n <= max(MULTIPLICITIES)]
    parts = [H.measure(S.members_of(P.pool, cap[cap.n == k]), pc) for k in MULTIPLICITIES]
    flags = pd.concat(parts, ignore_index=True).drop(columns="unit")
    tables["candidates"] = flags
    q = cap.merge(flags, on=["host", "n"], validate="1:1")
    hosts_iso = q.groupby("host").isolated.any()
    nelig = q.groupby("host").Nelig.first()
    out["capped"] = dict(
        configs=int(len(q)),
        hosts=int(q.host.nunique()),
        isolated=int(q.isolated.sum()),
        hosts_isolated=int(hosts_iso.sum()),
        hmcg_like=int(q.hmcg_like.sum()),
        median_Nelig_isolated_hosts=float(nelig[hosts_iso].median()),
        median_Nelig_other_hosts=float(nelig[~hosts_iso].median()),
    )
    # The matched selection repeated among the isolated configurations.
    sel = S.QuotaSelector(q[q.isolated].reset_index(drop=True), P.targets, "NTX").select()
    u = M.panel(P.cg, S.members_of(P.pool, sel))
    out["matched_isolated"] = dict(
        selection=S.describe_selection(sel, P.targets) | dict(cells=S.cell_table(sel)),
        hmcg_like=int(sel.hmcg_like.sum()),
        overlap_four=len(sel.merge(t.loc[t.hmcg_like, ["host", "n"]], on=["host", "n"], validate="1:1")),
        E=M.fit(u, "E", BASE),
        E_context=M.fit(u, "E", BASE + CONTEXT),
    )
    # Apply all four proxies before computing feasible quotas.
    four = S.QuotaSelector(q[q.hmcg_like].reset_index(drop=True), P.targets, "NTX").select()
    out["matched_four"] = dict(hosts=len(four), E=M.try_fit(M.panel(P.cg, S.members_of(P.pool, four)), "E", BASE))
    # The isolated and non-isolated subsets of the 138 matched cores.
    for key, mask in [("isolated", t.isolated), ("not_isolated", ~t.isolated)]:
        sub = P.cores[P.cores.host.isin(t.host[mask])]
        u = M.panel(P.cg, sub)
        out["subset_" + key] = dict(
            hosts=int(mask.sum()),
            by_n={str(n): int((t.n[mask] == n).sum()) for n in MULTIPLICITIES},
            median_Nelig=float(t.Nelig[mask].median()),
            E=M.fit(u, "E", BASE),
            E_context=M.fit(u, "E", BASE + CONTEXT),
        )
    return out, tables


def mass_bins(u):
    """Split a satellite panel, excluding missing masses on both sides."""
    return {"low": u[u.mass < 10], "high": u[u.mass >= 10]}


def activity_split(u):
    """Repeat the two activity contrasts on alternative control selections."""
    bins = mass_bins(u)
    return {
        key: {part: M.fit(v, y, BASE + extra)["estimate"] for part, v in bins.items()}
        for key, y, extra, _ in PROPERTY_MODELS if key in ("ha_E_ap", "lssfr")
    }


def mass_split(P: Populations, boot: M.CommonBootstrap) -> dict:
    """Exploratory satellite mass interactions, separate from the mean tests."""
    u = M.panel(P.cg, P.cores)
    bins = mass_bins(u)
    out = {k: dict(limit=10.0) for k in bins}
    out["difference"] = {}
    out["active_low"] = M.fit(bins["low"][bins["low"].Q.eq(0)], "lssfr", BASE)
    out["active_all"] = M.fit(u[u.Q.eq(0)], "lssfr", BASE)
    tests = {}
    # Fit the full measured sample. Limit the displayed range and also refit
    # within it to check the influence of galaxies in the sparse tails.
    grid = np.linspace(9.5, 11., 61)
    for key, y, extra, pops in PROPERTY_MODELS:
        if "sat" not in pops:
            continue
        cols = BASE + extra
        plot = key in ("E", "ha_E_ap", "lssfr", "dn4000")
        test = M.mass_interaction(u, y, cols, grid if plot else None)
        tests[key] = test
        if not plot and key not in ("Q", "Q_E"):
            continue
        for label, frame in bins.items():
            out[label][key] = M.fit(frame, y, cols)
            ref = frame[frame.cg == 1].dropna(subset=[y, *cols])
            out[label][key]["median_mass"] = ref.mass.median()
            out[label][key + "_context"] = M.fit(frame, y, cols + CONTEXT)
        if key in ("ha_E_ap", "lssfr", "dn4000"):
            checks = {
                "range": (u[u.mass.between(grid[0], grid[-1])], cols),
                "quadratic": (u, cols + ["m2"]),
                "context": (u, cols + CONTEXT),
                "magnitude": (u, cols + ["M_r"]),
                "bgg_magnitude": (u, cols + ["M_BGG"]),
                "no_close": (u[u.close == 0], cols),
                "no_agn_like": (u[u.agn != 1], cols),
            }
            test["sensitivity"] = {name: M.mass_interaction(v, y, c) for name, (v, c) in checks.items()}
        if key == "ha_E_ap":
            for label, frame in bins.items():
                out[label]["ha_no_agn_like"] = M.fit(frame[frame.agn != 1], y, cols)
        if key in ("ha_E_ap", "Q"):
            # The same host can contribute to both mass ranges.
            draws = [boot.draws(bins[k], y, cols) for k in ("low", "high")]
            out["difference"][key] = boot.summary(draws[0] - draws[1])
    q = multipletests([test["p"] for test in tests.values()], method="fdr_bh")[1]
    for test, value in zip(tests.values(), q):
        test["q_bh"] = value
    out["interactions"] = tests
    out["bh"] = dict(n_tests=len(tests), n_below_005=int((q < .05).sum()))
    return out


def bpt_checks(P: Populations) -> dict:
    """The S/N cut changes the sample, the EW requirement changes the outcome."""
    u = M.panel(P.cg, P.cores)
    # Keep the whole high-mass H-alpha denominator in every row, including
    # weak emitters without a BPT class. Flag unclassified strong emitters.
    cols = BASE + ["E", "ap"]
    high = mass_bins(u)["high"].dropna(subset=["ha", *cols])
    strong = high.ha.eq(1)
    split = {"total": M.fit(high, "ha", cols)}
    for label in ("starforming", "composite", "AGN_like"):
        event = strong & high.bpt.eq(label)
        split[label] = M.fit(high.assign(ha=event.astype(float)), "ha", cols)
    secure = strong & high.bpt.eq("composite") & high.bpt_sn3
    split["composite_sn3"] = M.fit(high.assign(ha=secure.astype(float)), "ha", cols)
    split["unclassified"] = int((strong & high.bpt.eq("unclassified")).sum())
    joint = M.fit(u, "agn_strong", BASE)
    both = M.fit(u[u.ha.notna()], "agn", BASE)
    return dict(
        strong_high=split,
        sn3=M.fit(u[u.bpt_sn3], "agn", BASE), joint=joint,
        **{arm: dict(agn=both["pos_" + arm], weak=both["pos_" + arm] - joint["pos_" + arm])
           for arm in ("cg", "ctrl")},
    )


def identification_losses(reg: pd.DataFrame) -> dict:
    """Why richer HMCGs are less often fully identified (Sect. 2.2).

    Members are compared with the Lim catalogue itself, which the repository
    holds; the registry gives the losses with respect to Lim--Tempel.
    """

    d = hmcg_members().join(hmcg_table()[["n", "flag"]], on="cg")
    d = d[d.flag == 0].copy()
    d["in_lim"] = d.objid.isin(H.lim_catalogue().objid)
    nearest = []
    for _, q in d.groupby("cg"):
        ra, dec = np.deg2rad(q.ra0.to_numpy()), np.deg2rad(q.dec0.to_numpy())
        c = np.sin(dec[:, None]) * np.sin(dec) + np.cos(dec[:, None]) * np.cos(dec) * np.cos(ra[:, None] - ra)
        a = np.rad2deg(np.arccos(np.clip(c, -1, 1))) * 3600
        np.fill_diagonal(a, np.inf)
        nearest.append(pd.Series(a.min(axis=1), index=q.index))
    d["nn"] = pd.concat(nearest)
    miss = d[~d.in_lim]
    r = reg[reg.flag == 0]
    by_n = r.groupby(r.n.clip(upper=7))
    return dict(
        members=int(r.n.sum()),
        missing=int((r.n - r.n_found).sum()),
        missing_from_lim=int(len(miss)),
        per_member_found={str(int(n)): float(s.n_found.sum() / s.n.sum()) for n, s in by_n if n <= 6},
        median_r_missing=float(miss.r0.median()),
        median_r_all=float(d.r0.median()),
        close_missing=float((miss.nn < CLOSE_ARCSEC).mean()),
        close_all=float((d.nn < CLOSE_ARCSEC).mean()),
    )


def morphology_composition(P: Populations) -> dict:
    """Two-way comparison of GZ1 and DS18 classes in the parent catalogue."""

    pc = P.pc
    g = pc[(pc.E == 1) & pc.ell.notna()]
    s0_all = pc[pc.s0 == 1]
    s0_cls = s0_all[s0_all.E.notna()]
    ell_cls = pc[(pc.ell == 1) & pc.E.notna()]
    return dict(
        n_matched=int(pc.ell.notna().sum()),
        n=int(len(g)),
        early=float((g.ell + g.s0).mean()),
        ell=float(g.ell.mean()),
        s0=float(g.s0.mean()),
        late=float(1 - g.ell.mean() - g.s0.mean()),
        s0_n=int(len(s0_cls)),
        s0_early=float(s0_cls.E.mean()),
        s0_all_n=int(len(s0_all)),
        s0_all_early=float((s0_all.E == 1).mean()),
        ell_n=int(len(ell_cls)),
        ell_early=float(ell_cls.E.mean()),
    )
