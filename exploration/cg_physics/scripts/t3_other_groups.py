"""Theme test 3 - the version of 15 December (halo model, Sects. 3.6 and 3.7).

Everything uses the paper's own halo model (src.cores.halo) and quenched boundary.  Nothing in src/cores or in the
manuscript is modified.  Samples of satellites, all inside 0.005 < z < 0.0452:
  A     the 75 compact groups (CGs) of the paper
  B     the other HMCGs lying in the paper's own 436 additional hosts (Appendix F): all members identified, one Lim host,
        same BGG, all members eligible.  They fail only the volume limit because their BGG is fainter
  ordinary   eligible satellites of every host, parent or additional, that shares no galaxy with an HMCG
Intervals are 95%.  Differences are in percentage points (CG minus ordinary).  These tests are exploratory.
"""
from base import *
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.special import expit
from src.cores import environment as EN, halo as HA, hickson as H, models as M
from src.cores.analysis import Populations
from src.cores.common import DATA, _ssfr_boundary, configuration_frame, hmcg_members, parent_catalogue
from src.cores.registry import load_registry
from src.sample_construction import lmass_200, r_200_kpc

COLS = ['host', 'objid', 'M_r', 'rmag', 'z', 'RA', 'Dec', 'Lum', 'M_BGG', 'eligible', 'Nelig', 'Ntot', 'r', 'halo', 'r200', 'mass', 'Q', 'E', 'touch_hmcg', 'Yang_z_CMB_group']
MODEL = HA.SCALED; RNG = np.random.default_rng(20261215); NB = 1500
show = lambda r: f"{r['estimate']:+6.1f} [{r['low']:+5.1f}, {r['high']:+5.1f}]"


def build():
    """Satellites of both catalogues with the paper's definitions, and the two sets of compact groups."""
    P = Populations(parent_catalogue(), load_registry()); pc = P.pc
    extra = EN.supplementary_hosts(pc)
    lim = pd.read_csv(DATA/'SDSS(L) group.dat', sep=r'\s+', skiprows=11, header=None, usecols=[0, 5], names=['host', 'mh']).set_index('host').mh
    from src.cores.common import COSMO
    z = extra.groupby('host').z.mean(); halo = {h: lmass_200(lim[h]-np.log10(COSMO.h), z[h]) for h in z.index}      # Eq. (A.11) of Paper I
    extra['halo'] = extra.host.map(halo); extra['r200'] = extra.host.map({h: r_200_kpc(halo[h], z[h]) for h in z.index})
    sdss = pd.read_pickle(DATA/'processed_sample.pkl')['SDSS_withAGN'].drop_duplicates('objid').set_index('objid')
    pe, ps = extra.objid.map(sdss.p_E), extra.objid.map(sdss.p_S); extra['E'] = np.where(pe > .5, 1., np.where(ps > .5, 0., np.nan))
    A = pd.concat([pc[COLS].assign(add=0.), extra[COLS].assign(add=1.)], ignore_index=True); assert A.objid.is_unique and A.halo.between(10, 16).all()
    A = A.sort_values(['host', 'M_r', 'objid']); A['rank'] = A.groupby('host').cumcount()+1; first = A[A['rank'] == 1].set_index('host')
    A['zbg'] = A.host.map(first.z); A['scaled'] = A.r/A.r200; A['log_x'] = np.log10(A.scaled.where(A.scaled > 0)); A['bend_x'] = (A.log_x+.5).clip(lower=0)
    A['cross_x'] = (A.halo-13.2)*(A.log_x+.5); A['m2'] = (A.mass-10.5)**2; A['logN'] = np.log10(A.Nelig)
    reg, mem = load_registry(), hmcg_members(); ok = A.set_index('objid').eligible
    all_eligible = mem.assign(e=mem.objid.map(ok)).groupby('cg').e.apply(lambda v: bool(v.notna().all() and v.fillna(False).astype(bool).all()))
    B = reg[reg.identified & reg.nlim.eq(1) & ~reg.final & reg.host.isin(extra.host) & reg.host.map(first.objid).eq(reg.bgg) & reg.cg.map(all_eligible).fillna(False)]
    A['set'] = np.select([A.objid.isin(P.cg.objid), A.objid.isin(mem[mem.cg.isin(B.cg)].objid)], ['A', 'B'], '')
    quartet = A[A.eligible].sort_values(['host', 'r', 'objid']).groupby('host').head(4); f = H.measure(configuration_frame(quartet.assign(unit=quartet.host)), A).set_index('host')
    A['iso'] = A.host.map(f.isolated).astype(float); A['comp'] = A.host.map(f.compact).astype(float); A['in4'] = A.objid.isin(quartet.objid)
    A['core'] = A.objid.isin(P.cores.objid)
    print(f"75 CGs: {A[A.set == 'A'].host.nunique()}; other HMCGs: {len(B)} (N = {B.n.value_counts().sort_index().to_dict()}), BGG magnitudes {first.M_r[B.host].min():.2f} to {first.M_r[B.host].max():.2f}")
    S = A[A.eligible & (A['rank'] > 1)].copy(); S['sat'] = 1.; S['cg'] = (S.set != '').astype(float); S['cghost'] = S.host.isin(S[S.cg == 1].host)
    return A, S, sdss, P


def pair(u, y, cols, codes):
    p = HA._predictions(u, y, cols, codes); return p, (lambda i, j: HA._interval(HA._difference(p[i], p[j])))


A, S, sdss, P = build()
both = S.dropna(subset=['E', 'Q', *MODEL]); ordinary = both[~both.touch_hmcg]; cg = both[both.cg == 1]; u = pd.concat([cg, ordinary])
low, high = (lambda v: v[v.mass < 10]), (lambda v: v[v.mass >= 10])
SAMPLES = {'75 (paper)': (lambda v: v[(v.set == 'A') | ((v.cg == 0) & (v['add'] == 0))], MODEL), '35 other HMCGs': (lambda v: v[(v.set == 'B') | ((v.cg == 0) & (v['add'] == 1))], MODEL), 'all 110': (lambda v: v, MODEL+['add'])}

print('\n1. The halo model of Sect. 3.6 in each set of compact groups')
for cut, f in (('M<10^9.8', lambda v: v[v.mass < 9.8]), ('M<10^10', low), ('M<10^10.2', lambda v: v[v.mass < 10.2]), ('M>=10^10', high)):
    for name, (g, cols) in SAMPLES.items():
        v = f(g(u)); r = {}
        for y in 'QE': p, d = pair(v, y, cols, (1-v.cg).astype(int)); r[y] = (p[0][0], p[1][0], d(0, 1), HA._difference(p[0], p[1]))
        dq = HA._interval(HA._difference(r['Q'][3], r['E'][3])); rich = M.fit(v, 'Q', cols+['logN'], min_arm=8); c = v[v.cg == 1]
        print(f"   {cut:10s}{name:15s} Q {int(c.Q.sum()):3d}/{len(c):3d} = {r['Q'][0]:.0f}% expected {r['Q'][1]:.0f}%: {show(r['Q'][2])} p={r['Q'][2]['p']:.4f} | E {r['E'][0]:.0f}% expected {r['E'][1]:.0f}%: {show(r['E'][2])} | Q-E {show(dq)} | Q with richness {show(rich)}")
for name, (g, cols) in list(SAMPLES.items())[1:]:
    v = low(g(u)); m = HA._matching(v); print(f"   direct matching, M<10^10, {name}: n={m['n']} Q {show(m['Q'])} | E {show(m['E'])}")

print('   only satellites massive enough to stay within three magnitudes of the BGG once quenched (limit of Appendix F, log M/L_r = 0.29)')
u['visible'] = u.mass >= (4.68-(u.M_BGG+3))/2.5+.29
for name, (g, cols) in SAMPLES.items():
    v = low(g(u)); v = v[v.visible]; c = v[v.cg == 1]; print(f"   M<10^10   {name:15s} CG {int(c.Q.sum())}/{len(c)} (of {len(low(g(u)).query('cg == 1'))}) = {100*c.Q.mean():.0f}%: Q {show(M.fit(v, 'Q', cols, min_arm=8))} | E {show(M.fit(v, 'E', cols, min_arm=8))}")

print('\n2. Quenched fraction by stellar mass: field, ordinary satellites at the positions of the CG satellites, CG satellites (110 HMCGs)')
members = H.lim_catalogue(); single = members[members.groupby('limgroup').objid.transform('size') == 1].copy(); single['mass'] = single.objid.map(sdss.lgm); ss = single.objid.map(sdss.sSFR)
single['Q'] = np.where(single.mass.between(8, 12.5) & ss.between(-25, -5), (ss <= _ssfr_boundary()(single.mass.fillna(10))).astype(float), np.nan); pe, ps = single.objid.map(sdss.p_E), single.objid.map(sdss.p_S)
single['E'] = np.where(pe > .5, 1., np.where(ps > .5, 0., np.nan)); single = single[single.z.between(.005, .0455)].dropna(subset=['E', 'Q']); lum = members.drop_duplicates('objid').set_index('objid').logL
tree = cKDTree(np.column_stack([single.mass/.1, single.z/.004])); bgg = A[A['rank'] == 1].set_index('host').objid


def field(t, k=60):
    """Mean field value at the same stellar mass, redshift and luminosity limit (Lim groups of one galaxy)."""
    limit = t.host.map(bgg).map(lum).to_numpy()-1.2; I = tree.query(np.column_stack([t.mass/.1, t.zbg/.004]), k=600)[1]; ok = single.logL.to_numpy()[I] >= limit[:, None]; use = ok & (np.cumsum(ok, 1) <= k); n = use.sum(1)
    return {y: np.where(n >= 15, (single[y].to_numpy()[I]*use).sum(1)/np.maximum(n, 1), np.nan) for y in 'QE'}


def design(v, add=True): return np.column_stack([np.ones(len(v)), v.mass-10, (v.mass-10)**2, (v.zbg-.033)*50, v.halo-13.2, v.log_x+.5, v.bend_x, v.cross_x]+([v['add']] if add else [])).astype(float)


def expected(t, o, y, w=None, add=True):
    """Ordinary-host prediction for the satellites t, fitted separately below and above 10^10 as in the paper."""
    out = np.full(len(t), np.nan)
    for f in (lambda v: (v.mass < 10).to_numpy(), lambda v: (v.mass >= 10).to_numpy()):
        a, b = f(o), f(t)
        if b.any(): out[b] = expit(design(t[b], add)@M.glm(design(o[a], add), o[a][y].to_numpy(float), np.ones(a.sum()) if w is None else w[a]))
    return out


def draws(v): h, k = np.unique(v.host, return_inverse=True); return lambda: RNG.multinomial(len(h), np.ones(len(h))/len(h))[k].astype(float)


ci = lambda x: f'[{np.nanquantile(x, .025):+.0f}, {np.nanquantile(x, .975):+.0f}]'
F = field(cg); cg = cg.assign(fQ=F['Q'], fE=F['E']); print(f'   field galaxies: {len(single)}; CG satellites without field counterpart: {int(cg.fQ.isna().sum())}')
BINS = [(9, 9.7), (9.7, 10), (10, 10.3), (10.3, 10.6), (10.6, 10.9), (10.9, 12)]; GROUPS = BINS+[(8, 10), (10, 13)]; dc, do = draws(cg), draws(ordinary); table = {}
for y in 'QE':
    base = expected(cg, ordinary, y); D = [(dc(), expected(cg, ordinary, y, do())) for _ in range(NB)]
    for lo, hi in GROUPS:
        b = (cg.mass >= lo).to_numpy() & (cg.mass < hi).to_numpy() & cg.fQ.notna().to_numpy(); obs, fl = cg[y].to_numpy(float)[b], cg['f'+y].to_numpy()[b]; av = lambda x, w: np.average(x[b] if len(x) == len(cg) else x, weights=w)
        sim = []
        for w, e in D:
            ww = w[b]
            if ww.sum() > 0: o1, f1, e1 = np.average(obs, weights=ww), np.average(fl, weights=ww), np.average(e[b], weights=ww); sim.append((o1, f1, e1, (o1-f1)/(1-f1), (e1-f1)/(1-f1)))
        sim = 100*np.array(sim); o0, f0, e0 = obs.mean(), fl.mean(), base[b].mean(); table[y, lo, hi] = (cg.mass[b].median(), 100*o0, *np.quantile(sim[:, 0], [.025, .975]), 100*f0, 100*e0, *np.quantile(sim[:, 2], [.025, .975]), b.sum(), 100*(o0-f0)/(1-f0), 100*(e0-f0)/(1-f0), sim[:, 3], sim[:, 4])
        print(f"   {y} {lo:4.1f}-{hi:4.1f} n={b.sum():3d} median {cg.mass[b].median():.2f}  field {100*f0:.0f}%  ordinary at same positions {100*e0:.0f}% {ci(sim[:, 2])}  CG {100*o0:.0f}% {ci(sim[:, 0])} | excess over field: ordinary {100*(e0-f0):+.0f}, CG {100*(o0-f0):+.0f} {ci(sim[:, 0]-sim[:, 1])} | fraction of field-active galaxies quenched: ordinary {100*(e0-f0)/(1-f0):.0f}% {ci(sim[:, 4])}, CG {100*(o0-f0)/(1-f0):.0f}% {ci(sim[:, 3])}")

c = low(cg); print(f"   low-mass CG satellites below 10^9.7, the lower limit of the Wetzel et al. (2013) sample: {int((c.mass[c.set == 'A'] < 9.7).sum())}/{int((c.set == 'A').sum())} in the 75, {int((c.mass[c.set == 'B'] < 9.7).sum())}/{int((c.set == 'B').sum())} in the 35")
step = []
for lo, hi in ((9.7, 10), (10, 10.3)): v = u[(u.mass >= lo) & (u.mass < hi)]; step.append(HA._difference(*HA._predictions(v, 'Q', MODEL+['add'], (1-v.cg).astype(int))))
print(f"   CG minus ordinary, Q, 110 HMCGs: 9.7-10.0 {show(HA._interval(step[0]))}, 10.0-10.3 {show(HA._interval(step[1]))}, step {show(HA._interval(HA._difference(step[1], step[0])))}")

print('\n3. Is isolation the explanation?  CG satellites (0), ordinary hosts with an isolated central quartet (1), without (2)')
for name, (g, cols) in SAMPLES.items():
    for lab, f in (('M<10^10', low), ('M>=10^10', high)):
        v = f(g(u)); code = np.where(v.cg == 1, 0, np.where(v.iso == 1, 1, 2))
        for y in 'QE':
            p, d = pair(v, y, cols, code); pr, dr = pair(v, y, cols+['logN'], code); full = HA._predictions(v, y, cols, (1-v.cg).astype(int)); change = HA._interval(HA._difference(HA._difference(p[0], p[1]), HA._difference(full[0], full[1])))
            print(f"   {lab:9s}{name:15s}{y}: CG {p[0][0]:.0f}%, isolated {p[1][0]:.0f}%, not isolated {p[2][0]:.0f}% | CG-isolated {show(d(0, 1))} | isolated-not {show(d(1, 2))}, at fixed richness {show(dr(1, 2))} | change of the CG contrast with isolated hosts only {show(change)}")

print('   change of the CG contrast from below to above 10^10, for three choices of ordinary hosts (separate fits)')
for name, (g, cols) in SAMPLES.items():
    v = g(u)
    for ref, w in (('all ordinary hosts', v), ('isolated only', v[(v.cg == 1) | (v.iso == 1)]), ('not isolated only', v[(v.cg == 1) | (v.iso == 0)])):
        o = []
        for y in 'QE':
            d = [HA._difference(*HA._predictions(x, y, cols, (1-x.cg).astype(int))) for x in (low(w), high(w))]
            o.append(f"{y}: below {show(HA._interval(d[0]))}, above {show(HA._interval(d[1]))}, change {show(HA._interval(HA._difference(d[1], d[0])))}")
        print(f"   {name:15s}{ref:20s}"+' | '.join(o))

print('\n4. Inside and outside the compact group, same hosts (each satellite against ordinary ones at its own position)')
hosts = both[both.cghost & both.touch_hmcg].copy()
for lab, f in (('M<10^10', low), ('M>=10^10', high)):
    for name, sets in (('75', [0.]), ('110', [0., 1.])):
        t, o = f(hosts[hosts['add'].isin(sets)]), f(ordinary[ordinary['add'].isin(sets)]); add = len(sets) > 1; i = (t.cg == 1).to_numpy(); dt, dd = draws(t), draws(o)
        for y in 'QE':
            X, T = design(o, add), design(t, add); yy, r = o[y].to_numpy(float), t[y].to_numpy(float); p = expit(T@M.glm(X, yy, np.ones(len(o)))); sim = []
            for _ in range(NB):
                e = r-expit(T@M.glm(X, yy, dd())); w = dt()
                if w[i].sum() and w[~i].sum(): sim.append((np.average(e[i], weights=w[i]), np.average(e[~i], weights=w[~i])))
            sim = 100*np.array(sim); a, c = 100*(r-p)[i].mean(), 100*(r-p)[~i].mean()
            print(f"   {lab:9s}{name:4s}{y}: inside {int(r[i].sum())}/{i.sum()} expected {p[i].sum():.1f}: {a:+.1f} {ci(sim[:, 0])} | outside {int(r[~i].sum())}/{(~i).sum()} expected {p[~i].sum():.1f}: {c:+.1f} {ci(sim[:, 1])} | difference {a-c:+.1f} {ci(sim[:, 0]-sim[:, 1])}")

print('\n5. Quenched spirals (GZ1 S class) and quenched early types below 10^10: observed and expected numbers')
iso = ordinary[ordinary.iso == 1]; core = ordinary[ordinary.core]; found = []
near = A[A.eligible].sort_values(['host', 'r', 'objid']); near['k'] = near.groupby('host').cumcount()+1
for n in range(4, 11):      # configurations of hosts without HMCG members that pass the four reconstructed criteria; the smallest one per host is kept
    m = near[(near.Nelig >= n) & (near.k <= n) & ~near.touch_hmcg]; f = H.measure(configuration_frame(m.assign(unit=m.host)), A); found.append(f[f.hmcg_like][['host']].assign(n=n))
found = pd.concat(found).drop_duplicates('host').set_index('host').n; like = ordinary[ordinary.objid.isin(near[near.k <= near.host.map(found)].objid)]; print(f'   CG-like configurations outside the HMCG catalogue: {len(found)}')
dn = P.pc.set_index('objid').dn4000
TEST = {'75 CGs': (cg[cg.set == 'A'], ordinary[ordinary['add'] == 0], False), '35 other HMCGs': (cg[cg.set == 'B'], ordinary[ordinary['add'] == 1], False), 'all 110': (cg, ordinary, True), '138 matched cores': (core, ordinary[(ordinary['add'] == 0) & ~ordinary.host.isin(core.host)], False), 'isolated ordinary vs not': (iso, ordinary[ordinary.iso == 0], True), 'CG-like, not HMCG': (like, ordinary[~ordinary.host.isin(found.index)], True)}
for name, (t, o, add) in TEST.items():
    for cls, e in (('S', 0), ('E', 1)):
        a, b = low(t), low(o); a, b = a[a.E == e], b[b.E == e]; X, T, yy = design(b, add), design(a, add), b.Q.to_numpy(float); p = expit(T@M.glm(X, yy, np.ones(len(b)))); dd = draws(b); sim = []; N = []
        for _ in range(NB):
            try: q = expit(T@M.glm(X, yy, dd()))
            except Exception: continue
            sim.append(q.sum()); N.append((RNG.random(len(q)) < q).sum())
        print(f"   {name:26s}{cls} class: quenched {int(a.Q.sum()):2d}/{len(a):3d}, expected {p.sum():5.1f} [{np.quantile(sim, .025):.1f}, {np.quantile(sim, .975):.1f}]; chance of so few {(1+np.sum(np.array(N) <= a.Q.sum()))/(1+len(N)):.4f}")

for limit in (1.4, 1.5):
    a, b = [low(v)[low(v).E == 0].assign(old=lambda w: w.objid.map(dn)).dropna(subset=['old']) for v in (cg[cg.set == 'A'], ordinary[ordinary['add'] == 0])]; p = expit(design(a, False)@M.glm(design(b, False), (b.old > limit).to_numpy(float), np.ones(len(b)))); print(f"   75 CGs, S class, Dn4000 > {limit}: {int((a.old > limit).sum())}/{len(a)}, expected {p.sum():.1f}")

print('\n6. Sect. 3.7 model (central quartets of ordinary hosts) for both outcomes: isolated minus not isolated')
groups = pd.read_csv(DATA/'SDSS(L) group.dat', sep=r'\s+', skiprows=11, header=None, usecols=[0, 2, 3, 4, 6], names=['host', 'ra', 'dec', 'z', 'nt']).set_index('host')
extra = A[A['add'] == 1]; D4 = EN.neighbour_distances(groups, set(A.host)); q = A[A.in4].copy(); q['D4'] = q.host.map(D4.D4)
dm = configuration_frame(q.assign(unit=q.host)).drop_duplicates('host').set_index('host').dm; q['ld'] = np.log10(q.host.map(dm)); q['far'] = (q.D4 >= EN.DISTANCE_MPC).astype(float)
q = q[(q['rank'] > 1) & ~q.touch_hmcg].copy(); q['u'] = np.log10(q.r.clip(lower=15)/q.r200)+.5; q['bend'] = q.u.clip(lower=0)


def effect(v, y, cat):
    cols = ['mass', 'm2', 'zbg', 'halo', 'logN', 'u', 'bend', 'ld']+(['add'] if cat else []); flags = ['comp', 'iso', 'far']; v = v.dropna(subset=[y, *cols, *flags]); x = v[cols].to_numpy(float)
    X = np.column_stack([np.ones(len(v)), (x-x.mean(0))/x.std(0), v[flags]]).astype(float); yy, w = v[y].to_numpy(float), np.ones(len(v)); b = M.glm(X, yy, w); C = M.robust_cov(X, yy, w, b, v.host.to_numpy(), True); a, c = X.copy(), X.copy(); a[:, -2], c[:, -2] = 1, 0
    pa, pc = expit(a@b), expit(c@b); g = 100*((pa*(1-pa))@a-(pc*(1-pc))@c)/len(v); return 100*(pa-pc).mean(), np.sqrt(g@C@g), len(v), v.host.nunique()


for lab, f in (('M<10^10', low), ('M>=10^10', high)):
    for y in 'QE':
        r = {n: effect(f(v), y, c) for n, v, c in (('main sample', q[q['add'] == 0], False), ('fainter BGGs', q[q['add'] == 1], False), ('both together', q, True))}
        (a, sa, *_), (b, sb, *_) = r['main sample'], r['fainter BGGs']
        print(f"   {lab:9s}{y}: "+' | '.join(f'{n} {e:+.1f} [{e-1.96*s:+.1f}, {e+1.96*s:+.1f}] (n={k})' for n, (e, s, k, _) in r.items())+f' | the two samples differ by {abs(a-b)/np.hypot(sa, sb):.1f} sigma')

print('\n7. Massive satellites as a control: move every CG satellite outwards until the low-mass quenched fraction is reproduced (75 CGs)')
from scipy.optimize import brentq
t, o = cg[cg.set == 'A'], ordinary[ordinary['add'] == 0]


def shifted(v, s): x = v.log_x+s; return v.assign(log_x=x, bend_x=(x+.5).clip(lower=0), cross_x=(v.halo-13.2)*(x+.5))


def control(wt, wo):
    lo = (t.mass < 10).to_numpy(); target = np.average(t.Q[lo], weights=wt[lo]); g = lambda s: np.average(expected(shifted(t, s), o, 'Q', wo, False)[lo], weights=wt[lo])-target
    try: s = brentq(g, -.5, 1.5)
    except ValueError: return [np.nan]*3
    return [s]+[100*(np.average(t[y][~lo], weights=wt[~lo])-np.average(expected(shifted(t, s), o, y, wo, False)[~lo], weights=wt[~lo])) for y in 'QE']


r0 = control(np.ones(len(t)), np.ones(len(o))); wt, wo = draws(t), draws(o); R = np.array([control(wt(), wo()) for _ in range(300)]); hi = t.mass >= 10
print(f"   shift {r0[0]:.2f} dex [{np.nanquantile(R[:, 0], .025):.2f}, {np.nanquantile(R[:, 0], .975):.2f}] ({np.isnan(R[:, 0]).mean():.0%} of the draws without solution)")
for j, y in enumerate('QE', 1): print(f"   massive satellites, {y}: observed {100*t[y][hi].mean():.0f}%, predicted after the shift {100*t[y][hi].mean()-r0[j]:.0f}%, gap {r0[j]:+.0f} {ci(R[:, j])}")

# figure: stellar-mass dependence in the field, at the same positions in ordinary groups, and in compact groups
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'mathtext.fontset': 'stix', 'axes.linewidth': .6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'pdf.fonttype': 42})
fig, ax = plt.subplots(1, 2, figsize=(7.08, 3.0), sharey=True, gridspec_kw=dict(wspace=.06))
for a, y, title in zip(ax, 'QE', ('(a) Quenched', '(b) Early type (GZ1)')):
    T = np.array([table[y, lo, hi][:9] for lo, hi in BINS]); x = T[:, 0]; full = T[:, 2] == T[:, 3]      # every satellite in the class: degenerate bootstrap, Wilson bound as in the paper's Appendix C
    T[full, 2] = 100*T[full, 8]/(T[full, 8]+1.96**2)
    a.fill_between(x, T[:, 6], T[:, 7], color='#0072B2', alpha=.18, lw=0); a.plot(x, T[:, 5], color='#0072B2', lw=1.6); a.plot(x, T[:, 4], color='#555555', lw=1.4, ls='--')
    a.errorbar(x, T[:, 1], yerr=[T[:, 1]-T[:, 2], T[:, 3]-T[:, 1]], fmt='o', ms=5, color='#B2182B', mec='white', mew=.6, elinewidth=1, capsize=2, zorder=5, clip_on=False)
    for xx, nn in zip(x, T[:, 8]): a.text(xx, 107.5, f'{int(nn)}', ha='center', va='center', fontsize=6.5, color='#555555')
    a.set(xlabel=r'$\log_{10}(M_\star/{\rm M}_\odot)$', ylim=(0, 113), xlim=(9.3, 11.2), yticks=range(0, 101, 20)); a.set_title(title, pad=5); a.axvline(10, color='#999999', lw=.6, ls=':', zorder=0)
ax[0].set_ylabel('Fraction of galaxies (%)')
ax[0].text(9.34, 60, 'ordinary groups,\nsame position', color='#0072B2', fontsize=7.5, va='bottom'); ax[0].text(10.6, 44, 'field', color='#555555', fontsize=7.5); ax[0].text(9.34, 87, 'compact groups (110)', color='#B2182B', fontsize=7.5)
(ROOT/'figures').mkdir(exist_ok=True); fig.savefig(ROOT/'figures'/'t3_masse_champ.png', dpi=220, bbox_inches='tight'); fig.savefig(ROOT/'figures'/'t3_masse_champ.pdf', bbox_inches='tight')
