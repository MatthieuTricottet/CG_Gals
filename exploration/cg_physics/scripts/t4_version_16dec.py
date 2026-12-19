"""Theme test 4 - the version of 16 December (extension, field reference and isolated hosts are now in the paper).

Same samples, halo model and quenched boundary as t3 (the paper's own).  Nothing in src/cores or in the manuscript is
modified.  CGs = the 75 of the paper plus its 35 additional ones; ordinary = satellites of hosts that share no galaxy with an
HMCG.  Differences are CG minus ordinary in percentage points, with 95% intervals.  Every test is exploratory, and section 4
was opened after several others: its definitions were tried one after the other and all are printed.
"""
from pathlib import Path
exec(compile(Path(__file__).with_name('t3_other_groups.py').read_text().split('\nA, S, sdss, P = build()')[0], 't3_other_groups.py', 'exec'))      # definitions of t3 only, not its tests
import statsmodels.api as sm

A, S, sdss, P = build(); pc = P.pc.set_index('objid'); B = _ssfr_boundary(); ix = pd.read_csv(DATA/'galspecindx_dr12.csv', dtype={'specobjid': 'int64'}).set_index('specobjid')
S['lssfr'] = S.objid.map(pc.lssfr).where(S['add'] == 0, S.objid.map(sdss.sSFR)); S['off'] = S.lssfr-B(S.mass.fillna(10)); S['dn4000'] = S.objid.map(pc.dn4000)
S['hda'] = pd.to_numeric(S.objid.map(pc.specobjid).map(ix.lick_hd_a.where((ix.lick_hd_a > -9000) & (ix.lick_hd_a_err > 0))))
both = S.dropna(subset=['E', 'Q', *MODEL]).copy(); ordinary = both[~both.touch_hmcg]; u = pd.concat([both[both.cg == 1], ordinary]); ALL = MODEL+['add']
low, high = (lambda v: v[v.mass < 10]), (lambda v: v[v.mass >= 10])


def fit(v, y, cols=ALL):
    """CG minus ordinary for any 0/1 outcome; the paper's estimator recognises binary outcomes by name, hence the column E."""
    v = v.assign(E=np.asarray(y, float)).dropna(subset=['E']); r = M.fit(v, 'E', cols, min_arm=5)
    return f"CG {int(r['pos_cg'])}/{r['n_cg']} = {r['raw_cg']:.1f}%, expected {r['raw_cg']-r['estimate']:.1f}%: {show(r)}"


def slope(v, y, cols, key):
    X = sm.add_constant(v[cols].astype(float)); r = sm.OLS(v[y].astype(float), X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(v.host)[0]})
    return f'{r.params[key]:+.3f} +- {r.bse[key]:.3f} ({r.params[key]/r.bse[key]:+.1f} sigma)'


print('\n1. Quenched fraction compared as in published studies, without projected radius, and as in the paper')
for lab, a, b in (('M<10', 0, 10), ('10 to 10.5', 10, 10.5), ('M<10.3 (GAMA limit, 10^10 h^-2)', 0, 10.3), ('M<10.5 (Coenda+15 limit)', 0, 10.5), ('M>=10.5', 10.5, 13)):
    v = u[(u.mass >= a) & (u.mass < b)]
    for name, cols in (('stellar mass and redshift', ['mass', 'm2', 'zbg', 'add']), ('+ halo mass', ['mass', 'm2', 'zbg', 'halo', 'add']), ('+ projected radius (paper)', ALL)): print(f'   {lab:33s}{name:28s}{fit(v, v.Q, cols)}')
from src.cores.common import COSMO
q = S[(S.Q == 1) & S.mass.between(9, 10.5) & ~S.touch_hmcg]; need = 17.77-5*np.log10(COSMO.luminosity_distance(.06).value*1e5); ml = (q.mass-(4.68-q.M_r)/2.5).median()
print(f'   Visibility in Coenda+15 (z >= 0.06, r <= 17.77): M_r < {need:.2f} before K correction. With the median log M/L_r = {ml:.2f} of quenched satellites this is log M* > {ml+(4.68-need)/2.5:.2f}')
for a, b in ((9.5, 9.7), (9.7, 9.8), (9.8, 9.9), (9.9, 10), (10, 10.2)): t = q[(q.mass >= a) & (q.mass < b)]; print(f'      quenched satellites with log M* {a}-{b}: {100*(t.M_r < need).mean():.0f}% bright enough (n={len(t)})')

print('\n2. Inside the compact group and in the rest of the same hosts (model fitted to ordinary satellites only)')
def arms(v, y, inside, outside):
    ref = v[~(inside | outside)]; mu, sd = ref[ALL].mean(), ref[ALL].std(); X = lambda t: np.column_stack([np.ones(len(t)), (t[ALL]-mu)/sd]).astype(float)
    b = M.glm(X(ref), ref[y].to_numpy(float), np.ones(len(ref))); return [(int(v[s][y].sum()), expit(X(v[s])@b).sum(), int(s.sum())) for s in (inside, outside)]
hostset = both[both.cghost | ~both.touch_hmcg]
for lab, f in (('M<10', low), ('M>=10', high)):
    for y in 'QE':
        w = f(hostset); i, o = w.cg == 1, w.cghost & (w.cg == 0); (a, ea, na), (c, ec, nc) = arms(w, y, i, o)
        X = w[ALL].astype(float); X = sm.add_constant((X-X.mean())/X.std()); X['i'], X['o'] = i.astype(float), o.astype(float); r = sm.GLM(w[y].astype(float), X, family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(w.host)[0]}); C = r.cov_params(); d = r.params['i']-r.params['o']; s = np.sqrt(C.loc['i', 'i']+C.loc['o', 'o']-2*C.loc['i', 'o'])
        print(f'   {lab:6s}{y}: inside {a}/{na}, expected {ea:.1f} | outside {c}/{nc}, expected {ec:.1f} | log odds inside minus outside {d:+.2f} +- {s:.2f} ({d/s:+.1f} sigma)')
cgh = S[S.cg == 1].groupby('host').size(); hosts = A[A['rank'] == 1].set_index('host')[['halo', 'zbg', 'Nelig', 'add', 'touch_hmcg']]; oh = hosts[~hosts.touch_hmcg]
key = lambda h: np.column_stack([h.halo/.2, h.zbg/.006, np.log10(h.Nelig)/.12, h['add']*10]); NEAR = cKDTree(key(oh)).query(key(hosts.loc[cgh.index]), k=25)[1]
near = S[S.host.isin(oh.index)].sort_values(['host', 'r', 'objid']).copy(); near['k'] = near.groupby('host').cumcount()+1; rng = np.random.default_rng(20261216)
def pseudo():
    """Ordinary hosts of similar halo mass, redshift and richness, each used once, with their n-1 nearest eligible satellites."""
    pick = {}
    for q in rng.permutation(len(cgh)):
        for j in rng.permutation(25):
            h = oh.index[NEAR[q, j]]
            if h not in pick: pick[h] = cgh.iloc[q]; break
    return near[near.k <= near.host.map(pick)].objid, set(pick)
base = low(ordinary); sim = []
for _ in range(600): ids, used = pseudo(); i = base.objid.isin(ids); (a, ea, na), (c, ec, nc) = arms(base, 'Q', i, base.host.isin(used) & ~i); sim.append((100*(a-ea)/na, 100*(c-ec)/nc))
sim = np.array(sim); w = low(hostset); (a, ea, na), (c, ec, nc) = arms(w, 'Q', w.cg == 1, w.cghost & (w.cg == 0)); obs = 100*(a-ea)/na-100*(c-ec)/nc; dif = sim[:, 0]-sim[:, 1]
print(f'   Placebo, low-mass Q, inside minus outside: observed {obs:+.1f}; ordinary hosts {dif.mean():+.1f} +- {dif.std():.1f}; as low in {100*np.mean(dif <= obs):.1f}% of 600 draws')

print('\n3. Are the massive quenched satellites of CGs recently quenched? (main sample, Dn4000 and HdeltaA)')
m = u[(u['add'] == 0) & (u.mass >= 10) & (u.Q == 1)]; G = ['mass', 'm2', 'zbg', 'halo']
for y in ('dn4000', 'hda'):
    w = m.dropna(subset=[y]); o = w[w.cg == 0]; iso = w[(w.cg == 1) | (w.iso == 1)]
    print(f"   {y:7s} CG minus ordinary, same halo mass and radius {slope(w, y, MODEL+['cg'], 'cg')} (n={int(w.cg.sum())} and {len(o)}) | against isolated hosts {slope(iso, y, MODEL+['cg'], 'cg')}")
    print(f"           scale: ordinary satellites at R < 0.2 r200 minus the others {slope(o.assign(inn=(o.scaled < .2).astype(float)), y, G+['inn'], 'inn')}")

print('\n4. Galaxies in transition between the star-forming and quenched populations')
band, valley = (lambda v: v.off.abs() < .3), (lambda v: v.lssfr.between(-11.8, -10.8))
for lab, v, c in (('110 CGs', u, ALL), ('the 75', u[u['add'] == 0], MODEL), ('the 35', u[u['add'] == 1], MODEL), ('110, M<10', low(u), ALL), ('110, M>=10', high(u), ALL), ('isolated ordinary hosts only', u[(u.cg == 1) | (u.iso == 1)], ALL)): print(f'   {lab:30s}within 0.3 dex of the boundary {fit(v, band(v), c)} | -11.8 < log sSFR < -10.8 {fit(v, valley(v), c)}')
print('   width of the band: '+'; '.join(f"{w} dex {fit(u, u.off.abs() < w).split(': ')[1].strip()}" for w in (.15, .2, .3, .4, .6)))
t = u[(u['add'] == 0) & ((u.cg == 1) | u.core)]; print(f'   75 CGs against the 138 matched cores, halo model: {fit(t, band(t), MODEL)} | {fit(t, valley(t), MODEL)}')
g = pd.read_csv(REPO/'output/cores/galaxies.csv'); g = g[(g.sat == 1) & g.population.isin(['CG', 'core'])].dropna(subset=['mass', 'lssfr']).copy(); g['cg'] = (g.population == 'CG').astype(float); g['off'] = g.lssfr-B(g.mass); print(f"   the same with the base model of the paper:         {fit(g, band(g), ['mass', 'z', 'logL', 'sigma'])} | {fit(g, valley(g), ['mass', 'z', 'logL', 'sigma'])}")
found = []; cand = A[A.eligible].sort_values(['host', 'r', 'objid']); cand['k'] = cand.groupby('host').cumcount()+1
for n in range(4, 11): x = cand[(cand.Nelig >= n) & (cand.k <= n) & ~cand.touch_hmcg]; f = H.measure(configuration_frame(x.assign(unit=x.host)), A); found.append(f[f.hmcg_like][['host']].assign(n=n))
found = pd.concat(found).drop_duplicates('host').set_index('host').n; ids = cand[cand.k <= cand.host.map(found)].objid; v = ordinary.copy(); v['cg'] = v.objid.isin(ids).astype(float); v = v[(v.cg == 1) | ~v.host.isin(found.index)]
print(f'   {len(found)} CG-like configurations outside the HMCG catalogue: {fit(v, band(v))} | {fit(v, valley(v))}')
sim = []; est = lambda v, y: M.fit(v.assign(E=y.astype(float)), 'E', ALL, min_arm=5)['estimate']
for _ in range(400): ids, used = pseudo(); v = ordinary.copy(); v['cg'] = v.objid.isin(ids).astype(float); v = v[(v.cg == 1) | ~v.host.isin(used)]; sim.append((est(v, band(v)), est(v, valley(v))))
sim = np.array(sim)
for j, (lab, y) in enumerate((('band', band(u)), ('valley', valley(u)))): o = est(u, y); print(f'   placebo, {lab}: observed {o:+.1f}; ordinary hosts {sim[:, j].mean():+.1f} +- {sim[:, j].std():.1f}; as low in {100*np.mean(sim[:, j] <= o):.1f}% of 400 draws')

print('\n5. Against ordinary hosts whose central quartet is also locally isolated')
iso = u[(u.cg == 1) | (u.iso == 1)]
for lab, f in (('all', lambda v: v), ('M<10', low), ('M>=10', high)): print(f'   {lab:6s} E {fit(f(iso), f(iso).E)} | Q {fit(f(iso), f(iso).Q)}')
for lab, v, c in (('with richness', high(iso), ALL+['logN']), ('central quartets only', high(iso[(iso.cg == 1) | iso.in4]), ALL), ('hosts with Nelig <= 6', high(iso[(iso.cg == 1) | (iso.Nelig <= 6)]), ALL), ('the 75', high(iso[iso['add'] == 0]), MODEL), ('the 35', high(iso[iso['add'] == 1]), MODEL)): print(f'   M>=10, {lab:22s} E {fit(v, v.E, c)} | Q {fit(v, v.Q, c)}')
t = S[(S['add'] == 0) & ((S.cg == 1) | ((S.iso == 1) & ~S.touch_hmcg))].dropna(subset=MODEL)
for y, name in (('DS', 'DS18 early type'), ('sersic', 'Sersic n_g > 2.5')): w = t.assign(y=t.objid.map(pc[y])).dropna(subset=['y']); print(f'   the 75, {name:17s} M<10 {fit(low(w), low(w).y, MODEL)} | M>=10 {fit(high(w), high(w).y, MODEL)}')
v = ordinary.copy(); v['cg'] = v.objid.isin(cand[cand.k <= cand.host.map(found)].objid).astype(float); v = v[(v.cg == 1) | ((v.iso == 1) & ~v.host.isin(found.index))]; print(f'   {len(found)} CG-like configurations outside the HMCG catalogue, M>=10: E {fit(high(v), high(v).E)} | Q {fit(high(v), high(v).Q)}')

print('\n6. Local isolation and surface brightness of the central quartet, in one model (a CG has both)')
def flags(v, y, names, extra=()):
    c = [*ALL, *extra]; X = np.column_stack([np.ones(len(v)), (v[c]-v[c].mean())/v[c].std(), v[list(names)]]).astype(float); r = v[y].to_numpy(float); w = np.ones(len(v)); b = M.glm(X, r, w); C = M.robust_cov(X, r, w, b, v.host.to_numpy(), True); out = []
    for j in range(-len(names), 0):
        a, k = X.copy(), X.copy(); a[:, j], k[:, j] = 1, 0; p, q = expit(a@b), expit(k@b); g = 100*((p*(1-p))@a-(q*(1-q))@k)/len(v); e, s = 100*(p-q).mean(), np.sqrt(g@C@g); out.append(f'{e:+.1f} [{e-1.96*s:+.1f}, {e+1.96*s:+.1f}]')
    return out
joint = pd.concat([u[u.cg == 1].assign(iso=1., comp=1.), ordinary])
for lab, f in (('M<10', low), ('M>=10', high)):
    for y in 'EQ': a, b, r = flags(f(ordinary), y, ('iso', 'comp')), flags(f(joint), y, ('iso', 'comp', 'cg')), flags(f(ordinary), y, ('iso', 'comp'), ('logN',)); print(f'   {lab:6s}{y} ordinary hosts: isolated {a[0]}, compact {a[1]} (with richness {r[0]}, {r[1]}) | CG beyond both {b[2]}')
