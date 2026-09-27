"""A3: galaxy-level and group-level propensity matching (Table 5, App. G), permutation and
bootstrap inference, and algorithmic sensitivity (penalised vs unpenalised propensity, greedy
order, optimal matching, sigma_v)."""
import numpy as np, pandas as pd, statsmodels.api as sm, warnings
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from ac_common import *
warnings.simplefilter('ignore')
RNG = np.random.default_rng(20260927)

f = build_frame()

def smd(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else 0.0

def propensity_logit(work, cols, penalised=True):
    Z = (work[cols] - work[cols].mean()) / work[cols].std(ddof=0).replace(0, 1)
    if penalised:
        p = LogisticRegression(max_iter=2000, random_state=20260612).fit(Z, work.is_CG4).predict_proba(Z)[:, 1]
    else:
        p = sm.GLM(work.is_CG4, sm.add_constant(Z), family=sm.families.Binomial()).fit().predict(sm.add_constant(Z))
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return np.log(p / (1 - p))

def greedy(tl, cl, caliper, order='closest', rng=None):
    D = np.abs(tl[:, None] - cl[None, :])
    if order == 'closest':
        idx = np.argsort(D.min(axis=1))
    else:
        idx = rng.permutation(len(tl))
    avail = np.ones(len(cl), bool); pairs = []
    for i in idx:
        d = np.where(avail, D[i], np.inf); j = int(np.argmin(d))
        if d[j] <= caliper:
            avail[j] = False; pairs.append((i, j))
    return pairs

def optimal(tl, cl, caliper):
    D = np.abs(tl[:, None] - cl[None, :]); big = 1e6
    Dc = np.where(D <= caliper, D, big)
    r, c = linear_sum_assignment(Dc)
    return [(i, j) for i, j in zip(r, c) if Dc[i, j] < big]

def signflip_p(d, n=9999, seed=20260612):
    rng = np.random.default_rng(seed); s = 2 * rng.integers(0, 2, (n, len(d))) - 1
    null = (s * d).mean(axis=1); return (np.sum(np.abs(null) >= abs(d.mean())) + 1) / (n + 1)

def boot_ci(t, c, n=9999, seed=20260612, blocks=None):
    rng = np.random.default_rng(seed); t = np.asarray(t, float); c = np.asarray(c, float)
    if blocks is None:
        b = np.array([np.mean(t[k] - c[k]) for k in (rng.integers(0, len(t), len(t)) for _ in range(n))])
    else:
        ub = pd.unique(blocks); mem = {u_: np.flatnonzero(blocks == u_) for u_ in ub}
        b = np.empty(n)
        for i in range(n):
            rows = np.concatenate([mem[ub[j]] for j in rng.integers(0, len(ub), len(ub))])
            b[i] = t[rows].mean() - c[rows].mean()
    lo, hi = np.quantile(b, [.025, .975]); p = min(1, 2 * min((np.sum(b <= 0) + 1) / (n + 1), (np.sum(b >= 0) + 1) / (n + 1)))
    return lo, hi, p

# ---------------- group-level per-control match (Table 5) ----------------
def group_table(label):
    x = f[f['sample'] == label]
    rows = []
    for uid, g in x.groupby('uid'):
        sats = g[g.sat == 1]; cls = sats.E.notna()
        rows.append(dict(uid=uid, phys=g.phys.iloc[0], is_CG4=int(label == 'CG4'), n_cls=int(cls.sum()),
                         n_E=int(sats.loc[cls, 'E'].sum()), z_group=g.z_grp.iloc[0],
                         logM_bgg=g.loc[g.rank_M == 1, 'logM'].iloc[0], logLq=g.logLq.iloc[0],
                         sigma_v=g.sigma_v.iloc[0], mean_sat_logM=sats.logM.mean(), cls=g.cg_class.iloc[0]))
    return pd.DataFrame(rows)

GT = {s: group_table(s) for s in SAMPLES}

def group_match(control, cols, penalised=True, method='closest', seed=None, return_pairs=False):
    w = pd.concat([GT['CG4'], GT[control]], ignore_index=True).dropna(subset=cols)
    w = w[w.n_cls > 0].reset_index(drop=True)
    w['pl'] = propensity_logit(w, cols, penalised)
    cal = 0.2 * w.pl.std(ddof=0)
    T = w[w.is_CG4 == 1].reset_index(drop=True); Cc = w[w.is_CG4 == 0].reset_index(drop=True)
    if method == 'optimal':
        pr = optimal(T.pl.values, Cc.pl.values, cal)
    else:
        pr = greedy(T.pl.values, Cc.pl.values, cal, order=method, rng=np.random.default_rng(seed))
    ti = [i for i, _ in pr]; ci = [j for _, j in pr]
    tf = (T.n_E / T.n_cls).values[ti]; cf = (Cc.n_E / Cc.n_cls).values[ci]
    out = dict(n=len(pr), delta=float(np.mean(tf - cf)))
    if return_pairs:
        out.update(T=T.iloc[ti].reset_index(drop=True), C=Cc.iloc[ci].reset_index(drop=True), tf=tf, cf=cf, cols=cols, w=w)
    return out

BASE = ['z_group', 'logM_bgg', 'logLq', 'sigma_v']
print('== Table 5 reproduction (penalised sklearn propensity, greedy closest-first, caliper 0.2 SD logit) ==')
for c in CONTROLS:
    r = group_match(c, BASE, return_pairs=True)
    lo, hi, pb = boot_ci(r['tf'], r['cf']); pp = signflip_p(r['tf'] - r['cf'])
    sm_b = {v: round(smd(r['w'].loc[r['w'].is_CG4==1, v], r['w'].loc[r['w'].is_CG4==0, v]), 2) for v in BASE}
    sm_a = {v: round(smd(r['T'][v], r['C'][v]), 2) for v in BASE + ['mean_sat_logM']}
    print(f"  {c:10s} pairs={r['n']:3d} delta={r['delta']:+.3f} CI=[{lo:+.3f},{hi:+.3f}] p_boot={pb:.3f} p_perm={pp:.4f}")
    print(f"             SMD before={sm_b}\n             SMD after ={sm_a}")
    # exact (exhaustive-like) sign-flip with more permutations for stability
    print(f"             p_perm (99,999 flips) = {signflip_p(r['tf']-r['cf'], n=99999, seed=1):.4f}")

print('\n== Algorithmic sensitivity of the group-level delta ==')
for c in CONTROLS:
    res = {}
    res['unpenalised'] = group_match(c, BASE, penalised=False)['delta']
    res['optimal'] = group_match(c, BASE, method='optimal')['delta']
    res['no_sigma_v'] = group_match(c, ['z_group', 'logM_bgg', 'logLq'])['delta']
    res['no_sigma_v_optimal'] = group_match(c, ['z_group', 'logM_bgg', 'logLq'], method='optimal')['delta']
    res['+mean_sat_logM'] = group_match(c, BASE + ['mean_sat_logM'])['delta']
    rnd = np.array([group_match(c, BASE, method='random', seed=s)['delta'] for s in range(300)])
    rnd_ns = np.array([group_match(c, ['z_group', 'logM_bgg', 'logLq'], method='random', seed=s)['delta'] for s in range(300)])
    print(f"  {c:10s} " + ' '.join(f"{k}={v:+.3f}" for k, v in res.items()))
    print(f"             random-order greedy (300 orders): with sigma_v median={np.median(rnd):+.3f} [5-95%: {np.quantile(rnd,.05):+.3f},{np.quantile(rnd,.95):+.3f}] ; without sigma_v median={np.median(rnd_ns):+.3f} [{np.quantile(rnd_ns,.05):+.3f},{np.quantile(rnd_ns,.95):+.3f}]")

# regression-based group-level alternative: binomial GLM on satellite E counts over ALL groups (no matching)
print('\n== Group-level binomial GLM on all quartets (no matching; adjusts the same 4 covariates) ==')
for c in CONTROLS:
    w = pd.concat([GT['CG4'], GT[c]]).query('n_cls>0').dropna(subset=BASE).copy()
    Z = (w[BASE] - w[BASE].mean()) / w[BASE].std(ddof=0)
    X = sm.add_constant(pd.concat([w[['is_CG4']], Z], axis=1))
    y = np.column_stack([w.n_E, w.n_cls - w.n_E])
    fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(scale='X2')  # quasi-binomial for overdispersion
    b = fit.params['is_CG4']; se = fit.bse['is_CG4']
    print(f"  {c:10s} OR={np.exp(b):.2f} [{np.exp(b-1.96*se):.2f},{np.exp(b+1.96*se):.2f}] p={fit.pvalues['is_CG4']:.3g} (quasi-binomial, dispersion={fit.scale:.2f}, groups={len(w)})")

# ---------------- galaxy-level match (App. G) ----------------
print('\n== Galaxy-level match (dedup pool; exact rank strata) ==')
pri = {'CG4': 0, 'RG4': 1, 'Control4B': 2, 'Control4C': 3}
ded = f.sort_values('sample', key=lambda s: s.map(pri), kind='stable')
ded = pd.concat([ded[ded.is_CG4 == 1], ded[ded.is_CG4 == 0].drop_duplicates('objid')]).sort_index()
print('control rows before/after dedup:', int((f.is_CG4 == 0).sum()), int((ded.is_CG4 == 0).sum()))
GCOLS = ['logM', 'z', 'rank_M', 'logLq', 'sigma_v']
def gal_match(cols, penalised=True, method='closest', seed=None):
    w = ded.dropna(subset=cols).copy()
    w['pl'] = propensity_logit(w, cols, penalised); cal = 0.2 * w.pl.std(ddof=0)
    P = []
    for r in sorted(w.loc[w.is_CG4 == 1, 'rank_M'].unique()):
        T = w[(w.is_CG4 == 1) & (w.rank_M == r)]; Cc = w[(w.is_CG4 == 0) & (w.rank_M == r)]
        pr = optimal(T.pl.values, Cc.pl.values, cal) if method == 'optimal' else greedy(T.pl.values, Cc.pl.values, cal, order=method, rng=np.random.default_rng(seed))
        P += [(T.index[i], Cc.index[j]) for i, j in pr]
    t = w.loc[[p[0] for p in P]].reset_index(drop=True); c = w.loc[[p[1] for p in P]].reset_index(drop=True)
    return t, c, w
t, c, w = gal_match(GCOLS)
print('matched CG4 galaxies:', len(t), ' kept-label composition of controls:', c['sample'].value_counts().to_dict())
bef = {v: round(abs(smd(w.loc[w.is_CG4==1, v], w.loc[w.is_CG4==0, v])), 2) for v in GCOLS}
aft = {v: round(abs(smd(t[v], c[v])), 2) for v in GCOLS}
print('|SMD| before:', bef, ' max', max(bef.values())); print('|SMD| after :', aft, ' max', max(aft.values()))
extra = {v: round(smd(t[v], c[v]), 2) for v in ['logM']}
for outcome in ['E', 'Q']:
    m = t[outcome].notna() & c[outcome].notna()
    lo, hi, p = boot_ci(t.loc[m, outcome].values, c.loc[m, outcome].values, blocks=t.loc[m, 'uid'].values)
    print(f"  {outcome}: n_pairs={int(m.sum())} delta={t.loc[m,outcome].mean()-c.loc[m,outcome].mean():+.3f} CI=[{lo:+.3f},{hi:+.3f}] p={p:.3f}  (block = CG4 group)")
ms = m = (t.rank_M > 1) & t.E.notna() & c.E.notna()
lo, hi, p = boot_ci(t.loc[m, 'E'].values, c.loc[m, 'E'].values, blocks=t.loc[m, 'uid'].values)
print(f"  E satellites: n_pairs={int(m.sum())} delta={t.loc[m,'E'].mean()-c.loc[m,'E'].mean():+.3f} CI=[{lo:+.3f},{hi:+.3f}] p={p:.3f}")
# sensitivity
for lab, kw in [('unpenalised', dict(penalised=False)), ('optimal', dict(method='optimal')), ('no sigma_v', dict()), ]:
    cols = [v for v in GCOLS if not (lab == 'no sigma_v' and v == 'sigma_v')]
    tt, cc, _ = gal_match(cols, **kw)
    m = tt.E.notna() & cc.E.notna(); ms = m & (tt.rank_M > 1)
    print(f"  [{lab}] matched={len(tt)} dE_all={tt.loc[m,'E'].mean()-cc.loc[m,'E'].mean():+.3f} dE_sat={tt.loc[ms,'E'].mean()-cc.loc[ms,'E'].mean():+.3f}")
rr = []
for s in range(100):
    tt, cc, _ = gal_match(GCOLS, method='random', seed=s); m = tt.E.notna() & cc.E.notna(); ms = m & (tt.rank_M > 1)
    rr.append((tt.loc[m,'E'].mean()-cc.loc[m,'E'].mean(), tt.loc[ms,'E'].mean()-cc.loc[ms,'E'].mean()))
rr = np.array(rr)
print(f"  random-order greedy (100): dE_all median={np.median(rr[:,0]):+.3f} [{np.quantile(rr[:,0],.05):+.3f},{np.quantile(rr[:,0],.95):+.3f}]; dE_sat median={np.median(rr[:,1]):+.3f} [{np.quantile(rr[:,1],.05):+.3f},{np.quantile(rr[:,1],.95):+.3f}]")
GT['CG4'].to_csv('a3_cg4_group_table.csv', index=False)
