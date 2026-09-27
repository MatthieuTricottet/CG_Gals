"""A4c: strong-Halpha deficit (Sect. 3.5) — reproduction of the hard-coded adjusted ORs and
physical stress tests (AGN/LINER emission, aperture/bulge, S0 proxies, timescale diagnostics)."""
import numpy as np, pandas as pd, warnings
from scipy.stats import fisher_exact
from ac_common import *
warnings.simplefilter('ignore')
obj = load_pickle(); f = build_frame(obj)
def _id(col): return col.map(lambda v: int(float(v)) if False else (int(v) if isinstance(v, str) and v.strip() not in ('', 'nan', '0') else pd.NA)).astype('Int64')
sz = pd.read_csv(f'{DATA}/sdss_size_columns.csv', dtype={'dr7objid': str, 'objid': str}); sz['dr7objid'] = _id(sz.dr7objid); sz['objid'] = _id(sz.objid).astype('int64'); sz = sz.drop_duplicates('objid')
sim = pd.read_csv(f'{DATA}/simard2011_subset.csv', dtype={'dr7objid': str}); sim['dr7objid'] = _id(sim.dr7objid); sim = sim.dropna(subset=['dr7objid']).drop_duplicates('dr7objid')
idx = pd.read_csv(f'{DATA}/galspecindx_dr12.csv').drop_duplicates('specobjid')
f = f.merge(sz[['objid','dr7objid','petroR50_r','petroR90_r','psfWidth_r']], on='objid', how='left')
f = f.merge(sim[['dr7objid','ng','e','PpS','Rhlr']], on='dr7objid', how='left')
f = f.merge(idx[['specobjid','d4000_n','d4000_n_err']], on='specobjid', how='left')
assert len(f) == 6076, len(f)
f['C'] = f.petroR90_r / f.petroR50_r
f['d4000'] = f.d4000_n.where((f.d4000_n > 0.5) & (f.d4000_n < 3) & (f.d4000_n_err > 0))
f['fib_cov'] = np.log10(1.5 / f.petroR50_r)          # fraction of R50 covered by the 3" fibre (log)
# BPT 3-class as in the paper (Kewley01 / Kauffmann03)
x, y = f.log_NII_Ha, f.log_OIII_Hb
ka = (y > 0.61/(x-0.05)+1.3) | (x >= 0.05); ke = (y > 0.61/(x-0.47)+1.19) | (x >= 0.47)
f['bpt'] = np.where(x.notna() & y.notna(), np.where(ke, 'AGN', np.where(ka, 'Comp', 'SF')), 'unclass')
print('== raw strong-Halpha fractions (paper: 32/41/43/57%, Fisher p 0.01, 0.002, <1e-4) ==')
for s_ in SAMPLES:
    v = f.loc[f['sample']==s_, 'ha_strong'].dropna(); print(f"  {s_:10s} {v.mean():.3f} (n={len(v)})", end='')
    if s_ != 'CG4':
        a = f.loc[f.is_CG4==1,'ha_strong'].dropna(); print(f"  Fisher p={fisher_exact([[a.sum(),len(a)-a.sum()],[v.sum(),len(v)-v.sum()]]).pvalue:.2g}")
    else: print()
def run(label, sub_fn, X, STD, y='ha_strong'):
    out = []
    for c in CONTROLS:
        sub = sub_fn(f[f['sample'].isin(['CG4', c])])
        try:
            r = logit_cluster(sub, y, X, standardize=STD); out.append(f"{r['OR']:.2f} [{r['lo']:.2f},{r['hi']:.2f}] p={r['p']:.2g} n={r['n']}")
        except Exception as e:
            out.append(f'fail {e}')
    print(f"  {label:62s} | " + ' | '.join(out))
print('\n== adjusted strong-Halpha ORs (CG4 vs CB / CC / RG4); paper (hard-coded): 0.55, 0.65, 0.56 ==')
run('logM + E  (E/S only, clustered by physical group)', lambda d: d, ['is_CG4','logM','E'], ['logM'])
run('logM + E + sat', lambda d: d, ['is_CG4','logM','E','sat'], ['logM'])
run('full Table-4 covariates + E', lambda d: d, ['is_CG4','logM','E','sat','z','logLq','sigma_v'], ['logM','z','logLq','sigma_v'])
run('satellites: full covariates + E', lambda d: d[d.sat==1], ['is_CG4','logM','E','z','logLq','sigma_v'], ['logM','z','logLq','sigma_v'])
run('logM + continuous p_E, p_S', lambda d: d[d.p_E.notna()], ['is_CG4','logM','p_E','p_S'], ['logM'])
run('logM + E + sSFR class Q', lambda d: d, ['is_CG4','logM','E','Q'], ['logM'])
print('  -- emission-line contamination --')
run('exclude BPT AGN (Kewley) ', lambda d: d[d.bpt!='AGN'], ['is_CG4','logM','E'], ['logM'])
run('exclude BPT AGN+composites', lambda d: d[~d.bpt.isin(['AGN','Comp'])], ['is_CG4','logM','E'], ['logM'])
print('  -- aperture / bulge (central-fibre EW) --')
run('logM + E + concentration C', lambda d: d, ['is_CG4','logM','E','C'], ['logM','C'])
run('logM + E + log(1.5"/R50) fibre coverage', lambda d: d, ['is_CG4','logM','E','fib_cov'], ['logM','fib_cov'])
run('logM + E + Sersic n (Simard)', lambda d: d, ['is_CG4','logM','E','ng'], ['logM','ng'])
print('  -- S0 proxies (E-class split by flattening / two-component need) --')
run('GZ1-S only: logM', lambda d: d[d.gz=='S'], ['is_CG4','logM'], ['logM'])
run('GZ1-E only: logM', lambda d: d[d.gz=='E'], ['is_CG4','logM'], ['logM'])
run('GZ1-E & round (Simard e<0.3): logM', lambda d: d[(d.gz=='E') & (d.e < 0.3)], ['is_CG4','logM'], ['logM'])
run('GZ1-E & flattened (e>=0.3): logM', lambda d: d[(d.gz=='E') & (d.e >= 0.3)], ['is_CG4','logM'], ['logM'])
run('logM + E + e + ng + PpS', lambda d: d, ['is_CG4','logM','E','e','ng','PpS'], ['logM','e','ng','PpS'])
print('\n== Is the E-class excess made of flattened / two-component (S0-like) systems? ==')
for lab, cond in [('E & e<0.3 (round)', lambda d: (d.gz=='E') & (d.e<0.3)), ('E & e>=0.3 (flattened)', lambda d: (d.gz=='E') & (d.e>=0.3)),
                  ('E & PpS<0.32 (B+D needed)', lambda d: (d.gz=='E') & (d.PpS<0.32))]:
    fr = f[f.sat==1].pipe(lambda d: d[d.gz.isin(['E','S']) & d.e.notna()]).assign(k=lambda d: cond(d).astype(float)).groupby('sample').k.mean()
    print(f"  satellites with Simard fit: frac {lab:28s}: " + ' '.join(f"{k}={v:.3f}" for k, v in fr.items()))
Xc = ['is_CG4','logM','z','logLq','sigma_v']; STD = ['logM','z','logLq','sigma_v']
for lab, cond in [('round E (e<0.3) vs S', lambda d: np.where(d.gz=='S', 0., np.where((d.gz=='E')&(d.e<0.3), 1., np.nan))),
                  ('flattened E (e>=0.3) vs S', lambda d: np.where(d.gz=='S', 0., np.where((d.gz=='E')&(d.e>=0.3), 1., np.nan)))]:
    g = f[f.sat==1].copy(); g['yy'] = cond(g)
    out = []
    for c in CONTROLS:
        r = logit_cluster(g[g['sample'].isin(['CG4',c])], 'yy', Xc, standardize=STD); out.append(f"{r['OR']:.2f} [{r['lo']:.2f},{r['hi']:.2f}] p={r['p']:.2g}")
    print(f"  satellite OR, {lab:26s}: " + ' | '.join(out))
print('\n== Timescale diagnostic: weak Halpha with young stars (EW>-3 A & Dn4000<1.5) at fixed mass & morphology ==')
f['weak_young'] = np.where(f.h_alpha_eqw.notna() & f.d4000.notna(), ((f.h_alpha_eqw > -3) & (f.d4000 < 1.5)).astype(float), np.nan)
for s_ in SAMPLES:
    v = f.loc[f['sample']==s_,'weak_young'].dropna(); print(f"  {s_:10s} fraction={v.mean():.3f} (n={len(v)}, k={int(v.sum())})")
run('weak-Halpha & Dn4000<1.5: logM + E', lambda d: d, ['is_CG4','logM','E'], ['logM'], y='weak_young')
print('\n  Among sSFR-classified star-forming galaxies: Halpha EW and Dn4000 at fixed mass (OLS, clustered)')
import statsmodels.formula.api as smf
g = f[(f.Q==0)].copy(); g['logEW'] = np.log10((-g.h_alpha_eqw).clip(lower=0.1))
for c in CONTROLS:
    sub = g[g['sample'].isin(['CG4',c])].dropna(subset=['logEW','logM','E','d4000'])
    m1 = smf.ols('logEW ~ is_CG4 + logM + E', sub).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(sub.phys)[0]})
    m2 = smf.ols('d4000 ~ is_CG4 + logM + E', sub).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(sub.phys)[0]})
    print(f"  SF only {c:10s} dlog(-EW)={m1.params['is_CG4']:+.3f}+-{m1.bse['is_CG4']:.3f} (p={m1.pvalues['is_CG4']:.2g}); dDn4000={m2.params['is_CG4']:+.3f}+-{m2.bse['is_CG4']:.3f} (p={m2.pvalues['is_CG4']:.2g}); n={len(sub)}")
print('\n  BPT class fractions:')
print(f.groupby('sample').bpt.value_counts(normalize=True).unstack().round(3).to_string())
f.to_csv('a4c_frame.csv', index=False)
