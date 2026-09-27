"""A8: spot-checks of textual claims in Sect. 2-3 (Tables 1-3, Fisher tests, BGG models,
Control4C projection/interloper test, mass-stratified Kitagawa)."""
import numpy as np, pandas as pd, warnings, itertools
from scipy.stats import fisher_exact
from astropy.cosmology import Planck15; import astropy.units as u
from ac_common import *
warnings.simplefilter('ignore')
obj = load_pickle(); f = build_frame(obj)
print('== Table 3 counts ==')
print(pd.crosstab(f['sample'], f.gz).to_string())
print('\n== Sect. 3.1 Fisher tests on E/(E+S) ==')
for scope, sel in [('all', lambda d: d), ('BGG', lambda d: d[d.sat==0]), ('sat', lambda d: d[d.sat==1]), ('SF only (sSFR)', lambda d: d[d.Q==0]), ('SF sat only', lambda d: d[(d.Q==0)&(d.sat==1)])]:
    cg = sel(f[f.is_CG4==1]); a = [int(cg.E.sum()), int((cg.E==0).sum())]
    out = []
    for c in CONTROLS:
        ct = sel(f[f['sample']==c]); b = [int(ct.E.sum()), int((ct.E==0).sum())]
        out.append(f"{c}: {b[0]/(sum(b)):.3f} p={fisher_exact([a,b]).pvalue:.2g}")
    print(f"  {scope:15s} CG4 fE={a[0]/sum(a):.3f} (n={sum(a)}) | " + ' | '.join(out))
print('\n== BGG-only adjusted E models (not tabulated in the paper) ==')
X = ['is_CG4','logM','z','logLq','sigma_v']; STD = ['logM','z','logLq','sigma_v']
for c in CONTROLS:
    print(f"  {c:10s} BGG: {fmt(logit_cluster(f[f['sample'].isin(['CG4',c]) & (f.sat==0)], 'E', X, standardize=STD))}")
print('\n== Table 1: median of the six pairwise projected separations (kpc) ==')
def med_rij(g):
    ra, de = np.deg2rad(g.RA.values), np.deg2rad(g.Dec.values)
    hav = np.sin((de[:,None]-de[None,:])/2)**2 + np.cos(de[:,None])*np.cos(de[None,:])*np.sin((ra[:,None]-ra[None,:])/2)**2
    th = 2*np.arcsin(np.sqrt(np.clip(hav,0,1))); iu = np.triu_indices(len(g), 1)
    return np.median(th[iu]) * Planck15.angular_diameter_distance(g.z.mean()).to(u.kpc).value
R = f.groupby(['sample','uid']).apply(med_rij, include_groups=False).rename('Rij').reset_index()
for s in SAMPLES:
    x = R.loc[R['sample']==s,'Rij']; print(f"  {s:10s} {x.median():.0f} ({x.quantile(.25):.0f}-{x.quantile(.75):.0f})")
print('\n== Line-of-sight interloper test: satellites by |v - v_BGG| / sigma_host ==')
pg = pd.read_csv(f'{DATA}/PC_Groups.csv')[['Group','Vdisp','r_200_kpc']].rename(columns={'Vdisp':'sig_host'})
f['host_key'] = f.host_lim.astype(float)
f = f.merge(pg.rename(columns={'Group':'host_key'}), on='host_key', how='left')
vb = f[f.rank_M==1].set_index('uid').z
f['dv'] = C*np.abs(f.z - f.uid.map(vb))/(1+f.uid.map(vb))
f['dv_norm'] = f.dv / f.sig_host
s = f[f.sat==1]
print(s.groupby('sample').dv_norm.describe(percentiles=[.5,.9])[['50%','90%','count']].round(2).to_string())
print('  fraction of satellites with |dv|/sigma_host > 1.5:', s.groupby('sample').apply(lambda d: round((d.dv_norm>1.5).mean(),3), include_groups=False).to_dict())
for thr in [1.0, 1.5]:
    ss = s[s.dv_norm <= thr]
    out = [f"{c}: {fmt(logit_cluster(ss[ss['sample'].isin(['CG4',c])], 'E', X, standardize=STD))}" for c in CONTROLS]
    print(f"  satellites with |dv|/sigma_host<={thr}:\n    " + '\n    '.join(out))
print('\n== Mass-stratified Kitagawa (all galaxies): conditional term at fixed GZ1 class x mass tercile ==')
fm = f[f.Q.notna() & f.gz.isin(['E','S','U']) & f.logM.notna()].copy()
fm['mb'] = pd.cut(fm.logM, [0, 10.2, 10.6, 13])
def kit(a, b):
    cells = list(itertools.product(['E','S','U'], fm.mb.cat.categories))
    na = np.array([((a.gz==g)&(a.mb==m)).sum() for g,m in cells], float); qa = np.array([a.loc[(a.gz==g)&(a.mb==m),'Q'].sum() for g,m in cells])
    nb = np.array([((b.gz==g)&(b.mb==m)).sum() for g,m in cells], float); qb = np.array([b.loc[(b.gz==g)&(b.mb==m),'Q'].sum() for g,m in cells])
    ok = (na>0)&(nb>0); wa, wb = na/na.sum(), nb/nb.sum(); ra = np.divide(qa,na,out=np.zeros_like(qa),where=na>0); rb = np.divide(qb,nb,out=np.zeros_like(qb),where=nb>0)
    cond = ((wa+wb)/2*(ra-rb))[ok].sum()/(((wa+wb)/2)[ok].sum()); return cond
rng = np.random.default_rng(3)
for scope in ['all','sat']:
    base = fm if scope=='all' else fm[fm.sat==1]; cg = base[base.is_CG4==1]
    for c in CONTROLS:
        ct = base[base['sample']==c]; obs = kit(cg, ct)
        ug, uc = cg.uid.unique(), ct.uid.unique(); gi = {k: v for k, v in cg.groupby('uid')}; ci = {k: v for k, v in ct.groupby('uid')}
        bs = [kit(pd.concat([gi[k] for k in rng.choice(ug, len(ug))]), pd.concat([ci[k] for k in rng.choice(uc, len(uc))])) for _ in range(400)]
        print(f"  [{scope}] vs {c:10s} conditional (morph x mass) = {obs:+.3f}  [{np.quantile(bs,.025):+.3f},{np.quantile(bs,.975):+.3f}]")
