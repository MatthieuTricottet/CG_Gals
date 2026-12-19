"""Probe 10b - attempts to break 'morphology follows local density, quenching does not'."""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov
import multiprocessing as mp

d=load(); s=pd.read_pickle('local.pkl'); hosts=set(d['pool'].host.unique()); tr0=s[s.host.isin(hosts)].copy()
def X(v,cols): return np.column_stack([np.ones(len(v))]+[v[c] for c in cols]).astype(float)
def fit(v,y,cols,binary=True):
    v=v.dropna(subset=[y,*cols]); w=np.ones(len(v)); b=glm(X(v,cols),v[y].to_numpy(float),w,binary); V=robust_cov(X(v,cols),v[y].to_numpy(float),w,b,v.host.to_numpy(),binary); return b,np.sqrt(np.diag(V)),len(v)
# flexible nuisance: splines in R and N
for k in (-.6,-.2,.2,.5): tr0[f'lRk{k}']=np.maximum(tr0.lR-k,0)
tr0['lN2']=tr0.lN**2; tr0['lRlN']=tr0.lR*tr0.lN; tr0['m2']=tr0.m**2; tr0['MBm']=tr0.MB*tr0.m
base_=['m','zz','lR','lR2','MB','lN']; flex=['m','m2','zz','lR']+[f'lRk{k}' for k in (-.6,-.2,.2,.5)]+['MB','lN','lN2','lRlN']
hi=tr0[tr0.mass>=10]; lo=tr0[tr0.mass<10]
tr0['Z']=1
print('1) outcome by outcome, M>=10, base and flexible nuisance, measure = neighbours within 150 kpc (per SD)')
for y,bi in [('E',1),('DS',1),('ell',1),('s0',1),('sersic',1),('TType',0),('conc',0),('ng',0),('Q',1),('lssfr',0),('dn4000',0),('ha',1),('agn',1)]:
    try:
        v=hi.copy(); sc=1.
        if not bi: sc=v[y].std(); v[y]=v[y]/sc
        a=fit(v,y,base_+['ln150'],bool(bi)); f=fit(v,y,flex+['ln150'],bool(bi)); t=fit(v,y,flex+['ltid'],bool(bi)); q=fit(v,y,flex+['lds'],bool(bi))
        print(f"   {y:8s} n={a[2]:4d} base {a[0][-1]:+.3f}±{a[1][-1]:.3f} (z={a[0][-1]/a[1][-1]:+.1f}) flex {f[0][-1]:+.3f}±{f[1][-1]:.3f} (z={f[0][-1]/f[1][-1]:+.1f}) | tidal index flex z={t[0][-1]/t[1][-1]:+.1f} | nearest satellite flex z={q[0][-1]/q[1][-1]:+.1f}")
    except Exception as ex: print('   ',y,'failed',ex)
print('2) E at fixed quenching state, and Q at fixed morphology (M>=10)')
for y,c in [('E','Q'),('Q','E'),('DS','Q'),('Q','DS')]:
    b=fit(hi,y,flex+[c,'ln150']); print(f"   {y}|{c}: ln150 {b[0][-1]:+.3f}±{b[1][-1]:.3f} z={b[0][-1]/b[1][-1]:+.1f} n={b[2]}")
print('3) separation criteria: excluding satellites with a neighbour closer than 55 arcsec or 30/50 kpc')
for lim in (30,50,75):
    v=hi[hi.dsat>lim]; b=fit(v,'E',flex+['ln150']); q=fit(v,'Q',flex+['ln150']); print(f"   dsat>{lim}: E {b[0][-1]:+.3f}±{b[1][-1]:.3f} z={b[0][-1]/b[1][-1]:+.1f} n={b[2]} | Q z={q[0][-1]/q[1][-1]:+.1f}")
print('4) by distance to the BGG')
for a,bb in [(0,200),(200,400),(400,700),(700,3000)]:
    v=hi[hi.r.between(a,bb)]; b=fit(v,'E',['m','zz','lR','MB','lN','ln150']); q=fit(v,'Q',['m','zz','lR','MB','lN','ln150']); print(f"   R {a}-{bb}: E {b[0][-1]:+.3f}±{b[1][-1]:.3f} z={b[0][-1]/b[1][-1]:+.1f} n={b[2]} | Q {q[0][-1]:+.3f}±{q[1][-1]:.3f} z={q[0][-1]/q[1][-1]:+.1f}")
print('5) host fixed effects (conditional logit by host)')
from statsmodels.discrete.conditional_models import ConditionalLogit
for y in ('E','DS','sersic','Q'):
    v=hi.dropna(subset=[y]).copy(); g=v.groupby('host')[y]; v=v[(g.transform('mean')>0)&(g.transform('mean')<1)]
    c=['m','lR','lR2','ln150']; r=ConditionalLogit(v[y].to_numpy(float),v[c].to_numpy(float),groups=v.host.to_numpy()).fit(disp=0); print(f"   {y}: ln150 {r.params[-1]:+.3f}±{r.bse[-1]:.3f} z={r.params[-1]/r.bse[-1]:+.1f} (n={len(v)}, hosts {v.host.nunique()})")
