"""Probe 26b - velocities of CG satellites relative to ordinary satellites at the same R, richness, BGG luminosity and redshift (2269 hosts)."""
from base import *
from scipy.spatial import cKDTree
from scipy.optimize import minimize_scalar
C=299792.458; rng=np.random.default_rng(5)
s=pd.read_pickle(W+'ext_s3.pkl'); x=pd.read_pickle(W+'ext.pkl'); zb=x[x.rank_M==1].set_index('host').z; s['dv']=C*(s.z-s.host.map(zb))/(1+s.host.map(zb)); s['v200']=np.sqrt(4.30091e-6*10**s.halo/s.r200); s['like']=s.set!=''
allh=s.like|(s.rkR<=s.h_n-1)&(s.h_n>0); s['cgl']=allh; from src.cores.common import hmcg_members
o=s[~s.cgl&(s.h_n==0)]
F=lambda v:np.column_stack([np.log10(v.Nelig)/.08,v.M_BGG/.3,np.log10(v.r.clip(lower=15))/.1,v.zb/.01]); T=cKDTree(F(o))
def sig(d):   # robust Gaussian + wide-tail scale: ML for a Gaussian of dispersion s convolved with 42 km/s errors, truncated tails via median
    return np.sqrt(max((np.median(np.abs(d))/.6745)**2-42**2,1.))
def ratio(te,nb=600,k=15):
    D,I=T.query(F(te),k=k); ok=D[:,k-1]<3.; te=te[ok]; I=I[ok]; a=te.dv.to_numpy(); c=o.dv.to_numpy()[I]; r0=np.log10(sig(a)/sig(c.ravel())); rr0=np.log10(np.sqrt(np.mean(np.clip(np.abs(a),0,1000)**2))/np.sqrt(np.mean(np.clip(np.abs(c),0,1000)**2))); h=te.host.to_numpy(); u,kk=np.unique(h,return_inverse=True); idx=[np.flatnonzero(kk==i) for i in range(len(u))]; B=[]
    for _ in range(nb):
        j=np.concatenate([idx[i] for i in rng.integers(0,len(u),len(u))]); B.append((np.log10(sig(a[j])/sig(c[j].ravel())),np.log10(np.sqrt(np.mean(np.clip(np.abs(a[j]),0,1000)**2))/np.sqrt(np.mean(np.clip(np.abs(c[j]),0,1000)**2)))))
    e=np.std(B,0); return f'sigma(CG) {sig(a):.0f} vs {sig(c.ravel()):.0f} km/s: {r0:+.3f}±{e[0]:.3f} dex (median-based), {rr0:+.3f}±{e[1]:.3f} dex (rms) n={len(a)}'
print('all CG-like (309 hosts)      ',ratio(s[s.cgl])); print('the 75                       ',ratio(s[s.set=='A paper 75'])); print('independent (B+C)            ',ratio(s[s.set.isin(['B HMCG outside volume','C CG-like, not in HMCG'])])); print('R<100 kpc                    ',ratio(s[s.cgl&(s.r<100)])); print('compact, not isolated        ',ratio(s[s.comp0]))
print('by richness (CG-like)'); 
for a,b in [(4,4),(5,6),(7,10),(11,60)]: print(f'   N {a}-{b}',ratio(s[s.cgl&s.Nelig.between(a,b)]))
# what a bound dense system would give, with the same hosts: halo mass enclosed within the group radius only
v=s[s.cgl].copy(); rad=v.h_rg.clip(lower=30); m=lambda a:np.log1p(5*a)-5*a/(1+5*a); s1=np.sqrt(4.30091e-6*10**v.halo*m(rad/v.r200)/m(1.)/rad/3); print('expected for a bound system virialised at the group radius: sigma_1D/v200 median %.2f against %.2f for the equilibrium halo population at the same R'%((s1/v.v200).median(),.73))
print('ordinary satellites R<0.3 r200: median |dv|/v200 by N_elig',{(a,b):round((o[(o.Nelig.between(a,b))&(o.r<.3*o.r200)].dv.abs()/o[(o.Nelig.between(a,b))&(o.r<.3*o.r200)].v200).median(),3) for a,b in [(4,5),(6,8),(9,15),(16,60)]})
