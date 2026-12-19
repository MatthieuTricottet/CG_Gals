"""Calibrate the phase-mixed tracer against the observed projected profile and velocity dispersion profile."""
from base import *
sys.path.insert(0,str(HERE))
from orblib import *
C=299792.458
d=load(); pc=d['pc']; e=pc[pc.eligible].copy(); zb=e[e.rank_M==1].set_index('host').z
s=e[e.rank_M>1].copy(); s['dv']=C*(s.z-s.host.map(zb))/(1+s.host.map(zb)); s['u']=s.dv/np.sqrt(4.30091e-6*10**s.halo/s.r200); xo=np.sort((s.r/s.r200).to_numpy())
bins=[0,.15,.3,.5,.8,1.2,2.5]
ob=[np.sqrt(np.mean(s.u[(s.r/s.r200).between(a,b)]**2)) for a,b in zip(bins[:-1],bins[1:])]
print('TUNIT Gyr',TUNIT); print('observed rms u',np.round(ob,3),'x quantiles',np.quantile(xo,[.05,.1,.25,.5,.75,.9,.95]).round(3))
for cdm in (5.,):
  for cg,xt in [(1.5,2.0),(2,1.8),(2,2.0),(3,1.8),(3,2.0),(4,2.0),(5,2.0),(5,1.8)]:
    t,P,V=library(6000,cg,xt,cdm,tout=2.,seed=3); R=np.hypot(P[...,0],P[...,1]).ravel(); u=V[...,2].ravel(); D=np.max(np.abs(np.searchsorted(np.sort(R),xo)/len(R)-np.arange(1,len(xo)+1)/len(xo)))
    m=[np.sqrt(np.mean(u[(R>=a)&(R<b)]**2)) for a,b in zip(bins[:-1],bins[1:])]
    print(cdm,cg,xt,'KS D',round(D,3),'xq',np.quantile(R,[.05,.1,.25,.5,.75,.9,.95]).round(3),'rms u',np.round(m,3))
