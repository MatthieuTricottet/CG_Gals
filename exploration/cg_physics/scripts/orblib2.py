"""Orbit library with constant anisotropy and optional velocity scaling (extends orblib)."""
import numpy as np
from orblib import mnfw, TUNIT
def library(n,cg=1.5,xt=2.0,cdm=5.,fv=1.0,beta=0.,tmix=8.,tout=9.,dtout=0.0143,nsub=8,seed=1):
    rng=np.random.default_rng(seed); xg=np.geomspace(1e-3,6,6000); rho=1/(xg*(1+cg*xg)**2)/(1+(xg/xt)**8)
    cum=np.concatenate([[0],np.cumsum(.5*(rho[1:]*xg[1:]**2+rho[:-1]*xg[:-1]**2)*np.diff(xg))]); x=np.interp(rng.uniform(0,1,n)*cum[-1],cum,xg)
    M=mnfw(cdm*xg)/mnfw(cdm); f=xg**(2*beta)*rho*M/xg**2; I=np.zeros_like(xg); seg=.5*(f[1:]+f[:-1])*np.diff(xg); I[:-1]=np.cumsum(seg[::-1])[::-1]; sr=np.sqrt(I/np.maximum(xg**(2*beta)*rho,1e-30)); s=np.interp(x,xg,sr)
    u=rng.normal(size=(n,3)); u/=np.linalg.norm(u,axis=1)[:,None]; p=u*x[:,None]; w=rng.normal(size=(n,3)); w-=(w*u).sum(1)[:,None]*u; w/=np.linalg.norm(w,axis=1)[:,None]; t2=np.cross(u,w)
    phi=lambda r:-np.log1p(cdm*r)/(r*mnfw(cdm)); vesc=np.sqrt(-2*phi(x)); k=np.sqrt(1-beta)
    def draw(m): return rng.normal(size=m),k*rng.normal(size=m),k*rng.normal(size=m)
    a1,a2,a3=draw(n); 
    for _ in range(60):
        bad=s*np.sqrt(a1**2+a2**2+a3**2)>.95*vesc
        if not bad.any(): break
        b=draw(bad.sum()); a1[bad],a2[bad],a3[bad]=b
    v=(u*a1[:,None]+w*a2[:,None]+t2*a3[:,None])*s[:,None]*fv
    def acc(p):
        r=np.sqrt((p**2).sum(1)+1e-6); return -(mnfw(cdm*r)/mnfw(cdm)/r**3)[:,None]*p*fv**2
    h=dtout/nsub; nt=int(tout/dtout); P=np.empty((nt,n,3),np.float32); V=np.empty((nt,n),np.float32); a=acc(p)
    for _ in range(int(tmix/h)):
        v+=.5*h*a; p+=h*v; a=acc(p); v+=.5*h*a
    for i in range(nt):
        P[i]=p; V[i]=v[:,2]
        for _ in range(nsub):
            v+=.5*h*a; p+=h*v; a=acc(p); v+=.5*h*a
    return np.arange(nt)*dtout*TUNIT,P,V
