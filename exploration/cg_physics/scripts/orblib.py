"""Universal orbit library for satellites in an NFW halo (units r200, v200, r200/v200 = 1/(10 H0))."""
import numpy as np
H0=70.; TUNIT=977.8/(10*H0)      # Gyr: r200/v200 for a mean density of 200 times critical
def mnfw(y): return np.log1p(y)-y/(1+y)
def sigma_iso(cdm,rho,xg):
    """isotropic Jeans: rho sigma^2 = int_x^inf rho M/x^2 dx"""
    M=mnfw(cdm*xg)/mnfw(cdm); f=rho*M/xg**2; I=np.zeros_like(xg); seg=.5*(f[1:]+f[:-1])*np.diff(xg); I[:-1]=np.cumsum(seg[::-1])[::-1]
    return np.sqrt(I/np.maximum(rho,1e-30))
def library(n,cg=1.5,xt=2.0,cdm=5.,fv=1.0,tmix=8.,tout=9.,dtout=0.0143,nsub=8,seed=1):
    """returns t (nt,), pos (nt,n,3), vel (nt,n,3) float32"""
    rng=np.random.default_rng(seed); xg=np.geomspace(1e-3,6,6000)
    rho=1/(xg*(1+cg*xg)**2)/(1+(xg/xt)**8)
    cum=np.concatenate([[0],np.cumsum(.5*(rho[1:]*xg[1:]**2+rho[:-1]*xg[:-1]**2)*np.diff(xg))]); x=np.interp(rng.uniform(0,1,n)*cum[-1],cum,xg)
    s=np.interp(x,xg,sigma_iso(cdm,rho,xg)); 
    def iso(a):
        u=rng.normal(size=(n,3)); u/=np.linalg.norm(u,axis=1)[:,None]; return u*a[:,None]
    p=iso(x); phi=lambda r:-np.log1p(cdm*r)/(r*mnfw(cdm)); v=rng.normal(size=(n,3))*s[:,None]; vesc=np.sqrt(-2*phi(x))
    for _ in range(50):
        bad=np.linalg.norm(v,axis=1)>.95*vesc
        if not bad.any(): break
        v[bad]=rng.normal(size=(bad.sum(),3))*s[bad][:,None]
    def acc(p):
        r=np.sqrt((p**2).sum(1)+1e-6); return -(mnfw(cdm*r)/mnfw(cdm)/r**3)[:,None]*p*fv**2
    v=v*fv; h=dtout/nsub; nt=int(tout/dtout); P=np.empty((nt,n,3),np.float32); V=np.empty((nt,n,3),np.float32)
    a=acc(p)
    for _ in range(int(tmix/h)):
        v+=.5*h*a; p+=h*v; a=acc(p); v+=.5*h*a
    for i in range(nt):
        P[i]=p; V[i]=v
        for _ in range(nsub):
            v+=.5*h*a; p+=h*v; a=acc(p); v+=.5*h*a
    return np.arange(nt)*dtout*TUNIT,P,V
