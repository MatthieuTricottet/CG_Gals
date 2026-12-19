"""Vectorised HMCG criteria for BGG-centred configurations of one host (many realisations)."""
import itertools, numpy as np
C=299792.458
def circles(P):
    """Smallest enclosing circle for P (nreal,n,2): centre (nreal,2), radius (nreal,)."""
    nr,n,_=P.shape; best=np.full(nr,np.inf); cen=np.zeros((nr,2))
    def upd(c,r):
        nonlocal best,cen
        inside=(np.hypot(P[...,0]-c[:,None,0],P[...,1]-c[:,None,1])<=r[:,None]*(1+1e-9)).all(1)&np.isfinite(r)
        k=inside&(r<best); best=np.where(k,r,best); cen=np.where(k[:,None],c,cen)
    for i,j in itertools.combinations(range(n),2):
        c=.5*(P[:,i]+P[:,j]); upd(c,np.hypot(*(P[:,i]-c).T))
    for i,j,k in itertools.combinations(range(n),3):
        a,b,c=P[:,i],P[:,j],P[:,k]
        D=2*(a[:,0]*(b[:,1]-c[:,1])+b[:,0]*(c[:,1]-a[:,1])+c[:,0]*(a[:,1]-b[:,1]))
        with np.errstate(divide='ignore',invalid='ignore'):
            a2,b2,c2=(a**2).sum(1),(b**2).sum(1),(c**2).sum(1)
            ux=(a2*(b[:,1]-c[:,1])+b2*(c[:,1]-a[:,1])+c2*(a[:,1]-b[:,1]))/D; uy=(a2*(c[:,0]-b[:,0])+b2*(a[:,0]-c[:,0])+c2*(b[:,0]-a[:,0]))/D
        o=np.stack([ux,uy],1); r=np.hypot(*(a-o).T); r=np.where(np.abs(D)<1e-12,np.inf,r); upd(np.nan_to_num(o),r)
    return cen,best
def search(xy,mag,cz,ext_xy,ext_dm,ext_cz,nmax=8,tol=0.3,mu_max=26.33,ratio=3.0):
    """xy: (nreal,k+1,2) arcsec, index 0 = BGG at the origin, all eligible members; mag, cz (nreal,k+1) or (k+1,).
    Returns dict of arrays (nreal,): n of the smallest passing configuration (0 if none) and its radius."""
    nr,K,_=xy.shape; mag=np.broadcast_to(mag,(nr,K)); cz=np.broadcast_to(cz,(nr,K))
    R=np.hypot(xy[...,0],xy[...,1]); o=np.argsort(R,axis=1); I=np.arange(nr)[:,None]
    xy=xy[I,o]; mag=mag[I,o]; cz=cz[I,o]
    out=np.zeros(nr,int); rad=np.full(nr,np.nan); muo=np.full(nr,np.nan)
    for n in range(4,min(K,nmax)+1):
        P=xy[:,:n]; c,r=circles(P); rb=mag[:,:n].min(1); vm=np.median(cz[:,:n],axis=1)
        mu=-2.5*np.log10(np.sum(10**(-0.4*mag[:,:n]),1)/(np.pi*r**2))
        ok=(mu<=mu_max)&(rb<=14.77)&(np.abs(cz[:,:n]-vm[:,None]).max(1)<=1000)&(mag[:,:n].max(1)<=rb+3.0+0.05)
        if K>n:
            q=np.hypot(xy[:,n:,0]-c[:,None,0],xy[:,n:,1]-c[:,None,1]); bad=(q<ratio*r[:,None])&(mag[:,n:]<=rb[:,None]+3-tol)&(np.abs(cz[:,n:]-vm[:,None])<=1000); ok&=~bad.any(1)
        if len(ext_xy):
            q=np.hypot(ext_xy[None,:,0]-c[:,None,0],ext_xy[None,:,1]-c[:,None,1]); bad=(q<ratio*r[:,None])&(ext_dm[None,:]<=(rb-mag.min(1))[:,None]+3-tol)&(np.abs(ext_cz[None,:]-vm[:,None])<=1000); ok&=~bad.any(1)
        k=ok&(out==0); out=np.where(k,n,out); rad=np.where(k,r,rad); muo=np.where(k,mu,muo)
    return out,rad,muo
