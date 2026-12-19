"""Orbit model on the 2269 extended hosts, with variants: duty cycle, ages, exposure, 3D depth."""
from base import *
sys.path.insert(0,str(HERE))
from orblib2 import library
from hcg import *
import multiprocessing as mp, time
NORB=20000
def quartet(xy,mag,cz,ext,edm,ecz):
    nt,K,_=xy.shape; mag=np.broadcast_to(mag,(nt,K)); R=np.hypot(xy[...,0],xy[...,1]); o=np.argsort(R,1); I=np.arange(nt)[:,None]; x2=xy[I,o]; m2=mag[I,o]; c2=cz[I,o]
    c,r=circles(x2[:,:4]); rb=m2[:,:4].min(1); vm=np.median(c2[:,:4],1); mu=-2.5*np.log10(np.sum(10**(-.4*m2[:,:4]),1)/(np.pi*r**2)); nb=np.zeros(nt,int)
    if K>4: q=np.hypot(x2[:,4:,0]-c[:,None,0],x2[:,4:,1]-c[:,None,1]); nb+=((q<3*r[:,None])&(m2[:,4:]<=rb[:,None]+2.7)&(np.abs(c2[:,4:]-vm[:,None])<=1000)).sum(1)
    if len(ext): q=np.hypot(ext[None,:,0]-c[:,None,0],ext[None,:,1]-c[:,None,1]); nb+=((q<3*r[:,None])&(edm[None]<=(rb-mag.min(1))[:,None]+2.7)&(np.abs(ecz[None]-vm[:,None])<=1000)).sum(1)
    rk=np.argsort(o,1); return mu<=26.33,nb,r,rk
def one(a):
    h,q,seed,nreal,tag=a; P=np.load(W+f'lib_{tag}_P.npy',mmap_mode='r'); V=np.load(W+f'lib_{tag}_V.npy',mmap_mode='r'); dt=0.0143*1.3968571; rng=np.random.default_rng(seed); k=len(q['mag'])-1; v200=np.sqrt(4.30091e-6*10**q['halo']/q['r200']); zb=q['cz'][0]/C; nt=P.shape[0]
    duty=[];L=[];age=[];sat=[];k0=int(4.05/dt)
    for r in range(nreal):
        ii=np.sort(rng.choice(NORB,k,replace=False)); p=np.asarray(P[:,ii,:],float)*q['r200']; v=np.asarray(V[:,ii],float); xy=np.zeros((nt,k+1,2)); xy[:,1:]=p[...,:2]/q['kpc']; cz=np.zeros((nt,k+1))+q['cz'][0]; cz[:,1:]+=v*v200*(1+zb)
        n,rad,_=search(xy,q['mag'],cz,q['ext'],q['edm'],q['ecz']); f=n>0; duty.append(f.mean()); g=np.r_[0,f.astype(int),0]; s0=np.flatnonzero(np.diff(g)==1); e0=np.flatnonzero(np.diff(g)==-1); ok=(s0>0)&(e0<nt); L+=list((e0-s0)[ok]*dt)
        comp,nb,rg,rk=quartet(xy,q['mag'],cz,q['ext'],q['edm'],q['ecz']); R=np.hypot(p[...,0],p[...,1]); r3=np.sqrt((p**2).sum(-1)); rks=rk[:,1:]; inq=(rks<=3); incomp=inq&comp[:,None]; incg=(rks<n[:,None])&f[:,None]; deep=r3<200
        cc,cg_,cd=[np.vstack([np.zeros((1,k)),np.cumsum(z,0)]) for z in (incomp,incg,deep)]
        last=np.zeros(nt); 
        for t in range(1,nt): last[t]=last[t-1]+1 if f[t] and f[t-1] else 0
        for t in range(k0+rng.integers(0,25),nt,50):
            if f[t]: age.append(last[t]*dt)
            for j in np.flatnonzero(inq[t]|incg[t]):
                ex=[ (c[t+1,j]-c[t+1-int(X/dt),j])/int(X/dt) for c in (cc,cg_,cd) for X in (1,2,4)]
                sat.append((h,comp[t],nb[t],f[t]&incg[t,j],inq[t,j],R[t,j],r3[t,j],k+1,*ex))
    return h,np.mean(duty),L,age,sat
def summary(tag,par,nreal=4):
    t0=time.time(); t,P,V=library(NORB,seed=11,**par); np.save(W+f'lib_{tag}_P.npy',P); np.save(W+f'lib_{tag}_V.npy',V); R2=np.hypot(P[::40,:,0],P[::40,:,1]).ravel(); u=V[::40].ravel(); sx=[np.sqrt(np.mean(u[(R2>=a)&(R2<b)]**2)) for a,b in ((0,.15),(.15,.3),(.3,.5),(.5,.8),(.8,1.2))]
    dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); jobs=[(h,q,100+i,nreal,tag) for i,(h,q) in enumerate(dat.items())]; jobs.sort(key=lambda a:-len(a[1]['mag']))
    with mp.get_context('spawn').Pool(12) as pool: res=pool.map(one,jobs,chunksize=3)
    d=np.array([r[1] for r in res]); L=np.array(sum([r[2] for r in res],[])); age=np.array(sum([r[3] for r in res],[])); S=pd.DataFrame(sum([r[4] for r in res],[]),columns=['host','comp','nb','cg','inq','R','r3','N','c1','c2','c4','g1','g2','g4','d1','d2','d4'])
    o=np.argsort(L); w=np.cumsum(L[o])/L.sum(); wl=lambda p:L[o][np.searchsorted(w,p)]
    # differential exposure at fixed projected distance and richness
    q=S[S.inq]; Xm=np.column_stack([np.ones(len(q)),q.comp.astype(float),(q.nb==0).astype(float),np.log10(q.N)]+[np.log10(q.R.clip(lower=15))**k for k in (1,2,3)]); dif={c:np.linalg.lstsq(Xm,q[c],rcond=None)[0][1:3] for c in ('c1','c2','c4','d4')}
    c=S[S.cg]; out=dict(tag=tag,**par,xq=np.quantile(R2,[.05,.25,.5]).round(3).tolist(),sig=np.round(sx,2).tolist(),ncg=d.sum(),mean_ep=L.mean(),med_ep=np.median(L),lw50=wl(.5),lw16=wl(.16),lw84=wl(.84),age50=np.median(age),age16=np.quantile(age,.16),age84=np.quantile(age,.84),f1=(age>1).mean(),f2=(age>2).mean(),r3med=c.r3.median(),Rmed=c.R.median(),f3_2R=(c.r3>2*c.R).mean(),f400=(c.r3>400).mean(),g4=c.g4.mean(),c4=c.c4.mean(),dc1=dif['c1'][0],dc2=2*dif['c2'][0],dc4=4*dif['c4'][0],iso_d4=dif['d4'][1],comp_d4=dif['d4'][0])
    if tag=='fid': S.to_pickle(W+'orb_ext_sat.pkl'); np.savez(W+'orb_ext.npz',L=L,age=age,duty=d,hosts=np.array([r[0] for r in res]))
    print(tag,{k:(round(v,3) if isinstance(v,(float,np.floating)) else v) for k,v in out.items() if k!='tag'},f'{time.time()-t0:.0f}s',flush=True); return out
if __name__=='__main__':
    V=[('fid',{}),('beta03',dict(beta=.3)),('betam03',dict(beta=-.3)),('c3',dict(cdm=3.)),('c8',dict(cdm=8.)),('slow',dict(fv=.85)),('fast',dict(fv=1.15)),('conc',dict(cg=3.)),('wide',dict(cg=1.0))]
    pd.DataFrame([summary(t,p) for t,p in V]).to_csv(W+'orb_variants.csv',index=False)
