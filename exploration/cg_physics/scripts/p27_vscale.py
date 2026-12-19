"""Probe 27 - orbit model with speeds recalibrated on the MEDIAN |dv| of ordinary satellites as a function of host richness (robust to interlopers)."""
from base import *
sys.path.insert(0,str(HERE))
from hcg import *
from p19_orbvar import quartet
import multiprocessing as mp, time
NORB=20000
def one(a):
    h,q,seed,nreal,fv=a; P=np.load(W+'lib_fid_P.npy',mmap_mode='r'); V=np.load(W+'lib_fid_V.npy',mmap_mode='r'); dt0=0.0143*1.3968571; dt=dt0/fv; rng=np.random.default_rng(seed); k=len(q['mag'])-1; v200=np.sqrt(4.30091e-6*10**q['halo']/q['r200']); zb=q['cz'][0]/C; nt=P.shape[0]
    duty=[];L=[];age=[];sat=[];vel=[];k0=int(4.05/dt)+1
    for r in range(nreal):
        ii=np.sort(rng.choice(NORB,k,replace=False)); p=np.asarray(P[:,ii,:],float)*q['r200']; v=fv*np.asarray(V[:,ii],float); xy=np.zeros((nt,k+1,2)); xy[:,1:]=p[...,:2]/q['kpc']; cz=np.zeros((nt,k+1))+q['cz'][0]; cz[:,1:]+=v*v200*(1+zb)
        n,rad,_=search(xy,q['mag'],cz,q['ext'],q['edm'],q['ecz']); f=n>0; duty.append(f.mean()); g=np.r_[0,f.astype(int),0]; s0=np.flatnonzero(np.diff(g)==1); e0=np.flatnonzero(np.diff(g)==-1); ok=(s0>0)&(e0<nt); L+=[(h,x) for x in (e0-s0)[ok]*dt]
        comp,nb,rg,rk=quartet(xy,q['mag'],cz,q['ext'],q['edm'],q['ecz']); R=np.hypot(p[...,0],p[...,1]); r3=np.sqrt((p**2).sum(-1)); rks=rk[:,1:]; inq=(rks<=3); incomp=inq&comp[:,None]; incg=(rks<n[:,None])&f[:,None]
        cc,cg_=[np.vstack([np.zeros((1,k)),np.cumsum(z,0)]) for z in (incomp,incg)]
        last=np.zeros(nt)
        for t in range(1,nt): last[t]=last[t-1]+1 if f[t] and f[t-1] else 0
        for t in range(k0+rng.integers(0,25),nt,50):
            if f[t]: age.append((h,last[t]*dt))
            for j in np.flatnonzero(inq[t]|incg[t]):
                ex=[(c[t+1,j]-c[t+1-int(X/dt),j])/int(X/dt) for c in (cc,cg_) for X in (1,2,4)]
                sat.append((h,comp[t],nb[t],f[t]&incg[t,j],inq[t,j],R[t,j],r3[t,j],k+1,abs(v[t,j]*v200+rng.normal(0,42)),v200,*ex))
    return h,np.mean(duty),L,age,sat
if __name__=='__main__':
    dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); s=pd.read_pickle(W+'ext_s3.pkl'); x=pd.read_pickle(W+'ext.pkl'); zb=x[x.rank_M==1].set_index('host').z
    s['dv']=C*(s.z-s.host.map(zb))/(1+s.host.map(zb)); s['v200']=np.sqrt(4.30091e-6*10**s.halo/s.r200); s['x']=s.r/s.r200; s['cgl']=(s.set!='')|((s.rkR<=s.h_n-1)&(s.h_n>0)); o=s[(s.h_n==0)&(~s.cgl)&(s.x<.5)]
    P=np.load(W+'lib_fid_P.npy',mmap_mode='r'); V=np.load(W+'lib_fid_V.npy',mmap_mode='r'); R2=np.hypot(P[::40,:,0],P[::40,:,1]).ravel(); U=V[::40].ravel(); bins=np.array([0,.06,.12,.2,.3,.4,.5]); ib=np.digitize(R2,bins)-1; rng=np.random.default_rng(1)
    # ratio of medians at identical radii, v200 and redshift errors
    edges=[(4,4),(5,5),(6,7),(8,10),(11,15),(16,30),(31,500)]; F={}
    for a,b in edges:
        g=o[o.Nelig.between(a,b)]; k=np.digitize(g.x,bins)-1; pools=[U[ib==i] for i in range(6)]; mod=lambda f:np.median(np.abs(np.concatenate([f*rng.choice(pools[i],20)*v+rng.normal(0,42,20) for i,v in zip(k,g.v200)]))/np.repeat(g.v200.to_numpy(),20))
        ob=(g.dv.abs()/g.v200).median(); fs=np.linspace(.5,1.3,33); m=np.array([mod(f) for f in fs]); c=np.polyfit(fs,m,2); r=np.roots([c[0],c[1],c[2]-ob]); r=r[(r>.4)&(r<1.4)].real; F[(a,b)]=float(r[0]) if len(r) else np.nan; bo=[(g.dv.abs()/g.v200).sample(frac=1,replace=True,random_state=i).median() for i in range(200)]; print(f'N {a}-{b}: observed median |dv|/v200 {ob:.3f}±{np.std(bo):.3f}; model at f=1 {mod(1.):.3f}; speed scale f={F[(a,b)]:.2f} (n={len(g)})',flush=True)
    fv=lambda n:next(F[(a,b)] for a,b in edges if a<=n<=b)
    jobs=[(h,q,100+i,4,fv(q['N'])) for i,(h,q) in enumerate(dat.items())]; jobs.sort(key=lambda a:-len(a[1]['mag']))
    with mp.get_context('spawn').Pool(12) as pool: res=pool.map(one,jobs,chunksize=3)
    d=np.array([r[1] for r in res]); L=np.array([b for r in res for a,b in r[2]]); age=np.array([b for r in res for a,b in r[3]]); S=pd.DataFrame(sum([r[4] for r in res],[]),columns=['host','comp','nb','cg','inq','R','r3','N','adv','v200','c1','c2','c4','g1','g2','g4'])
    o_=np.argsort(L); w=np.cumsum(L[o_])/L.sum(); wl=lambda p:L[o_][np.searchsorted(w,p)]
    print(f'expected CGs {d.sum():.0f}; duration (length-weighted) median {wl(.5):.2f} [{wl(.16):.2f}-{wl(.84):.2f}] Gyr; age median {np.median(age):.2f} [{np.quantile(age,.16):.2f}-{np.quantile(age,.84):.2f}]; older than 1 Gyr {100*(age>1).mean():.0f}%, 2 Gyr {100*(age>2).mean():.0f}%')
    q=S[S.inq]; Xm=np.column_stack([np.ones(len(q)),q.comp.astype(float),(q.nb==0).astype(float),np.log10(q.N)]+[np.log10(q.R.clip(lower=15))**k for k in (1,2,3)])
    for c,X in (('c1',1),('c2',2),('c4',4)): print(f'   differential compact exposure over the last {X} Gyr: {X*np.linalg.lstsq(Xm,q[c],rcond=None)[0][1]:+.2f} Gyr')
    c=S[S.cg]; ob=s[s.cgl]; print('CG members |dv|/v200 median: model %.3f, observed %.3f; km/s: model %.0f, observed %.0f'%((c.adv/c.v200).median(),(ob.dv.abs()/ob.v200).median(),c.adv.median(),ob.dv.abs().median()))
    print('r3D median %.0f, R median %.0f, r3D>2R %.2f, r3D>400 %.2f'%(c.r3.median(),c.R.median(),(c.r3>2*c.R).mean(),(c.r3>400).mean()))
    S.to_pickle(W+'orb_vs_sat.pkl'); np.savez(W+'orb_vs.npz',L=L,age=age,duty=d,hosts=np.array([r[0] for r in res]),F=np.array(list(F.values())))
