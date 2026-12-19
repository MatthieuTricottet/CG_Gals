"""Orbit model of the compact phase: every parent host keeps its richness, magnitudes, r200, redshift and
sky surroundings; satellites orbit in an NFW halo (equilibrium, isotropic, calibrated on the observed
projected profile and velocity dispersion profile).  The HMCG criteria are applied every 20 Myr."""
from base import *
sys.path.insert(0,str(HERE))
from orblib import *
from hcg import *
import multiprocessing as mp, time

NORB=30000; NREAL=12; TOUT=9.0
def one(a):
    hh,q,seed=a; P=np.load(W+'lib_P.npy',mmap_mode='r'); V=np.load(W+'lib_V.npy',mmap_mode='r'); rng=np.random.default_rng(seed); out=[]
    k=len(q['mag'])-1; v200=np.sqrt(4.30091e-6*10**q['halo']/q['r200']); zb=q['cz'][0]/C
    for r in range(NREAL):
        ii=np.sort(rng.choice(NORB,k,replace=False)); p=np.asarray(P[:,ii,:],float); v=np.asarray(V[:,ii,2],float); nt=len(p)
        kp=p*q['r200']; xy=np.zeros((nt,k+1,2)); xy[:,1:]=kp[...,:2]/q['kpc']; cz=np.zeros((nt,k+1))+q['cz'][0]; cz[:,1:]+=v*v200*(1+zb)
        n,rad,mu=search(xy,q['mag'],cz,q['ext'],q['edm'],q['ecz'])
        n0,rad0,_=search(xy,q['mag'],cz,q['ext'][:0],q['edm'][:0],q['ecz'][:0],ratio=0.)      # compact but isolation ignored
        R=np.hypot(kp[...,0],kp[...,1]); r3=np.sqrt((kp**2).sum(-1)); z=kp[...,2]
        out.append(dict(host=hh,n=n.astype(np.int8),rad=(rad*q['kpc']).astype(np.float32),n0=n0.astype(np.int8),rad0=(rad0*q['kpc']).astype(np.float32),R=R.astype(np.float32),r3=r3.astype(np.float32),z=z.astype(np.float32),dv=(v*v200).astype(np.float32),xy=kp[...,:2].astype(np.float32)))
    return hh,out
if __name__=='__main__':
    t0=time.time(); t,P,V=library(NORB,1.5,2.0,5.,tout=TOUT,seed=77); np.save(W+'lib_P.npy',P); np.save(W+'lib_V.npy',V); np.save(W+'lib_t.npy',t); print('library',P.shape,time.time()-t0)
    dat=pickle.load(open('hostdat.pkl','rb')); jobs=[(hh,q,1000+i) for i,(hh,q) in enumerate(dat.items())]; jobs.sort(key=lambda a:-len(a[1]['mag']))
    res={}
    with mp.get_context('spawn').Pool(12) as pool:
        for hh,o in pool.imap_unordered(one,jobs,chunksize=2): res[hh]=o
    pickle.dump((t,res),open(W+'orbit.pkl','wb'),protocol=4); print('done',time.time()-t0)
