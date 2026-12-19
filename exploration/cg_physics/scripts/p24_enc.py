"""Probe 24 - in the orbit model: 3D nearest-neighbour distance and speed of CG satellites, and the rate of close (<30 kpc) encounters."""
from base import *

sys.path.insert(0,str(HERE))
from hcg import *
import multiprocessing as mp
def one(a):
    h,q,seed=a; P=np.load(W+'lib_fid_P.npy',mmap_mode='r'); V=np.load(W+'lib_fid_V.npy',mmap_mode='r'); rng=np.random.default_rng(seed); dt=0.0143*1.3968571; k=len(q['mag'])-1; v200=np.sqrt(4.30091e-6*10**q['halo']/q['r200']); zb=q['cz'][0]/C; out=[]; frac=[]
    for r in range(3):
        ii=np.sort(rng.choice(P.shape[1],k,replace=False)); p=np.asarray(P[:,ii,:],float)*q['r200']; v=np.asarray(V[:,ii],float); nt=len(p); xy=np.zeros((nt,k+1,2)); xy[:,1:]=p[...,:2]/q['kpc']; cz=np.zeros((nt,k+1))+q['cz'][0]; cz[:,1:]+=v*v200*(1+zb)
        n,_,_=search(xy,q['mag'],cz,q['ext'],q['edm'],q['ecz']); R=np.hypot(p[...,0],p[...,1]); rk=np.argsort(np.argsort(R,1),1); full=np.zeros((nt,k+1,3)); full[:,1:]=p
        for t in range(0,nt,10):
            if n[t]==0 and t%50: continue
            D=np.sqrt(((full[t,1:,None]-full[t,None])**2).sum(-1)); D[np.arange(k),np.arange(k)+1]=np.inf; nn3=D.min(1); D2=np.hypot(full[t,1:,None,0]-full[t,None,:,0],full[t,1:,None,1]-full[t,None,:,1]); D2[np.arange(k),np.arange(k)+1]=np.inf; nn2=D2.min(1); m=rk[t]<max(n[t]-1,0)
            for j in range(k): out.append((bool(n[t]>0 and m[j]),R[t,j],nn2[j],nn3[j]))
    return out
if __name__=='__main__':
    dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); jobs=[(h,q,i) for i,(h,q) in enumerate(dat.items()) if q['N']<=60]
    with mp.get_context('spawn').Pool(12) as p: R=pd.DataFrame(sum(p.map(one,jobs,chunksize=5),[]),columns=['cg','R','nn2','nn3'])
    R.to_pickle(W+'enc_nn.pkl')
    c=R[R.cg]; print('CG satellites: projected nearest neighbour median %.0f kpc, 3D median %.0f kpc; <30 kpc projected %.3f, 3D %.3f; <50 kpc 3D %.3f'%(c.nn2.median(),c.nn3.median(),(c.nn2<30).mean(),(c.nn3<30).mean(),(c.nn3<50).mean())); o=R[~R.cg]; print('others: projected %.0f, 3D %.0f; <30 projected %.3f 3D %.3f'%(o.nn2.median(),o.nn3.median(),(o.nn2<30).mean(),(o.nn3<30).mean())); w=c[c.nn2<30]; print('CG satellites with a projected neighbour <30 kpc: truly <50 kpc in 3D',(w.nn3<50).mean().round(3))
