"""Null calibration of the extended abundance test: mock universes in which compact groups ARE random draws."""
from base import *
sys.path.insert(0,str(HERE))
from hcg import *
import multiprocessing as mp

dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); H_=list(dat); NN=np.array([dat[h]['N'] for h in H_]); HM=np.array([dat[h]['halo'] for h in H_])
def realise(h,x,rng):
    q=dat[h]; nr,k=x.shape; ph=rng.uniform(0,2*np.pi,(nr,k)); rr=x*q['r200']/q['kpc']; xy=np.zeros((nr,k+1,2)); xy[:,1:,0]=rr*np.cos(ph); xy[:,1:,1]=rr*np.sin(ph); return search(xy,q['mag'],q['cz'],q['ext'],q['edm'],q['ecz'])[0]
def pools(X,skip=None):
    """X: list of x=r/r200 arrays per host -> pool for each host"""
    keep=np.ones(len(H_),bool) if skip is None else ~skip; lab=np.concatenate([np.full(len(x),i) for i,x in enumerate(X)]); xx=np.concatenate(X); ok=keep[lab]; xx,lab=xx[ok],lab[ok]; sN,sM=np.log10(NN[lab]),HM[lab]; out=[]
    for i in range(len(H_)):
        for f in (1,1.5,2,3,5,8):
            m=(np.abs(sN-np.log10(NN[i]))<0.08*f)&(np.abs(sM-HM[i])<0.15*f)&(lab!=i)
            if m.sum()>=60: break
        out.append(xx[m])
    return out
X0=[np.hypot(*dat[h]['p'].T)[1:]*dat[h]['kpc']/dat[h]['r200'] for h in H_]
def expected(X,flag,rng,nr=30):
    r=[]
    for skip in (None,flag):
        P=pools(X,skip); r.append(sum((realise(h,rng.choice(P[i],(nr,len(X[i]))),rng)>0).mean() for i,h in enumerate(H_)))
    return r
def mock(seed):
    rng=np.random.default_rng(seed); P=pools(X0); X=[rng.choice(P[i],len(X0[i])) for i in range(len(H_))]; flag=np.array([realise(h,X[i][None],rng)[0]>0 for i,h in enumerate(H_)]); a,b=expected(X,flag,rng); return flag.sum(),a,b
if __name__=='__main__':
    obs,_,_=pickle.load(open(W+'ext_abund.pkl','rb')); flag=(obs.n.reindex(H_).to_numpy()>0); a,b=expected(X0,flag,np.random.default_rng(1),100); print('REAL: observed',flag.sum(),' expected incl. %.1f (ratio %.3f) excl. CG-like hosts %.1f (ratio %.3f)'%(a,flag.sum()/a,b,flag.sum()/b))
    with mp.get_context('spawn').Pool(12) as p: M=np.array(p.map(mock,range(96)))
    r1=M[:,0]/M[:,1]; r2=M[:,0]/M[:,2]; np.save(W+'ext_null.npy',M); print('NULL ratios incl %.3f±%.3f ; excl %.3f±%.3f (95%% %.2f-%.2f); p(excl>=obs) %.3f ; p(incl>=obs) %.3f'%(r1.mean(),r1.std(),r2.mean(),r2.std(),*np.quantile(r2,[.025,.975]),(r2>=flag.sum()/b).mean(),(r1>=flag.sum()/a).mean()))
