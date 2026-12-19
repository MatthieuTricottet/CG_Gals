"""Flags for the extended sample: compact without isolation, and neighbour counts on several scales."""
from base import *
sys.path.insert(0,str(HERE))
from hcg import *
import multiprocessing as mp

def job(a):
    h,q=a; n,r,mu=search(q['p'][None],q['mag'],q['cz'],q['ext'],q['edm'],q['ecz']); n0,r0,mu0=search(q['p'][None],q['mag'],q['cz'],q['ext'][:0],q['edm'][:0],q['ecz'][:0],ratio=0.)
    R=np.hypot(*q['p'].T)*q['kpc']; v=q['cz']-np.median(q['cz']); v=v/(1+q['z']); s=np.sort(v); k=len(s); i=np.arange(1,k); sg=np.sqrt(np.pi)/(k*(k-1))*np.sum(i*(k-i)*np.diff(s))
    return h,n[0],r[0]*q['kpc'],n0[0],r0[0]*q['kpc'],sg,(R[1:]<150).sum(),(R[1:]<300).sum(),(R[1:]<500).sum()
if __name__=='__main__':
    dat=pickle.load(open(W+'ext_hostdat.pkl','rb'))
    with mp.get_context('spawn').Pool(10) as p: R=p.map(job,list(dat.items()),chunksize=20)
    f=pd.DataFrame(R,columns=['host','n','rg','n0','rg0','sig','n150','n300','n500']).set_index('host'); f.to_pickle(W+'ext_flags.pkl'); print(pd.crosstab(f.n>0,f.n0>0)); print(f.groupby([f.n>0,f.n0>0])[['rg0','sig','n150','n300','n500']].median())
