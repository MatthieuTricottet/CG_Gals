"""Azimuth placebo: same radii, random azimuths -> neighbours decorrelated from morphology, nuisance structure kept."""
from base import *
import multiprocessing as mp
src=open(HERE/'p10b_check.py').read().split("tr0['Z']=1")[0].split('"""',2)[2].replace('from base import *',''); exec(src)
H=[g for _,g in tr0.groupby('host')]
def one(seed):
    rng=np.random.default_rng(seed); out=[]
    for g in H:
        R=g.r.to_numpy(); ph=rng.uniform(0,2*np.pi,len(R)); P=np.c_[R*np.cos(ph),R*np.sin(ph)]; D=np.hypot(P[:,None,0]-P[None,:,0],P[:,None,1]-P[None,:,1]); np.fill_diagonal(D,np.inf); out.append(pd.Series(np.log10(1+(D<150).sum(1)),index=g.index))
    v=tr0.assign(ln150=pd.concat(out)); v['ln150']=(v.ln150-v.ln150.mean())/v.ln150.std(); v=v[v.mass>=10]; r=[]
    for y in ('E','Q'):
        b=fit(v,y,flex+['ln150']); r+=[b[0][-1]/b[1][-1]]
    return r
if __name__=='__main__':
    with mp.get_context('spawn').Pool(12) as p: Z=np.array(p.map(one,range(300)))
    print('placebo z: E mean %.2f sd %.2f max %.2f; Q mean %.2f sd %.2f'%(Z[:,0].mean(),Z[:,0].std(),Z[:,0].max(),Z[:,1].mean(),Z[:,1].std()))
