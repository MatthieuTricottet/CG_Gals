"""Expected number of Hickson-like groups if satellites are independent draws from the mean profile."""
from base import *
from hcg import *
import time
dat=pickle.load(open('hostdat.pkl','rb')); obs=pd.read_pickle('obsflag.pkl'); d=load(); pc=d['pc']
sat=pc[pc.eligible&(pc.rank_M>1)]; xr=(sat.r/sat.r200).to_numpy(); sh=sat.host.to_numpy(); sN=np.log10(sat.Nelig.to_numpy()); sM=sat.halo.to_numpy()
rng=np.random.default_rng(2026); nr=500; resA={}; resB={}; radA={}; radB={}; t0=time.time()
for hh,q in dat.items():
    R=np.hypot(*q['p'].T)[1:]; k=len(R); N,M=np.log10(q['N']),q['halo']
    for f in (1,1.5,2,3,5,8):
        m=(np.abs(sN-N)<0.08*f)&(np.abs(sM-M)<0.15*f)&(sh!=hh)
        if m.sum()>=60: break
    ph=rng.uniform(0,2*np.pi,(nr,k))
    for name,rr,store,rs in [('A',np.broadcast_to(R,(nr,k)),resA,radA),('B',rng.choice(xr[m],(nr,k))*q['r200']/q['kpc'],resB,radB)]:
        xy=np.zeros((nr,k+1,2)); xy[:,1:,0]=rr*np.cos(ph); xy[:,1:,1]=rr*np.sin(ph)
        n,r,mu=search(xy,q['mag'],q['cz'],q['ext'],q['edm'],q['ecz']); store[hh]=n; rs[hh]=r*q['kpc']
A=pd.DataFrame(resA); B=pd.DataFrame(resB); pickle.dump((A,B,pd.DataFrame(radA),pd.DataFrame(radB)),open('cgexp.pkl','wb')); print('time',time.time()-t0)
def line(lab,hh):
    o=(obs.n.reindex(hh)>0).sum(); a=(A[hh]>0).sum(1); b=(B[hh]>0).sum(1)
    print(f"{lab:26s} hosts {len(hh):4d} observed {o:4d} ({o/len(hh):.3f}) | azimuth {a.mean():6.1f}±{a.std():4.1f} | universal profile {b.mean():6.1f}±{b.std():4.1f}  obs/exp {o/b.mean():.2f}")
al=obs.index; line('all',al)
for lo,hi in [(4,4),(5,5),(6,7),(8,10),(11,15),(16,200)]: line(f'Nelig {lo}-{hi}',al[obs.Nelig.between(lo,hi)])
hal=pd.Series({k:v['halo'] for k,v in dat.items()})
for lo,hi in [(12,12.95),(12.95,13.2),(13.2,13.5),(13.5,15)]: line(f'halo {lo}-{hi}',al[hal.reindex(al).between(lo,hi)])
for k in (4,5,6,7):
    print('n=',k,'observed',(obs.n==k).sum(),' azimuth',round((A==k).sum(1).mean(),1),' profile',round((B==k).sum(1).mean(),1),'±',round((B==k).sum(1).std(),1))
print('median radius of passing: observed',obs[obs.n>0].rg.median(),' profile',np.nanmedian(pd.DataFrame(radB).to_numpy()))
