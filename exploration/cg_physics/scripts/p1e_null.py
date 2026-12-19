"""Calibrate the circularity: under the null (one profile for all hosts) what obs/exp ratio is
found when the hosts that pass the CG criteria are removed from the pool that supplies radii?
Also the power: add a fraction of genuinely concentrated hosts and see when the test notices."""
from base import *
from hcg import *
dat=pickle.load(open('hostdat.pkl','rb')); d=load(); pc=d['pc']
hosts=list(dat); sat=pc[pc.eligible&(pc.rank_M>1)]; sat=sat[sat.host.isin(hosts)]
xr0=(sat.r/sat.r200).to_numpy(); sh=sat.host.to_numpy(); sN=np.log10(sat.Nelig.to_numpy()); sM=sat.halo.to_numpy()
win={hh:[np.flatnonzero((np.abs(sN-np.log10(q['N']))<0.08*f)&(np.abs(sM-q['halo'])<0.15*f)&(sh!=hh)) for f in (1,1.5,2,3,5,8,20)] for hh,q in dat.items()}
own={hh:np.flatnonzero(sh==hh) for hh in hosts}
def draw(x,use,nr,rng,keep=None):
    """expected flags for every host; x: radii of every satellite slot, use: boolean mask of slots allowed"""
    out={}; rad={}
    for hh,q in dat.items():
        for m in win[hh]:
            m=m[use[m]]
            if len(m)>=60: break
        k=q['N']-1; rr=x[rng.choice(m,(nr,k))]; ph=rng.uniform(0,2*np.pi,(nr,k)); s=rr*q['r200']/q['kpc']
        xy=np.zeros((nr,k+1,2)); xy[:,1:,0]=s*np.cos(ph); xy[:,1:,1]=s*np.sin(ph); out[hh]=search(xy,q['mag'],q['cz'],q['ext'],q['edm'],q['ecz'])[0]>0; rad[hh]=rr
    return out,rad
rng=np.random.default_rng(77); allu=np.ones(len(sh),bool); R=[]
for t in range(60):
    f,rad=draw(xr0,allu,1,rng); nm=sum(v[0] for v in f.values())
    x=xr0.copy()
    for hh in hosts: x[own[hh]]=rad[hh][0]
    ps=np.array([hh for hh in hosts if f[hh][0]]); use=~np.isin(sh,ps)
    a,_=draw(x,allu,25,rng); b,_=draw(x,use,25,rng)
    ea=np.mean(np.sum(list(a.values()),0)); eb=np.mean(np.sum(list(b.values()),0)); R.append((nm,ea,eb,nm/ea,nm/eb))
R=np.array(R); print('null universes: N_CG',R[:,0].mean(),'±',R[:,0].std(),' ratio incl',R[:,3].mean().round(3),'±',R[:,3].std().round(3),' ratio excl',R[:,4].mean().round(3),'±',R[:,4].std().round(3))
print('observed: ratio incl 1.08, ratio excl 1.46 ; null 95% range excl',np.quantile(R[:,4],[.025,.5,.975]).round(2),' p(excl>=1.46)=',np.mean(R[:,4]>=1.46))
np.save('null.npy',R)
