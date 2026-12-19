"""Robustness of the expected number of CGs: who supplies the radii, how they are scaled,
whether luminosity and velocity travel with the radius."""
from base import *
from hcg import *
dat=pickle.load(open('hostdat.pkl','rb')); obs=pd.read_pickle('obsflag.pkl'); d=load(); pc=d['pc']; h=pd.read_pickle('host.pkl')
sat=pc[pc.eligible&(pc.rank_M>1)].copy(); sat['dm']=sat.rmag-sat.host.map(pc[pc.rank_M==1].set_index('host').rmag); sat['dv']=C*(sat.z-sat.host.map(pc[pc.rank_M==1].set_index('host').z))
cgh=set(obs.index[obs.n>0]); cls=sat.host.map(h.cls)
def run(poolmask,scale='r200',joint=False,seed=1,nr=300,dN=0.08,dM=0.15,label=''):
    S=sat[poolmask]; xr=(S.r/S.r200 if scale=='r200' else S.r).to_numpy(); sh=S.host.to_numpy(); sN=np.log10(S.Nelig.to_numpy()); sM=S.halo.to_numpy(); dm=S.dm.to_numpy(); dv=S.dv.to_numpy()
    rng=np.random.default_rng(seed); res={}
    for hh,q in dat.items():
        k=q['N']-1; N,M=np.log10(q['N']),q['halo']
        for f in (1,1.5,2,3,5,8,20):
            m=np.flatnonzero((np.abs(sN-N)<dN*f)&(np.abs(sM-M)<dM*f)&(sh!=hh))
            if len(m)>=60: break
        pick=rng.choice(m,(nr,k)); rr=xr[pick]*(q['r200'] if scale=='r200' else 1)/q['kpc']; ph=rng.uniform(0,2*np.pi,(nr,k))
        xy=np.zeros((nr,k+1,2)); xy[:,1:,0]=rr*np.cos(ph); xy[:,1:,1]=rr*np.sin(ph)
        if joint: mag=np.c_[np.full(nr,q['mag'][0]),q['mag'][0]+dm[pick]]; cz=np.c_[np.full(nr,q['cz'][0]),q['cz'][0]+dv[pick]]
        else: mag,cz=q['mag'],q['cz']
        res[hh]=search(xy,mag,cz,q['ext'],q['edm'],q['ecz'])[0]
    B=pd.DataFrame(res)>0; b=B.sum(1); nel=pd.Series({k:v['N'] for k,v in dat.items()})
    med=np.median([np.median(nel[B.columns[r]]) for r in B.to_numpy()]) 
    print(f"{label:58s} expected {b.mean():6.1f}±{b.std():4.1f}  obs/exp {112/b.mean():.2f}  median Nelig of expected CG hosts {med:.0f}")
    return B
allm=np.ones(len(sat),bool)
run(allm,label='all hosts, r200 scaling (reference)')
run(allm,joint=True,label='all hosts, magnitude and velocity travel with radius')
run(allm,scale='kpc',label='all hosts, radii in kpc')
run((cls!='CG75').to_numpy(),label='without the 75 CG hosts')
run(~sat.touch_hmcg.to_numpy(),label='622 ordinary hosts only (no HMCG member)')
run(~sat.host.isin(cgh).to_numpy(),label='without any host that passes the criteria (112)')
run(allm,dN=0.16,dM=0.3,label='wider richness and mass window')
print('observed median Nelig of passing hosts',obs[obs.n>0].Nelig.median(),' all hosts',obs.Nelig.median())
