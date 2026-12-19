"""Probe 1 - are compact cores the Poisson tail of the ordinary satellite distribution?
Every host keeps its own number of eligible satellites, halo mass and magnitudes.  Satellite radii
(in r200) are drawn from satellites of other hosts of similar richness and halo mass; azimuths are
uniform.  (a) Only azimuths are scrambled; (b) radii and azimuths are redrawn."""
from base import *
from src.cores.common import projected_kpc
d=load(); pc=d['pc']; h=pd.read_pickle('host.pkl')
e=pc[pc.eligible].copy()
# tangent-plane offsets in kpc around the BGG
dec0=np.deg2rad(e.Dec_BGG); dra=np.deg2rad((e.RA-e.RA_BGG+180)%360-180); x=dra*np.cos(np.deg2rad(e.Dec)); y=np.deg2rad(e.Dec-e.Dec_BGG); th=np.hypot(x,y); ok=th>0
e['x']=np.where(ok,x/np.where(ok,th,1)*e.r,0); e['y']=np.where(ok,y/np.where(ok,th,1)*e.r,0)
hosts=e.host.unique(); sat=e[e.rank_M>1]
meta=e.groupby('host')[['Nelig','halo','r200']].first()
def dbar(xy,n):
    p=np.vstack([[0,0],xy[np.argsort(np.hypot(*xy.T))[:n-1]]]); i,j=np.triu_indices(n,1); return np.hypot(*(p[i]-p[j]).T).mean()
obs4=pd.Series({hh:dbar(g[['x','y']].to_numpy(),4) for hh,g in sat.groupby('host')})
xr=(sat.r/sat.r200).to_numpy(); sh=sat.host.to_numpy(); sN=np.log10(sat.Nelig.to_numpy()); sM=sat.halo.to_numpy()
rng=np.random.default_rng(11)
pools={}
for hh in hosts:
    N,M=np.log10(meta.Nelig[hh]),meta.halo[hh]
    for k in (1,1.5,2,3,5):
        m=(np.abs(sN-N)<0.08*k)&(np.abs(sM-M)<0.15*k)&(sh!=hh)
        if m.sum()>=60: break
    pools[hh]=xr[m]
nreal=400; n4a={}; n4b={}
for hh,g in sat.groupby('host'):
    R=g.r.to_numpy(); k=len(R); r2=meta.r200[hh]
    ph=rng.uniform(0,2*np.pi,(nreal,k)); A=np.stack([R*np.cos(ph),R*np.sin(ph)],-1)
    rr=rng.choice(pools[hh],(nreal,k))*r2; B=np.stack([rr*np.cos(ph),rr*np.sin(ph)],-1)
    n4a[hh]=[dbar(a,4) for a in A]; n4b[hh]=[dbar(b,4) for b in B]
A=pd.DataFrame(n4a); B=pd.DataFrame(n4b); pickle.dump((obs4,A,B,meta),open('poisson.pkl','wb'))
print('Observed vs expected number of hosts with a quartet core of mean separation below d')
for lim in (60,80,100,125,150,200,250,300,400):
    o=(obs4<lim).sum(); a=(A<lim).sum(1); b=(B<lim).sum(1)
    print(f"  d4<{lim:3d} kpc: observed {o:4d} | azimuth scrambled {a.mean():6.1f}±{a.std():4.1f} | universal profile {b.mean():6.1f}±{b.std():4.1f}  ratio {o/b.mean():.2f}")
print('by richness, d4<200 kpc')
for lo,hi in [(4,4),(5,5),(6,7),(8,10),(11,15),(16,200)]:
    hh=meta.index[meta.Nelig.between(lo,hi)]; o=(obs4[hh]<200); b=(B[hh]<200).sum(1); a=(A[hh]<200).sum(1)
    print(f"  Nelig {lo}-{hi}: hosts {len(hh):4d} observed {o.sum():3d} ({o.mean():.2f}) expected {b.mean():5.1f}±{b.std():3.1f} ({b.mean()/len(hh):.2f}); azimuth {a.mean():5.1f}±{a.std():3.1f}")
