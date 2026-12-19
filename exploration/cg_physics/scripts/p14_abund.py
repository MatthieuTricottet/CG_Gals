"""Probe 14 - abundance of Hickson-like configurations in the extended (r_BGG<=14.77) sample: observed versus random draws of the ordinary satellite profile."""
from base import *
sys.path.insert(0,str(HERE))
from hcg import *
from src.cores import hickson as H
from src.cores.common import COSMO, hmcg_members
import multiprocessing as mp, time

def job(a):
    hh,q,pool,nr,seed=a; rng=np.random.default_rng(seed); n,r,mu=search(q['p'][None],q['mag'],q['cz'],q['ext'],q['edm'],q['ecz']); k=len(q['mag'])-1; ph=rng.uniform(0,2*np.pi,(nr,k)); R=np.hypot(*q['p'].T)[1:]
    out=[]
    for rr in (np.broadcast_to(R,(nr,k)),rng.choice(pool,(nr,k))*q['r200']/q['kpc']):
        xy=np.zeros((nr,k+1,2)); xy[:,1:,0]=rr*np.cos(ph); xy[:,1:,1]=rr*np.sin(ph); m,rg,_=search(xy,q['mag'],q['cz'],q['ext'],q['edm'],q['ecz']); out.append((m.astype(np.int8),(rg*q['kpc']).astype(np.float32)))
    return hh,(n[0],r[0]*q['kpc'],mu[0]),out
if __name__=='__main__':
    t0=time.time(); x=pd.read_pickle(W+'ext.pkl'); x['halo']=x.logM_180-0.1404; x['r200']=10**(x.halo/3-1.68085); e=x[x.eligible].copy(); e=e[e.Nelig<=250]
    lim=H.lim_catalogue(); tree=H._lim_tree(); logl=lim.set_index('objid').logL; dat={}
    for hh,g in e.groupby('host'):
        g=g.sort_values('rank_M'); b=g.iloc[0]; p=H.tangent(g.RA,g.Dec,b.RA,b.Dec); kpc=COSMO.angular_diameter_distance(b.Yang_z_CMB_group).to_value('kpc')*np.pi/180/3600
        idx=tree.query_ball_point(H._unit(b.RA,b.Dec),2*np.sin(np.deg2rad(min(3000/kpc/3600,8))/2)); o=lim.iloc[idx]; o=o[(o.limgroup!=hh)&(np.abs(C*(o.z-b.z))<2000)]; lb=float(logl.get(b.objid,np.log10(b.Lum)-0.32))
        dat[hh]=dict(p=p,mag=g.rmag.to_numpy(),cz=C*g.z.to_numpy(),ext=H.tangent(o.RA,o.Dec,b.RA,b.Dec),edm=-2.5*(o.logL.to_numpy()-lb),ecz=C*o.z.to_numpy(),kpc=kpc,r200=b.r200,halo=b.halo,N=len(g),z=b.z,MB=b.M_BGG)
    print('hosts',len(dat),time.time()-t0); pickle.dump(dat,open(W+'ext_hostdat.pkl','wb'))
    sat=e[e.rank_M>1]; xr=(sat.r/sat.r200).to_numpy(); sh=sat.host.to_numpy(); sN=np.log10(sat.Nelig.to_numpy()); sM=sat.halo.to_numpy(); jobs=[]
    for i,(hh,q) in enumerate(dat.items()):
        for f in (1,1.5,2,3,5,8):
            m=(np.abs(sN-np.log10(q['N']))<0.08*f)&(np.abs(sM-q['halo'])<0.15*f)&(sh!=hh)
            if m.sum()>=60: break
        jobs.append((hh,q,xr[m],300,7000+i))
    jobs.sort(key=lambda a:-len(a[1]['mag']))
    with mp.get_context('spawn').Pool(12) as pool: R=pool.map(job,jobs,chunksize=4)
    obs=pd.DataFrame({h:o for h,o,_ in R},index=['n','rg','mu']).T; A=pd.DataFrame({h:o[0][0] for h,_,o in R}); B=pd.DataFrame({h:o[1][0] for h,_,o in R}); rB=np.concatenate([o[1][1] for _,_,o in R])
    obs['N']=[dat[k]['N'] for k in obs.index]; obs['z']=[dat[k]['z'] for k in obs.index]; obs['halo']=[dat[k]['halo'] for k in obs.index]; obs['MB']=[dat[k]['MB'] for k in obs.index]; pickle.dump((obs,A,B),open(W+'ext_abund.pkl','wb'))
    cg=pd.read_pickle(W+'ext_cg.pkl'); touch=set(e.host[e.objid.isin(hmcg_members().objid)]); obs['hm']=obs.index.isin(cg.host); obs['touch']=obs.index.isin(touch)
    print('HMCG aligned hosts recovered by the search:',(obs.n[obs.hm]>0).sum(),'of',obs.hm.sum()); print('CG-like total',(obs.n>0).sum(),' not touching any HMCG',((obs.n>0)&~obs.touch).sum())
    def line(lab,hh):
        o=(obs.n.reindex(hh)>0).sum(); a=(A[hh]>0).sum(1); b=(B[hh]>0).sum(1); print(f"{lab:22s} hosts {len(hh):4d} observed {o:4d} ({o/len(hh):.3f}) | azimuth {a.mean():6.1f}±{a.std():4.1f} | universal profile {b.mean():6.1f}±{b.std():4.1f} obs/exp {o/b.mean():.2f}")
    al=obs.index; line('all',al)
    for lo,hi in [(4,4),(5,5),(6,7),(8,10),(11,15),(16,30),(31,250)]: line(f'Nelig {lo}-{hi}',al[obs.N.between(lo,hi)])
    for lo,hi in [(0,.03),(.03,.0452),(.0452,.06),(.06,.09)]: line(f'z {lo}-{hi}',al[obs.z.between(lo,hi)])
    for k in (4,5,6,7,8): print('n=',k,'observed',(obs.n==k).sum(),' profile',round((B==k).sum(1).mean(),1),'±',round((B==k).sum(1).std(),1))
    print('radius median obs',obs[obs.n>0].rg.median(),' expected',np.nanmedian(rB),time.time()-t0)
