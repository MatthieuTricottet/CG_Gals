from base import *
from hcg import *
from src.cores import hickson as H
from src.cores.common import COSMO
d=load(); pc=d['pc']; h=pd.read_pickle('host.pkl')
lim=H.lim_catalogue(); tree=H._lim_tree(); logl=lim.set_index('objid').logL
e=pc[pc.eligible].sort_values(['host','M_r']).copy()
hosts=np.sort(e.host.unique()); dat={}
for hh,g in e.groupby('host'):
    b=g.iloc[0]; assert b.rank_M==1
    p=H.tangent(g.RA,g.Dec,b.RA,b.Dec); kpc=COSMO.angular_diameter_distance(b.Yang_z_CMB_group).to_value('kpc')*np.pi/180/3600
    idx=tree.query_ball_point(H._unit(b.RA,b.Dec),2*np.sin(np.deg2rad(min(3000/kpc/3600,8))/2)); o=lim.iloc[idx]; o=o[(o.limgroup!=hh)&(np.abs(C*(o.z-b.z))<2000)]
    lb=float(logl.get(b.objid,np.log10(b.Lum)-0.32))
    dat[hh]=dict(p=p,mag=g.rmag.to_numpy(),cz=C*g.z.to_numpy(),ext=H.tangent(o.RA,o.Dec,b.RA,b.Dec),edm=-2.5*(o.logL.to_numpy()-lb),ecz=C*o.z.to_numpy(),kpc=kpc,r200=b.r200,halo=b.halo,N=len(g))
pickle.dump(dat,open('hostdat.pkl','wb'))
obs={}
for hh,q in dat.items():
    n,r,mu=search(q['p'][None],q['mag'],q['cz'],q['ext'],q['edm'],q['ecz']); obs[hh]=(n[0],r[0]*q['kpc'],mu[0])
obs=pd.DataFrame(obs,index=['n','rg','mu']).T; obs['cls']=h.cls; obs['Nelig']=[dat[k]['N'] for k in obs.index]
obs.to_pickle('obsflag.pkl')
print('hosts with a BGG-centred HMCG-like configuration:',(obs.n>0).sum(),'of',len(obs)); print(pd.crosstab(obs.cls,obs.n>0))
print('multiplicity of passing:',obs[obs.n>0].n.value_counts().to_dict())
