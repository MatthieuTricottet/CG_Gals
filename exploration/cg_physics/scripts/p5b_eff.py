"""Probe 5b - same efficiencies, with a field reference cut at the same absolute magnitude as
each satellite's host (M_r <= M_BGG + 3), so that the loss of passive low-mass galaxies is identical."""
from base import *
from scipy.spatial import cKDTree
d=load(); pc=d['pc']; f=pd.read_pickle('field.pkl')
lt=pd.read_csv(os.environ.get('LIM_TEMPEL','/Users/matt/Astrophysics/CG_Gals_old/data/Lim-Tempel_Gals.csv'),usecols=['objid','M_r','z','rmag'],dtype={'objid':'int64'}).drop_duplicates('objid').set_index('objid')
f['M_r']=f.objid.map(lt.M_r); f['zc']=f.objid.map(lt.z); f=f.dropna(subset=['M_r']); f=f[f.lgm.between(8.8,11.7)]
f['E']=np.where(f.p_E>0.5,1.0,np.where(f.p_S>0.5,0.0,np.nan)); f=f.sort_values('lgm').reset_index(drop=True)
f.to_pickle('field2.pkl'); print('field with M_r',len(f))
m=f.lgm.to_numpy(); Mr=f.M_r.to_numpy(); q=f.Q.to_numpy(); e=f.E.to_numpy()
def ref(mass,lim,y,dm=0.1):
    out=np.full(len(mass),np.nan)
    for i,(a,l) in enumerate(zip(mass,lim)):
        lo,hi=np.searchsorted(m,[a-dm,a+dm]); k=(Mr[lo:hi]<=l)&np.isfinite(y[lo:hi]); 
        if k.sum()>=15: out[i]=y[lo:hi][k].mean()
    return out
s=pc[pc.eligible&(pc.rank_M>1)&pc.mass.between(9,11.6)].copy()
s['fq']=ref(s.mass.to_numpy(),(s.M_BGG+3).to_numpy(),q); s['fe']=ref(s.mass.to_numpy(),(s.M_BGG+3).to_numpy(),e)
s[['objid','fq','fe']].to_pickle('fieldref.pkl')
pool=d['pool']; inp=s.host.isin(pool.host)
sets={'CG':s[s.objid.isin(d['cg'].objid)],'matched cores':s[s.objid.isin(d['cores'].objid)],'ordinary R<150':s[inp&(s.r<150)],'ordinary 150-300':s[inp&s.r.between(150,300)],'ordinary 300-600':s[inp&s.r.between(300,600)],'ordinary >600':s[inp&(s.r>600)],'CG hosts, outside':s[s.host.isin(d['cg'].host)&~s.objid.isin(d['cg'].objid)]}
rng=np.random.default_rng(5); res=[]
def eff(v,col,fc):
    v=v.dropna(subset=[col,fc]); y=v[col].to_numpy(float); e0=v[fc].to_numpy(float); ids=np.unique(v.host); pos=np.searchsorted(ids,v.host)
    st=lambda w:(np.sum(w*y)/w.sum(),np.sum(w*e0)/w.sum()); a,b=st(np.ones(len(v))); B=[]
    for _ in range(2000):
        w=rng.multinomial(len(ids),np.ones(len(ids))/len(ids))[pos].astype(float)
        if w.sum()>0: x,yy=st(w); B.append((x-yy)/(1-yy))
    return len(v),a,b,(a-b)/(1-b),*np.quantile(B,[.16,.84,.025,.975])
for lab,lo,hi in [('9-10',9,10),('10-10.5',10,10.5),('>10.5',10.5,11.6),('all',9,11.6)]:
    print('\nmass',lab)
    for nm,v in sets.items():
        w=v[v.mass.between(lo,hi)]; r=eff(w,'Q','fq'); t=eff(w,'E','fe'); res.append((lab,nm,*r,*t))
        print(f"  {nm:20s} nQ={r[0]:4d} fQ={r[1]:.2f} field {r[2]:.2f} eps_q={r[3]:+.2f} [{r[6]:+.2f},{r[7]:+.2f}] | nE={t[0]:4d} fE={t[1]:.2f} field {t[2]:.2f} eps_E={t[3]:+.2f} [{t[6]:+.2f},{t[7]:+.2f}]")
pd.DataFrame(res,columns='mass set nQ fQ fQf eq eq16 eq84 eqlo eqhi nE fE fEf ee ee16 ee84 eelo eehi'.split()).to_csv('eff.csv',index=False)
