"""Probe 15 - the low-mass effect by direct matching in the extended sample, in three independent CG sets."""
from base import *
from scipy.spatial import cKDTree

s=pd.read_pickle(W+'ext_s.pkl'); obs,_,_=pickle.load(open(W+'ext_abund.pkl','rb')); s['n_like']=s.host.map(obs.n).fillna(0).astype(int); s['rkR']=s.groupby('host').r.rank(method='first')
from src.cores.common import hmcg_members
x=pd.read_pickle(W+'ext.pkl'); touch=set(x.host[x.eligible&x.objid.isin(hmcg_members().objid)]); s['set']=''
s.loc[s.iscg&s.in75,'set']='A paper 75'; s.loc[s.iscg&~s.in75,'set']='B HMCG outside volume'; s.loc[(s.n_like>0)&(s.rkR<=s.n_like-1)&~s.host.isin(touch),'set']='C CG-like, not in HMCG'
ord_=s[~s.host.isin(touch)&(s.n_like==0)].copy(); print('ordinary satellites (hosts without any compact configuration)',len(ord_),ord_.host.nunique()); print(s.set.value_counts().to_dict())
def feats(v,use): 
    F=dict(m=v.m0/.12,r=np.log10(v.r.clip(lower=15))/.1,N=np.log10(v.Nelig)/.1,MB=v.M_BGG/.35,z=v.zb/.007); return np.column_stack([F[k] for k in use])
def matched(te,use,k=10,rmax=2.5,nb=1000,seed=1):
    t=cKDTree(feats(ord_,use)); D,I=t.query(feats(te,use),k=k,distance_upper_bound=rmax); ok=np.isfinite(D).sum(1)>=3; out={}
    for y,sc in (('Qc',100),('ssfrp',1),('gr',1)):
        v=np.r_[ord_[y].to_numpy(),np.nan]; c=np.nanmean(v[np.minimum(I,len(ord_))],1); d=sc*(te[y].to_numpy()-c)[ok]; h=te.host.to_numpy()[ok]; u,kk=np.unique(h,return_inverse=True); S=np.bincount(kk,d); n=np.bincount(kk); e=np.sqrt(np.sum((S-n*d.mean())**2)*len(u)/(len(u)-1))/len(d); out[y]=(d.mean(),e,ok.sum(),len(te))
    return out
for lab,f in [('M<10',lambda q:q.m0<10),('10-10.5',lambda q:q.m0.between(10,10.5)),('>10.5',lambda q:q.m0>=10.5)]:
    print('\n',lab)
    for use in (['m','r','z'],['m','r','z','MB'],['m','r','z','MB','N']):
        for nm in ['A paper 75','B HMCG outside volume','C CG-like, not in HMCG','ALL','B+C']:
            te=s[(s.set!='') if nm=='ALL' else (s.set.isin(['B HMCG outside volume','C CG-like, not in HMCG']) if nm=='B+C' else s.set==nm)]; te=te[f(te)]; r=matched(te,use); print(f"   match {'+'.join(use):12s} {nm:24s} matched {r['Qc'][2]:3d}/{r['Qc'][3]:3d}  quenched {r['Qc'][0]:+6.1f}±{r['Qc'][1]:4.1f}  sSFR proxy {r['ssfrp'][0]:+.3f}±{r['ssfrp'][1]:.3f}  g-r {r['gr'][0]:+.3f}±{r['gr'][1]:.3f}")
s.to_pickle(W+'ext_s2.pkl')
