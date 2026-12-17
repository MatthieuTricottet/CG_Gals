"""Probe 15b - same matched test with MPA-JHU sSFR, H-alpha and GZ1 classes, z <= 0.0452 (all hosts with r_BGG<=14.77)."""
from base import *
from scipy.spatial import cKDTree
from src.cores.common import _ssfr_boundary, hmcg_members

s=pd.read_pickle(W+'ext_s2.pkl'); P=pickle.load(open('data/processed_sample.pkl','rb'))['SDSS_withAGN'].drop_duplicates('objid').set_index('objid'); s=s[s.zb<=.0452].copy()
for a,b in [('lgm','lgm'),('sSFR','mpa'),('h_alpha_eqw','ew'),('p_E','pE'),('p_S','pS')]: s[b]=s.objid.map(P[a])
print('z<=0.0452 satellites',len(s),' with MPA sSFR',s.mpa.notna().mean().round(3)); print(s.groupby('set').mpa.apply(lambda v:(len(v),v.notna().mean().round(3))).to_dict())
ok=s.lgm.between(8,12.5)&s.mpa.between(-25,-5); s=s[ok].copy(); s['Q']=(s.mpa<=_ssfr_boundary()(s.lgm)).astype(float); s['ha']=np.where(s.ew>-9000,(s.ew<=-3).astype(float),np.nan); s['E']=np.where(s.pE>.5,1.,np.where(s.pS>.5,0.,np.nan)); s['m']=s.lgm
x=pd.read_pickle(W+'ext.pkl'); touch=set(x.host[x.eligible&x.objid.isin(hmcg_members().objid)])
ord_=s[~s.host.isin(touch)&(s.n_like==0)].copy(); print('ordinary',len(ord_),ord_.host.nunique())
def feats(v,use):
    F=dict(m=v.m/.12,r=np.log10(v.r.clip(lower=15))/.1,N=np.log10(v.Nelig)/.1,MB=v.M_BGG/.35,z=v.zb/.007); return np.column_stack([F[k] for k in use])
def matched(te,use,ys,k=10,rmax=2.5):
    out={}
    for y,sc in ys:
        o=ord_.dropna(subset=[y]); t2=te.dropna(subset=[y]); t=cKDTree(feats(o,use)); D,I=t.query(feats(t2,use),k=k,distance_upper_bound=rmax); g=np.isfinite(D).sum(1)>=3; v=np.r_[o[y].to_numpy(float),np.nan]; c=np.nanmean(v[np.minimum(I,len(o))],1); d=sc*(t2[y].to_numpy(float)-c)[g]; h=t2.host.to_numpy()[g]; u,kk=np.unique(h,return_inverse=True); S=np.bincount(kk,d); n=np.bincount(kk); e=np.sqrt(np.sum((S-n*d.mean())**2)*len(u)/(len(u)-1))/len(d); out[y]=(d.mean(),e,len(d),sc*np.nanmean(t2[y].to_numpy(float)[g]),sc*np.nanmean(c[g]))
    return out
ys=[('Q',100),('mpa',1),('ha',100),('E',100)]
for lab,f in [('M<10',lambda q:q.m<10),('10-10.5',lambda q:q.m.between(10,10.5)),('>10.5',lambda q:q.m>=10.5)]:
    print('\n',lab)
    for use in (['m','r','z','MB'],['m','r','z','MB','N']):
        for nm in ['A paper 75','B HMCG outside volume','C CG-like, not in HMCG','B+C','ALL']:
            te=s[(s.set!='') if nm=='ALL' else (s.set.isin(['B HMCG outside volume','C CG-like, not in HMCG']) if nm=='B+C' else s.set==nm)]; te=te[f(te)]; r=matched(te,use,ys)
            print(f"   {'+'.join(use):12s} {nm:24s} n={r['Q'][2]:3d} Q {r['Q'][3]:.0f}% vs {r['Q'][4]:.0f}%: {r['Q'][0]:+6.1f}±{r['Q'][1]:4.1f} | sSFR {r['mpa'][0]:+.2f}±{r['mpa'][1]:.2f} | Ha {r['ha'][0]:+6.1f}±{r['ha'][1]:4.1f} (n={r['ha'][2]}) | E {r['E'][0]:+6.1f}±{r['E'][1]:4.1f} (n={r['E'][2]})")
s.to_pickle(W+'ext_spec.pkl')
