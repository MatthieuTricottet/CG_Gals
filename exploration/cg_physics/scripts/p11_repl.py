"""Probe 11 - does the mass-dependent departure from the ordinary law replicate in the CG-like groups that are not in the paper's CG sample?"""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov
d=load(); s=pd.read_pickle('local.pkl'); obs=pd.read_pickle('obsflag.pkl'); s['rkR']=s.groupby('host').r.rank(method='first')
s['n_hcg']=s.host.map(obs.n).astype(int); s['cls']=s.host.map(obs.cls); s['cg75']=s.objid.isin(d['cg'].objid)
s['like']=(s.n_hcg>0)&(s.rkR<=s.n_hcg-1)&(s.cls!='CG75')
print('CG-like groups outside the 75:',obs[(obs.n>0)&(obs.cls!='CG75')].cls.value_counts().to_dict(),' satellites',s.like.sum())
print('  median R: CG75',s[s.cg75].r.median().round(0),' CG-like',s[s.like].r.median().round(0),' N_elig',s[s.cg75].Nelig.median(),s[s.like].Nelig.median())
ordh=~s.cg75&~s.like&~s.cls.isin(['CG75'])&(obs.n.reindex(s.host).to_numpy()==0)&(s.cls!='hmcg_other')
tr0=s[ordh]; print('training: satellites of ordinary hosts without any HCG-like core',len(tr0),tr0.host.nunique())
# evolutionary-stage index: first principal component of standardised indicators (fitted on ordinary satellites)
ind=['n_s','conc','lssfr','dn4000','ha']; s['n_s']=np.log10(s.ng.clip(lower=.3))
cols=['m','zz','lR','lR2','MB','lN']
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
A=s.dropna(subset=ind); o=A[A.index.isin(tr0.index)]; mu,sd=o[ind].mean(),o[ind].std(); Zo=(o[ind]-mu)/sd; w,v=np.linalg.eigh(np.cov(Zo.T)); pcv=v[:,-1]*np.sign(v[list(ind).index('dn4000'),-1]); print('PC1 loadings',dict(zip(ind,pcv.round(2))),' variance',round(w[-1]/w.sum(),2)); s['stage']=((s[ind]-mu)/sd)@pcv; s['stage']/=s.loc[tr0.index,'stage'].std()
tr0=s[ordh]
def resid(te,y,bi,f,cols=cols):
    tr=tr0[f(tr0)].dropna(subset=[y]); te=te[f(te)].dropna(subset=[y]); b=glm(X(tr,cols),tr[y].to_numpy(float),np.ones(len(tr)),bi); p=X(te,cols)@b; p=expit(p) if bi else p; r=te[y].to_numpy(float)-p
    hh=te.host.to_numpy(); u,k=np.unique(hh,return_inverse=True); S=np.bincount(k,r); n=len(r); e=np.sqrt(np.sum((S-np.bincount(k)*r.mean())**2)*len(u)/(len(u)-1))/n; sc=100 if bi else 1; return sc*r.mean(),sc*e,n
def inter(te,y,bi,m0=None):
    """CG x mass interaction: regress residual-law model with indicator and slope"""
    v=pd.concat([tr0.assign(g=0.),te.assign(g=1.)]).dropna(subset=[y]); v['gm']=v.g*(v.mass-10); c=cols+['g','gm']; XX=X(v,c); yy=v[y].to_numpy(float); b=glm(XX,yy,np.ones(len(v)),bi); V=robust_cov(XX,yy,np.ones(len(v)),b,v.host.to_numpy(),bi); return b[-1],np.sqrt(V[-1,-1])
sets={'CG75':s[s.cg75],'CG-like (38)':s[s.like]}
for y,bi in [('stage',False),('E',True),('DS',True),('sersic',True),('conc',False),('Q',True),('lssfr',False),('ha',True),('dn4000',False),('agn',True)]:
    print(f'{y:7s}',end='')
    for nm,te in sets.items():
        a=resid(te,y,bi,lambda q:q.mass<10); b=resid(te,y,bi,lambda q:q.mass>=10); c=inter(te,y,bi)
        fm=(lambda r:f'{r[0]:+6.1f}±{r[1]:4.1f} ({r[2]})') if bi else (lambda r:f'{r[0]:+6.3f}±{r[1]:.3f} ({r[2]})')
        print(f' | {nm}: M<10 {fm(a)}  M>=10 {fm(b)}  slope {c[0]:+.2f}±{c[1]:.2f} (z={c[0]/c[1]:+.1f})',end='')
    print()
s.to_pickle('stage.pkl')
