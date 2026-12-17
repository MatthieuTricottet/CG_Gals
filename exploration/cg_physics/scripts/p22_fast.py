"""Probe 22 - fast clocks in the 2x2 design: main-sequence offset, EW(Ha) of star-forming satellites, green valley."""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov
from src.cores.common import _ssfr_boundary

q=pd.read_pickle(W+'ext_q.pkl'); P=pickle.load(open('data/processed_sample.pkl','rb'))['SDSS_withAGN'].drop_duplicates('objid').set_index('objid'); q['ew']=q.objid.map(P.h_alpha_eqw); q['mg']=q.lgm-9.8; q['mg2']=q.mg**2; q=q[q.Q.notna()].copy(); q['lr2']=np.maximum(q.lr,0)
fld=pd.read_pickle('field.pkl'); print('field columns',list(fld.columns)[:20])
# main sequence of the field sample: median log sSFR of non-quenched galaxies in mass bins
f=fld[(fld.Q==0)&fld.lgm.between(8.5,11.6)]; col=[c for c in ('sSFR','lssfr','mpa') if c in f.columns][0]; edges=np.arange(8.5,11.7,.1); mid=.5*(edges[1:]+edges[:-1]); med=np.array([f[f.lgm.between(a,b)][col].median() for a,b in zip(edges[:-1],edges[1:])]); okm=np.isfinite(med); ms=lambda m:np.interp(m,mid[okm],med[okm])
q['dms']=np.where(q.Q==0,q.mpa-ms(q.lgm),np.nan); q['lew']=np.where((q.Q==0)&(q.ew<-.5),np.log10(-q.ew.clip(upper=-.01)),np.nan); q['gv']=q.mpa.between(-11.6,-10.8).astype(float); q['burst']=np.where(q.Q==0,(q.dms>.3).astype(float),np.nan)
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def fit(v,y,c,bi): v=v.dropna(subset=[y]); Z=X(v,c); b=glm(Z,v[y].to_numpy(float),np.ones(len(v)),bi); V=robust_cov(Z,v[y].to_numpy(float),np.ones(len(v)),b,v.host.to_numpy(),bi); return b,np.sqrt(np.diag(V)),len(v)
B=['mg','mg2','zz','MB','lr','lr2','lNN','compact','iso']
for lab,g in [('all',lambda v:v.lgm>0),('M<10',lambda v:v.lgm<10),('M>=10',lambda v:v.lgm>=10)]:
    for y,bi,nm in [('dms',False,'main-sequence offset of star-forming satellites (dex)'),('lew',False,'log EW(Ha) of star-forming satellites (dex)'),('burst',True,'sSFR > 2 x main sequence (log-odds)'),('gv',True,'green valley (log-odds)')]:
        b,e,n=fit(q[g(q)],y,B,bi); print(f'  {lab:6s} {nm:56s} n={n:4d} compact {b[-2]:+.3f}±{e[-2]:.3f}  isolated {b[-1]:+.3f}±{e[-1]:.3f}')
print('mean main-sequence offset by cell:',{k:(round(v.dms.mean(),3),round(v.dms.std()/np.sqrt(v.dms.notna().sum()),3),int(v.dms.notna().sum())) for k,v in q.groupby(['compact','iso'])})
# distance-dependent enhancement: nearest neighbour among satellites or BGG
print('\n--- scrutiny of the M>=10 star-forming enhancement ---')
v=q[(q.lgm>=10)&q.dms.notna()].copy(); print('cells',{k:(round(w.dms.mean(),3),round(w.dms.std()/np.sqrt(len(w)),3),len(w)) for k,w in v.groupby(['compact','iso'])})
dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); s=pd.read_pickle(W+'ext_s3.pkl'); s['mpa']=s.objid.map(P.sSFR); s['lgm']=s.objid.map(P.lgm); x=pd.read_pickle(W+'ext.pkl'); x=x[x.eligible]
from src.cores import hickson as H
near={}
for h,g in x[x.host.isin(s.host.unique())].groupby('host'):
    b=g.iloc[0]; p=H.tangent(g.RA,g.Dec,b.RA,b.Dec)*dat[h]['kpc'] if h in dat else None
    if p is None: continue
    D=np.hypot(p[:,None,0]-p[None,:,0],p[:,None,1]-p[None,:,1]); np.fill_diagonal(D,np.inf); o=D.argmin(1)
    for i,oid in enumerate(g.objid): near[oid]=(D[i,o[i]],o[i]==0)
s['dnn']=s.objid.map({k:a[0] for k,a in near.items()}); s['nnB']=s.objid.map({k:a[1] for k,a in near.items()})
ok=s.lgm.between(8.5,11.6)&s.mpa.between(-25,-5); s=s[ok].copy(); s['Q']=(s.mpa<=_ssfr_boundary()(s.lgm)).astype(float); s['dms']=np.where(s.Q==0,s.mpa-ms(s.lgm),np.nan); s['mg']=s.lgm-10; s['mg2']=s.mg**2; s['zz']=(s.zb-.03)/.01; s['MB']=s.M_BGG+22; s['lNN']=np.log10(s.Nelig/6); s['lr']=np.log10(s.r.clip(lower=15)/300)
for lab,g in [('M<10',s[s.lgm<10]),('M>=10',s[s.lgm>=10])]:
    print(lab,'main-sequence offset versus distance to the nearest eligible galaxy (all satellites, z<=0.0452)')
    g=g[g.dms.notna()]
    for a,b in [(0,30),(30,60),(60,100),(100,200),(200,2000)]: w=g[g.dnn.between(a,b)]; print(f'    {a}-{b} kpc: {w.dms.mean():+.3f}±{w.dms.std()/np.sqrt(len(w)):.3f} (n={len(w)}) median {w.dms.median():+.3f}')
    g=g.assign(ln=-np.log10(g.dnn.clip(lower=10)/100)); b,e,n=fit(g,'dms',['mg','mg2','zz','MB','lNN','lr','ln'],False); print(f'    slope per dex closer: {b[-1]:+.3f}±{e[-1]:.3f} n={n}')
