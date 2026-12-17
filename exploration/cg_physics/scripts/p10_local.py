"""Probe 10 - local (neighbours) versus global (host) environment at fixed distance to the BGG."""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov
d=load(); pc=d['pc']; h=pd.read_pickle('host.pkl')
e=pc[pc.eligible].copy(); dec0=np.deg2rad(e.Dec_BGG); dra=np.deg2rad((e.RA-e.RA_BGG+180)%360-180); x=dra*np.cos(np.deg2rad(e.Dec)); y=np.deg2rad(e.Dec-e.Dec_BGG); th=np.hypot(x,y); ok=th>0
e['x']=np.where(ok,x/np.where(ok,th,1)*e.r,0); e['y']=np.where(ok,y/np.where(ok,th,1)*e.r,0); e['lumr']=10**(-.4*(e.M_r+21)); e['sm']=10**(e.mass.fillna(e.mass.median())-10.5)
out={}
for hh,g in e.groupby('host'):
    P=g[['x','y']].to_numpy(); D=np.hypot(P[:,None,0]-P[None,:,0],P[:,None,1]-P[None,:,1]); np.fill_diagonal(D,np.inf); b=(g.rank_M==1).to_numpy(); M=g.sm.to_numpy(); L=g.lumr.to_numpy()
    for i,o in enumerate(g.objid):
        if b[i]: continue
        o2=~b; o2[i]=False; dd=D[i][o2]; ds=np.sort(dd)
        out[o]=dict(dsat=ds[0] if len(ds) else np.nan,d2=ds[1] if len(ds)>1 else np.nan,n100=(dd<100).sum(),n150=(dd<150).sum(),n200=(dd<200).sum(),tid=np.log10(np.sum(M[o2]/M[i]*(30/np.maximum(dd,15))**3)+1e-9),tidB=np.log10(M[b][0]/M[i]*(30/max(D[i][b][0],15))**3),Lsat200=np.sum(L[o2][dd<200]))
l=pd.DataFrame(out).T; s=e[(e.rank_M>1)&e.mass.notna()].join(l,on='objid')
s['lR']=np.log10(np.maximum(s.r,15)/150); s['lR2']=np.maximum(s.lR,0); s['lN']=np.log10(s.Nelig/6); s['MB']=s.M_BGG+22.25; s['m']=s.mass-10.2; s['zz']=(s.z-.035)/.01
s['lds']=-np.log10(np.maximum(s.dsat,15)/150); s['ln150']=np.log10(1+s.n150); s['l3']=-np.log10(np.maximum(s.d2,15)/200); s['ltid']=s.tid; s['ltidB']=s.tidB
for q in ('lds','ln150','l3','ltid','ltidB'): s[q]=(s[q]-s[q].mean())/s[q].std()
s.to_pickle('local.pkl')
tr0=s[s.host.isin(d['pool'].host.unique())]; cg=s[s.objid.isin(d['cg'].objid)]; co=s[s.objid.isin(d['cores'].objid)]
def X(v,cols): return np.column_stack([np.ones(len(v))]+[v[c] for c in cols]).astype(float)
def fit(v,y,cols):
    v=v.dropna(subset=[y,*cols]); w=np.ones(len(v)); b=glm(X(v,cols),v[y].to_numpy(float),w); V=robust_cov(X(v,cols),v[y].to_numpy(float),w,b,v.host.to_numpy(),True); return b,np.sqrt(np.diag(V)),len(v)
base_=['m','zz','lR','lR2','MB','lN']
for lab,f in [('all masses',lambda q:q.mass>0),('M<10',lambda q:q.mass<10),('M>=10',lambda q:q.mass>=10)]:
  for y in ('E','Q'):
    print('\n',lab,y,'(ordinary hosts) coefficient per SD of each local measure at fixed mass, z, R, M_BGG, N_elig')
    for q in ('lds','ln150','l3','ltid','ltidB'):
        b,er,n=fit(tr0[f(tr0)],y,base_+[q]); print(f'    {q:6s} {b[-1]:+.2f}±{er[-1]:.2f}  z={b[-1]/er[-1]:+.1f}  (n={n}); inner R<300: ',end='')
        v=tr0[f(tr0)&(tr0.r<300)]; b,er,n=fit(v,y,['m','zz','lR','MB','lN',q]); print(f'{b[-1]:+.2f}±{er[-1]:.2f} (n={n})')
# residual of the CG and of the cores once local density is in the law
from numpy.random import default_rng
def resid(y,cols,f,nb=500):
    tr=tr0[f(tr0)].dropna(subset=[y,*cols]); b=glm(X(tr,cols),tr[y].to_numpy(float),np.ones(len(tr))); ids=np.unique(tr.host); pos=np.searchsorted(ids,tr.host); rng=default_rng(2); r=[]
    for nm,te in (('CG',cg),('cores',co)):
        te=te[f(te)].dropna(subset=[y,*cols]); t=np.unique(te.host); tp=np.searchsorted(t,te.host); o=te[y].to_numpy(float); XT=X(te,cols); D=[]
        for _ in range(nb):
            w=rng.multinomial(len(ids),np.ones(len(ids))/len(ids)).astype(float); bb=glm(X(tr,cols),tr[y].to_numpy(float),w[pos],b=b); wt=(w[np.searchsorted(ids,te.host)] if nm=='cores' else rng.multinomial(len(t),np.ones(len(t))/len(t))[tp]).astype(float); D.append(100*np.sum(wt*(o-expit(XT@bb)))/wt.sum())
        r.append(f'{nm} {100*(o-expit(XT@b)).mean():+5.1f} [{np.quantile(D,.025):+.1f},{np.quantile(D,.975):+.1f}]')
    return ' | '.join(r)
print('\nObserved minus predicted with the local term in the law')
for lab,f in [('all masses',lambda q:q.mass>0),('M<10',lambda q:q.mass<10),('M>=10',lambda q:q.mass>=10)]:
    for y in ('E','Q'):
        for add in ([],['ln150'],['lds'],['ltid']): print(f'  {lab:10s} {y} +{add}: ',resid(y,base_+add,f))
