"""Probe 17 - compactness versus isolation, 2x2, on the innermost quartets of 2269 hosts."""
from base import *
from scipy.spatial import cKDTree
from scipy.special import expit
from src.cores.models import glm, robust_cov

s=pd.read_pickle(W+'ext_s3.pkl'); c=pd.read_pickle(W+'ext_conf.pkl'); f=c[c.n==4].set_index('host')
for k in ('rg','mu','nb','near'): s['q_'+k]=s.host.map(f[k])
P=pickle.load(open('data/processed_sample.pkl','rb'))['SDSS_withAGN'].drop_duplicates('objid').set_index('objid'); pE,pS=s.objid.map(P.p_E),s.objid.map(P.p_S); s['E']=np.where(pE>.5,1.,np.where(pS>.5,0.,np.nan))
q=s[s.rkR<=3].copy(); q['compact']=(q.q_mu<=26.33).astype(float); q['iso']=(q.q_nb==0).astype(float); q['both']=q.compact*q.iso
q['lr']=np.log10(q.r.clip(lower=15)/120); q['lrg']=np.log10(q.q_rg/150); q['mm']=q.m0-9.8; q['zz']=(q.zb-.045)/.02; q['lNN']=np.log10(q.Nelig/6); q['lnb']=np.log10(1+q.q_nb)
print('quartet satellites',len(q),'| cells',q.groupby(['compact','iso']).size().to_dict())
def X(v,cols): return np.column_stack([np.ones(len(v))]+[v[k] for k in cols]).astype(float)
def fit(v,y,cols,bi=True):
    v=v.dropna(subset=[y]); b=glm(X(v,cols),v[y].to_numpy(float),np.ones(len(v)),bi); V=robust_cov(X(v,cols),v[y].to_numpy(float),np.ones(len(v)),b,v.host.to_numpy(),bi); return b,np.sqrt(np.diag(V)),len(v)
base_=['mm','zz','MB','lr']
for lab,g in [('M<10',lambda v:v.m0<10),('M 10-10.5',lambda v:v.m0.between(10,10.5)),('M>10.5',lambda v:v.m0>10.5)]:
    v=q[g(q)]; print('\n'+lab,'raw colour-quenched fraction by cell:',{k:(round(100*a.Qc.mean(),1),len(a)) for k,a in v.groupby(['compact','iso'])})
    for y,bi in [('Qc',True),('ssfrp',False),('Q',True),('E',True)]:
        for add in (['compact','iso'],['lNN','compact','iso'],['lNN','compact','iso','both']):
            try: b,e,n=fit(v,y,base_+add,bi)
            except Exception as ex: print('  ',y,add,'failed'); continue
            print(f"   {y:6s} n={n:4d} "+' '.join(f'{k}={x:+.2f}±{d:.2f}({x/d:+.1f})' for k,x,d in zip(add,b[-len(add):],e[-len(add):])))
v=q[q.m0<10]; print('\ncontinuous: number of neighbours in the annulus (log(1+n)), M<10')
for y,bi in [('Qc',True),('ssfrp',False),('Q',True)]:
    for add in (['lrg','lnb'],['lNN','lrg','lnb']): b,e,n=fit(v,y,base_+add,bi); print(f"   {y:6s} n={n:4d} "+' '.join(f'{k}={x:+.2f}±{d:.2f}({x/d:+.1f})' for k,x,d in zip(add,b[-len(add):],e[-len(add):])))
print('raw quenched fraction vs neighbours in the annulus, M<10'); 
for a,b_ in [(0,0),(1,1),(2,2),(3,4),(5,9),(10,99)]:
    w=v[v.q_nb.between(a,b_)]; print(f'   nb {a}-{b_}: n={len(w)} Qc {100*w.Qc.mean():.1f}±{100*np.sqrt(w.Qc.mean()*(1-w.Qc.mean())/len(w)):.1f}  MPA Q {100*w.Q.mean():.1f} (n={w.Q.notna().sum()})  mean mass {w.m0.mean():.2f} N {w.Nelig.median()} R {w.r.median():.0f}')
q.to_pickle(W+'ext_q.pkl')
