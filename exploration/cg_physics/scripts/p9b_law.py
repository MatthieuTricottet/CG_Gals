"""Probe 9b - the one-law residual for every morphological and star-formation indicator."""
from base import *
from scipy.special import expit
from src.cores.models import glm
d=load(); s=pd.read_pickle('local.pkl'); tr0=s[s.host.isin(d['pool'].host.unique())]; cg=s[s.objid.isin(d['cg'].objid)]; co=s[s.objid.isin(d['cores'].objid)]; br=s[s.objid.isin(d['broad'].objid)]
cols=['m','zz','lR','lR2','MB','lN']
def X(v): return np.column_stack([np.ones(len(v))]+[v[c] for c in cols]).astype(float)
def resid(y,bi,f=lambda q:q.mass>0,nb=800,seed=2):
    tr=tr0[f(tr0)].dropna(subset=[y]); g=(lambda XX,yy,w,b=None:glm(XX,yy,w,True,b)) if bi else (lambda XX,yy,w,b=None:glm(XX,yy,w,False)); lk=expit if bi else (lambda a:a); sc=100 if bi else 1
    XT,yt=X(tr),tr[y].to_numpy(float); b=g(XT,yt,np.ones(len(tr))); ids=np.unique(tr.host); pos=np.searchsorted(ids,tr.host); rng=np.random.default_rng(seed)
    T={nm:te[f(te)].dropna(subset=[y]) for nm,te in (('CG',cg),('cores',co),('quartets',br))}; XX={k:X(v) for k,v in T.items()}; O={k:v[y].to_numpy(float) for k,v in T.items()}; t=np.unique(T['CG'].host); tp=np.searchsorted(t,T['CG'].host); ix={k:np.searchsorted(ids,v.host) for k,v in T.items() if k!='CG'}
    def st(b,w,wt):
        W={'CG':wt,'cores':w[ix['cores']],'quartets':w[ix['quartets']]}; o={k:sc*np.sum(W[k]*O[k])/W[k].sum() for k in T}; p={k:sc*np.sum(W[k]*lk(XX[k]@b))/W[k].sum() for k in T}
        return [o['CG']-o['quartets'],p['CG']-p['quartets'],o['CG']-p['CG'],o['cores']-p['cores'],(o['CG']-p['CG'])-(o['cores']-p['cores'])]
    one=st(b,np.ones(len(ids)),np.ones(len(tp))); D=[]
    for _ in range(nb):
        w=rng.multinomial(len(ids),np.ones(len(ids))/len(ids)).astype(float); wt=rng.multinomial(len(t),np.ones(len(t))/len(t))[tp].astype(float)
        try: D.append(st(g(XT,yt,w[pos],b),w,wt))
        except Exception: pass
    q=np.quantile(D,[.025,.975],axis=0); return one,q,len(T['CG']),len(tr)
res={}
for lab,f in [('all',lambda q:q.mass>0),('M<10',lambda q:q.mass<10),('M>=10',lambda q:q.mass>=10)]:
    print('\n'+lab+'   outcome: excess over quartets observed | predicted by the law | CG residual | core residual | CG-core residual')
    for y,bi in [('E',1),('DS',1),('ell',1),('s0',1),('sersic',1),('conc',0),('TType',0),('Q',1),('lssfr',0),('ha',1),('dn4000',0),('agn',1)]:
        try: o,q,n,nt=resid(y,bi,f)
        except Exception as ex: print(y,'failed',ex); continue
        res[lab,y]=(o,q,n); fm=(lambda i:f'{o[i]:+6.1f} [{q[0][i]:+.1f},{q[1][i]:+.1f}]') if bi else (lambda i:f'{o[i]:+6.3f} [{q[0][i]:+.3f},{q[1][i]:+.3f}]')
        print(f'  {y:7s} n={n:3d}/{nt:4d} '+' | '.join(fm(i) for i in range(5)))
pickle.dump(res,open('law_all.pkl','wb'))
