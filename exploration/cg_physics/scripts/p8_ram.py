"""Probe 8 - low-mass satellites: is f_Q set by the host (sigma, richness) and radius?"""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov
d=load(); pc=d['pc']; h=pd.read_pickle('host.pkl')
s=pc[pc.eligible&(pc.rank_M>1)&pc.mass.notna()&pc.Q.notna()].copy()
s['cls']=s.host.map(h.cls); s['lsig']=np.log10(s.host.map(h.sig_el).clip(lower=40)/200); s['lN']=np.log10(s.Nelig/6); s['MB']=s.M_BGG+22.25
s['lR']=np.log10(np.maximum(s.r,10)/150); s['lx']=np.log10(np.maximum(s.r,10)/s.r200/0.3); s['incg']=s.objid.isin(d['cg'].objid); s['incore']=s.objid.isin(d['cores'].objid)
s['m']=s.mass-10; s['Pram']=2*s.lsig-2*s.lx   # rho ~ r^-2 in the outskirts
def lg(df,y,cols):
    X=np.column_stack([np.ones(len(df))]+[df[c] for c in cols]).astype(float); w=np.ones(len(df)); b=glm(X,df[y].to_numpy(float),w); V=robust_cov(X,df[y].to_numpy(float),w,b,df.host.to_numpy(),True); return b,np.sqrt(np.diag(V))
for lab,q in [('M<10',s[s.mass<10]),('10-10.5',s[s.mass.between(10,10.5)]),('>10.5',s[s.mass>=10.5])]:
    o=q[~q.incg]
    print(lab,'ordinary n',len(o))
    for cols in (['m','lR'],['m','lx'],['m','lR','lN'],['m','lR','lN','MB'],['m','lR','lsig'],['m','lR','lN','MB','lsig'],['m','Pram']):
        b,e=lg(o,'Q',cols); print('   Q ~',' '.join(f"{c}={x:+.2f}±{y:.2f}" for c,x,y in zip(cols,b[1:],e[1:])))
# Predicted versus observed in the compact groups and in the matched cores
def oe(train,test,y,cols,nb=400):
    b,_=lg(train,y,cols); X=np.column_stack([np.ones(len(test))]+[test[c] for c in cols]).astype(float); p=expit(X@b)
    rng=np.random.default_rng(3); ids=np.unique(train.host); pos=np.searchsorted(ids,train.host); XT=np.column_stack([np.ones(len(train))]+[train[c] for c in cols]).astype(float); yt=train[y].to_numpy(float)
    tid=np.unique(test.host); tpos=np.searchsorted(tid,test.host); yo=test[y].to_numpy(float); D=[]
    for _ in range(nb):
        w=rng.multinomial(len(ids),np.ones(len(ids))/len(ids))[pos]; bb=glm(XT,yt,w.astype(float),b=b); wt=rng.multinomial(len(tid),np.ones(len(tid))/len(tid))[tpos]
        D.append(100*(np.sum(wt*yo)-np.sum(wt*expit(X@bb)))/wt.sum())
    return yo.mean()*100,p.mean()*100,100*(yo.mean()-p.mean()),*np.quantile(D,[.025,.975]),len(test)
pool=s[s.host.isin(d['pool'].host.unique())]
print('\nObserved minus predicted (training on all satellites of the 622 ordinary hosts)')
for y in ('Q','E'):
    for cols in (['m','lR'],['m','lR','lN','MB'],['m','lR','lN','MB','lsig']):
        for lab,f in [('M<10',lambda q:q.mass<10),('M>=10',lambda q:q.mass>=10)]:
            tr=pool[f(pool)].dropna(subset=[y]); 
            for nm,te in [('CG sats',s[s.incg]),('matched cores',s[s.incore]),('outside CG, CG hosts',s[(s.cls=='CG75')&~s.incg])]:
                te=te[f(te)].dropna(subset=[y]); tr2=tr[~tr.objid.isin(te.objid)]
                r=oe(tr2,te,y,cols); print(f" {y} {'+'.join(cols):18s} {lab:6s} {nm:22s} n={r[5]:4d} obs {r[0]:5.1f} pred {r[1]:5.1f} diff {r[2]:+5.1f} [{r[3]:+.1f},{r[4]:+.1f}]")
