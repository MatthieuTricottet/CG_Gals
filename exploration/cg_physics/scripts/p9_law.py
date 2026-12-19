"""Probe 9 - one radial law for all ordinary satellites: how much of the CG excess over the 622 quartets does it predict?"""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov
d=load(); pc=d['pc']; h=pd.read_pickle('host.pkl')
s=pc[pc.eligible&(pc.rank_M>1)&pc.mass.notna()].copy()
s['lR']=np.log10(np.maximum(s.r,15)/150); s['lR2']=np.maximum(s.lR,0)          # allow a break at 150 kpc
s['lx']=np.log10(np.maximum(s.r,15)/s.r200/.3); s['lN']=np.log10(s.Nelig/6); s['MB']=s.M_BGG+22.25; s['m']=s.mass-10.2; s['zz']=(s.z-.035)/.01; s['lsig']=np.log10(s.host.map(h.sig_el).clip(lower=40)/200)
cg=s[s.objid.isin(d['cg'].objid)]; co=s[s.objid.isin(d['cores'].objid)]; br=s[s.objid.isin(d['broad'].objid)]; tr0=s[s.host.isin(d['pool'].host.unique())]
print('training satellites',len(tr0),'hosts',tr0.host.nunique(),'| CG',len(cg),'cores',len(co),'quartets',len(br))
def X(v,cols): return np.column_stack([np.ones(len(v))]+[v[c] for c in cols]).astype(float)
def run(y,cols,nb=1000,excl=False):
    tr=tr0.dropna(subset=[y]); C,K,B=[q.dropna(subset=[y]) for q in (cg,co,br)]
    if excl: tr=tr[~tr.objid.isin(d['cores'].objid)]
    XT,yt=X(tr,cols),tr[y].to_numpy(float); b=glm(XT,yt,np.ones(len(tr))); f=lambda v,b:expit(X(v,cols)@b)
    rng=np.random.default_rng(8); ids=np.unique(tr.host); pos=np.searchsorted(ids,tr.host); cid=np.unique(C.host); cpos=np.searchsorted(cid,C.host); bw=lambda w,v:w[np.searchsorted(ids,v.host)]
    XC,XK,XB=X(C,cols),X(K,cols),X(B,cols); yc,yk,yb=[v[y].to_numpy(float) for v in (C,K,B)]
    def stat(b,wt,wc):
        wb=bw(wt,B); wk=bw(wt,K); a=lambda q,w:100*np.sum(q*w)/np.sum(w); oc,ok_,ob=a(yc,wc),a(yk,wk),a(yb,wb); pc_,pk,pb=a(expit(XC@b),wc),a(expit(XK@b),wk),a(expit(XB@b),wb); return oc,pc_,ok_,pk,ob,pb,oc-ob,pc_-pb,oc-pc_,ok_-pk,ob-pb
    one=stat(b,np.ones(len(ids)),np.ones(len(C))); D=[]
    for _ in range(nb):
        w=rng.multinomial(len(ids),np.ones(len(ids))/len(ids)).astype(float); wc=rng.multinomial(len(cid),np.ones(len(cid))/len(cid))[cpos].astype(float)
        try: bb=glm(XT,yt,w[pos],b=b)
        except Exception: continue
        D.append(stat(bb,w,wc))
    q=np.quantile(D,[.025,.975],axis=0); V=robust_cov(XT,yt,np.ones(len(tr)),b,tr.host.to_numpy(),True)
    print(f"\n{y} ~ {'+'.join(cols)}{' (cores excluded from training)' if excl else ''}; coef",' '.join(f'{c}={x:+.2f}±{e:.2f}' for c,x,e in zip(cols,b[1:],np.sqrt(np.diag(V))[1:])))
    for i,l in enumerate(['CG observed','CG predicted','cores observed','cores predicted','quartets observed','quartets predicted','EXCESS CG-quartets observed','EXCESS predicted by the law','CG observed-predicted','cores observed-predicted','quartets observed-predicted']): print(f'   {l:32s} {one[i]:+6.1f} [{q[0][i]:+.1f}, {q[1][i]:+.1f}]')
    return one,q
R={}
for y in ('E','Q'):
    R[y,'R']=run(y,['m','zz','lR','lR2']); R[y,'R+host']=run(y,['m','zz','lR','lR2','MB','lN']); R[y,'R+host+sig']=run(y,['m','zz','lR','lR2','MB','lN','lsig'])
run('E',['m','zz','lR','lR2','MB','lN'],excl=True); run('E',['m','zz']); run('E',['m','zz','MB','lN'])
pickle.dump(R,open('law.pkl','wb'))
