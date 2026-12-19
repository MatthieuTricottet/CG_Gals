"""Probe 32 - closure against isolated loose cores, and likelihood gain versus aperture with host members and galaxies of other groups."""
from base import *
from scipy.spatial import cKDTree
from scipy.special import expit
from src.cores.models import glm, robust_cov
exec(open(HERE/'p31_closure.py').read().split("def match(te")[1].join(["def match(te",""]).split("s['lR_']=")[0])

q=pd.read_pickle(W+'ext_q3.pkl'); s=pd.read_pickle(W+'ext_s3.pkl'); s['cgl']=(s.set!='')|((s.rkR<=s.h_n-1)&(s.h_n>0)); f=q.groupby('host')[['compact','iso']].first(); s['compact']=s.host.map(f.compact); s['iso']=s.host.map(f.iso); s['lR_']=np.log10(s.r.clip(lower=15)); s['lN_']=np.log10(s.Nelig)
b=[('m0',.12),('lR_',.12),('M_BGG',.4),('zb',.008)]
def line(lab,te,o): print(f'   {lab:58s}','colour %+.1f±%.1f (n=%d)'%match(te,'Qc',b,o),'| MPA %+.1f±%.1f (n=%d)'%match(te,'Q',b,o))
for lab,g in [('M<10^10',lambda v:v.m0<10),('M 10-10.5',lambda v:v.m0.between(10,10.5))]:
    c=s[s.cgl&g(s)]; i=s[(~s.cgl)&(s.h_n==0)&(s.iso==1)&(s.compact==0)&(s.rkR<=3)&g(s)]; l=s[(~s.cgl)&(s.h_n==0)&(s.iso==0)&(s.compact==0)&(s.rkR<=3)&g(s)]; k=s[(~s.cgl)&(s.h_n==0)&(s.iso==0)&(s.compact==1)&(s.rkR<=3)&g(s)]; print(lab)
    line('CG-like vs isolated loose quartets',c,i); line('CG-like vs non-isolated loose quartets',c,l); line('CG-like vs compact non-isolated quartets',c,k); line('isolated loose vs non-isolated loose',i,l); line('compact non-isolated vs non-isolated loose',k,l)
# aperture scan, all eligible satellites at R<300 kpc
dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); g=pd.read_pickle(W+'ext_scale.pkl'); g['lr2']=np.maximum(g.lr,0); RI={h:np.hypot(*d['p'].T)[1:]*d['kpc'] for h,d in dat.items()}; RX={}
for h,d in dat.items():
    if len(d['ext']): k=(d['edm']<=2.7)&(np.abs(d['ecz']-d['cz'][0])<=1000); RX[h]=np.hypot(*d['ext'][k].T)*d['kpc']
    else: RX[h]=np.zeros(0)
AP=[100,150,200,250,300,400,500,700,1000,1500,2000,3000]; B=['mm','mm2','zz','MB','lr','lr2']
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def ll(v,y,cols):
    v=v.dropna(subset=[y]); Z=X(v,cols); yy=v[y].to_numpy(float); b_=glm(Z,yy,np.ones(len(v)),True); p=expit(Z@b_); V=robust_cov(Z,yy,np.ones(len(v)),b_,v.host.to_numpy(),True); return 2*np.sum(yy*np.log(p)+(1-yy)*np.log(1-p)),b_[-1],np.sqrt(V[-1,-1]),len(v)
for a in AP: g[f'a{a}']=np.log10([1+max((RI[h]<a).sum()-(r<a),0)+(RX[h]<a).sum() for h,r in zip(g.host,g.r)]); g[f'n{a}']=np.log10([1+max((RI[h]<a).sum()-(r<a),0) for h,r in zip(g.host,g.r)]); g[f'x{a}']=np.log10([1+(RX[h]<a).sum() for h in g.host])
out=[]
for lab,m in [('M<10',g.m0<10),('10-10.5',g.m0.between(10,10.5)),('M>10.5',g.m0>10.5)]:
    for y in ('Qc','Q'):
        w=g[m]; l0,_,_,n=ll(w,y,B)
        for a in AP:
            r=[lab,y,n,a]
            for c in ('a','n','x'):
                try:
                    if (w.dropna(subset=[y])[f'{c}{a}']>0).sum()<15: raise ValueError
                    l,b_,e,_=ll(w,y,B+[f'{c}{a}']); r+=[l-l0,b_,e]
                except Exception: r+=[np.nan]*3
            out.append(r)
t=pd.DataFrame(out,columns=['mass','y','n','a','all','ball','eall','int','bint','eint','ext','bext','eext']); t.to_csv(W+'scale_all.csv',index=False); print(t.round(2).to_string())
