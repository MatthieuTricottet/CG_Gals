"""Probe 28 - upper limits on an extra transformation rate during the compact phase, and on the mean tidal enhancement expected in compact groups."""
from base import *
from scipy.special import expit
from scipy.spatial import cKDTree
from src.cores.models import glm, robust_cov

q=pd.read_pickle(W+'ext_q2.pkl'); q['mm2']=q.mm**2; q['lr2']=np.maximum(q.lr,0); print([c for c in q.columns])
S=pd.read_pickle(W+'orb_vs_sat.pkl'); Z=np.load(W+'orb_vs.npz')
# 1. rates: f(compact)-f(loose) = (1-f) * G * dT   with dT the differential compact exposure from the orbit model (last 4 Gyr: +0.93, last 2 Gyr: +0.63)
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def ame(v,y,cols,flags):
    v=v.dropna(subset=[y]); A0=X(v,cols+flags); yy=v[y].to_numpy(float); w=np.ones(len(v)); b=glm(A0,yy,w); V=robust_cov(A0,yy,w,b,v.host.to_numpy(),True); out={}
    for f in flags:
        j=1+len(cols)+flags.index(f); A=A0.copy(); A[:,j]=1; C_=A0.copy(); C_[:,j]=0; pa,pc_=expit(A@b),expit(C_@b); g=((pa*(1-pa))@A-(pc_*(1-pc_))@C_)/len(v); out[f]=(np.mean(pa-pc_),np.sqrt(g@V@g),np.mean(pc_),len(v))
    return out
B=['mm','mm2','zz','MB','lr','lr2']; q['lNN']=np.log10(q.Nelig)
for lab,g in [('all masses',q),('M<10^10',q[q.m0<10]),('M>10^10',q[q.m0>=10])]:
    print('\n'+lab)
    for y,nm in (('E','E (GZ1)'),('Q','quenched (MPA)'),('Qc','quenched (colour)')):
        if y not in g: print('   missing',y); continue
        for c,cl in ((B,'without richness'),(B+['lNN'],'with richness')):
            d,e,f0,n=ame(g,y,c,['compact','iso'])['compact']; up=d+1.645*e; lim=[100*up/((1-f0)*t) for t in (.93,.63)]; print(f'   {nm:20s} {cl:17s} compact effect {100*d:+5.1f}±{100*e:.1f} points (n={n}, f={f0:.2f}); 95% upper {100*up:+.1f} -> extra rate < {lim[0]:.1f}%/Gyr (exposure 0.93 Gyr), < {lim[1]:.1f}%/Gyr (0.63 Gyr)')
# 2. expected mean main-sequence enhancement from neighbours, CG-like minus matched ordinary satellites
s=pd.read_pickle(W+'ext_pairs.pkl'); s['cgl']=(s.set!='')|((s.rkR<=s.h_n-1)&(s.h_n>0)); near=pickle.load(open(W+'near.pkl','rb')); s['dnn']=s.objid.map({k:a[0] for k,a in near.items()}) if 'dnn' not in s else s.dnn
w=s[s.dnn.notna()]; o=w[(~w.cgl)&(w.h_n==0)]; c=w[w.cgl]; F=lambda v:np.column_stack([np.log10(v.r.clip(lower=15))/.1,np.log10(v.Nelig)/.1,v.M_BGG/.35,v.zb/.01]); T=cKDTree(F(o)); D,I=T.query(F(c),k=10); ok=D[:,9]<2.5; c=c[ok]; I=I[ok]; dn=o.dnn.to_numpy()[I]
enh={'<30':.175,'30-60':.060,'60-100':.018}; err={'<30':.044,'30-60':.025,'60-100':.018}; b=[(0,30),(30,60),(60,100)]
fc=np.array([((c.dnn>=a)&(c.dnn<z)).mean() for a,z in b]); fo=np.array([((dn>=a)&(dn<z)).mean() for a,z in b]); A=np.array(list(enh.values())); E=np.array(list(err.values()))
print(f'\nneighbour fractions <30/30-60/60-100 kpc: CG-like {fc.round(3)} ; matched ordinary satellites (same R, N, M_BGG, z) {fo.round(3)} (n={len(c)})')
print(f'mean enhancement of star-forming satellites expected from neighbours: CG {fc@A:+.3f} dex, matched {fo@A:+.3f}, difference {(fc-fo)@A:+.4f}±{np.sqrt(((fc-fo)**2)@(E**2)):.4f} dex')
for lab,f in [('the 75',c.set=='A paper 75'),('independent',c.set.isin(['B HMCG outside volume','C CG-like, not in HMCG']))]:
    cc=c[f]; dd=dn[f.to_numpy()]; fc1=np.array([((cc.dnn>=a)&(cc.dnn<z)).mean() for a,z in b]); fo1=np.array([((dd>=a)&(dd<z)).mean() for a,z in b]); print(f'   {lab}: {fc1.round(3)} vs {fo1.round(3)}, expected difference {(fc1-fo1)@A:+.4f} dex')
