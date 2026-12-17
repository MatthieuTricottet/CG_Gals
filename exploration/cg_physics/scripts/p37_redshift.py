"""Probe 37 - why is the isolation effect not seen beyond z=0.0452 below 10^10 Msun? Completeness of passive galaxies, and the 10-10.5 range where they are still complete."""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov

q=pd.read_pickle(W+'ext_q3.pkl'); s=pd.read_pickle(W+'ext_s3.pkl')
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def ame(*a):
    try: return ame_(*a)
    except Exception as e: return f'not estimable ({e}) n={len(a[0])}'
def ame_(v,y,cols,flags):
    v=v.dropna(subset=[y]); A0=X(v,cols+flags); yy=v[y].to_numpy(float); w=np.ones(len(v)); b=glm(A0,yy,w); V=robust_cov(A0,yy,w,b,v.host.to_numpy(),True); o=[]
    for f in flags:
        j=1+len(cols)+flags.index(f); A=A0.copy(); A[:,j]=1; C_=A0.copy(); C_[:,j]=0; pa,pc_=expit(A@b),expit(C_@b); g=((pa*(1-pa))@A-(pc_*(1-pc_))@C_)/len(v); o.append(f'{f} {100*np.mean(pa-pc_):+5.1f}±{100*np.sqrt(g@V@g):.1f}')
    return '  '.join(o)+f'  n={len(v)} (isolated {int(v.iso.sum())})'
pas=s[(s.Qc==1)&s.m0.between(9.3,11.3)]; c=np.polyfit(pas.m0,pas.M_r,1); q['Mp']=np.polyval(c,q.m0)-q.M_BGG; B=['mm','mm2','zz','MB','lr','lr2']
for lab,g in [('M<10',q[q.m0<10]),('10-10.5',q[q.m0.between(10,10.5)]),('10.5-11',q[q.m0.between(10.5,11)])]:
    for a,b in [(0,.03),(.03,.0452),(.0452,.06),(.06,.09)]:
        v=g[g.zb.between(a,b)]; f=(v.Mp<2.8).mean(); w=v[v.Mp<2.8]
        print(f'{lab:8s} z {a}-{b}: passive galaxies of that mass inside the magnitude range for {100*f:3.0f}% of satellites; all:',ame(v,'Qc',B,['compact','iso']),'| complete part:',ame(w,'Qc',B,['compact','iso']) if len(w)>150 and w.iso.sum()>20 else f'n={len(w)} too few')
for lab,g in [('all masses, passive-complete, z<=0.0452',q[(q.Mp<2.8)&(q.zb<=.0452)]),('all masses, passive-complete, z>0.0452',q[(q.Mp<2.8)&(q.zb>.0452)]),('M<10.5, passive-complete, z>0.0452',q[(q.Mp<2.8)&(q.zb>.0452)&(q.m0<10.5)])]: print(lab,ame(g,'Qc',B,['compact','iso']))
