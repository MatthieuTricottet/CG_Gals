"""Probe 34 - E class with host and outside neighbours, merger times within the validity range of Kitzbichler & White (2008), neighbour distances saved for the figure."""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov

q=pd.read_pickle(W+'ext_q3.pkl')
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def ame(v,y,cols,flags):
    v=v.dropna(subset=[y]); A0=X(v,cols+flags); yy=v[y].to_numpy(float); w=np.ones(len(v)); b=glm(A0,yy,w); V=robust_cov(A0,yy,w,b,v.host.to_numpy(),True); o=[]
    for f in flags:
        j=1+len(cols)+flags.index(f); A=A0.copy(); A[:,j]=1; C_=A0.copy(); C_[:,j]=0; pa,pc_=expit(A@b),expit(C_@b); g=((pa*(1-pa))@A-(pc_*(1-pc_))@C_)/len(v); o.append(f'{f} {100*np.mean(pa-pc_):+5.1f}±{100*np.sqrt(g@V@g):.1f}')
    return '  '.join(o)+f'  n={len(v)}'
q['fin']=(q.nin>0).astype(float); q['fex']=(q.nex>0).astype(float); B=['mm','mm2','zz','MB','lr','lr2']
for lab,v in [('all',q),('M<10',q[q.m0<10]),('M>=10',q[q.m0>=10])]: print(lab,'E: ',ame(v,'E',B,['compact','fin','fex']),'| + richness',ame(v,'E',B+['lNN'],['compact','fin','fex'])); print(lab,'E 2x2:',ame(v,'E',B,['compact','iso']),'| + richness',ame(v,'E',B+['lNN'],['compact','iso']))
# the external-only lead of the Paper III notebook: compact cores disqualified only by an outside neighbour
for lab,v in [('compact cores',q[q.compact==1])]:
    v=v.assign(extonly=((v.nin==0)&(v.nex>0)).astype(float),hostnb=(v.nin>0).astype(float)); print(lab,'E relative to isolated compact cores:',ame(v,'E',B,['extonly','hostnb'])); print(lab,'quenched:',ame(v,'Q',B,['extonly','hostnb']))
# merger times
d=load(); cg=d['cg']; w=cg[cg.sat==1].dropna(subset=['mass']).copy(); b=cg[cg.sat==0].set_index('host').mass; w['mb']=w.host.map(b); h=.678; dz=d['pc']; z0=dz[dz.rank_M==1].set_index('host').z; w['dv']=299792.458*(w.z-w.host.map(z0)).abs()/(1+w.z)
print('\nsatellites with BGG mass',w.mb.notna().sum(),'of',len(w),'; |dv|<300 km/s fraction',(w.dv<300).mean().round(2)); maj=w[(w.mb-w.mass<np.log10(4))&(w.mass>np.log10(5e9/h))]; print('major pairs (ratio <4, M*>5e9/h):',len(maj))
for lab,M,v in [('satellite mass, all satellites',w.mass,w),('satellite mass, major',maj.mass,maj),('BGG mass, major',maj.mb,maj)]:
    T=np.where(v.dv<300,2.2*(v.r*h/50)*(10**M*h/4e10)**-.3*(1+v.z/8),3.2*(v.r*h/50)*(10**M*h/4e10)**-.3*(1+v.z/20)); print(f'   {lab}: median {np.median(T):.1f} Gyr, 16-84% {np.quantile(T,.16):.1f}-{np.quantile(T,.84):.1f}, <1 Gyr {np.mean(T<1):.3f} (n={len(T)})')
