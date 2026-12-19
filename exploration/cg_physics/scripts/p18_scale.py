"""Probe 18 - marginal effects of compactness and isolation (points), residual CG effect, and the scale of the environment."""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov

q=pd.read_pickle(W+'ext_q.pkl'); q['mm2']=q.mm**2; q['lr2']=np.maximum(q.lr,0); q['spec']=q.Q.notna()
def X(v,cols): return np.column_stack([np.ones(len(v))]+[v[k] for k in cols]).astype(float)
def ame(v,y,cols,flags,bi=True):
    v=v.dropna(subset=[y]); Z=X(v,cols+flags); yy=v[y].to_numpy(float); b=glm(Z,yy,np.ones(len(v)),bi); V=robust_cov(Z,yy,np.ones(len(v)),b,v.host.to_numpy(),bi); out=[]
    for f in flags:
        j=1+len(cols)+flags.index(f); A=Z.copy(); A[:,j]=1; C=Z.copy(); C[:,j]=0
        if 'both' in flags and f!='both':
            jb=1+len(cols)+flags.index('both'); oth=1+len(cols)+flags.index('iso' if f=='compact' else 'compact'); A[:,jb]=A[:,oth]; C[:,jb]=0
        if bi:
            pa,pc_=expit(A@b),expit(C@b); d=100*(pa-pc_).mean(); g=100*((pa*(1-pa))@A-(pc_*(1-pc_))@C)/len(v)
        else: d=((A-C)@b).mean(); g=(A-C).mean(0)
        out.append((d,np.sqrt(g@V@g)))
    return out,len(v)
base_=['mm','mm2','zz','MB','lr','lr2']
print('Average marginal effects at fixed mass, z, M_BGG and distance to the BGG (points; dex for ssfr)')
for lab,g in [('all masses',lambda v:v.m0>0),('M<10',lambda v:v.m0<10),('M>=10',lambda v:v.m0>=10)]:
    for y,bi,nm in [('E',True,'GZ1 E (z<0.045)'),('Q',True,'MPA quenched (z<0.045)'),('Qc',True,'colour quenched (all z)'),('ssfrp',False,'sSFR proxy (all z)')]:
        for add,al in (([],'base'),(['lNN'],'+richness')):
            o,n=ame(q[g(q)],y,base_+add,['compact','iso'],bi); fm=(lambda a:f'{a[0]:+5.1f}±{a[1]:.1f}') if bi else (lambda a:f'{a[0]:+.3f}±{a[1]:.3f}'); print(f'  {lab:10s} {nm:24s} {al:10s} n={n:4d}  compact {fm(o[0])}   isolated {fm(o[1])}')
print('\nResidual effect of being a full Hickson-like quartet once neighbours are counted (M<10)')
v=q[q.m0<10].copy(); v['like']=v.both
for y,bi in [('Qc',True),('Q',True),('ssfrp',False)]:
    for add in ([],['lnb'],['lnb','lrg'],['lNN','lrg','lnb']): o,n=ame(v,y,base_+add,['like'],bi); print(f'  {y:6s} + {add}: {o[0][0]:+.3f}±{o[0][1]:.3f} n={n}')
# scale of the environment: count eligible neighbours in fixed apertures around the BGG, satellites at R<300 kpc
dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); s=pd.read_pickle(W+'ext_s3.pkl'); s=s[(s.r<300)].copy(); s['mm']=s.m0-9.8; s['mm2']=s.mm**2; s['lr']=np.log10(s.r.clip(lower=15)/120); s['lr2']=np.maximum(s.lr,0); s['zz']=(s.zb-.045)/.02
RR={h:np.hypot(*d['p'].T)[1:]*d['kpc'] for h,d in dat.items()}; s=s[s.host.isin(RR)]
aps=[150,250,350,500,700,1000,1500]
for a in aps: s[f'N{a}']=np.log10([max((RR[h]<a).sum()-(r<a),0)+1 for h,r in zip(s.host,s.r)])
s['Nr']=np.log10([max((RR[h]<.5*r2).sum()-(r<.5*r2),0)+1 for h,r,r2 in zip(s.host,s.r,s.r200)]); s['Nr1']=np.log10([max((RR[h]<r2).sum()-1,0)+1 for h,r2 in zip(s.host,s.r200)]); s['Nt']=np.log10(s.Nelig); s['lsig']=np.log10(s.h_sig.clip(lower=40)/200)
from numpy.linalg import slogdet
def ll(v,y,cols):
    v=v.dropna(subset=[y]); Z=X(v,cols); yy=v[y].to_numpy(float); b=glm(Z,yy,np.ones(len(v)),True); p=expit(Z@b); V=robust_cov(Z,yy,np.ones(len(v)),b,v.host.to_numpy(),True); return 2*np.sum(yy*np.log(p)+(1-yy)*np.log(1-p)),b[-1]*v[cols[-1]].std(),np.sqrt(V[-1,-1])*v[cols[-1]].std(),len(v)
for lab,g in [('M<10',lambda v:v.m0<10),('M 10-10.5',lambda v:v.m0.between(10,10.5)),('M>10.5',lambda v:v.m0>10.5)]:
    for y in ('Qc','Q'):
        w=s[g(s)]; l0,_,_,n=ll(w,y,base_); print(f'\n{lab} {y} (n={n}, R<300 kpc): likelihood gain (Delta 2lnL) and log-odds per SD of each environment measure'); print('   '+'  '.join(f"{c}: {ll(w,y,base_+[c])[0]-l0:5.1f} ({ll(w,y,base_+[c])[1]:+.2f}±{ll(w,y,base_+[c])[2]:.2f})" for c in [f'N{a}' for a in aps]+['Nr','Nr1','Nt','lsig']))
s.to_pickle(W+'ext_scale.pkl')
