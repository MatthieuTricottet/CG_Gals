"""Probe 29 - does halo mass explain the isolation effect?  Stacked satellite velocities (dynamical mass at fixed BGG luminosity) of isolated and compact hosts, and the quenched fraction of low-mass satellites versus stacked velocity dispersion."""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov
C=299792.458; rng=np.random.default_rng(7)
q=pd.read_pickle(W+'ext_q2.pkl'); x=pd.read_pickle(W+'ext.pkl'); zb=x[x.rank_M==1].set_index('host').z
H=q.groupby('host')[['compact','iso','nout1000','M_BGG','Nelig','halo']].first()
m=x[(x.rank_M>1)&x.host.isin(H.index)].copy(); print(len(m),'members;',[c for c in x.columns][:40])
for c in ('compact','iso','nout1000','Nelig'): m[c]=m.host.map(H[c])
m['MB']=m.host.map(H.M_BGG); m['dv']=C*(m.z-m.host.map(zb))/(1+m.host.map(zb)); m=m[m.dv.abs()<1500]; m['dv2']=(m.dv**2-42**2).clip(lower=0)/1e4
# quasi-Poisson regression of dv^2 with log link, clustered by host
def qp(v,cols,y='dv2'):
    Z=np.column_stack([np.ones(len(v))]+[v[c]-v[c].mean() if c not in ('compact','iso','both') else v[c] for c in cols]).astype(float); yy=v[y].to_numpy(float); b=np.zeros(Z.shape[1]); b[0]=np.log(yy.mean())
    for _ in range(60):
        mu=np.exp(Z@b); st=np.linalg.solve((Z*mu[:,None]).T@Z,Z.T@(yy-mu)); b+=st
        if np.abs(st).max()<1e-9: break
    mu=np.exp(Z@b); A=np.linalg.inv((Z*mu[:,None]).T@Z); U=Z*(yy-mu)[:,None]; g=pd.DataFrame(U).groupby(v.host.to_numpy()).sum().to_numpy(); V_=A@(g.T@g)@A; return {c:(b[i+1]/2/np.log(10),np.sqrt(V_[i+1,i+1])/2/np.log(10)) for i,c in enumerate(cols)}
m['zz']=m.host.map(zb)
fmt=lambda r:'  '.join(f'{k} {a:+.3f}±{e:.3f}' for k,(a,e) in r.items())
print('Delta log sigma at fixed M_BGG and z (dex):'); print('   all members          ',fmt(qp(m,['compact','iso','MB','zz']))); w=m[m.r<500] if 'r' in m else m; print('   R<500 kpc            ',fmt(qp(w,['compact','iso','MB','zz'])))
m['lN']=np.log10(m.Nelig); m['lo']=np.log10(1+m.nout1000); print('   + log N_elig         ',fmt(qp(m,['compact','iso','MB','zz','lN']))); print('   + log(1+outer)       ',fmt(qp(m,['compact','iso','MB','zz','lo'])))
# Relation between the quenched fraction of low-mass satellites and the stacked dispersion of their hosts
low=q[q.m0<10]
from scipy.optimize import minimize
def sig(v,nb=300):
    f=lambda a:np.sqrt(max((np.median(np.abs(a))/.6745)**2-42**2,1)); h=v.host.to_numpy(); u,k=np.unique(h,return_inverse=True); ix=[np.flatnonzero(k==i) for i in range(len(u))]; a=v.dv.to_numpy(); s0=f(a); rs=np.sqrt(np.mean(a**2)-42**2); b=[];b2=[]
    for _ in range(nb): j=np.concatenate([ix[i] for i in rng.integers(0,len(u),len(u))]); b.append(f(a[j])); b2.append(np.sqrt(np.mean(a[j]**2)-42**2))
    return s0,np.std(b),rs,np.std(b2)
def qf(v,y='Qc'):
    v=v.dropna(subset=[y]); p=v[y].mean(); g=v.groupby('host')[y].agg(['sum','size']); n=g['size'].sum(); e=np.sqrt(((g['sum']-p*g['size'])**2).sum())/n; return p,e,n
print('\nbins of outer galaxies within 1 Mpc (all R): stacked sigma (median-based, rms) and quenched fraction of M<10^10 satellites, R<300 kpc')
out=[]
for cell,fl in [('not isolated',lambda v:v.iso==0),('isolated',lambda v:v.iso==1),('compact+isolated',lambda v:(v.iso==1)&(v.compact==1)),('compact, not isolated',lambda v:(v.iso==0)&(v.compact==1))]:
    for a,b in [(0,0),(1,2),(3,5),(6,10),(11,20),(21,500)]:
        mm_=m[fl(m)&m.nout1000.between(a,b)]; l=low[fl(low)&low.nout1000.between(a,b)&(low.r<300)]
        if len(l)<25 or mm_.host.nunique()<10: continue
        s=sig(mm_); p=qf(l); p2=qf(l,'Q'); out.append((cell,a,b,mm_.host.nunique(),*s,*p,*p2,mm_.MB.mean())); print(f'   {cell:22s} {a:3d}-{b:<3d} hosts {mm_.host.nunique():4d} <M_BGG> {mm_.drop_duplicates("host").MB.mean():.2f} sigma {s[0]:.0f}±{s[1]:.0f} (rms {s[2]:.0f}±{s[3]:.0f})  Qc {100*p[0]:.0f}±{100*p[1]:.0f}% ({p[2]})  MPA {100*p2[0]:.0f}±{100*p2[1]:.0f}% ({p2[2]})')
pd.DataFrame(out,columns=['cell','a','b','nh','sig','esig','rms','erms','qc','eqc','nqc','q','eq','nq','MB']).to_csv(W+'halo_rel.csv',index=False)
