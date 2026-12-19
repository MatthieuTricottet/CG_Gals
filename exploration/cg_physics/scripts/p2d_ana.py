"""Duty cycle, episode lengths, turnover and 3D depth of the compact phase."""
from base import *

t,res=pickle.load(open(W+'orbit.pkl','rb')); dt=t[1]-t[0]; nt=len(t); obs=pd.read_pickle('obsflag.pkl'); print('dt',dt,'Gyr; span',t[-1])
dat=pickle.load(open('hostdat.pkl','rb')); N=pd.Series({h:q['N'] for h,q in dat.items()}); hal=pd.Series({h:q['halo'] for h,q in dat.items()})
F=np.array([[ (o['n']>0) for o in res[h]] for h in N.index]); Nn=np.array([[o['n'] for o in res[h]] for h in N.index]); F0=np.array([[(o['n0']>0) for o in res[h]] for h in N.index])
print('POSITIVE CONTROL: duty cycle (fraction of hosts in a CG-like state)'); d=F.mean((1,2)); print(' all  model %.3f -> %.1f hosts; observed %d (%.3f)'%(d.mean(),d.sum(),(obs.n>0).sum(),(obs.n>0).mean()))
for lo,hi in [(4,4),(5,5),(6,7),(8,10),(11,15),(16,200)]:
    m=N.between(lo,hi).to_numpy(); print(f'  Nelig {lo}-{hi}: hosts {m.sum()} model {d[m].sum():5.1f} observed {(obs.n.reindex(N.index).to_numpy()[m]>0).sum()}  duty {d[m].mean():.3f}; compact without isolation {F0[m].mean():.3f}')
print('  multiplicity model',{k:round((Nn==k).mean((1,2)).sum(),1) for k in (4,5,6,7,8)})
# episode durations: contiguous runs not touching the edges
def runs(f):
    f=np.concatenate([[0],f.astype(int),[0]]); s=np.flatnonzero(np.diff(f)==1); e=np.flatnonzero(np.diff(f)==-1); return s,e
for lab,FF in [('HMCG criteria',F),('compact, isolation ignored',F0)]:
    L=[]; 
    for i in range(len(N)):
        for r in range(FF.shape[1]):
            s,e=runs(FF[i,r]); k=(s>0)&(e<nt); L+=list((e-s)[k]*dt)
    L=np.array(L); w=L/L.sum()
    o=np.argsort(L); cw=np.cumsum(w[o]); print(f'{lab}: episodes {len(L)}, mean {L.mean():.3f} median {np.median(L):.3f} Gyr; length-weighted (as observed) median {L[o][np.searchsorted(cw,.5)]:.3f}, 16-84% {L[o][np.searchsorted(cw,.16)]:.3f}-{L[o][np.searchsorted(cw,.84)]:.3f}, 95% {L[o][np.searchsorted(cw,.95)]:.3f}; frac observed in episodes >0.5 Gyr {w[L>.5].sum():.3f} >1 Gyr {w[L>1].sum():.3f} >2 {w[L>2].sum():.3f}')
# autocorrelation
print('P(CG at t+D | CG at t), and baseline'); base_=F.mean()
for D in (.1,.2,.3,.5,.75,1,1.5,2,3,4):
    k=int(round(D/dt)); a=F[:,:,:-k]; b=F[:,:,k:]; a0=F0[:,:,:-k]; b0=F0[:,:,k:]; print(f'  {D} Gyr: {(a&b).sum()/a.sum():.3f}  (host-level baseline {(a.sum(2)*b.mean(2)).sum()/a.sum():.3f})  no-isolation {(a0&b0).sum()/a0.sum():.3f}')
# how many distinct hosts pass through a CG phase in the past X Gyr
for X in (1,2,4,8,12):
    k=int(X/dt); print(f'  hosts with at least one CG phase within {X} Gyr: {F[:,:,-k:].any(2).mean():.3f}')
