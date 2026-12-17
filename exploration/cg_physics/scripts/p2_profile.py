"""Projected profile of eligible satellites and the 3D tracer density used in the orbit model."""
from base import *
from scipy.optimize import minimize
d=load(); pc=d['pc']
s=pc[pc.eligible&(pc.rank_M>1)]; x=(s.r/s.r200).to_numpy()
print('x quantiles',np.quantile(x,[.05,.1,.25,.5,.75,.9,.95,.99]).round(3),'n',len(x))
# tracer rho ~ 1/(x (1+c x)^2) truncated at xt; projected numerically by Monte Carlo
rng=np.random.default_rng(0)
def sample(c,xt,n):
    u=rng.uniform(size=n); g=np.linspace(1e-4,xt,4000); m=np.log(1+c*g)-c*g/(1+c*g); r=np.interp(u*m[-1],m,g); mu=rng.uniform(-1,1,n); return r*np.sqrt(1-mu**2),r
q=np.linspace(.02,.98,49); xo=np.quantile(x,q); best=[]
for c in (0.5,1,1.5,2,3,4,6):
    for xt in (1.2,1.4,1.6,1.8,2.0,2.5):
        R,_=sample(c,xt,200000); D=np.max(np.abs(np.searchsorted(np.sort(R),np.sort(x))/len(R)-np.arange(1,len(x)+1)/len(x))); best.append((D,c,xt))
best.sort(); print(best[:8])
