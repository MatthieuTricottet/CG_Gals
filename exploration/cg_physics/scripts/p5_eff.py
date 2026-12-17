"""Probe 5 - environmental efficiencies relative to isolated (N=1) Lim centrals of the same
stellar mass: eps_q = (f_q - f_q,field)/(1 - f_q,field) and the same for the E class."""
from base import *
from src.cores.models import glm
from scipy.special import expit
d=load(); pc=d['pc']; f=pd.read_pickle('field.pkl'); h=pd.read_pickle('host.pkl')
f=f[f.lgm.between(8.8,11.6)].rename(columns={'lgm':'mass'}); f['zz']=f.z if 'z' in f else np.nan
f['cls']=np.where(f.p_E>0.5,1.0,np.where(f.p_S>0.5,0.0,np.nan))
f['Mr']=4.68-2.5*f.logL   # Lim luminosity (z=0.1 frame, h^-2) - only used to mimic the cut
print('field',len(f),'E known',f.cls.notna().sum(),'E frac by mass')
bins=[9,9.6,9.8,10,10.2,10.4,10.7,11,11.5]
for a,b in zip(bins[:-1],bins[1:]):
    q=f[f.mass.between(a,b)]; print(f"  {a}-{b}: n={len(q)} fQ={q.Q.mean():.3f} fE={q.cls.mean():.3f}")
# smooth field relations (cubic logistic in mass)
def poly(m): m=np.asarray(m)-10.2; return np.column_stack([np.ones_like(m),m,m**2,m**3])
def fitf(col):
    v=f.dropna(subset=[col]); return glm(poly(v.mass),v[col].to_numpy(float),np.ones(len(v)))
bq,be=fitf('Q'),fitf('cls')
fq=lambda m: expit(poly(m)@bq); fe=lambda m: expit(poly(m)@be)
pool=d['pool']; sets={'CG':d['cg'],'matched cores':d['cores'],'ordinary R<150':pool[(pool.r>0)&(pool.r<150)],'ordinary 150-300':pool[pool.r.between(150,300)],'ordinary 300-600':pool[pool.r.between(300,600)],'ordinary >600':pool[pool.r>600],
      'CG hosts, outside':pc[pc.eligible&pc.host.isin(d['cg'].host)&~pc.objid.isin(d['cg'].objid)]}
rng=np.random.default_rng(5)
def eff(s,col,ff):
    v=s[(s.rank_M>1)].dropna(subset=['mass',col]); v=v[v.mass.between(9,11.6)]; e=ff(v.mass); y=v[col].to_numpy(float)
    ids=np.unique(v.host); pos=np.searchsorted(ids,v.host)
    def st(w): return np.sum(w*y)/w.sum(),np.sum(w*e)/w.sum()
    a,b=st(np.ones(len(v))); B=[]
    for _ in range(1000):
        w=rng.multinomial(len(ids),np.ones(len(ids))/len(ids))[pos].astype(float)
        if w.sum()==0: continue
        x,yy=st(w); B.append((x-yy)/(1-yy))
    return len(v),a,b,(a-b)/(1-b),*np.quantile(B,[.16,.84])
for lab,lo,hi in [('9-10',9,10),('10-10.5',10,10.5),('>10.5',10.5,11.6),('all',9,11.6)]:
    print('\nmass',lab)
    for nm,s in sets.items():
        q=s[s.mass.between(lo,hi)]
        r=eff(q,'Q',fq); t=eff(q,'E',fe)
        print(f"  {nm:20s} nQ={r[0]:4d} fQ={r[1]:.2f} field {r[2]:.2f} eps_q={r[3]:+.2f} [{r[4]:+.2f},{r[5]:+.2f}] | nE={t[0]:4d} fE={t[1]:.2f} field {t[2]:.2f} eps_E={t[3]:+.2f} [{t[4]:+.2f},{t[5]:+.2f}]  ratio E/q={t[3]/r[3]:.2f}")
