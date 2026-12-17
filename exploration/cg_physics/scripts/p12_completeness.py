"""Probe 12 - is the low-mass star-formation contrast a stellar-mass completeness effect?
Satellites are selected within 3 mag of the BGG in M_r.  At fixed stellar mass a passive
galaxy is fainter in r than a star-forming one, so passive satellites drop out first."""
from base import *
from src.cores import models as M
from src.cores.common import BASE
d=load(); pc=d['pc']; cg=d['cg']; co=d['cores']; pool=d['pool']
ms=4.68
for df in (pc,cg,co,pool):
    df['logLr']=(ms-df.M_r)/2.5
    df['ml']=df.mass-df.logLr
    df['Mlimr']=df.M_BGG+3
    df['dM']=df.M_r-df.M_BGG
# M/L_r of passive and star-forming satellites
el=pc[pc.eligible&(pc.rank_M>1)&pc.mass.notna()&pc.Q.notna()]
for lo,hi in [(9,9.6),(9.6,9.8),(9.8,10),(10,10.3),(10.3,10.7),(10.7,11.5)]:
    s=el[el.mass.between(lo,hi)]
    print(f"{lo}-{hi}: n={len(s)} fQ={s.Q.mean():.2f}  log M/L_r passive med={s[s.Q==1].ml.median():.3f} (p84 {s[s.Q==1].ml.quantile(.84):.3f})  SF med={s[s.Q==0].ml.median():.3f} (p84 {s[s.Q==0].ml.quantile(.84):.3f})")
mlq=el[(el.Q==1)&el.mass.between(9.8,10.8)].ml
print('passive M/L: med',mlq.median(),'p84',mlq.quantile(.84),'p95',mlq.quantile(.95))
for name,df in [('CG',cg),('cores',co)]:
    s=df[df.sat==1].copy(); s['mlim50']=(ms-s.Mlimr)/2.5+mlq.median(); s['mlim95']=(ms-s.Mlimr)/2.5+mlq.quantile(.95)
    print(name,'limiting M_r median',s.groupby('unit').Mlimr.first().median(),'passive mass limit (median M/L) quartiles',s.groupby('unit').mlim50.first().quantile([.1,.25,.5,.75,.9]).round(2).tolist(),' p95:',s.groupby('unit').mlim95.first().quantile([.1,.25,.5,.75,.9]).round(2).tolist())
    low=s[s.mass<10]; print('  low-mass sats',len(low),'complete at median M/L:',(low.mass>low.mlim50).sum(),' at p95:',(low.mass>low.mlim95).sum())
    print('  dM of low-mass sats median',low.dM.median(),' r mag',low.rmag.median(), 'M_r',low.M_r.median())
