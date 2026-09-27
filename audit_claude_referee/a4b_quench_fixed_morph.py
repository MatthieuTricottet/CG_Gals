"""A4b: quenching at fixed morphology AND fixed stellar mass (satellites) — does the
'no CG-specific quenching' claim survive mass adjustment within morphology strata?"""
import numpy as np, pandas as pd, warnings
from ac_common import *
warnings.simplefilter('ignore')
f = build_frame(); s = f[f.sat == 1]
Xc = ['is_CG4','logM','z','logLq','sigma_v']; STD = ['logM','z','logLq','sigma_v']
print('Satellite logM* median (IQR) by sample and GZ1 class:')
print(s[s.gz.isin(['E','S'])].groupby(['gz','sample']).logM.describe()[['25%','50%','75%','count']].round(2).to_string())
print('\n== Q ~ CG4 + covariates within GZ1 strata (satellites) ==')
for gz in ['E','S']:
    for c in CONTROLS:
        sub = s[s['sample'].isin(['CG4',c]) & (s.gz==gz)]
        r = logit_cluster(sub,'Q',Xc,standardize=STD); r2 = logit_cluster(sub,'Q',['is_CG4','logM'],standardize=['logM'])
        print(f"  GZ1-{gz} {c:10s} full covs: {fmt(r)}\n  {'':13s} mass only: {fmt(r2)}")
print('\n== Q ~ CG4 + E + covariates, continuous p_E instead of binary class (satellites) ==')
for c in CONTROLS:
    sub = s[s['sample'].isin(['CG4',c]) & s.p_E.notna()]
    print(f"  {c:10s} +p_E,p_S: {fmt(logit_cluster(sub,'Q',Xc+['p_E','p_S'],standardize=STD))}")
    print(f"  {'':10s} +E + logR-free, mass only: {fmt(logit_cluster(sub[sub.E.notna()],'Q',['is_CG4','logM','E'],standardize=['logM']))}")
# pooled dedup
pri = {'CG4':0,'RG4':1,'Control4B':2,'Control4C':3}
ded = f.sort_values('sample', key=lambda x: x.map(pri), kind='stable'); ded = pd.concat([ded[ded.is_CG4==1], ded[ded.is_CG4==0].drop_duplicates('objid')])
sd = ded[ded.sat==1]
print(f"\n  pooled dedup satellites Q | E,covs: {fmt(logit_cluster(sd,'Q',Xc+['E'],standardize=STD))}")
print(f"  pooled dedup satellites E | Q,covs: {fmt(logit_cluster(sd,'E',Xc+['Q'],standardize=STD))}")
