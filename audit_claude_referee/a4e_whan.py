"""A4e/f: WHAN-style decomposition of the strong-Halpha deficit (needs a4c_frame.csv)."""
import pandas as pd, numpy as np, warnings
from ac_common import *
warnings.simplefilter('ignore')
f = pd.read_csv('a4c_frame.csv'); ew = -f.h_alpha_eqw; nh = f.log_NII_Ha
f['whan_agn'] = np.where(ew.notna(), ((ew >= 3) & (nh >= -0.4)).astype(float), np.nan)
f['whan_sf'] = np.where(ew.notna(), ((ew >= 3) & (nh < -0.4)).astype(float), np.nan)
f['sAGN'] = np.where(ew.notna(), ((ew > 6) & (nh >= -0.4)).astype(float), np.nan)
f['wAGN'] = np.where(ew.notna(), ((ew.between(3, 6)) & (nh >= -0.4)).astype(float), np.nan)
print(f.groupby('sample')[['ha_strong','whan_sf','whan_agn','sAGN','wAGN']].mean().round(3).to_string())
for y in ['ha_strong','whan_sf','whan_agn','sAGN','wAGN']:
    out=[]
    for c in CONTROLS:
        r = logit_cluster(f[f['sample'].isin(['CG4',c])], y, ['is_CG4','logM','E'], standardize=['logM']); out.append(f"{r['OR']:.2f} [{r['lo']:.2f},{r['hi']:.2f}] p={r['p']:.2g}")
    print(f"  {y:10s} ~ CG4 + logM + E : " + ' | '.join(out))
Xf = ['is_CG4','logM','E','z','logLq','sigma_v']; STDf=['logM','z','logLq','sigma_v']
for y in ['whan_sf','whan_agn']:
    out=[]
    for c in CONTROLS:
        r = logit_cluster(f[f['sample'].isin(['CG4',c]) & (f.sat==1)], y, Xf, standardize=STDf); out.append(f"{r['OR']:.2f} [{r['lo']:.2f},{r['hi']:.2f}] p={r['p']:.2g}")
    print(f"  satellites {y:8s} full covs + E: " + ' | '.join(out))
pri={'CG4':0,'RG4':1,'Control4B':2,'Control4C':3}
d=f.sort_values('sample', key=lambda s: s.map(pri), kind='stable'); d=pd.concat([d[d.is_CG4==1], d[d.is_CG4==0].drop_duplicates('objid')])
print('  pooled dedup, WHAN AGN-like, full covariates + E:', fmt(logit_cluster(d, 'whan_agn', Xf+['sat'], standardize=STDf)))
