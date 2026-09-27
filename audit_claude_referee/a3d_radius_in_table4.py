"""A3d: does BGG-centric projected radius absorb the between-sample satellite E excess?"""
import numpy as np, pandas as pd, warnings
from astropy.cosmology import Planck15
import astropy.units as u
from ac_common import *
warnings.simplefilter('ignore')
f = build_frame()
theta = (f.dist2BGG.values / 3600.0) * u.rad
f['Rbgg'] = (theta.to(u.arcmin) * Planck15.kpc_proper_per_arcmin(f.z_grp.values)).to(u.kpc).value
f['logR'] = np.log10(f.Rbgg.where(f.Rbgg > 0))
s = f[f.sat == 1].copy()
print('Satellite BGG-centric radius [kpc] median (IQR):')
print(s.groupby('sample').Rbgg.describe(percentiles=[.25,.5,.75])[['25%','50%','75%']].round(0).to_string())
X = ['is_CG4','logM','z','logLq','sigma_v']; STD = ['logM','z','logLq','sigma_v','logR']
print('\n== Satellite E-vs-S: published covariates vs + log R_BGG ==')
for c in CONTROLS:
    sub = s[s['sample'].isin(['CG4', c])]
    r0 = logit_cluster(sub, 'E', X, standardize=STD)
    r1 = logit_cluster(sub, 'E', X + ['logR'], standardize=STD)
    fit, d = logit_cluster(sub, 'E', X + ['logR'], standardize=STD, return_fit=True)
    print(f"  {c:10s} base: {fmt(r0)}\n  {'':10s} +logR: {fmt(r1)}   [logR OR/SD={np.exp(fit.params['logR']):.2f}, p={fit.pvalues['logR']:.2g}]")
    # common support in radius: keep satellites with R_BGG within the CG4 5-95% range
    lo, hi = s.loc[s.is_CG4==1,'Rbgg'].quantile([.05,.95])
    cs = sub[sub.Rbgg.between(lo, hi)]
    r2 = logit_cluster(cs, 'E', X + ['logR'], standardize=STD)
    print(f"  {'':10s} radial common support [{lo:.0f},{hi:.0f}] kpc +logR: {fmt(r2)}")
print('\n== Same for the quenched outcome (satellites) ==')
for c in CONTROLS:
    sub = s[s['sample'].isin(['CG4', c])]
    print(f"  {c:10s} base: {fmt(logit_cluster(sub,'Q',X,standardize=STD))}\n  {'':10s} +logR: {fmt(logit_cluster(sub,'Q',X+['logR'],standardize=STD))}")
# raw E fraction in radial bins
s['Rbin'] = pd.cut(s.Rbgg, [0, 75, 150, 300, 600, 5000])
print('\nSatellite E fraction by BGG-centric radius bin (E/(E+S), n):')
t = s.dropna(subset=['E']).groupby(['Rbin','sample'], observed=True).E.agg(['mean','size']).round(2).unstack()
print(t.to_string())
