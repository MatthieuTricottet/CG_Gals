"""A1: sample accounting, Table 4 refit, split-group and Lim-3688 sensitivities."""
import numpy as np, pandas as pd
from ac_common import *

obj = load_pickle()
f = build_frame(obj)
print('== Table 1 accounting ==')
for s in SAMPLES:
    x = f[f['sample'] == s]
    print(f"{s:10s} groups={x.Group.nunique():4d} galaxies={len(x):5d} phys_clusters={x.phys.nunique()}")
print('CG4 class counts (groups):', obj['CG4_Groups']['Class'].value_counts().to_dict())
print('CG4 phys groups that are HMCG-only (no Lim host):', f.loc[f.is_CG4==1,'phys'].str.startswith('HMCG').sum())
# overlap checks
cg_obj = set(f.loc[f.is_CG4==1,'objid'])
for s in CONTROLS:
    print(f"  {s}: CG4 objids in control = {len(cg_obj & set(f.loc[f['sample']==s,'objid']))}; control phys groups shared with CG4 hosts = {len(set(f.loc[f['sample']==s,'phys']) & set(f.loc[f.is_CG4==1,'phys']))}")

X = ['is_CG4', 'logM', 'z', 'sat', 'logLq', 'sigma_v']
STD = ['logM', 'z', 'logLq', 'sigma_v']
def table4(frame, label):
    print(f'\n== Table 4 E-vs-S [{label}] ==')
    out = {}
    for c in CONTROLS:
        sub = frame[frame['sample'].isin(['CG4', c])]
        ra = logit_cluster(sub, 'E', X, standardize=STD)
        rs = logit_cluster(sub[sub.sat == 1], 'E', [v for v in X if v != 'sat'], standardize=STD)
        print(f"  {c:10s} all: {fmt(ra)}\n  {'':10s} sat: {fmt(rs)}")
        out[c] = (ra, rs)
    return out

base = table4(f, 'published sample')
print('\n== Table 4 quenched rows ==')
for c in CONTROLS:
    sub = f[f['sample'].isin(['CG4', c])]
    print(f"  {c:10s} Q all: {fmt(logit_cluster(sub,'Q',X,standardize=STD))}")
    print(f"  {'':10s} Q sat: {fmt(logit_cluster(sub[sub.sat==1],'Q',[v for v in X if v!='sat'],standardize=STD))}")

# --- split-group sensitivity: rebuild CG4 from the 78-group CSVs ---
cg78 = pd.read_csv(f'{DATA}/CG4_Gals.csv'); G78 = pd.read_csv(f'{DATA}/CG4_Groups.csv')
print('\nCSV CG4 groups:', G78.Group.nunique(), 'galaxies:', len(cg78), 'split groups:', (G78.Class=='Split').sum())
# consistency of non-split rows between CSV and pickle
m = obj['CG4_Gals'][['objid','lgm','z','rank_M']].merge(cg78[['objid','lgm','z','rank_M']], on='objid', suffixes=('_pkl','_csv'))
print('non-split rows matched CSV<->pickle:', len(m), ' max|dlgm|', np.nanmax(np.abs(m.lgm_pkl-m.lgm_csv)), ' rank equal:', (m.rank_M_pkl==m.rank_M_csv).all())
cg78 = cg78.copy(); cg78['lgm'] = pd.to_numeric(cg78['lgm'], errors='coerce').where(lambda v: v.between(5,14))
f78 = build_frame(obj, cg_gals=cg78, cg_groups=G78)
spl = f78[(f78.is_CG4==1) & f78.Group.isin(G78.loc[G78.Class=='Split','Group'])]
print('split galaxies:', len(spl), ' GZ classes:', spl.gz.value_counts().to_dict(), ' split sat E-frac:', round(spl.loc[spl.sat==1,'E'].mean(),3))
ns = f78[(f78.is_CG4==1) & ~f78.Group.isin(G78.loc[G78.Class=='Split','Group'])]
print('non-split sat E-frac:', round(ns.loc[ns.sat==1,'E'].mean(),3))
with_split = table4(f78, 'with 16 split groups restored')
# split-only CG4 vs controls
fs = pd.concat([spl, f78[f78.is_CG4==0]])
table4(fs, 'split groups ONLY (16 groups) vs controls')

# --- Lim 3688 retained ---
ext = {}
for s in ['Control4B', 'Control4C']:
    raw = pd.read_csv(f'{DATA}/{s}_Gals.csv'); rawG = pd.read_csv(f'{DATA}/{s}_Groups.csv')
    add = raw[raw.Group == 3688].copy()
    g = pd.concat([obj[s+'_Gals'], add], ignore_index=True, sort=False)
    G = pd.concat([obj[s+'_Groups'], rawG[rawG.Group==3688]], ignore_index=True, sort=False)
    ext[s] = (g, G)
f3688 = build_frame(obj, extra_control=ext)
print('\n3688 quartet sigma_v:', f3688.loc[f3688.Group==3688].groupby('sample').sigma_v.first().round(0).to_dict())
table4(f3688[f3688['sample']!='RG4'].pipe(lambda d: pd.concat([d, f[f['sample']=='RG4']])), 'Lim 3688 retained')

# velocity outliers in other control quartets (interloper audit)
print('\n== interloper audit: max |v_i - v_mean|/(1+z) per quartet ==')
for s in SAMPLES:
    x = f[f['sample']==s]
    dv = x.groupby('Group').apply(lambda d: (C*(d.z - d.z.mean())/(1+d.z.mean())).abs().max())
    sv = x.groupby('Group').sigma_v.first()
    print(f"  {s:10s} sigma_v median={sv.median():.0f} p95={sv.quantile(.95):.0f} max={sv.max():.0f}; quartets with max|dv|>1000 km/s: {(dv>1000).sum()} (>1500: {(dv>1500).sum()})")
