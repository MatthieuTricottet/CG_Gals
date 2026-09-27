"""A3c: within-host conditional logit (Sect. 3.1, App. H) — replication and specification audit."""
import numpy as np, pandas as pd, warnings
from astropy.cosmology import Planck15
import astropy.units as u
from statsmodels.discrete.conditional_models import ConditionalLogit
import statsmodels.formula.api as smf, statsmodels.api as sm
from ac_common import *
warnings.simplefilter('ignore')
obj = load_pickle()
pc = pd.read_csv(f'{DATA}/PC_Gals.csv'); pg = pd.read_csv(f'{DATA}/PC_Groups.csv')
G = obj['CG4_Groups']; cg = obj['CG4_Gals']
emb = G.loc[G.Class.isin(['Embedded', 'Predom']), 'Group']
cgm = cg[cg.Group.isin(emb)]
hosts = cgm[['objid','Group']].merge(pc[['objid','Group']].rename(columns={'Group':'host'}), on='objid')
H = pc[pc.Group.isin(hosts.host.unique())].copy()
H['cg'] = H.objid.isin(cgm.objid).astype(int)
H['cg_id'] = H.objid.map(cgm.set_index('objid').Group)
sd = obj['SDSS_withAGN'].drop_duplicates('objid')[['objid','p_E','p_S']]
H = H.merge(sd, on='objid', how='left')
H['E'] = np.where(H.p_E > .5, 1.0, np.where(H.p_S > .5, 0.0, np.nan))
H['logM'] = pd.to_numeric(H.lgm_tot_p50, errors='coerce').where(lambda v: v.between(5, 14))
zg = pd.to_numeric(H.Yang_z_CMB_group, errors='coerce').fillna(H.z)
theta = (H.dist2BGG.values / 3600.0) * u.rad
H['R'] = (theta.to(u.arcmin) * Planck15.kpc_proper_per_arcmin(zg.values)).to(u.kpc).value
H = H.merge(pg[['Group','r_200_kpc','lMass_200','NbGal']], on='Group', how='left')
H['R_r200'] = H.R / H.r_200_kpc
H['logR'] = np.log10(H.R + 20.0)     # softened log radius (BGG at R=0)
H['rank'] = H.rank_M
H['bgg'] = (H['rank'] == 1).astype(int)
print(f"hosts={H.Group.nunique()} members={len(H)} CG members={H.cg.sum()} hosts with >1 CG4: {(hosts.groupby('host').Group.nunique()>1).sum()}")
print('host BGGs that are CG members:', int(H.loc[H.bgg==1,'cg'].sum()), '/', int(H.bgg.sum()))
print(f"host richness: median N={H.groupby('Group').size().median():.0f}, max={H.groupby('Group').size().max()}")

def clogit(df, covs, label, y='E'):
    d = df[['Group','cg',y,*covs]].dropna()
    inf = d.groupby('Group')[y].nunique(); d = d[d.Group.isin(inf[inf > 1].index)]
    Xd = d[['cg', *covs]].astype(float).copy()
    for c in covs:
        if Xd[c].nunique() > 2: Xd[c] = (Xd[c] - Xd[c].mean()) / Xd[c].std(ddof=0)
    r = ConditionalLogit(d[y].values.astype(float), Xd.values, groups=d.Group.values).fit(method='bfgs', disp=False, maxiter=2000)
    ci = r.conf_int()[0]
    print(f"  {label:58s} OR={np.exp(r.params[0]):.2f} [{np.exp(ci[0]):.2f},{np.exp(ci[1]):.2f}] p={r.pvalues[0]:.3g} n={len(d)} strata={d.Group.nunique()} nCG={int(d.cg.sum())}")
    return r

print('\n== Replication (paper: 1.47 [0.92,2.35] p=0.108; without radius 1.90 [1.23,2.95] p=0.004) ==')
clogit(H, ['logM','rank','R'], 'mass + host rank + R[kpc, linear]  (published)')
clogit(H, ['logM','rank'], 'mass + host rank  (published, no radius)')
globals().pop('C', None)
d_fe = H[['Group','cg','E','logM','rank','R']].dropna().copy()
for c in ['logM','rank','R']: d_fe[c] = (d_fe[c]-d_fe[c].mean())/d_fe[c].std(ddof=0)
fe = smf.glm('E ~ cg + logM + rank + R + C(Group)', data=d_fe, family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d_fe.Group)[0]})
print(f"  FE-GLM (published robustness 1.57 [1.02,2.43] p=0.041): OR={np.exp(fe.params['cg']):.2f} [{np.exp(fe.conf_int().loc['cg'][0]):.2f},{np.exp(fe.conf_int().loc['cg'][1]):.2f}] p={fe.pvalues['cg']:.3g}")

print('\n== Specification audit ==')
clogit(H, ['logM','rank','logR'], 'log radius instead of linear kpc')
clogit(H, ['logM','rank','R_r200'], 'R/r200 (host-scaled radius)')
clogit(H, ['logM','R'], 'drop host luminosity rank (mass + R)')
clogit(H, ['logM','logR'], 'drop host rank, log radius')
clogit(H, ['logM','rank','R','bgg'], 'add explicit BGG indicator')
S = H[H.bgg == 0]
print(' -- satellites of the host only (host BGG removed) --')
clogit(S, ['logM','rank'], 'satellites: mass + rank')
clogit(S, ['logM','rank','R'], 'satellites: mass + rank + R')
clogit(S, ['logM','logR'], 'satellites: mass + log R')
clogit(S, ['logM'], 'satellites: mass only')
# radial common support: per host keep non-CG members within the max CG-member radius of that host
mx = H[H.cg==1].groupby('Group').R.max()
CS = H[(H.cg==1) | (H.R <= H.Group.map(mx))]
print(' -- radial common support (non-CG members inside max CG radius of their host) --')
clogit(CS, ['logM','rank'], 'common support: mass + rank')
clogit(CS, ['logM','rank','R'], 'common support: mass + rank + R')
clogit(CS[CS.bgg==0], ['logM','R'], 'common support, satellites: mass + R')
# overlap diagnostics
print('\nRadial overlap: CG members R median={:.0f} kpc (90%={:.0f}); non-CG median={:.0f} kpc; fraction of non-CG inside their host max CG radius={:.2f}'.format(
    H.loc[H.cg==1,'R'].median(), H.loc[H.cg==1,'R'].quantile(.9), H.loc[H.cg==0,'R'].median(), (H.loc[H.cg==0,'R'] <= H.loc[H.cg==0,'Group'].map(mx)).mean()))
# propensity of CG membership from radius alone (how collinear?)
from sklearn.metrics import roc_auc_score
dd = H.dropna(subset=['R'])
print('AUC of CG membership from host-centric R alone: {:.3f}; from R + rank: '.format(roc_auc_score(dd.cg, -dd.R)), end='')
lr = sm.GLM(dd.cg, sm.add_constant(dd[['R','rank']].astype(float)), family=sm.families.Binomial()).fit()
print(f"{roc_auc_score(dd.cg, lr.predict()):.3f}")
# E-fraction by radial bin for CG vs non-CG satellites
S2 = H[(H.bgg==0) & H.E.notna()].copy(); S2['Rbin'] = pd.cut(S2.R, [0,100,200,400,800,5000])
print('\nSatellite E-fraction by host-centric radius (kpc):')
print(S2.groupby(['Rbin','cg'], observed=True).E.agg(['mean','size']).unstack().round(2).to_string())
H.to_csv('a3c_host_frame.csv', index=False)
