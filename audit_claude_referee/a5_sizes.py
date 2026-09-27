"""A5: Simard (2011) seeing-corrected sizes — reproduction, GIM2D-bound galaxies, differential
completeness (77% vs 71%) and survivorship-bias bounds (IPW and extreme imputation)."""
import numpy as np, pandas as pd, warnings, statsmodels.formula.api as smf, statsmodels.api as sm
from astropy.cosmology import Planck15
import astropy.units as u
from ac_common import *
warnings.simplefilter('ignore')
f = build_frame()
sz = pd.read_csv(f'{DATA}/sdss_size_columns.csv', dtype={'dr7objid': str, 'objid': str}); sz['dr7objid'] = read_id_int64(sz.dr7objid); sz['objid'] = read_id_int64(sz.objid).astype('int64'); sz = sz.drop_duplicates('objid')
sim = pd.read_csv(f'{DATA}/simard2011_subset.csv', dtype={'dr7objid': str}); sim['dr7objid'] = read_id_int64(sim.dr7objid); sim = sim.dropna(subset=['dr7objid']).drop_duplicates('dr7objid')
f = f.merge(sz[['objid','dr7objid','petroR50_r','petroR90_r','psfWidth_r']], on='objid', how='left')
f = f.merge(sim[['dr7objid','z','Scale','Rchl_r','ng','e']].rename(columns={'z':'z_sim'}), on='dr7objid', how='left')
assert len(f) == 6076
kpa = Planck15.kpc_proper_per_arcmin(f.z.values).to(u.kpc/u.arcmin).value / 60.0
f['Re_kpc'] = f.Rchl_r / f.Scale * kpa
f['zbad'] = (f.z_sim - f.z).abs() > 0.005
f['peg'] = (f.ng <= 0.55) | (f.ng >= 7.9)
f['inwin'] = f.Re_kpc.between(0.1, 50)
f['ok'] = f.Re_kpc.notna() & ~f.zbad & f.inwin & ~f.peg
f['ok_incl_peg'] = f.Re_kpc.notna() & ~f.zbad & f.inwin
f['logRe'] = np.where(f.ok, np.log10(f.Re_kpc), np.nan)
f['logRe_peg'] = np.where(f.ok_incl_peg, np.log10(f.Re_kpc), np.nan)
f['C'] = f.petroR90_r / f.petroR50_r
print('Simard matches with |dz|>0.005 (dropped):', int((f.Re_kpc.notna() & f.zbad).drop_duplicates().sum()), ' unique objids:', f.loc[f.Re_kpc.notna() & f.zbad, 'objid'].nunique())
print('pegged (GIM2D bound) rows / unique galaxies:', int((f.Re_kpc.notna() & ~f.zbad & f.peg).sum()), '/', f.loc[f.Re_kpc.notna() & ~f.zbad & f.peg, 'objid'].nunique())
pri = {'CG4':0,'RG4':1,'Control4B':2,'Control4C':3}
ded = f.sort_values('sample', key=lambda x: x.map(pri), kind='stable'); ded = pd.concat([ded[ded.is_CG4==1], ded[ded.is_CG4==0].drop_duplicates('objid')])
print('\nCompleteness of the primary Simard size (dedup frame): CG4 = {:.3f}, controls = {:.3f}'.format(ded.loc[ded.is_CG4==1,'ok'].mean(), ded.loc[ded.is_CG4==0,'ok'].mean()))
print('Pegged fraction among Simard-matched: ', ded[ded.Re_kpc.notna() & ~ded.zbad].groupby('is_CG4').peg.mean().round(4).to_dict())
print('Per-sample completeness (all rows):', f.groupby('sample').ok.mean().round(3).to_dict())
# who is missing? logistic model of availability
fit, d = logit_cluster(ded.assign(okf=ded.ok.astype(float), Ef=ded.E.fillna(0.5)), 'okf', ['is_CG4','logM','z','sat'], standardize=['logM','z'], return_fit=True)
print('Availability model OR:', {k: round(float(np.exp(v)),2) for k, v in fit.params.items()}, ' p:', {k: round(float(v),4) for k, v in fit.pvalues.items()})
cr = pd.read_csv('a2c_crowding_flags.csv')[['sample','objid','any55']]
ded = ded.merge(cr, on=['sample','objid'], how='left')
print('Availability by crowding (any Lim neighbour <55"):', ded.groupby(['is_CG4','any55']).ok.mean().round(3).to_dict())

def size_model(df, y='logRe', extra=(), weights=None):
    d = df.dropna(subset=[y,'logM','z','logLq','sigma_v']).copy()
    for c in ['logM','z','logLq','sigma_v', *extra]:
        d['c_'+c] = (d[c]-d[c].mean())/d[c].std(ddof=0)
    d['c_logM2'] = (d.c_logM**2 - (d.c_logM**2).mean())/(d.c_logM**2).std(ddof=0)
    form = f"{y} ~ is_CG4 + c_logM + c_logM2 + c_z + c_logLq + c_sigma_v" + ''.join(' + c_'+c for c in extra) + (' + sat' if d.sat.nunique()>1 else '')
    if weights is None:
        m = smf.ols(form, d).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.phys)[0]})
    else:
        m = smf.wls(form, d, weights=d[weights]).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.phys)[0]})
    ci = m.conf_int().loc['is_CG4']
    return f"{m.params['is_CG4']:+.3f} dex [{ci[0]:+.3f},{ci[1]:+.3f}] p={m.pvalues['is_CG4']:.2g} n={int(m.nobs)} clusters={d.phys.nunique()}"
S = ded[ded.sat==1]
print('\n== Adjusted size offsets (paper: sat -0.010 [-0.039,0.019] p=0.51 n=2575/754; all -0.006 p=0.65) ==')
print('  satellites        :', size_model(S)); print('  all galaxies      :', size_model(ded))
print('  sat incl. pegged  :', size_model(S, 'logRe_peg')); print('  all incl. pegged  :', size_model(ded, 'logRe_peg'))
print('  sat + Sersic n    :', size_model(S, extra=('ng',)))
for c in CONTROLS:
    print(f"  per-control {c:10s} (all):", size_model(f[f['sample'].isin(['CG4',c])]))
# IPW for availability (inverse probability of having a primary size)
av = ded.copy(); av['okf'] = av.ok.astype(float); av['any55f'] = av.any55.astype(float)
m = sm.GLM(av.okf, sm.add_constant(av[['is_CG4','logM','z','sat','any55f']].fillna(av[['logM','z']].median())), family=sm.families.Binomial()).fit()
av['w'] = 1/np.clip(m.predict(), 0.05, 1)
print('  satellites, IPW (availability ~ CG4+logM+z+sat+crowding):', size_model(av[av.sat==1], weights='w'))
# extreme imputation bounds for missing CG4 satellite sizes
print('\n== Survivorship bounds: impute missing sizes from the control mass-size relation +/- k*scatter ==')
ctrl = S[(S.is_CG4==0) & S.logRe.notna()]
co = np.polyfit(ctrl.logM, ctrl.logRe, 2); resid_sd = np.std(ctrl.logRe - np.polyval(co, ctrl.logM))
for k in [-1.0, -0.5, 0.0, 0.5, 1.0]:
    Sx = S.copy(); miss = Sx.logRe.isna() & Sx.logM.notna() & (Sx.is_CG4==1)
    Sx.loc[miss, 'logRe'] = np.polyval(co, Sx.loc[miss,'logM']) + k*resid_sd
    print(f"  CG4 missing sizes set to control relation {k:+.1f} sigma ({int(miss.sum())} satellites): {size_model(Sx)}")
print(f"  (control residual scatter = {resid_sd:.3f} dex)")
ded.to_csv('a5_size_frame.csv', index=False)
