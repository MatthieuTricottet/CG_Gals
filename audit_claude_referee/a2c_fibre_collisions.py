"""A2c: fibre-collision / crowding audit with (i) the authors' quartet-only definition and
(ii) the full Lim (2017) DR7 galaxy catalogue, incl. z_src=3 (nearest-neighbour redshift =
fibre-collided galaxies without their own spectrum)."""
import numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from ac_common import *

obj = load_pickle(); f = build_frame(obj)
cols = ['gid','objid','limgroup','RA','Dec','l','b','zcmb','zedd','zcomp','zsrc','distNN','logL','logMs','col']
lim = pd.read_csv(f'{DATA}/SDSS(L) galaxy.dat', sep=r'\s+', comment='#', header=None, names=cols)
lim = lim[(lim.zcmb > 0.0) & (lim.zcmb < 0.06)].reset_index(drop=True)
print('Lim galaxies with z_CMB<0.06:', len(lim), ' z_src counts:', lim.zsrc.value_counts().to_dict())

# (i) authors' definition: nearest neighbour among the quartet co-members
def nn_quartet(df):
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby('uid'):
        c = SkyCoord(g.RA.values*u.deg, g.Dec.values*u.deg)
        sep = c[:, None].separation(c[None, :]).arcsec
        np.fill_diagonal(sep, np.inf)
        out.loc[g.index] = sep.min(axis=1)
    return out
f['nn_quartet'] = nn_quartet(f)

# (ii)-(iv) against the full Lim catalogue
cs = SkyCoord(f.RA.values*u.deg, f.Dec.values*u.deg); cl = SkyCoord(lim.RA.values*u.deg, lim.Dec.values*u.deg)
i1, i2, d2, _ = cs.search_around_sky(cl[:0] if False else cs, 0*u.arcsec) if False else (None,)*4
idx_s, idx_l, sep, _ = cl.search_around_sky(cs, 55*u.arcsec)  # note: returns (idx of cs, idx of cl)
pairs = pd.DataFrame({'row': idx_s, 'lim': idx_l, 'sep': sep.arcsec})
pairs['objid_self'] = f.objid.values[pairs.row]; pairs['objid_nb'] = lim.objid.values[pairs.lim]
pairs = pairs[pairs.objid_self != pairs.objid_nb]
pairs = pairs[pairs.sep > 1.0]  # drop duplicate photometric entries of the same object
pairs['zsrc'] = lim.zsrc.values[pairs.lim]
pairs['dv'] = C*np.abs(lim.zcmb.values[pairs.lim] - f.z.values[pairs.row])/(1+f.z.values[pairs.row])
f['any55'] = f.index.isin(pairs.row)
f['nnz55'] = f.index.isin(pairs.loc[pairs.zsrc == 3, 'row'])          # a fibre-collided (no-spectrum) neighbour
f['phys55'] = f.index.isin(pairs.loc[pairs.dv < 1000, 'row'])         # neighbour within 1000 km/s (incl. NN-z)
f['q55'] = f.nn_quartet < 55
print('\nFraction of galaxies with a companion within 55 arcsec:')
tab = f.groupby('sample')[['q55','any55','phys55','nnz55']].mean().mul(100).round(1)
tab['n'] = f.groupby('sample').size()
print(tab.to_string())
print('pooled controls (rows):', f[f.is_CG4==0][['q55','any55','phys55','nnz55']].mean().mul(100).round(1).to_dict())
dd = f[f.is_CG4==0].drop_duplicates('objid')
print('pooled controls (unique galaxies):', dd[['q55','any55','phys55','nnz55']].mean().mul(100).round(1).to_dict())

# missing companions: fibre-collided (z_src=3) Lim galaxies lying inside each quartet's footprint
print('\nQuartets with >=1 fibre-collided (z_src=3) Lim galaxy within 55" of a member and |dv|<1000 km/s:')
fc = pairs[(pairs.zsrc==3) & (pairs.dv<1000)]
f['fc_companion'] = f.index.isin(fc.row)
print(f.groupby('sample').apply(lambda d: round(100*d.groupby('uid').fc_companion.any().mean(),1), include_groups=False).to_dict(), '(% of quartets)')

# refit Table 4 after exclusions
X = ['is_CG4','logM','z','sat','logLq','sigma_v']; STD = ['logM','z','logLq','sigma_v']
for flag in ['q55','any55','phys55']:
    print(f'\n== E-vs-S after excluding galaxies with {flag} ==')
    for c in CONTROLS:
        sub = f[f['sample'].isin(['CG4', c]) & ~f[flag]]
        ra = logit_cluster(sub,'E',X,standardize=STD); rs = logit_cluster(sub[sub.sat==1],'E',[v for v in X if v!='sat'],standardize=STD)
        rq = logit_cluster(sub[sub.sat==1],'Q',[v for v in X if v!='sat'],standardize=STD)
        print(f"  {c:10s} all E: {fmt(ra)}\n  {'':10s} sat E: {fmt(rs)}\n  {'':10s} sat Q: {fmt(rq)}")
print('\n== E-vs-S with any55 flag as covariate ==')
f['any55f'] = f.any55.astype(float)
for c in CONTROLS:
    sub = f[f['sample'].isin(['CG4', c])]
    fit, d = logit_cluster(sub,'E',X+['any55f'],standardize=STD, return_fit=True)
    print(f"  {c:10s} CG4 OR={np.exp(fit.params['is_CG4']):.2f} p={fit.pvalues['is_CG4']:.2g}; flag OR={np.exp(fit.params['any55f']):.2f} p={fit.pvalues['any55f']:.2g}")
# relation between missing sSFR / missing GZ and crowding
f['miss_ssfr'] = f.sSFR_status.astype(str).eq('NosSFR'); f['miss_gz'] = f.gz.eq('NoGZ')
print('\nCrowding among missing vs non-missing sSFR rows (any55 %):', f.groupby('miss_ssfr').any55.mean().mul(100).round(1).to_dict())
print('Crowding among NoGZ vs GZ rows (any55 %):', f.groupby('miss_gz').any55.mean().mul(100).round(1).to_dict())
print('Overlap NoGZ & missing sSFR:', pd.crosstab(f.miss_gz, f.miss_ssfr).to_dict())
f[['sample','objid','uid','nn_quartet','any55','phys55','nnz55','fc_companion']].to_csv('a2c_crowding_flags.csv', index=False)
