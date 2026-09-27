"""A2a: audit of the 394 missing-sSFR rows (Table 2, Appendix A) and recoverability."""
import numpy as np, pandas as pd
from ac_common import *

obj = load_pickle()
f = build_frame(obj)
sdss = obj['SDSS_withAGN'].drop_duplicates('objid')
spec = pd.read_csv(f'{ROOT}/results/diagnostics/gary_r2/d1_specobjall_dr12.csv')
prov = pd.read_csv(f'{DATA}/sdss_spectral_provenance_dr12.csv')
f['missing'] = f['sSFR_status'].astype(str).eq('NosSFR')
print('Missing sSFR rows per sample:', f.groupby('sample').missing.sum().to_dict(), ' total =', int(f.missing.sum()))
print('Unique missing galaxies (objid):', f.loc[f.missing,'objid'].nunique())
spec_small = spec[['specObjID','survey','instrument','run2d','sfr_tot_p50','lgm_tot_p50','snMedian_r','zWarning','reliable']].copy()
spec_small['specObjID'] = spec_small['specObjID'].astype('int64')
m = f.merge(spec_small, left_on='specobjid', right_on='specObjID', how='left')
def cat(r):
    if pd.isna(r.specobjid) or r.specobjid in (0, -1) or pd.isna(r.specObjID):
        return 'no-spec/unlinked'
    if str(r.survey).lower() == 'boss':
        return 'BOSS'
    if pd.notna(r.sfr_tot_p50) and r.sfr_tot_p50 < -9000:
        return 'legacy-sentinel'
    if pd.isna(r.sfr_tot_p50):
        return 'legacy-no-galSpecExtra'
    return 'legacy-valid'
m['cat'] = m.apply(cat, axis=1)
print('\nMissing rows by provenance category:')
print(pd.crosstab(m.loc[m.missing,'sample'], m.loc[m.missing,'cat'], margins=True))
print('\nrun2d of BOSS rows:', m.loc[m.missing & (m.cat=="BOSS"),'run2d'].value_counts().to_dict())
print('Non-missing rows with category other than legacy-valid:', m.loc[~m.missing,'cat'].value_counts().to_dict())

# --- recoverability: does the same photometric object have an MPA-JHU (legacy) entry in the DR16 SDSS table?
f2 = f.merge(sdss[['objid','sSFR','lgm','specObjID']].rename(columns={'sSFR':'sSFR_dr16','lgm':'lgm_dr16','specObjID':'specobj_dr16'}), on='objid', how='left')
mm = f2[f2.missing]
rec = mm['sSFR_dr16'].between(-25,-5)
print(f'\nMissing-sSFR rows whose objid HAS a valid MPA-JHU specsfr_tot_p50 in the DR16 legacy join: {int(rec.sum())} / {len(mm)}')
print('  by sample:', mm.groupby('sample').apply(lambda d: int(d.sSFR_dr16.between(-25,-5).sum()), include_groups=False).to_dict())
print('  missing rows with GZ1 votes available:', int(mm.p_E.notna().sum()), ' with Halpha EW:', int(mm.h_alpha_eqw.notna().sum()))
# classify recovered values with the paper's own GMM boundary proxy: use the SDSS table label if present
lab = obj['SDSS'].drop_duplicates('objid').set_index('objid')['sSFR_status']
mm = mm.assign(recovered_status=mm.objid.map(lab))
print('  recovered labels via SDSS non-AGN table (AGN rows unlabeled):', mm.recovered_status.value_counts(dropna=False).to_dict())
# fraction of recoverable legacy duplicates among BOSS
mb = mm.merge(m[['objid','sample','cat']], on=['objid','sample'])
print('  recoverable among BOSS rows:', int(mb.loc[mb.cat=='BOSS','sSFR_dr16'].between(-25,-5).sum()), '/', int((mb.cat=='BOSS').sum()))
print('  recoverable among sentinel rows:', int(mb.loc[mb.cat=='legacy-sentinel','sSFR_dr16'].between(-25,-5).sum()), '/', int((mb.cat=='legacy-sentinel').sum()))
# S/N comparison
from scipy.stats import mannwhitneyu
u = m.drop_duplicates('specobjid')
a = u.loc[u.missing,'snMedian_r'].dropna(); b = u.loc[~u.missing,'snMedian_r'].dropna()
print(f"\nsnMedian_r median missing={a.median():.1f} (n={len(a)}) classified={b.median():.1f} (n={len(b)}) MWU p={mannwhitneyu(a,b).pvalue:.2g}")
# are missing rows different in mass / morphology / rank? (MAR check)
print('\nMissingness vs covariates (all samples pooled):')
print(f.groupby('missing').agg(logM=('logM','median'), sat=('sat','mean'), fE=('E','mean'), n=('objid','size')).round(3))
fit, d = logit_cluster(f.assign(miss=f.missing.astype(float)), 'miss', ['is_CG4','logM','z','sat'], standardize=['logM','z'], return_fit=True)
print('Missingness model (cluster-robust) OR:', np.exp(fit.params).round(2).to_dict(), ' p:', fit.pvalues.round(4).to_dict())
