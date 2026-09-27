"""A4a: sSFR classification audit — ML-GMM vs the pipeline's KL-minimised constrained mixture,
fixed -11 cut, specsfr_tot_p50 vs sfr_tot_p50-lgm_tot_p50, and Kitagawa decomposition."""
import numpy as np, pandas as pd, json, warnings
from sklearn.mixture import GaussianMixture
from scipy.stats import multivariate_normal, chi2_contingency, fisher_exact
from ac_common import *
warnings.simplefilter('ignore')
obj = load_pickle(); f = build_frame(obj)
ref = obj['SDSS'].copy(); ref = ref[ref.sSFR.between(-25, -5) & ref.lgm.between(5, 14)]
X = ref[['lgm', 'sSFR']].values
gm0 = GaussianMixture(2, covariance_type='full', n_init=10, random_state=1).fit(X)
print('ML-GMM on the AGN-filtered reference: means', gm0.means_.round(3).tolist(), ' weights', gm0.weights_.round(3).tolist(), '(both components on the SF sequence -> no usable boundary)')
refA = obj['SDSS_withAGN'].copy(); refA = refA[refA.sSFR.between(-25,-5) & refA.lgm.between(5,14)]
gm = GaussianMixture(2, covariance_type='full', n_init=10, random_state=1).fit(refA[['lgm','sSFR']].values)
sf = int(np.argmax(gm.means_[:, 1]))
print('ML-GMM on the AGN-inclusive reference (n=%d): means' % len(refA), gm.means_.round(3).tolist(), ' weights', gm.weights_.round(3).tolist())
def ml_sf(lgm, ssfr):
    lgm = np.asarray(lgm, float); ssfr = np.asarray(ssfr, float); out = np.zeros(len(lgm), bool); ok = np.isfinite(lgm) & np.isfinite(ssfr)
    P = gm.predict_proba(np.column_stack([lgm[ok], ssfr[ok]])); out[ok] = P[:, sf] >= 0.5; return out
b = json.load(open(f'{ROOT}/output/results_build.json'))['sSFR_interp']
bx, by = np.array(b['x']), np.array(b['y'])
def pipe_boundary(m): return np.interp(m, bx, by, left=np.nan, right=np.nan) if False else np.polyval(np.polyfit(bx[-40:], by[-40:], 1), m) if np.ndim(m)==0 and m > bx.max() else np.interp(m, bx, by)
# ML boundary at a few masses
grid = np.linspace(-13.5, -8.5, 4001)
print('Boundary sSFR at logM =   9.5    10.0   10.5   11.0   11.5')
print('  pipeline (KL-min)   :', ' '.join(f"{np.interp(m,bx,by):6.2f}" for m in [9.5,10,10.5,11,11.5]))
mlb = []
for m in [9.5, 10, 10.5, 11, 11.5]:
    P = gm.predict_proba(np.column_stack([np.full_like(grid, m), grid]))[:, sf]; mlb.append(grid[np.argmin(np.abs(P - .5))])
print('  ML-GMM (EM)         :', ' '.join(f"{v:6.2f}" for v in mlb))
ref_ml = ml_sf(ref.lgm, ref.sSFR); ref_pipe = ref.sSFR_status.eq('Starforming').values
print(f"Reference non-AGN: quenched fraction pipeline={1-ref_pipe.mean():.3f}  ML-GMM={1-ref_ml.mean():.3f}  -11 cut={np.mean(ref.sSFR<=-11):.3f}; agreement pipeline vs ML = {np.mean(ref_ml==ref_pipe):.3f}")

# group galaxies: stored sSFR (sfr_p50 - lgm_p50) vs DR12 specsfr_tot_p50 from the provenance table
prov = pd.read_csv(f'{DATA}/sdss_spectral_provenance_dr12.csv')[['source_specobjid','source_specsfr','source_sfr','source_lgm']]
f = f.merge(prov.drop_duplicates('source_specobjid'), left_on='specobjid', right_on='source_specobjid', how='left')
meas = f.Q.notna()
d = (f.sSFR - f.source_specsfr)[meas]
print(f"\nGroup galaxies: stored sSFR - DR12 specsfr_tot_p50: median={d.median():+.3f} dex, 5-95%=[{d.quantile(.05):+.2f},{d.quantile(.95):+.2f}]")
for lab, qq in [('pipeline', f.Q)]:
    pass
f['Q_ml'] = np.where(meas, (~ml_sf(f.logM, f.sSFR)).astype(float), np.nan)
f['Q_ml_spec'] = np.where(meas & f.source_specsfr.between(-25,-5), (~ml_sf(f.logM, f.source_specsfr)).astype(float), np.nan)
f['Q_pipe_spec'] = np.where(meas & f.source_specsfr.between(-25,-5), (f.source_specsfr <= np.interp(f.logM, bx, by)).astype(float), np.nan)
f['Q_m11'] = np.where(meas, (f.sSFR <= -11.0).astype(float), np.nan)
f['Q_m11_spec'] = np.where(meas & f.source_specsfr.between(-25,-5), (f.source_specsfr <= -11.0).astype(float), np.nan)
f['Q_bp'] = np.where(meas, (f.sSFR <= np.interp(f.logM, bx, by)).astype(float), np.nan)
print('pipeline label reproduced by interpolated boundary:', f"{np.nanmean(f.Q_bp[meas]==f.Q[meas]):.4f}")
for k in ['Q_ml','Q_ml_spec','Q_pipe_spec','Q_m11','Q_m11_spec']:
    m = f.Q.notna() & f[k].notna()
    print(f"  class agreement pipeline vs {k:12s}: {np.mean(f.loc[m,k]==f.loc[m,'Q']):.3f}  (n={int(m.sum())})")

Xc = ['is_CG4','logM','z','logLq','sigma_v']; STD = ['logM','z','logLq','sigma_v']
print('\n== Satellite quenched fractions & adjusted ORs under alternative classifications ==')
for k in ['Q','Q_ml','Q_ml_spec','Q_pipe_spec','Q_m11','Q_m11_spec']:
    s = f[f.sat==1]
    fr = s.groupby('sample')[k].mean()
    line = f"  {k:12s} fQ(sat): " + ' '.join(f"{sm}={fr[sm]:.3f}" for sm in SAMPLES)
    ors = []
    for c in CONTROLS:
        r = logit_cluster(s[s['sample'].isin(['CG4',c])], k, Xc, standardize=STD); ors.append(f"{r['OR']:.2f}(p={r['p']:.2g})")
    print(line + ' | adj OR 4B/4C/RG4: ' + ' '.join(ors))
# -11 cut: SF fractions quoted in the text (CG4 vs RG4 satellites 41.4% vs 60.2%)
s = f[f.sat==1]
for c in ['CG4','RG4']:
    x = s.loc[s['sample']==c,'Q_m11'].dropna(); print(f"  -11 cut satellites {c}: SF fraction={1-x.mean():.3f} (n={len(x)})")
a = s.loc[s['sample']=='CG4','Q_m11'].dropna(); bq = s.loc[s['sample']=='RG4','Q_m11'].dropna()
print('  Fisher p (CG4 vs RG4 sat, -11 cut):', f"{fisher_exact([[a.sum(), len(a)-a.sum()],[bq.sum(), len(bq)-bq.sum()]]).pvalue:.2g}")

# ---- Kitagawa decomposition (morph categories E,S,U; all galaxies; group-blocked bootstrap) ----
def kit(df_cg, df_ct, qcol):
    cats = ['E','S','U']
    def arr(d):
        d = d[d[qcol].notna() & d.gz.isin(cats)]
        n = np.array([(d.gz==c).sum() for c in cats], float); q = np.array([d.loc[d.gz==c, qcol].sum() for c in cats], float); return n, q
    n1,q1 = arr(df_cg); n2,q2 = arr(df_ct)
    w1, w2 = n1/n1.sum(), n2/n2.sum(); r1 = np.divide(q1, n1, out=np.zeros(3), where=n1>0); r2 = np.divide(q2, n2, out=np.zeros(3), where=n2>0)
    return ((w1-w2)*(r1+r2)/2).sum(), ((w1+w2)/2*(r1-r2)).sum(), q1.sum()/n1.sum()-q2.sum()/n2.sum()
def kit_boot(scope, qcol, B=2000, seed=42):
    rng = np.random.default_rng(seed); out = {}
    base = f if scope=='all' else f[f.sat==1]
    cg = base[base.is_CG4==1]; gcg = cg.uid.unique()
    for c in CONTROLS:
        ct = base[base['sample']==c]; gct = ct.uid.unique()
        mix, cond, raw = kit(cg, ct, qcol)
        bc = []
        icg = {g: np.flatnonzero(cg.uid.values==g) for g in gcg}; ict = {g: np.flatnonzero(ct.uid.values==g) for g in gct}
        for _ in range(B):
            a = cg.iloc[np.concatenate([icg[g] for g in rng.choice(gcg, len(gcg))])]
            bb = ct.iloc[np.concatenate([ict[g] for g in rng.choice(gct, len(gct))])]
            bc.append(kit(a, bb, qcol)[1])
        out[c] = (raw, mix, cond, *np.percentile(bc, [2.5, 97.5]))
    return out
print('\n== Kitagawa (paper: conditional -0.017 [-0.073,+0.038], +0.002 [-0.054,+0.058], +0.050 [-0.035,+0.136]) ==')
for scope in ['all','sat']:
    for qcol in ['Q','Q_ml','Q_m11']:
        res = kit_boot(scope, qcol)
        print(f"  [{scope:3s} {qcol:5s}] " + ' | '.join(f"{c}: raw={r[0]:+.3f} mix={r[1]:+.3f} cond={r[2]:+.3f} [{r[3]:+.3f},{r[4]:+.3f}]" for c, r in res.items()))
# ---- symmetric (reverse) decomposition: E-fraction difference into Q-mix and conditional-on-Q terms ----
def rev(df_cg, df_ct):
    def arr(d):
        d = d[d.Q.notna() & d.E.notna()]; n = np.array([(d.Q==v).sum() for v in [0,1]], float); e = np.array([d.loc[d.Q==v,'E'].sum() for v in [0,1]], float); return n, e
    n1,e1 = arr(df_cg); n2,e2 = arr(df_ct); w1,w2 = n1/n1.sum(), n2/n2.sum(); r1,r2 = e1/n1, e2/n2
    return e1.sum()/n1.sum()-e2.sum()/n2.sum(), ((w1-w2)*(r1+r2)/2).sum(), ((w1+w2)/2*(r1-r2)).sum(), r1, r2
print('\n== Reverse decomposition: Delta f_E = [quenched-mix term] + [E excess at fixed sSFR class] (satellites) ==')
s = f[f.sat==1]
for c in CONTROLS:
    raw, mix, cond, r1, r2 = rev(s[s.is_CG4==1], s[s['sample']==c])
    print(f"  {c:10s} raw dfE={raw:+.3f}  Q-mix term={mix:+.3f}  conditional-on-Q term={cond:+.3f}   P(E|SF) CG4={r1[0]:.2f} ctrl={r2[0]:.2f}; P(E|Q) CG4={r1[1]:.2f} ctrl={r2[1]:.2f}")
# adjusted E model conditioning on Q, and Q model conditioning on E (satellites)
print('\n== Adjusted mutual conditioning (satellites) ==')
for c in CONTROLS:
    sub = s[s['sample'].isin(['CG4',c])]
    rE = logit_cluster(sub, 'E', Xc+['Q'], standardize=STD); rQ = logit_cluster(sub, 'Q', Xc+['E'], standardize=STD)
    print(f"  {c:10s} E | Q,covs: {fmt(rE)}\n  {'':10s} Q | E,covs: {fmt(rQ)}")
f.to_csv('a4a_frame_with_alt_Q.csv', index=False)
