"""A7: (i) fragility of Table-5 p-values to an equally good re-measurement of sigma_v,
(ii) isolated-CG small-number statistics, (iii) tidal-index/selection entanglement,
(iv) cluster bootstrap of Table-4 satellite ORs (few treated clusters)."""
import numpy as np, pandas as pd, warnings, statsmodels.api as sm
from scipy.stats import fisher_exact, beta
from sklearn.metrics import roc_auc_score
from ac_common import *
warnings.simplefilter('ignore')
rng = np.random.default_rng(11)
exec(open('a3_matching.py').read().split("BASE = ['z_group'")[0])
BASE = ['z_group', 'logM_bgg', 'logLq', 'sigma_v']
orig = {k: v.copy() for k, v in GT.items()}
print('== (i) Table 5 under re-drawn sigma_v (lambda=1: one extra N=4-gapper noise realisation) ==')
for c in CONTROLS:
    D, P = [], []
    for b in range(100):
        for k in ['CG4', c]:
            GT[k] = orig[k].copy(); GT[k]['sigma_v'] = GT[k].sigma_v * 10**rng.normal(0, 0.211, len(GT[k]))
        r = group_match(c, BASE, return_pairs=True); D.append(r['delta']); P.append(signflip_p(r['tf']-r['cf'], n=2999, seed=b))
    for k in ['CG4', c]: GT[k] = orig[k].copy()
    D, P = np.array(D), np.array(P)
    print(f"  {c:10s} delta median={np.median(D):+.3f} [5-95%: {np.quantile(D,.05):+.3f},{np.quantile(D,.95):+.3f}]  P(p_perm<0.05)={np.mean(P<0.05):.2f}  median p={np.median(P):.3f}")

print('\n== (ii) Isolated CG4 (N=6 groups) ==')
f = build_frame(); s = f[f.sat == 1]
iso = s[s.cg_class == 'Isolated']; rest = s[(s.is_CG4 == 1) & (s.cg_class != 'Isolated')]; rg = s[s['sample'] == 'RG4']
for lab, d in [('isolated', iso), ('embedded+predominant', rest), ('RG4', rg), ('Control4C', s[s['sample']=='Control4C'])]:
    k, n = int(d.E.sum()), int(d.E.notna().sum()); p, lo, hi = wilson(k, n)
    print(f"  {lab:22s} satellite fE={k}/{n}={p:.3f} Wilson95=[{lo:.3f},{hi:.3f}]  groups={d.uid.nunique()}")
print('  per-isolated-group satellite E/S:', iso.groupby('uid').E.agg(lambda x: f"{int(x.sum())}/{int(x.notna().sum())}").to_dict())
k1, n1 = int(iso.E.sum()), int(iso.E.notna().sum()); k2, n2 = int(rest.E.sum()), int(rest.E.notna().sum())
print(f"  Fisher iso vs rest (galaxy level, ignores clustering): p={fisher_exact([[k1,n1-k1],[k2,n2-k2]]).pvalue:.3f}")
# group-level permutation with exact enumeration of which 6 of 62 groups are 'isolated'
gm = s[s.is_CG4==1].groupby('uid').agg(fe=('E','mean'), cls=('cg_class','first')).dropna()
obs = gm.loc[gm.cls=='Isolated','fe'].mean() - gm.loc[gm.cls!='Isolated','fe'].mean()
ni = int((gm.cls=='Isolated').sum()); null = []
for _ in range(50000):
    idx = rng.permutation(len(gm)); a = gm.fe.values[idx[:ni]].mean() - gm.fe.values[idx[ni:]].mean(); null.append(a)
null = np.array(null); print(f"  group-level perm iso vs rest: obs diff={obs:+.3f}, two-sided p={(np.sum(np.abs(null)>=abs(obs))+1)/(len(null)+1):.3f} (n_iso groups with classified sats={ni})")
# power: probability that 6 groups detect a true difference of the size seen for CG4 vs RG4
p_rest, p_rg = rest.E.mean(), rg.E.mean()
print(f"  point estimates: fE(rest)={p_rest:.3f}, fE(RG4)={p_rg:.3f}; with n_iso={n1} satellites, a Fisher test vs rest has power ~", end='')
pw = np.mean([fisher_exact([[rng.binomial(n1, p_rest), 0], [k2, n2-k2]] if False else [[x, n1-x], [k2, n2-k2]]).pvalue < 0.05 for x in rng.binomial(n1, p_rg, 4000)])
print(f"{pw:.2f} to detect fE={p_rg:.2f} (i.e. an RG4-like isolated population)")
# leave-one-isolated-group-out
for u_ in iso.uid.unique():
    d = iso[iso.uid != u_]; k, n = int(d.E.sum()), int(d.E.notna().sum())
    print(f"    drop {u_}: iso fE={k}/{n}={k/n:.2f}", end=';')
print()
# posterior (Jeffreys) probability that isolated fE < RG4 fE
a = beta(k1+.5, n1-k1+.5).rvs(200000, random_state=1); b = beta(int(rg.E.sum())+.5, int(rg.E.notna().sum()-rg.E.sum())+.5).rvs(200000, random_state=2)
print(f"  Jeffreys posterior: P(fE_iso < fE_RG4) = {np.mean(a<b):.2f}; 95% CrI on difference iso-RG4 = [{np.quantile(a-b,.025):+.2f},{np.quantile(a-b,.975):+.2f}]")

print('\n== (iii) Tidal index vs compact-group selection ==')
from astropy.cosmology import Planck15; import astropy.units as u
def tidal(df):
    out = pd.Series(np.nan, index=df.index)
    for _, g_ in df.groupby('uid'):
        ra, de = np.deg2rad(g_.RA.values), np.deg2rad(g_.Dec.values)
        hav = np.sin((de[:,None]-de[None,:])/2)**2 + np.cos(de[:,None])*np.cos(de[None,:])*np.sin((ra[:,None]-ra[None,:])/2)**2
        th = 2*np.arcsin(np.sqrt(np.clip(hav,0,1))); kpc = th * Planck15.angular_diameter_distance(g_.z_grp.iloc[0]).to(u.kpc).value
        M = 10**g_.logM.fillna(-np.inf).values
        with np.errstate(divide='ignore'):
            T = np.where(np.eye(len(g_))==1, 0, M[None,:]/kpc**3)
        with np.errstate(divide='ignore'):
            lt = np.log10(T.sum(axis=1))
        out.loc[g_.index] = np.where(np.isfinite(lt), lt, np.nan)
    return out
f['logT'] = tidal(f)
q = f.groupby('uid').agg(logT=('logT','median'), cg=('is_CG4','first'))
print(f"  AUC for CG4 membership from galaxy log T_i: {roc_auc_score(f.loc[f.logT.notna(),'is_CG4'], f.loc[f.logT.notna(),'logT']):.3f}; from quartet median log T: {roc_auc_score(q.dropna().cg, q.dropna().logT):.3f}")
print(f"  median log T_i: CG4={f.loc[f.is_CG4==1,'logT'].median():.2f}, controls={f.loc[f.is_CG4==0,'logT'].median():.2f}")
X = ['is_CG4','logM','sat']; STD = ['logM','logT']
r0 = logit_cluster(f, 'E', X, standardize=STD); r1 = logit_cluster(f, 'E', X+['logT'], standardize=STD)
print(f"  pooled (undeduplicated) E model: base {fmt(r0)}\n                                  +logT {fmt(r1)}   (paper: 1.95 -> 1.39)")
# within-control-only slope: does T_i predict E among controls alone, with the same strength?
fc = f[f.is_CG4==0]; fit, d = logit_cluster(fc, 'E', ['logM','sat','logT'], standardize=STD, return_fit=True) if False else (None, None)
d = fc.dropna(subset=['E','logM','logT']).copy(); 
for c_ in ['logM','logT']: d[c_] = (d[c_]-f[c_].mean())/f[c_].std()
m = sm.GLM(d.E, sm.add_constant(d[['logM','sat','logT']]), family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d.phys)[0]})
dc = f[f.is_CG4==1].dropna(subset=['E','logM','logT']).copy()
for c_ in ['logM','logT']: dc[c_] = (dc[c_]-f[c_].mean())/f[c_].std()
m2 = sm.GLM(dc.E, sm.add_constant(dc[['logM','sat','logT']]), family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(dc.phys)[0]})
print(f"  logT OR per pooled SD: controls-only={np.exp(m.params['logT']):.2f} (p={m.pvalues['logT']:.2g}); CG4-only={np.exp(m2.params['logT']):.2f} (p={m2.pvalues['logT']:.2g})")
# predicted CG4 E-fraction from the control-only T-relation (out-of-support extrapolation?)
p_pred = m.predict(sm.add_constant(dc[['logM','sat','logT']], has_constant='add')).mean()
print(f"  CG4 observed fE={dc.E.mean():.3f}; predicted by control-only logistic in (logM, sat, logT)={p_pred:.3f}; fraction of CG4 logT above control 95th pct={np.mean(dc.logT > d.logT.quantile(.95)):.2f}")

print('\n== (iv) Cluster (pairs) bootstrap of Table-4 satellite E ORs, stratified by arm ==')
Xs = ['is_CG4','logM','z','logLq','sigma_v']; STDs = ['logM','z','logLq','sigma_v']
for c in CONTROLS:
    sub = s[s['sample'].isin(['CG4', c])].dropna(subset=['E']+Xs[1:]).copy()
    for c_ in STDs: sub[c_] = (sub[c_]-sub[c_].mean())/sub[c_].std(ddof=0)
    cl_cg = sub.loc[sub.is_CG4==1,'phys'].unique(); cl_ct = sub.loc[sub.is_CG4==0,'phys'].unique()
    groups = {k: g_ for k, g_ in sub.groupby('phys')}
    B = []
    for b in range(1000):
        pick = list(rng.choice(cl_cg, len(cl_cg))) + list(rng.choice(cl_ct, len(cl_ct)))
        bs = pd.concat([groups[k] for k in pick])
        try:
            mm = sm.GLM(bs.E, sm.add_constant(bs[Xs]), family=sm.families.Binomial()).fit()
            B.append(mm.params['is_CG4'])
        except Exception: pass
    B = np.array(B); print(f"  {c:10s} OR={np.exp(np.median(B)):.2f}  cluster-bootstrap 95% CI=[{np.exp(np.quantile(B,.025)):.2f},{np.exp(np.quantile(B,.975)):.2f}]  P(OR<=1)={np.mean(B<=0):.4f}  (B={len(B)})")
