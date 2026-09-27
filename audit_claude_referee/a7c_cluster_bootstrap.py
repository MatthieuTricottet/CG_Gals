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
f = build_frame(); s = f[f.sat == 1]
print('\n== (iv) Cluster (pairs) bootstrap of Table-4 satellite E ORs, stratified by arm ==')
Xs = ['is_CG4','logM','z','logLq','sigma_v']; STDs = ['logM','z','logLq','sigma_v']
for c in CONTROLS:
    sub = s[s['sample'].isin(['CG4', c])].dropna(subset=['E']+Xs[1:]).copy()
    for c_ in STDs: sub[c_] = (sub[c_]-sub[c_].mean())/sub[c_].std(ddof=0)
    cl_cg = sub.loc[sub.is_CG4==1,'phys'].unique(); cl_ct = sub.loc[sub.is_CG4==0,'phys'].unique()
    groups = {k: g_ for k, g_ in sub.groupby('phys')}
    B = []
    for b in range(300):
        pick = list(rng.choice(cl_cg, len(cl_cg))) + list(rng.choice(cl_ct, len(cl_ct)))
        bs = pd.concat([groups[k] for k in pick])
        try:
            mm = sm.GLM(bs.E, sm.add_constant(bs[Xs]), family=sm.families.Binomial()).fit()
            B.append(mm.params['is_CG4'])
        except Exception: pass
    B = np.array(B); print(f"  {c:10s} OR={np.exp(np.median(B)):.2f}  cluster-bootstrap 95% CI=[{np.exp(np.quantile(B,.025)):.2f},{np.exp(np.quantile(B,.975)):.2f}]  P(OR<=1)={np.mean(B<=0):.4f}  (B={len(B)})")
