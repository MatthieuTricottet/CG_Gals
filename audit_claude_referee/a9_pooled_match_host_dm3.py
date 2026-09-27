"""A9: pooled group-level match (Table 5 last row) and within-host clogit restricted to host
members within 3 mag of the host BGG (the CG4 eligibility window)."""
import numpy as np, pandas as pd, warnings
from statsmodels.discrete.conditional_models import ConditionalLogit
from ac_common import *
warnings.simplefilter('ignore')
exec(open('a3_matching.py').read().split("BASE = ['z_group'")[0])
BASE = ['z_group', 'logM_bgg', 'logLq', 'sigma_v']
# pooled: one quartet per physical control group, priority RG4 > 4B > 4C
pool = []; seen = set()
for lab in ['RG4','Control4B','Control4C']:
    t = GT[lab]; t = t[~t.phys.isin(seen)]; seen |= set(t.phys); pool.append(t)
GT['POOL'] = pd.concat(pool, ignore_index=True)
r = group_match('POOL', BASE, return_pairs=True); lo, hi, pb = boot_ci(r['tf'], r['cf'])
print(f"Pooled group match: pairs={r['n']} delta={r['delta']:+.3f} CI=[{lo:+.3f},{hi:+.3f}] p_perm={signflip_p(r['tf']-r['cf']):.3f}  (paper: 54, 0.167 [0.040,0.290], 0.02)")
print('  matched-control composition:', r['C'].uid.str.split(':').str[0].value_counts().to_dict())
H = pd.read_csv('a3c_host_frame.csv')
H['dm'] = H.M_r - H.M_BGG
def clogit(df, covs, label):
    d = df[['Group','cg','E',*covs]].dropna(); inf = d.groupby('Group').E.nunique(); d = d[d.Group.isin(inf[inf>1].index)]
    Xd = d[['cg',*covs]].astype(float).copy()
    for c in covs: Xd[c] = (Xd[c]-Xd[c].mean())/Xd[c].std(ddof=0)
    m = ConditionalLogit(d.E.values.astype(float), Xd.values, groups=d.Group.values).fit(method='bfgs', disp=False, maxiter=2000)
    ci = m.conf_int()[0]; print(f"  {label:50s} OR={np.exp(m.params[0]):.2f} [{np.exp(ci[0]):.2f},{np.exp(ci[1]):.2f}] p={m.pvalues[0]:.3g} n={len(d)} strata={d.Group.nunique()}")
print('\nWithin-host, members restricted to dm<=3 of the host BGG:')
Hd = H[H.dm <= 3.0]
print(f"  members kept: {len(Hd)}/{len(H)}; CG members kept: {int(Hd.cg.sum())}/{int(H.cg.sum())}")
clogit(Hd, ['logM','rank'], 'dm<=3: mass + rank')
clogit(Hd, ['logM','rank','R'], 'dm<=3: mass + rank + R (linear kpc)')
clogit(Hd, ['logM','rank','logR'], 'dm<=3: mass + rank + log R')
clogit(Hd[Hd.bgg==0], ['logM','logR'], 'dm<=3, satellites: mass + log R')
