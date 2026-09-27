"""A6: errors-in-variables in the N=4 gapper sigma_v — reliability ratio, SIMEX for the
adjusted regression (Table 4) and for the group-level propensity match (Table 5)."""
import numpy as np, pandas as pd, warnings, statsmodels.api as sm
from ac_common import *
warnings.simplefilter('ignore')
rng = np.random.default_rng(7)
# Monte Carlo of the N=4 gapper estimator
v = rng.normal(size=(200000, 4)); vs = np.sort(v, axis=1); n = 4
w = np.arange(1, n) * (n - np.arange(1, n))
g = np.sqrt(np.pi)/(n*(n-1)) * (w * np.diff(vs, axis=1)).sum(axis=1)
lr = np.log10(g)
print(f"gapper(N=4)/sigma_true: median={np.median(g):.2f}, 16-84%=[{np.quantile(g,.16):.2f},{np.quantile(g,.84):.2f}] (paper: 0.96, 0.57-1.42)")
print(f"log10 scatter of the estimator: sd={lr.std():.3f} dex (robust 16-84 half-width {(np.quantile(lr,.84)-np.quantile(lr,.16))/2:.3f})")
f = build_frame()
grp = f.groupby(['sample','uid']).sigma_v.first().reset_index()
print('\nObserved log10 sigma_v scatter per sample and implied reliability ratio lambda = 1 - var(noise)/var(obs):')
for s in SAMPLES:
    x = np.log10(grp.loc[grp['sample']==s,'sigma_v'].clip(lower=10))
    print(f"  {s:10s} sd(log sigma_v)={x.std():.3f} dex  -> lambda={1 - lr.var()/x.var():.2f}   (N={len(x)})")
# ---------- SIMEX: Table 4 satellite E model ----------
X = ['is_CG4','logM','z','logLq','lsig']; STD = ['logM','z','logLq','lsig']
f['lsig'] = np.log10(f.sigma_v.clip(lower=10))
noise_sd = lr.std()
def simex_table4(control, lambdas=(0, .5, 1, 1.5, 2), B=40):
    sub = f[f['sample'].isin(['CG4', control]) & (f.sat == 1)].copy()
    uids = sub.uid.unique(); res = []
    for lam in lambdas:
        ors, bs = [], []
        for b in range(B if lam > 0 else 1):
            e = pd.Series(rng.normal(0, np.sqrt(lam)*noise_sd, len(uids)), index=uids)
            s2 = sub.copy(); s2['lsig'] = s2.lsig + s2.uid.map(e)
            fit, d = logit_cluster(s2, 'E', X, standardize=[c for c in STD if c != 'lsig'], return_fit=True)
            ors.append(fit.params['is_CG4']); bs.append(fit.params['lsig'])
        res.append((lam, np.mean(ors), np.mean(bs)))
    r = np.array(res); pc = np.polyfit(r[:, 0], r[:, 1], 2); pb = np.polyfit(r[:, 0], r[:, 2], 2)
    return r, np.polyval(pc, -1), np.polyval(pb, -1)
print('\n== SIMEX on the satellite E-vs-S model (log sigma_v, noise sd from the N=4 gapper MC) ==')
for c in CONTROLS:
    r, cg_ex, b_ex = simex_table4(c)
    print(f"  {c:10s} naive CG4 OR={np.exp(r[0,1]):.2f}, sigma_v coef(per dex)={r[0,2]:+.2f} | lambda=2: OR={np.exp(r[-1,1]):.2f}, coef={r[-1,2]:+.2f} | SIMEX-extrapolated (lambda=-1): OR={np.exp(cg_ex):.2f}, coef={b_ex:+.2f}")
# ---------- SIMEX: group-level match delta (Table 5) ----------
exec(open('a3_matching.py').read().split("BASE = ['z_group'")[0])   # reuse group_table / group_match
BASE = ['z_group', 'logM_bgg', 'logLq', 'sigma_v']
print('\n== SIMEX on the group-level matched delta (multiplicative gapper noise added to BOTH arms) ==')
orig = {k: v.copy() for k, v in GT.items()}
for c in CONTROLS:
    out = []
    for lam in [0, .5, 1, 1.5, 2]:
        ds = []
        for b in range(1 if lam == 0 else 60):
            for k in ['CG4', c]:
                GT[k] = orig[k].copy(); GT[k]['sigma_v'] = GT[k].sigma_v * 10**rng.normal(0, np.sqrt(lam)*noise_sd, len(GT[k]))
            ds.append(group_match(c, BASE)['delta'])
        out.append((lam, np.mean(ds), np.std(ds)))
        for k in ['CG4', c]: GT[k] = orig[k].copy()
    o = np.array(out); ex = np.polyval(np.polyfit(o[:, 0], o[:, 1], 2), -1)
    print(f"  {c:10s} " + ' '.join(f"lam={l:.1f}: {m:+.3f}(+-{s:.3f})" for l, m, s in out) + f"  -> SIMEX(-1) = {ex:+.3f}")
