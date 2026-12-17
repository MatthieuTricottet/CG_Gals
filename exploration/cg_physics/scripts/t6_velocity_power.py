"""Theme test 6 (17 December 2026) - would the velocity test of the paper have seen interlopers or first infall?

The paper finds no larger velocity offsets in the low-mass satellites of CGs (stellar_mass.velocity in output/cores/results.json).
Here a share of the CG satellites is replaced by one of three simulated populations and the same fit is repeated.  Toy estimates:
  unrelated       offsets spread evenly up to the 99th percentile of ordinary satellites at R < r200c/2 (window of the group finder)
  infall inside   galaxies released at rest at 2.5 r200c in an NFW potential (c = 6), seen inside r200c, weighted by time spent
  infall to 2.5   the same, seen anywhere on the way in
Shares: 79% produces the whole deficit if the replaced galaxies are quenched like the field, 46% if none is quenched.
Run from the root of the repository: PYTHONPATH=.:src .venv_clean/bin/python exploration/cg_physics/scripts/t6_velocity_power.py
"""
import numpy as np, pandas as pd
from src.cores import analysis as A, halo as H, models as M, stellar_mass as SM
from src.cores.common import COSMO, DATA, parent_catalogue
from src.cores.environment import environment
from src.cores.registry import load_registry

rng = np.random.default_rng(1); reg = load_registry(); P = A.Populations(parent_catalogue(), reg)
extra = environment(P, A.hickson_criteria(P)[1], False)[2]
sdss = pd.read_pickle(DATA/'processed_sample.pkl')['SDSS_withAGN'].set_index('objid', verify_integrity=True)
t = SM._catalogues(P, reg, extra, sdss)[2]; low = t[t.mass < 10].reset_index(drop=True)
low['v200'] = 10*COSMO.H(low.zbg.to_numpy()).value/1000*low.r200; low['u'] = SM.C_KMS*(low.z-low.zbg).abs()/(1+low.zbg)/low.v200
cg = low[low.cg == 1]; x = 10**cg.log_x.to_numpy(); umax = low.u[(low.cg == 0) & (low.log_x < np.log10(.5))].quantile(.99)
show = lambda r: f"{r['estimate']:+.2f} [{r['low']:+.2f}, {r['high']:+.2f}]"
print(f'{len(cg)} CG and {len(low)-len(cg)} ordinary satellites; window {umax:.2f} v200c'); print('observed mean offset, CG minus ordinary:', show(M.fit(low, 'u', SM.COMBINED)), '; offsets clipped at 3 v200c:', show(M.fit(low.assign(u=low.u.clip(upper=3)), 'u', SM.COMBINED)))


def phi(r, c=6.): return -np.log(1+c*r)/r/(np.log(1+c)-c/(1+c))      # NFW potential in units of v200c^2, r in r200c


def infall(rmax, n=400000, rta=2.5):
    r = np.exp(rng.uniform(np.log(.03), np.log(rmax), n)); v = np.sqrt(2*(phi(rta)-phi(r))); mu = rng.uniform(0, 1, n); R = r*np.sqrt(1-mu**2); k = (R >= x.min()) & (R <= x.max())
    return (v*mu)[k], (r/v)[k]/(r/v)[k].sum()


POP = {'unrelated': None, 'infall inside r200c': infall(1.), 'infall to 2.5 r200c': infall(2.49)}
for name, p in POP.items():
    if p is not None: print(f'{name:20s} mean offset {p[0]@p[1]:.2f} v200c, {100*(p[0] > 1)@p[1]:.0f}% beyond v200c')
for name, p in POP.items():
    for share in (.2, .46, .79):
        mean, far = [], []
        for _ in range(100):
            i = rng.permutation(cg.index)[:round(share*len(cg))]; w = low.copy(); w.loc[i, 'u'] = rng.uniform(0, umax, len(i)) if p is None else rng.choice(p[0], len(i), p=p[1]); w['far'] = (w.u > 1).astype(float)
            a, b = M.fit(w, 'u', SM.COMBINED), H._interval(SM._diff(w, 'far', SM.COMBINED)); mean.append((a['estimate'], a['low'] > 0)); far.append((b['estimate'], b['low'] > 0))
        (a, da), (b, db) = np.mean(mean, 0), np.mean(far, 0); print(f'   {name:20s} share {share:.2f}: mean offset {a:+.2f} (detected in {100*da:.0f}% of the draws), beyond v200c {b:+.0f} points ({100*db:.0f}%)')
