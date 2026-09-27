"""Independent referee-audit loader (does NOT import the authors' src/ code).

Builds a harmonised galaxy frame from data/processed_sample.pkl and the committed
CSVs, recomputing the quantities the manuscript relies on (GZ1 classes, gapper
sigma_v, quartet luminosity, physical Lim-group identity) so that the referee
re-analysis is independent of the pipeline implementation.
"""
from __future__ import annotations
import os, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.path.join(ROOT, 'data')
C = 299792.458
SAMPLES = ['CG4', 'Control4B', 'Control4C', 'RG4']
CONTROLS = ['Control4B', 'Control4C', 'RG4']


def load_pickle():
    return pd.read_pickle(os.path.join(DATA, 'processed_sample.pkl'))


def gapper(zs):
    z = np.sort(np.asarray(zs, float)); n = len(z)
    if n < 2:
        return np.nan
    w = np.arange(1, n) * (n - np.arange(1, n))
    sz = np.sqrt(np.pi) / (n * (n - 1)) * np.sum(w * np.diff(z))
    return C * sz / (1 + z.mean())


def cg_host_map(cg_gals: pd.DataFrame) -> pd.Series:
    pc = pd.read_csv(os.path.join(DATA, 'PC_Gals.csv'), usecols=['objid', 'Group'])
    m = cg_gals[['objid', 'Group']].merge(pc.rename(columns={'Group': 'lim'}), on='objid', how='left')
    return m.groupby('Group')['lim'].agg(lambda v: v.dropna().mode().iloc[0] if v.notna().any() else np.nan)


def gz_class(pE, pS):
    pE = pd.to_numeric(pE, errors='coerce'); pS = pd.to_numeric(pS, errors='coerce')
    out = np.where(pE > 0.5, 'E', np.where(pS > 0.5, 'S', np.where(pE.notna() & pS.notna(), 'U', 'NoGZ')))
    return pd.Series(out, index=pE.index)


def build_frame(obj=None, cg_gals=None, cg_groups=None, extra_control=None):
    """Return one row per (sample, galaxy). cg_gals/cg_groups override the CG4 sample
    (used for the split-group sensitivity)."""
    obj = load_pickle() if obj is None else obj
    sdss = obj['SDSS_withAGN'].drop_duplicates('objid')
    pieces = []
    for s in SAMPLES:
        g = obj[s + '_Gals'].copy() if not (s == 'CG4' and cg_gals is not None) else cg_gals.copy()
        G = obj[s + '_Groups'].copy() if not (s == 'CG4' and cg_groups is not None) else cg_groups.copy()
        if extra_control is not None and s in extra_control:
            g = extra_control[s][0].copy(); G = extra_control[s][1].copy()
        g['sample'] = s
        # recompute group-level covariates independently
        sig = g.groupby('Group')['z'].apply(gapper)
        Lq = g.groupby('Group')['Lum'].sum()
        zq = g.groupby('Group')['z'].mean()
        g['sigma_v'] = g['Group'].map(sig)
        g['logLq'] = np.log10(g['Group'].map(Lq))
        g['z_grp'] = g['Group'].map(zq)
        if s == 'CG4':
            hm = cg_host_map(g)
            host = g['Group'].map(hm)
            g['phys'] = np.where(host.notna(), 'Lim:' + host.astype('Int64').astype(str), 'HMCG:' + g['Group'].astype(str))
            g['host_lim'] = host
            cls = G.set_index('Group')['Class'] if 'Class' in G else None
            g['cg_class'] = g['Group'].map(cls) if cls is not None else np.nan
        else:
            g['phys'] = 'Lim:' + g['Group'].astype(str)
            g['host_lim'] = g['Group']
            g['cg_class'] = np.nan
        g['uid'] = s + ':' + g['Group'].astype(str)
        pieces.append(g)
    f = pd.concat(pieces, ignore_index=True, sort=False)
    # attach GZ1 + emission lines from the SDSS/MPA-JHU/zooSpec table by objid
    keep = ['objid', 'p_E', 'p_S', 'h_alpha_eqw', 'h_alpha_flux', 'h_beta_flux', 'oiii_5007_flux',
            'nii_6584_flux', 'log_NII_Ha', 'log_OIII_Hb', 'is_AGN', 'u_obs', 'r_obs', 'g_obs']
    f = f.drop(columns=[c for c in ['p_E', 'p_S'] if c in f]).merge(sdss[keep], on='objid', how='left')
    f['gz'] = gz_class(f['p_E'], f['p_S'])
    f['E'] = np.where(f['gz'] == 'E', 1.0, np.where(f['gz'] == 'S', 0.0, np.nan))
    st = f['sSFR_status'].astype(str).str.lower() if 'sSFR_status' in f else pd.Series('', index=f.index)
    f['Q'] = np.where(st == 'quenched', 1.0, np.where(st == 'starforming', 0.0, np.nan))
    f['is_CG4'] = (f['sample'] == 'CG4').astype(int)
    f['sat'] = (f['rank_M'] > 1).astype(int)
    f['logM'] = pd.to_numeric(f['lgm'], errors='coerce')
    f['ha_strong'] = np.where(np.isfinite(f['h_alpha_eqw']), (f['h_alpha_eqw'] <= -3).astype(float), np.nan)
    return f


def logit_cluster(df, y, X, cluster='phys', standardize=(), cov='cluster', return_fit=False):
    d = df[[y, *X, cluster]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    for c in standardize:
        if c in d:
            sd = d[c].std(ddof=0)
            d[c] = (d[c] - d[c].mean()) / sd if sd > 0 else 0.0
    Xm = sm.add_constant(d[X].astype(float), has_constant='add')
    mod = sm.GLM(d[y].astype(float), Xm, family=sm.families.Binomial())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if cov == 'cluster':
            fit = mod.fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d[cluster])[0]})
        else:
            fit = mod.fit(cov_type=cov)
    if return_fit:
        return fit, d
    b = fit.params['is_CG4']; ci = fit.conf_int().loc['is_CG4']
    return dict(OR=np.exp(b), lo=np.exp(ci[0]), hi=np.exp(ci[1]), p=fit.pvalues['is_CG4'], n=int(fit.nobs),
                ncl=int(d[cluster].nunique()))


def fmt(r):
    return f"OR={r['OR']:.2f} [{r['lo']:.2f},{r['hi']:.2f}] p={r['p']:.2g} n={r['n']} clusters={r['ncl']}"


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


def read_id_int64(series):
    """Parse 18-digit SDSS identifiers without float64 precision loss."""
    return series.map(lambda v: int(v) if isinstance(v, str) and v.strip() not in ('', 'nan', '0') else pd.NA).astype('Int64')
