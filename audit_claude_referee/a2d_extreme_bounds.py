"""A2d: Table B.1 extreme-assignment bounds (raw) + adjusted-model extreme assignments."""
import numpy as np, pandas as pd, itertools
from scipy.stats import fisher_exact
from ac_common import *
f = build_frame()
f['miss'] = f.sSFR_status.astype(str).eq('NosSFR')
print('== Raw bounds (reproducing Table B.1) ==')
for scope, sel in [('All', lambda d: d), ('Sat', lambda d: d[d.sat==1])]:
    cg = sel(f[f.is_CG4==1])
    for c in CONTROLS:
        ct = sel(f[f['sample']==c])
        def parts(d): return (d.Q==1).sum(), (d.Q==0).sum(), d.miss.sum(), len(d)
        q1,s1,m1,n1 = parts(cg); q2,s2,m2,n2 = parts(ct)
        obs = q1/(q1+s1) - q2/(q2+s2)
        corners = {(a,b): (q1+a*m1)/n1 - (q2+b*m2)/n2 for a,b in itertools.product([0,1],[0,1])}
        # significance in the worst corner
        a,b = min(corners, key=corners.get)
        tbl = [[q1+a*m1, n1-(q1+a*m1)], [q2+b*m2, n2-(q2+b*m2)]]
        pw = fisher_exact(tbl).pvalue
        print(f"  {scope:3s} {c:10s} miss% CG={100*m1/n1:.1f} ctrl={100*m2/n2:.1f}  obs={obs:+.3f}  min={min(corners.values()):+.3f} max={max(corners.values()):+.3f}  Fisher p at min-corner={pw:.2g}")
print('\n== Adjusted satellite quenched model under the four extreme assignments ==')
X = ['is_CG4','logM','z','logLq','sigma_v']; STD = ['logM','z','logLq','sigma_v']
for c in CONTROLS:
    sub = f[f['sample'].isin(['CG4',c]) & (f.sat==1)].copy()
    res = []
    for a,b in itertools.product([0,1],[0,1]):
        s2 = sub.copy()
        s2.loc[s2.miss & (s2.is_CG4==1),'Q'] = a; s2.loc[s2.miss & (s2.is_CG4==0),'Q'] = b
        r = logit_cluster(s2,'Q',X,standardize=STD); res.append((a,b,r))
    base = logit_cluster(sub,'Q',X,standardize=STD)
    print(f"  {c:10s} complete-case {fmt(base)}")
    for a,b,r in res: print(f"     CG4 missing->{'Q' if a else 'SF'}, ctrl missing->{'Q' if b else 'SF'}: OR={r['OR']:.2f} [{r['lo']:.2f},{r['hi']:.2f}] p={r['p']:.2g}")
