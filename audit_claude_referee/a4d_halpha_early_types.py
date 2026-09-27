"""A4d: BPT/WHAN nature of the strong-Halpha emitters among GZ1-E and GZ1-S galaxies (needs a4c_frame.csv)."""
import pandas as pd, numpy as np
from ac_common import *
f = pd.read_csv('a4c_frame.csv')
e = f[(f.gz=='E') & f.ha_strong.notna()]
for s in SAMPLES:
    x = e[e['sample']==s]; st = x[x.ha_strong==1]
    print(f"  {s:10s} n_E={len(x):4d} strong={x.ha_strong.mean():.3f}  strong-emitter BPT: {st.bpt.value_counts(normalize=True).round(2).to_dict()}  | sSFR-SF among strong: {st.Q.eq(0).mean():.2f}")
for lab, sel in [('GZ1-E', f.gz=='E'), ('GZ1-S', f.gz=='S')]:
    w = f[sel & f.ha_strong.notna()].copy(); ew = -w.h_alpha_eqw
    w['whan'] = np.where(ew < 3, 'retired/passive', np.where(w.log_NII_Ha > -0.4, 'AGN/LINER', 'SF'))
    print(lab); print(w.groupby('sample').whan.value_counts(normalize=True).unstack().round(3).to_string())
for lab, cond in [('E: strong & NII/Ha<-0.4 (SF-like)', lambda d: ((d.ha_strong==1)&(d.log_NII_Ha<-0.4)).astype(float)),
                  ('E: strong & NII/Ha>=-0.4 (AGN/LINER-like)', lambda d: ((d.ha_strong==1)&(d.log_NII_Ha>=-0.4)).astype(float))]:
    g = e.copy(); g['yy'] = cond(g); out=[]
    for c in CONTROLS:
        r = logit_cluster(g[g['sample'].isin(['CG4',c])],'yy',['is_CG4','logM'],standardize=['logM']); out.append(f"{r['OR']:.2f} [{r['lo']:.2f},{r['hi']:.2f}] p={r['p']:.2g}")
    print(f"  {lab:42s}: " + ' | '.join(out))
