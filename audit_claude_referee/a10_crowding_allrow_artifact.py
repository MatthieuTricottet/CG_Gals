"""A10: is the 'rising' all-row E fraction after the 55" exclusion (App. H) a missing-data artefact?"""
import pandas as pd, numpy as np
from ac_common import *
f = build_frame(); cr = pd.read_csv('a2c_crowding_flags.csv')
f = f.merge(cr[['sample','objid','nn_quartet']], on=['sample','objid'], how='left'); f['q55'] = f.nn_quartet < 55
for s in ['CG4','Control4C']:
    x = f[f['sample']==s]
    print(f"{s:10s} crowded rows: {int(x.q55.sum())}; class mix of crowded rows: {x.loc[x.q55,'gz'].value_counts().to_dict()}")
    print(f"{'':10s} all-row E fraction: full={np.mean(x.gz=='E'):.3f}, after exclusion={np.mean(x.loc[~x.q55,'gz']=='E'):.3f}; E/(E+S): full={x.E.mean():.3f}, after={x.loc[~x.q55,'E'].mean():.3f}")
