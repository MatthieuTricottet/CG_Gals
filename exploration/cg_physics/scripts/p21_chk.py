"""Probe 21 - GZ1 missing classes, and the green-valley deficit in independent samples."""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov

d=load(); pc=d['pc']; cg,co=d['cg'],d['cores']
for lab,w in [('CG',cg[cg.sat==1]),('cores',co[co.sat==1]),('pool satellites',pc[pc.eligible&(pc.rank_M>1)&pc.host.isin(d['pool'].host)].assign(sat=1))]:
    w=w[w.mass.notna()]; u=w[w.E.isna()]; print(f"{lab}: with mass {len(w)}, unclassified {len(u)} ({100*len(u)/len(w):.1f}%): no votes {u.p_E.isna().sum()} ({100*u.p_E.isna().mean():.0f}%), uncertain {u.p_E.notna().sum()}; source counts {w.gz1_source.value_counts(dropna=False).to_dict()}")
    v=w[w.p_E.notna()]; print('    uncertain share among voted',round(100*v.E.isna().mean(),1),'% ; archive verified',w.gz1_archive_verified.value_counts(dropna=False).to_dict())
s=pd.read_pickle(W+'ext_spec.pkl'); x=pd.read_pickle(W+'ext.pkl'); s['gv']=s.mpa.between(-11.6,-10.8).astype(float); s['lr']=np.log10(s.r.clip(lower=15)/150); s['lN']=np.log10(s.Nelig/6); s['mc']=s.m-10; s['mc2']=s.mc**2
print('\ngreen valley, z<=0.0452'); 
from src.cores.common import hmcg_members
touch=set(x.host[x.eligible&x.objid.isin(hmcg_members().objid)]); o=s[~s.host.isin(touch)&(s.n_like==0)]
for k in ['A paper 75','B HMCG outside volume','C CG-like, not in HMCG']:
    t=s[s.set==k]; v=pd.concat([o.assign(g=0.),t.assign(g=1.)]); Z=np.column_stack([np.ones(len(v)),v.mc,v.mc2,v.lr,v.lN,v.g]); b=glm(Z,v.gv.to_numpy(),np.ones(len(v)),True); V=robust_cov(Z,v.gv.to_numpy(),np.ones(len(v)),b,v.host.to_numpy(),True); print(f'   {k:26s} {int(t.gv.sum())}/{len(t)} = {100*t.gv.mean():.1f}% vs ordinary {100*o.gv.mean():.1f}%; log-odds {b[-1]:+.2f}±{np.sqrt(V[-1,-1]):.2f}')
