"""Probe 33 - the paper's own samples: low-mass satellites of the isolated and non-isolated matched cores and of the 75 compact groups."""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov
d=load(); cores=d['cores']; cg=d['cg']; cf=pd.read_pickle('capflags.pkl'); cc=d['core_configs']; print(cc.columns.tolist()[:30]); key='host'
m=cc.merge(cf[['host','n','isolated','hmcg_like']],left_on=['host','n'] if 'n' in cc else ['host','N'],right_on=['host','n'],how='left'); print('cores',len(m),'isolated',int(m.isolated.sum()),'all four criteria',int(m.hmcg_like.sum())); iso=set(m.host[m.isolated.astype(bool)])
c=cores[(cores.rank_M>1)&(cores.eligible)].copy(); g=cg[cg.sat==1].copy(); c['iso']=c.host.isin(iso); print('satellites',len(c),len(g))
fr=lambda v,y:(int(v[y].sum()),int(v[y].notna().sum()),round(100*v[y].mean(),1))
for lab,a,b in [('M<10^10',0,10),('10-10.5',10,10.5),('>10.5',10.5,13)]:
    sel=lambda v:v[v.mass.between(a,b,inclusive='left')]; print(lab); 
    for y in ('Q','E'): print('   ',y,'CG',fr(sel(g),y),' isolated cores',fr(sel(c[c.iso]),y),' non-isolated cores',fr(sel(c[~c.iso]),y))
# same statement over all 339 capped configurations and over the quartets of the 764 hosts with MPA classes
q=pd.read_pickle(W+'ext_q3.pkl'); h=set(d['pc'].host); cgh=set(g.host); w=q[q.host.isin(h)&(q.m0<10)&q.Q.notna()]
print('innermost quartets of the 764 hosts, M<10^10, MPA classes: cells (compact,isolated) quenched/total'); print({k:(int(v.Q.sum()),len(v),round(100*v.Q.mean(),1)) for k,v in w.groupby(['compact','iso'])})
# adjusted: CG vs cores, with isolation of the cores as a flag
v=pd.concat([g.assign(cgf=1.,nis=0.),c.assign(cgf=0.,nis=(~c.iso).astype(float))]); v['mm']=v.mass-9.8; v['zz']=(v.z-.033)/.01; v['MB']=v.M_BGG+22.3; v['lr']=np.log10(v.r.clip(lower=15)/120)
for lab,k in [('M<10^10',v.mass<10),('all',v.mass>0)]:
    for y in ('Q','E'):
        a=v[k].dropna(subset=[y,'mass']); X=np.column_stack([np.ones(len(a))]+[a[k_].astype(float) for k_ in ('mm','zz','MB','lr','cgf','nis')]); yy=a[y].to_numpy(float); b=glm(X,yy,np.ones(len(a))); V=robust_cov(X,yy,np.ones(len(a)),b,a.host.to_numpy(),True); print(f'{lab} {y}: log-odds CG vs isolated cores {b[5]:+.2f}±{np.sqrt(V[5,5]):.2f}; non-isolated vs isolated cores {b[6]:+.2f}±{np.sqrt(V[6,6]):.2f} (n={len(a)})')
