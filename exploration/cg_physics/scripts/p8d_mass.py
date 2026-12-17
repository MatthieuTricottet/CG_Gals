"""Mass-selected version of the low-mass test: every host member inside the configuration
radius, whatever its magnitude difference with the BGG (volume complete for M_r<=-18.81)."""
from base import *
from src.cores.models import glm, robust_cov
from scipy.stats import fisher_exact
d=load(); pc=d['pc']; fr=pd.read_pickle('fieldref.pkl').set_index('objid')
s=pc[(pc.rank_M>1)&pc.mass.notna()&pc.Q.notna()].copy()
rmax=pd.concat([d['cg'].groupby('host').rmax.first(),d['cores'].groupby('host').rmax.first()]); cfg=pd.concat([d['cg'].groupby('host')[['logL','sigma','n']].first(),d['cores'].groupby('host')[['logL','sigma','n']].first()])
s['rm']=s.host.map(rmax); s['cgh']=s.host.isin(d['cg'].host).astype(float)
for c in cfg: s[c]=s.host.map(cfg[c])
s=s[s.rm.notna()]; s['lR']=np.log10(np.maximum(s.r,10)/150); s['ldm']=0
inn=s[s.r<=s.rm*1.001]
cnt=lambda q: f"{int(q.Q.sum()):3d}/{len(q):3d}={q.Q.mean():.2f}"
def test(q,cols,lab,y='Q',binary=True):
    q=q.dropna(subset=cols+[y]); X=np.column_stack([np.ones(len(q)),q.cgh]+[(q[c]-q[c].mean())/q[c].std() for c in cols]); yy=q[y].to_numpy(float); w=np.ones(len(q)); b=glm(X,yy,w,binary); V=robust_cov(X,yy,w,b,q.host.to_numpy(),binary)
    return f"{b[1]:+.2f}±{np.sqrt(V[1,1]):.2f}"
for lab,mk in [('eligible only, M<10',inn.eligible&(inn.mass<10)),('all members, M<10',inn.mass<10),('M_r<=-18.81, M<10',(inn.mass<10)&(inn.M_r<=-18.81)),('9.7-10, M_r<=-18.81',inn.mass.between(9.7,10)&(inn.M_r<=-18.81)),('9.8-10.1, M_r<=-18.81',inn.mass.between(9.8,10.1)&(inn.M_r<=-18.81)),('only dM>3, M<10',(~inn.eligible)&(inn.mass<10)),('only dM>3, 9.5-10, Mr<-18.81',(~inn.eligible)&inn.mass.between(9.5,10)&(inn.M_r<=-18.81))]:
    q=inn[mk]; a,b=q[q.cgh==1],q[q.cgh==0]
    print(f"{lab:32s} CG {cnt(a)}  cores {cnt(b)}  lnOR(mass,z,R)={test(q,['mass','z','lR'],lab)}  lnOR(+logL,sigma)={test(q,['mass','z','lR','logL','sigma'],lab)}  dlogsSFR={test(q,['mass','z','lR','logL','sigma'],lab,'lssfr',False)}")
# mass interaction on the mass-selected sample
from scipy.stats import norm
for lab,mk in [('eligible (paper)',inn.eligible),('volume-complete M_r<=-18.81',(inn.M_r<=-18.81)),('mass complete M>9.7',(inn.M_r<=-18.81)&(inn.mass>9.7)),('mass complete M>9.8',(inn.M_r<=-18.81)&(inn.mass>9.82))]:
    for y,bi in (('lssfr',False),('Q',True)):
        q=inn[mk].dropna(subset=[y,'mass','z','logL','sigma']).copy(); cols=['mass','z','logL','sigma']
        X=np.column_stack([np.ones(len(q)),q.cgh]+[(q[c]-q[c].mean())/q[c].std() for c in cols]+[q.cgh*(q.mass-10)]); yy=q[y].to_numpy(float); w=np.ones(len(q)); b=glm(X,yy,w,bi); V=robust_cov(X,yy,w,b,q.host.to_numpy(),bi); se=np.sqrt(V[-1,-1])
        print(f"  interaction {lab:30s} {y:6s} n={int(q.cgh.sum())}/{int((q.cgh==0).sum())} {b[-1]:+.3f}±{se:.3f} p={2*norm.sf(abs(b[-1]/se)):.2g}  (contrast at 10^10: {b[1]:+.3f}±{np.sqrt(V[1,1]):.3f})")
