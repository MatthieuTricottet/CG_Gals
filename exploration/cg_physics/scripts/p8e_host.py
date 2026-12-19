"""Which host property carries the low-mass quenching contrast between CGs and matched cores?"""
from base import *
from src.cores.models import glm, robust_cov
from scipy.stats import norm
d=load(); pc=d['pc']; h=pd.read_pickle('host.pkl')
N188=pc[pc.M_r<=-18.81].groupby('host').size(); L188=np.log10(pc[pc.M_r<=-18.81].groupby('host').Lum.sum())
s=pc[(pc.rank_M>1)&pc.mass.notna()&pc.Q.notna()].copy()
cfg=pd.concat([d['cg'].groupby('host')[['logL','sigma','n','rmax','dm']].first(),d['cores'].groupby('host')[['logL','sigma','n','rmax','dm']].first()])
s['cgh']=s.host.isin(d['cg'].host).astype(float)
for c in cfg: s[c]=s.host.map(cfg[c])
s['lR']=np.log10(np.maximum(s.r,10)/150); s['lN']=np.log10(s.Nelig); s['lN188']=np.log10(s.host.map(N188)); s['L188']=s.host.map(L188); s['lsh']=np.log10(s.host.map(h.sig_all).clip(lower=50)); s['lse']=np.log10(s.host.map(h.sig_el).clip(lower=50))
s['MB']=s.M_BGG
inn=s[s.rmax.notna()&(s.r<=s.rmax*1.001)]
def fit(q,cols,y='Q',bi=True):
    q=q.dropna(subset=cols+[y]); X=np.column_stack([np.ones(len(q)),q.cgh]+[(q[c]-q[c].mean())/q[c].std() for c in cols]); yy=q[y].to_numpy(float); w=np.ones(len(q)); b=glm(X,yy,w,bi); V=robust_cov(X,yy,w,b,q.host.to_numpy(),bi); se=np.sqrt(np.diag(V)); return b,se,len(q)
print('host properties (medians) CG vs cores:')
for c in ['Nelig','lN188','L188','lsh','lse','MB','halo']:
    g=inn.groupby('host')[[c,'cgh']].first(); print('  ',c,round(g[g.cgh==1][c].median(),3),round(g[g.cgh==0][c].median(),3))
for lab,mk in [('all members M<10',inn.mass<10),('M_r<=-18.81, M<10',(inn.mass<10)&(inn.M_r<=-18.81)),('complete 9.7-10.1',inn.mass.between(9.7,10.1)&(inn.M_r<=-18.81)),('M>=10 eligible',(inn.mass>=10)&inn.eligible)]:
    q=inn[mk]; print(lab,'n',int(q.cgh.sum()),int((q.cgh==0).sum()))
    for cols in (['mass','M_r','z','lR'],['mass','M_r','z','lR','lN'],['mass','M_r','z','lR','lN188'],['mass','M_r','z','lR','lsh'],['mass','M_r','z','lR','lse'],['mass','M_r','z','lR','L188'],['mass','M_r','z','lR','MB'],['mass','M_r','z','lR','lN188','MB','lsh']):
        b,e,n=fit(q,cols); ex=' '.join(f"{c}={x:+.2f}±{y:.2f}" for c,x,y in zip(cols[4:],b[6:],e[6:])); print(f"    CG lnOR={b[1]:+.2f}±{e[1]:.2f} (p={2*norm.sf(abs(b[1]/e[1])):.3f})  | {ex}")
