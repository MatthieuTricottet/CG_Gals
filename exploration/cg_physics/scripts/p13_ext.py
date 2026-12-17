"""Probe 13 - independent replication: HMCG compact groups outside the volume limit, with 0.1(g-r) colours."""
from base import *
from src.cores.common import hmcg_members, hmcg_table
from src.cores.models import glm, robust_cov
from scipy.special import expit

x=pd.read_pickle(W+'ext.pkl'); d=load(); pc=d['pc']; h=hmcg_table(); mem=hmcg_members()
x['halo']=x.logM_180-0.1404; x['r200']=10**(x.halo/3-1.68085); x['m0']=x.limM-0.084
x=x[x.eligible].copy(); x['sat']=x.rank_M>1
# HMCG systems fully inside one extended host, BGG aligned
ok=[]; q=mem.merge(x[['objid','host','rank_M','Nelig','zb','M_BGG']],on='objid',how='left')
for cg,g in q.groupby('cg'):
    if h.flag[cg]!=0 or g.host.isna().any() or g.host.nunique()!=1 or not (g.rank_M==1).any(): continue
    ok.append(dict(cg=cg,host=int(g.host.iloc[0]),n=len(g),zb=g.zb.iloc[0],MB=g.M_BGG.iloc[0]))
ok=pd.DataFrame(ok); h75=set(d['cg'].host); ok['in75']=ok.host.isin(h75); print('extended CG sample:',len(ok),'| in the 75:',ok.in75.sum(),'| independent:',(~ok.in75).sum(),ok[~ok.in75].n.value_counts().to_dict()); ok=ok.drop_duplicates('host'); ind=ok[~ok.in75]; print('independent: z',ind.zb.describe().round(3).to_dict()); print('  z<=0.0452',(ind.zb<=.0452).sum())
cgid=mem[mem.cg.isin(ok.cg)].set_index('objid').cg; x['cg']=x.objid.map(cgid); touch=set(x.host[x.objid.isin(mem.objid)])
# colour-based star-formation state: residual colour and red fraction (cut of van den Bosch et al. 2008)
lm=x.limM; x['red']=(x.gr>0.76+0.15*(lm-10.0)).astype(float); x['m']=x.m0-10.2
x['lR']=np.log10(np.maximum(x.r,15)/150); x['lR2']=np.maximum(x.lR,0); x['MB']=x.M_BGG+22.25; x['lN']=np.log10(x.Nelig/6); x['zz']=(x.zb-.045)/.02; x['z2']=x.zz**2
s=x[x.sat&x.gr.notna()&x.gr.between(0,1.4)&x.m0.between(8.5,12)].copy()
# sSFR proxy calibrated on the paper's parent sample
cal=s.merge(pc[['objid','lssfr','mass','Q','dn4000']],on='objid'); c=cal.dropna(subset=['lssfr']); A=np.column_stack([np.ones(len(c)),c.gr,c.gr**2,c.gr**3,c.m0-10,(c.m0-10)*c.gr]); co=np.linalg.lstsq(A,c.lssfr,rcond=None)[0]; pred=A@co; print('sSFR proxy: rms',(c.lssfr-pred).std().round(3),'corr',np.corrcoef(pred,c.lssfr)[0,1].round(3)); print('red vs Q agreement',(cal.dropna(subset=['Q']).red==cal.dropna(subset=['Q']).Q).mean().round(3))
s['ssfrp']=np.column_stack([np.ones(len(s)),s.gr,s.gr**2,s.gr**3,s.m0-10,(s.m0-10)*s.gr])@co
qq=cal.dropna(subset=['Q']); AQ=lambda v:np.column_stack([np.ones(len(v)),(v.gr-.85)/.15,((v.gr-.85)/.15)**2,v.m0-10,(v.m0-10)*(v.gr-.85)/.15]); bq=glm(AQ(qq),qq.Q.to_numpy(float),np.ones(len(qq))); print('colour class vs Q agreement',((expit(AQ(qq)@bq)>.5)==(qq.Q==1)).mean().round(3)); s['Qc']=(expit(AQ(s)@bq)>.5).astype(float)
s['in75']=s.host.isin(h75); s['iscg']=s.cg.notna(); tr0=s[~s.host.isin(touch)]; print('ordinary training satellites',len(tr0),'hosts',tr0.host.nunique())
cols=['m','zz','z2','lR','lR2','MB','lN']
def X(v,c=cols): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def resid(te,y,bi,f):
    tr=tr0[f(tr0)]; te=te[f(te)]; b=glm(X(tr),tr[y].to_numpy(float),np.ones(len(tr)),bi); p=X(te)@b; p=expit(p) if bi else p; r=te[y].to_numpy(float)-p; u,k=np.unique(te.host,return_inverse=True); S=np.bincount(k,r); n=len(r); e=np.sqrt(np.sum((S-np.bincount(k)*r.mean())**2)*len(u)/(len(u)-1))/n; sc=100 if bi else 1; return f'{sc*r.mean():+.2f}±{sc*e:.2f} (n={n})' if bi else f'{r.mean():+.3f}±{e:.3f} (n={n})'
def inter(te,y,bi):
    v=pd.concat([tr0.assign(g=0.),te.assign(g=1.)]); v['gm']=v.g*(v.m0-10); c=cols+['g','gm']; b=glm(X(v,c),v[y].to_numpy(float),np.ones(len(v)),bi); V=robust_cov(X(v,c),v[y].to_numpy(float),np.ones(len(v)),b,v.host.to_numpy(),bi); return f'slope {b[-1]:+.2f}±{np.sqrt(V[-1,-1]):.2f} (z={b[-1]/np.sqrt(V[-1,-1]):+.1f}), level at 10^10 {b[-2]:+.2f}±{np.sqrt(V[-2,-2]):.2f}'
S={'the 75 of the paper':s[s.iscg&s.in75],'independent CGs':s[s.iscg&~s.in75],'  of which z<=0.0452':s[s.iscg&~s.in75&(s.zb<=.0452)],'  of which z>0.0452':s[s.iscg&~s.in75&(s.zb>.0452)],'all CGs':s[s.iscg]}
for y,bi in [('Qc',True),('ssfrp',False),('gr',False)]:
    print('\n'+y)
    for nm,te in S.items(): print(f"  {nm:22s} M<10 {resid(te,y,bi,lambda q:q.m0<10)} | M>=10 {resid(te,y,bi,lambda q:q.m0>=10)} | all {resid(te,y,bi,lambda q:q.m0>0)} | {inter(te,y,bi)}")
s.to_pickle(W+'ext_s.pkl'); ok.to_pickle(W+'ext_cg.pkl')
