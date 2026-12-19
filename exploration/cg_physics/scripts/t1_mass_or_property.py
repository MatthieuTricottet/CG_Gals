"""Theme test 1 - four populations of Sect. 3.5 (commit c8c6ea3): do morphology and quenching differ once compared at the same stellar mass?  Uses the repository's own populations and models; no cache needed."""
from base import *
from scipy.spatial import cKDTree
from scipy.special import expit
from src.cores import analysis as A, environment as EN, hickson as H, models as M, registry as REG, selection as S
from src.cores.common import DATA, _ssfr_boundary, parent_catalogue
os.chdir(REPO); rng=np.random.default_rng(5); P=A.Populations(parent_catalogue(),REG.load_registry()); hick=A.hickson_criteria(P)[1]; keep={}; crossed=EN._crossed
def capture(arms,d): keep.update(arms=arms,d=d); return crossed(arms,d)
EN._crossed=capture; EN.environment(P,hick); EN._crossed=crossed; d=keep['d']; BASE=['mass','z','logL','sigma']; RICH=['mass','z','M_BGG','logN']; LAB=['compactness','isolation','cg-core','cg-extended isolated']; C=np.array([[.5,.5,-.5,-.5],[.5,-.5,.5,-.5],[1,-1,0,0],[1,0,-1,0]]); BINS=(('M<10^10',0,10),('M>=10^10',10,15)); cut=lambda v,lo,hi:v[v.mass.between(lo,hi,inclusive='left')]
u=pd.concat([f.assign(arm=i) for i,f in enumerate(keep['arms'])],ignore_index=True)
def four(v,y,cols=BASE): return M.four_arm_adjusted(v[v.sat==1],cols,y,arms=EN.ARMS,labels=LAB,contrasts=C,reference=(0,1,2,3))['contrasts']
txt=lambda r,ks=LAB[:2]:'  '.join(f"{k} {r[k]['estimate']:+5.1f} [{r[k]['low']:+.0f},{r[k]['high']:+.0f}]" for k in ks)
print('1. Main effects (points, 95%), averaged over the satellites of each mass range')
for lab,lo,hi in BINS:
    for y in ('E','DS','sersic','Q'): print(f'   {lab:9s}{y:7s}',txt(four(cut(u,lo,hi),y)),' | fixed richness:',txt(four(cut(u,lo,hi),y,RICH)))
print('2. Change of each effect between the two mass ranges (bootstrap over hosts)')
s=u[u.sat==1].dropna(subset=['mass']+BASE).reset_index(drop=True); ids=s.host.unique(); pos=pd.Index(ids).get_indexer(s.host); arm=s.groupby('host').arm.first().reindex(ids).to_numpy(); sel={(b,y):np.flatnonzero(s.mass.between(lo,hi,inclusive='left')&s[y].notna()) for b,lo,hi in BINS for y in ('E','Q')}
def effects(v,y,w): X=v[BASE].to_numpy(float); X=(X-X.mean(0))/X.std(0); b=M.glm(np.column_stack([np.eye(4)[v.arm],X]),v[y].to_numpy(float),w); return 100*C[:2]@np.array([expit(b[k]+X@b[4:]).mean() for k in range(4)])
def delta(w): return np.concatenate([effects(s.iloc[sel[BINS[1][0],y]],y,w[sel[BINS[1][0],y]])-effects(s.iloc[sel[BINS[0][0],y]],y,w[sel[BINS[0][0],y]]) for y in ('E','Q')])
e,B=delta(np.ones(len(s))),[]
for _ in range(1500):
    w=np.zeros(len(ids))
    for k in range(4): j=np.flatnonzero(arm==k); w[j]=rng.multinomial(len(j),np.ones(len(j))/len(j))
    try: B.append(delta(w[pos]))
    except Exception: pass
for i,n in enumerate(('compactness on E','isolation on E','compactness on Q','isolation on Q')): print(f'   {n:17s} high minus low mass {e[i]:+5.1f} [%+.0f,%+.0f]'%tuple(np.quantile(np.array(B)[:,i],[.025,.975])))
print('3. Same satellites against matched field galaxies (Lim groups of one, same mass, redshift and magnitude limit)')
sd=pd.read_pickle(DATA/'processed_sample.pkl')['SDSS_withAGN'].drop_duplicates('objid').set_index('objid'); lim=H.lim_catalogue(); f=lim[lim.groupby('limgroup').objid.transform('size')==1].copy(); f['mass']=f.objid.map(sd.lgm); f['Q']=f.objid.map(sd.sSFR); f=f[f.mass.between(8,12.5)&f.Q.between(-25,-5)&f.z.between(.008,.0455)]; f['Q']=(f.Q<=_ssfr_boundary()(f.mass)).astype(float); pe,ps=f.objid.map(sd.p_E),f.objid.map(sd.p_S); f['E']=np.where(pe>.5,1.,np.where(ps>.5,0.,np.nan)); L=dict(zip(lim.objid,lim.logL))
def field(v,y):
    g=f.dropna(subset=[y]); b=v.host.map(heads.logL0); I=cKDTree(np.column_stack([g.mass/.1,g.z/.004])).query(np.column_stack([v.mass/.1,v.host.map(heads.z)/.004]),k=400)[1]; ok=g.logL.to_numpy()[I]>=(b.to_numpy()-1.2)[:,None]; use=ok&(np.cumsum(ok,1)<=60); n=use.sum(1); return np.where(n>=15,(g[y].to_numpy()[I]*use).sum(1)/np.maximum(n,1),np.nan)
sets=[(n,u[u.arm==i]) for i,n in enumerate(('CGs (D4>1.5)','compact, not isolated','extended, isolated','extended, not isolated'))]+[('all 75 CGs',P.cg),('138 cores',P.cores)]
for y in ('Q','E'):
    for lab,lo,hi in BINS:
        for n,t in sets:
            heads=t[t.sat==0].drop_duplicates('host').set_index('host'); heads=heads.assign(logL0=heads.objid.map(L)); v=cut(t[t.sat==1],lo,hi).dropna(subset=[y]).copy(); v['ff']=field(v,y); v=v.dropna(subset=['ff']); h,k=np.unique(v.host,return_inverse=True); a,b,m=np.bincount(k,v[y]),np.bincount(k,v.ff),np.bincount(k); q=[]
            for _ in range(2000): j=rng.integers(0,len(h),len(h)); q.append(100*(a[j].sum()-b[j].sum())/m[j].sum())
            l1,l2=np.quantile(q,[.025,.975]); print(f'   {y} {lab:9s}{n:24s}{int(a.sum()):4d}/{m.sum():<4d}= {100*a.sum()/m.sum():3.0f}%  field {100*b.sum()/m.sum():3.0f}%  excess {100*(a.sum()-b.sum())/m.sum():+4.0f} [{l1:+.0f},{l2:+.0f}]')
print('4. Effects on the low-mass quenched fraction for other choices (+-1 sigma)')
def arms(dmin=1.5,win=(400.,600.)):
    far=d.index[d.D4>=dmin]; fl=pd.concat([hick['cg_whole'],hick['cg_embedded']]); cf=P.cg[P.cg.host.isin(far)]; cg=cf[cf.host.isin(fl.loc[fl.hmcg_like,'host'])]; wide=P.rg[P.rg.dm.between(*win)]; wf=H.measure(wide,P.pc); ext=wide[wide.host.isin(far)]; iso=ext.host.isin(wf.loc[wf.isolated,'host']); cap=P.capped.merge(hick['candidates'],on=['host','n'],validate='1:1'); c=cap[cap.bright&cap.concordant&cap.compact&~cap.isolated]; c=c[c.host.isin(far)&~c.host.isin(ext.host)]; core=S.members_of(P.pool,S.QuotaSelector(c,S.geometry_targets(cf),'NTX').select()); return pd.concat([t.assign(arm=i) for i,t in enumerate((cg,core,ext[iso],ext[~iso]))],ignore_index=True)
sh=lambda r:'  '.join(f"{k} {r[k]['estimate']:+5.1f}±{(r[k]['high']-r[k]['low'])/3.92:.1f}" for k in LAB)
for dm in (0.,1.,1.5,2.,2.5): print(f'   D4 >= {dm} Mpc            ',sh(four(cut(arms(dm),0,10),'Q')))
for win in ((300.,500.),(300.,600.),(350.,700.),(500.,800.)): print(f'   extended {win[0]:.0f}-{win[1]:.0f} kpc      ',sh(four(cut(arms(1.5,win),0,10),'Q')))
for m in (9.8,10.,10.2,10.4): print(f'   mass limit 10^{m}        ',sh(four(cut(u,0,m),'Q')))
print('5. 75 CGs minus 138 cores, three morphology indicators')
for lab,lo,hi in BINS:
    for y in ('E','DS','sersic','Q'): r=M.fit(cut(M.panel(P.cg,P.cores),lo,hi),y,BASE); print(f"   {lab:9s}{y:7s}{r['pos_cg']}/{r['n_cg']} against {r['pos_ctrl']}/{r['n_ctrl']}  {r['estimate']:+.1f} [{r['low']:+.1f},{r['high']:+.1f}]")
