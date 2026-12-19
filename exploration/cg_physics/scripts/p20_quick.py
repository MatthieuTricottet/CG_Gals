"""Probe 20 - density puzzle, post-starbursts, green valley, merger times, checks on the paper's controls."""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov, panel, Design
from scipy.stats import fisher_exact

d=load(); pc=d['pc']; s=pd.read_pickle('stage.pkl'); cg,co,br=d['cg'],d['cores'],d['broad']
print('(a) density puzzle: naive density n = N / (4/3 pi R^3) with R = radius of the smallest circle around the members; GZ1 classes of satellites')
c=pd.read_pickle(W+'ext_conf.pkl'); cf=c[c.n==4].set_index('host')
def naive(n,r): return n/(4/3*np.pi*(r/1000)**3)
obs=pd.read_pickle('obsflag.pkl')
def line(lab,v,r,n):
    v=v[v.sat==1] if 'sat' in v else v; e=v.dropna(subset=['E']); print(f"   {lab:34s} median R {np.median(r):5.0f} kpc  log n(Mpc^-3) {np.log10(np.median(naive(n,r))):.2f}  satellites: E {100*e.E.mean():.0f}%  S {100*(1-e.E.mean()):.0f}% (n={len(e)})")
h75=d['cg'].groupby('host').n.first(); conf=c.set_index(['host','n']); rr=np.array([conf.rg.get((h,n),np.nan) for h,n in h75.items()]); line('75 compact groups',cg,rr[np.isfinite(rr)],h75.to_numpy()[np.isfinite(rr)])
hc=co.groupby('host').n.first(); rr=np.array([conf.rg.get((h,n),np.nan) for h,n in hc.items()]); line('138 matched cores',co,rr[np.isfinite(rr)],hc.to_numpy()[np.isfinite(rr)])
hb=br.groupby('host').n.first(); rr=np.array([conf.rg.get((h,n),np.nan) for h,n in hb.items()]); line('622 quartets',br,rr[np.isfinite(rr)],hb.to_numpy()[np.isfinite(rr)])
el=pc[pc.eligible&(pc.rank_M>1)]; g=pc[pc.eligible].groupby('host').agg(N=('objid','size'),r200=('r200','first')); line('whole hosts (eligible, r200)',el.assign(sat=1),g.r200.to_numpy(),g.N.to_numpy())
for lab,lo,hi in [('  matched to low naive density',2.6,3.2)]: pass
q=br[br.sat==1].copy(); q['rg']=q.host.map(cf.rg); q['ln']=np.log10(naive(4,q.rg)); 
for a,b in [(0,1),(1,1.5),(1.5,2),(2,2.5),(2.5,3.5),(3.5,5)]:
    w=q[q.ln.between(a,b)].dropna(subset=['E']); print(f'      ordinary quartets with log n {a}-{b}: E {100*w.E.mean():.0f}±{100*np.sqrt(w.E.mean()*(1-w.E.mean())/max(len(w),1)):.0f}% (n={len(w)})  R median {w.r.median():.0f} N_elig {w.Nelig.median()}')
print('\n(b) post-starburst / fast quenching: HdA > 3 and EW(Ha) > -3 (weak emission)')
v=pc[pc.eligible&(pc.rank_M>1)].copy(); v['psb']=np.where(v.hda.notna()&v.ew_ha.notna(),((v.hda>3)&(v.ew_ha>-3)).astype(float),np.nan)
for lab,w in [('CG satellites',v[v.objid.isin(cg.objid)]),('matched cores',v[v.objid.isin(co.objid)]),('622 quartets',v[v.objid.isin(br.objid)]),('all ordinary satellites',v[v.host.isin(d['pool'].host)])]: print(f"   {lab:26s} {int(w.psb.sum())}/{w.psb.notna().sum()} = {100*w.psb.mean():.2f}%")
print('   HdA at fixed Dn4000 (linear model, all satellites): CG offset',end=' ')
w=v.dropna(subset=['hda','dn4000','mass']).copy(); w=w[w.hda.between(-10,12)]; w['g']=w.objid.isin(cg.objid).astype(float); w['c']=w.objid.isin(co.objid).astype(float); Z=np.column_stack([np.ones(len(w)),w.dn4000,w.dn4000**2,w.dn4000**3,w.mass-10,w.g,w.c]); b=glm(Z,w.hda.to_numpy(),np.ones(len(w)),False); V=robust_cov(Z,w.hda.to_numpy(),np.ones(len(w)),b,w.host.to_numpy(),False); print(f'{b[5]:+.2f}±{np.sqrt(V[5,5]):.2f} A; cores {b[6]:+.2f}±{np.sqrt(V[6,6]):.2f} A')
print('\n(c) green valley (-11.6 < log sSFR < -10.8)'); v['gv']=np.where(v.lssfr.notna(),v.lssfr.between(-11.6,-10.8).astype(float),np.nan)
for lab,w in [('CG satellites',v[v.objid.isin(cg.objid)]),('matched cores',v[v.objid.isin(co.objid)]),('all ordinary satellites',v[v.host.isin(d['pool'].host)])]: print(f"   {lab:26s} {int(w.gv.sum())}/{w.gv.notna().sum()} = {100*w.gv.mean():.1f}%  M<10: {100*w[w.mass<10].gv.mean():.1f}%  M>=10: {100*w[w.mass>=10].gv.mean():.1f}%")
w=v.dropna(subset=['gv','mass']).copy(); w['g']=w.objid.isin(cg.objid).astype(float); w['c']=w.objid.isin(co.objid).astype(float); w['lr']=np.log10(w.r.clip(lower=15)/150); Z=np.column_stack([np.ones(len(w)),w.mass-10,(w.mass-10)**2,w.lr,np.log10(w.Nelig/6),w.g,w.c]); b=glm(Z,w.gv.to_numpy(),np.ones(len(w)),True); V=robust_cov(Z,w.gv.to_numpy(),np.ones(len(w)),b,w.host.to_numpy(),True); print(f'   log-odds at fixed mass, R, N: CG {b[5]:+.2f}±{np.sqrt(V[5,5]):.2f}; cores {b[6]:+.2f}±{np.sqrt(V[6,6]):.2f}')
print('\n(d) merger time with the BGG, Kitzbichler & White (2008): T = 2.2 Gyr (rp/50 h^-1 kpc)(M*/4e10 h^-1)^-0.3 (1+z/8)')
w=cg[cg.sat==1].dropna(subset=['mass']); T=2.2*(w.r*.678/50)*(10**w.mass*.678/4e10)**-.3*(1+w.z/8); print('   CG satellites: median %.1f Gyr, 16-84%% %.1f-%.1f, fraction <1 Gyr %.2f'%(T.median(),T.quantile(.16),T.quantile(.84),(T<1).mean()))
print('\n(e) GZ1 unclassified satellites'); 
for lab,w in [('CG',cg[cg.sat==1]),('cores',co[co.sat==1])]: 
    u=w[w.E.isna()]; print(f"   {lab}: {len(u)}/{len(w)}; no votes {u.p_E.isna().sum()}, votes but uncertain {u.p_E.notna().sum()}; median r {u.r.median():.0f} mass {u.mass.median():.2f} rmag {u.rmag.median():.2f}")
print('   with stellar mass:',[(lab,int(w[w.mass.notna()].E.isna().sum()),int(w.mass.notna().sum())) for lab,w in [('CG',cg[cg.sat==1]),('cores',co[co.sat==1])]], fisher_exact([[int(cg[(cg.sat==1)&cg.mass.notna()].E.isna().sum()),int(cg[(cg.sat==1)&cg.mass.notna()].E.notna().sum())],[int(co[(co.sat==1)&co.mass.notna()].E.isna().sum()),int(co[(co.sat==1)&co.mass.notna()].E.notna().sum())]]))
print('\n(f) paper base model with the CG-like controls removed'); likeh=set(obs.index[(obs.n>0)]); BASE=['mass','z','logL','sigma']
def contrast(a,b,y='E'):
    u=panel(a,b); D=Design(u,y,BASE); bb=glm(D.X,D.yv,D.w,D.binary); V=robust_cov(D.X,D.yv,D.w,bb,D.hosts,D.binary); e,gr=D.contrast(bb); return e,np.sqrt(gr@V@gr)
for lab,k in [('138 cores',co),('116 cores without CG-like',co[~co.host.isin(likeh)]),('22 CG-like cores',co[co.host.isin(likeh)])]: print('   ',lab,'E %+.1f±%.1f'%contrast(cg,k),' Q %+.1f±%.1f'%contrast(cg,k,'Q'))
