"""Theme test 2 - same question in the 2269 hosts of the report (needs ext_q3.pkl and ext_spec.pkl from run_main.sh)."""
from base import *
from scipy.spatial import cKDTree
from scipy.special import expit
from src.cores.common import hmcg_members
from src.cores.models import glm, robust_cov
from src.agn_environment import _classify
rng=np.random.default_rng(8); q=pd.read_pickle(W+'ext_q3.pkl'); q['mm2']=q.mm**2; q['lr2']=np.maximum(q.lr,0); q['lNN']=np.log10(q.Nelig/6); m=load()['pc'].set_index('objid')
for c in ('DS','sersic'): q[c]=q.objid.map(m[c])
def ame(v,y,cols):
    v=v.dropna(subset=[y]); Z=np.column_stack([np.ones(len(v))]+[v[c] for c in cols]+[v.compact,v.iso]).astype(float); yy=v[y].to_numpy(float); w=np.ones(len(v)); b=glm(Z,yy,w); V=robust_cov(Z,yy,w,b,v.host.to_numpy(),True); o=[]
    for j in (-2,-1): a=Z.copy(); a[:,j]=1; c=Z.copy(); c[:,j]=0; pa,pc=expit(a@b),expit(c@b); g=((pa*(1-pa))@a-(pc*(1-pc))@c)/len(v); o+=[100*(pa-pc).mean(),100*np.sqrt(g@V@g)]
    return 'compact %+5.1f±%.1f  isolated %+5.1f±%.1f'%tuple(o)
nor=['mm','mm2','zz','MB']; rad=nor+['lr','lr2']
print('1. Central quartets: effects of compactness and isolation (points, 1 sigma); Q spectra, Qc colours')
for lab,v in (('M<10^10',q[q.m0<10]),('M>=10^10',q[q.m0>=10])):
    for y in ('E','DS','sersic','Q','Qc'): print(f'   {lab:9s}{y:7s}n={v[y].notna().sum():5d}  {ame(v,y,nor)} | fixed distance: {ame(v,y,rad)} | and richness: {ame(v,y,rad+["lNN"])}')
print('2. Satellites of compact groups minus matched ordinary satellites (mass, projected distance, BGG luminosity, redshift), same galaxies for both properties (95%)')
sp=pd.read_pickle(W+'ext_spec.pkl'); x=pd.read_pickle(W+'ext.pkl'); touch=set(x.host[x.eligible&x.objid.isin(hmcg_members().objid)]); sp['lR_']=np.log10(sp.r.clip(lower=15)); sets={'the 75':['A paper 75'],'78 others':['B HMCG outside volume','C CG-like, not in HMCG']}; sets['all']=sum(sets.values(),[]); K=[('lgm',.12),('lR_',.1),('M_BGG',.35),('zb',.007)]; F=lambda v:np.column_stack([v[c]/w for c,w in K])
def pairs(t,o): D,I=cKDTree(F(o)).query(F(t),k=10); ok=(D<2.5).sum(1)>=3; w=(D[ok]<2.5).astype(float); return t[ok],w/w.sum(1)[:,None],I[ok]
def contrast(t,o,ys,n=3000):
    t,w,I=pairs(t,o); h,k=np.unique(t.host,return_inverse=True); oh,ok=np.unique(o.host,return_inverse=True); T,O=t[ys].to_numpy(float),o[ys].to_numpy(float)[I]; e=100*(T-(w[:,:,None]*O).sum(1)).mean(0); B=[]
    for _ in range(n): a=rng.multinomial(len(h),np.ones(len(h))/len(h))[k].astype(float); c=rng.multinomial(len(oh),np.ones(len(oh))/len(oh)).astype(float)[ok][I]*w; z=c.sum(1); g=(z>0)&(a>0); B.append(100*np.average(T[g]-(c[g][:,:,None]*O[g]).sum(1)/z[g][:,None],axis=0,weights=a[g]))
    return e,np.array(B),len(t),len(h),T.sum(0)
two=sp.dropna(subset=['E','Q','lgm']); po=two[~two.host.isin(touch)&(two.n_like==0)]
for lab,g in (('M<10^10',lambda v:v[v.lgm<10]),('M>=10^10',lambda v:v[v.lgm>=10])):
    for n,s in sets.items(): e,B,a,b,_=contrast(g(two[two.set.isin(s)]),g(po).reset_index(drop=True),['E','Q']); D=np.column_stack([B,B[:,0]-B[:,1]]); qt=np.quantile(D,[.025,.975],axis=0); print(f'   {lab:9s}{n:10s}n={a:3d} hosts={b:3d}  '+'  '.join(f'{k} {v:+5.1f} [{qt[0,i]:+.0f},{qt[1,i]:+.0f}]' for i,(k,v) in enumerate(zip(('E','quenched','E minus quenched'),(*e,e[0]-e[1])))))
print('3. Strong H-alpha above 10^10 by line-ratio class, same matching (95%)')
R=pickle.load(open(REPO/'data/processed_sample.pkl','rb'))['SDSS_withAGN'].drop_duplicates('objid').set_index('objid'); fl=lambda n:pd.to_numeric(sp.objid.map(R[n]),errors='coerce').where(lambda f:f>0); sp['bpt']=_classify(pd.DataFrame(dict(log_NII_Ha=np.log10(fl('nii_6584_flux')/fl('h_alpha_flux')),log_OIII_Hb=np.log10(fl('oiii_5007_flux')/fl('h_beta_flux'))))).bpt_class.to_numpy(); ys=['ha']
for k in ('starforming','composite','AGN_like'): sp[k]=np.where(sp.ha.notna(),((sp.ha==1)&(sp.bpt==k)).astype(float),np.nan); ys.append(k)
hi=sp[(sp.lgm>=10)&sp.ha.notna()]; po=hi[~hi.host.isin(touch)&(hi.n_like==0)].reset_index(drop=True)
for n in ('the 75','78 others'): e,B,a,b,T=contrast(hi[hi.set.isin(sets[n])],po,ys); qt=np.quantile(B,[.025,.975],axis=0); print(f'   {n:10s}n={a} hosts={b}  '+'  '.join(f'{k} {int(T[i])} {e[i]:+.1f} [{qt[0,i]:+.0f},{qt[1,i]:+.0f}]' for i,k in enumerate(ys)))
