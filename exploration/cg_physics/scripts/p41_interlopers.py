"""Probe 41 - are the satellites of isolated cores less often quenched because more of them are field galaxies seen in projection?  Excess over the field in the four kinds of cores, contamination needed, contamination expected from the surroundings, velocities, and the effect for slow and fast satellites."""
from p40_faint import *
import json
from scipy.spatial import cKDTree
from src.cores import hickson as H
from src.cores.common import _ssfr_boundary
C=299792.458; rng=np.random.default_rng(3); R={}; bgg=x[x.rank_M==1].set_index('host'); h=q.groupby('host')[['halo','r200','iso','compact']].first(); h['v200']=np.sqrt(4.30091e-6*10**h.halo/h.r200)
m['dv']=C*(m.z-m.host.map(bgg.z)).abs()/(1+m.host.map(bgg.z)); m['u']=m.dv/m.host.map(h.v200); r3=m[m.eligible].sort_values('r').groupby('host').head(3); low=r3[r3.m0<10]
# field galaxies (Lim groups of one) of the same mass and redshift, cut at the same luminosity (3 magnitudes below the BGG of the satellite)
lim=H.lim_catalogue(); L0=dict(zip(lim.objid,lim.logL)); m['logLb']=m.host.map(bgg.objid.map(L0)); low=low.assign(logLb=low.host.map(bgg.objid.map(L0))); r3=r3.assign(logLb=r3.host.map(bgg.objid.map(L0)))
f=lim[lim.groupby('limgroup').objid.transform('size')==1].merge(pd.read_csv('data/SDSS(L) galaxy.dat',sep=r'\s+',comment='#',header=None,usecols=[1,13,14],names=['objid','limM','gr'],dtype={1:'int64'}).drop_duplicates('objid'),on='objid'); f['m0']=f.limM-.084; f=f[f.gr.between(0,1.4)&f.m0.between(8.5,11.5)&f.z.between(.005,.092)].copy(); f['Qc']=(expit(AQ(f)@bq)>.5).astype(float)
f['lgm']=f.objid.map(P.lgm); f['mpa']=f.objid.map(P.sSFR); f['Q']=np.where(f.lgm.between(7.5,12.5)&f.mpa.between(-25,-5)&(f.z<=.0452),(f.mpa<=_ssfr_boundary()(f.lgm)).astype(float),np.nan); print(len(f),'field galaxies')
def field(v,y,k=60):
    g=f.dropna(subset=[y]); I=cKDTree(np.column_stack([g.m0/.1,g.z/.004])).query(np.column_stack([v.m0/.1,v.zb/.004]),k=400)[1]; ok=g.logL.to_numpy()[I]>=(v.logLb.to_numpy()-1.2)[:,None]; use=ok&(np.cumsum(ok,1)<=k); n=use.sum(1); return np.where(n>=15,(g[y].to_numpy()[I]*use).sum(1)/np.maximum(n,1),np.nan)
def cell(v,y):
    v=v.dropna(subset=[y]).copy(); v['ff']=field(v,y); v=v.dropna(subset=['ff']); u,k=np.unique(v.host,return_inverse=True); Y,F,N=np.bincount(k,v[y]),np.bincount(k,v.ff),np.bincount(k); o=[]
    for _ in range(1000): j=rng.integers(0,len(u),len(u)); o.append((Y[j].sum()/N[j].sum(),F[j].sum()/N[j].sum()))
    o=np.array(o); a,b=Y.sum()/N.sum(),F.sum()/N.sum(); return [float(t) for t in (100*a,100*b,100*(a-b),100*np.std(o[:,0]-o[:,1]),(a-b)/(1-b),np.std((o[:,0]-o[:,1])/(1-o[:,1])))]+[len(v),len(u)]
R['field']={}
for nm,v0 in (('M<10^10',low),('M<10^10, passive-complete',low[low.full]),('all masses, passive-complete',r3[r3.full])):
    print(nm)
    for y in ('Qc','Q'):
        for lab,c_,i_ in (('loose, not isolated',0,0),('compact, not isolated',1,0),('loose, isolated',0,1),('compact, isolated',1,1),('not isolated',None,0),('isolated',None,1)):
            o=cell(v0[(v0.iso==i_)&((v0.compact==c_) if c_ is not None else True)],y); R['field'][f'{nm} | {y} | {lab}']=o; print(f'   {y:3s} {lab:22s} quenched {o[0]:.1f}%  field {o[1]:.1f}%  excess {o[2]:+.1f}±{o[3]:.1f}  fraction of active galaxies quenched by the environment {o[4]:+.2f}±{o[5]:.2f}  n={o[6]} hosts={o[7]}')
# contamination needed to turn ordinary satellites into those of isolated cores
for y in ('Qc','Q'): e=ame(low,y)[0][1]; a=R['field'][f'M<10^10 | {y} | isolated']; R['needed '+y]=float(100*-e[0]/(a[0]-e[0]-a[1])); print(f'{y}: effect {e[0]:+.1f}±{e[1]:.1f}; {R["needed "+y]:.0f}% of the satellites of isolated cores would have to be extra field galaxies')
# velocities: galaxies seen in projection spread over the whole window of the group finder
um=float(m.u.quantile(.99)); R['window']=um
for lab,v in (('isolated',low[low.iso==1]),('not isolated',low[low.iso==0])): k=(v.u>um/2).mean(); R['fast '+lab]=[float(100*k),float(100*np.sqrt(k*(1-k)/len(v))),len(v)]; print(f'   {lab:13s} median |dv| {v.dv.median():.0f} km/s; beyond half the window ({um/2:.2f} v200) {100*k:.1f}±{R["fast "+lab][1]:.1f}%')
a,b=R['fast isolated'],R['fast not isolated']; R['extra allowed']=[2*(a[0]-b[0]),2*float(np.hypot(a[1],b[1]))]; print(f'   extra projected galaxies in isolated cores, from the velocities: {R["extra allowed"][0]:+.0f}±{R["extra allowed"][1]:.0f}%')
# chance galaxies expected within the quartets from the surface density at 1-3 Mpc (other groups, same velocity window, within 3 magnitudes of the BGG)
tree=H._lim_tree(); dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); rows=[]
for hh,d_ in dat.items():
    if hh not in h.index: continue
    b=bgg.loc[hh]; o=lim.iloc[np.array(tree.query_ball_point(H._unit(b.RA,b.Dec),2*np.sin(np.deg2rad(min(3000/d_['kpc']/3600,12))/2)))]; rr=np.hypot(*H.tangent(o.RA,o.Dec,b.RA,b.Dec).T)*d_['kpc']; dm=-2.5*(o.logL.to_numpy()-float(np.log10(b.Lum)-0.32))+5*np.log10(o.z.to_numpy()/b.z); dv=np.abs(C*(o.z.to_numpy()-b.z)/(1+b.z))
    n=((o.limgroup.to_numpy()!=hh)&(dm<=3)&(dv<um*h.v200[hh])&(rr>1000)&(rr<3000)).sum(); rows.append((hh,n/8*(np.sort(np.hypot(*d_['p'].T)[1:]*d_['kpc'])[2]/1000)**2))
e=pd.DataFrame(rows,columns=['host','chance']).set_index('host').join(h[['iso','compact']])
for lab,v in (('isolated',e[e.iso==1]),('not isolated',e[e.iso==0])): R['chance '+lab]=float(100*v.chance.mean()/3); print(f'   {lab:13s} chance galaxies expected: {R["chance "+lab]:.1f}% of the three satellites')
# slow and fast satellites (older and more recent arrivals, on average)
al=m[m.m0.between(8.5,10)&(m.r<300)].copy(); al['fast']=(al.u>.4).astype(float); al['if']=al.iso*al.fast; al['cf']=al.compact*al.fast
for y in ('Qc','Q'):
    a,b=ame(al[al.fast==0],y),ame(al[al.fast==1],y); v=al.dropna(subset=[y]); cols=['mm','mm2','zz','MB','lr','lr2','compact','iso','fast','cf','if']; A=X(v,cols); yy=v[y].to_numpy(float); bb=glm(A,yy,np.ones(len(v))); V=robust_cov(A,yy,np.ones(len(v)),bb,v.host.to_numpy(),True)
    R['slow fast '+y]=dict(slow=[*map(float,a[0][1]),a[1]],fast=[*map(float,b[0][1]),b[1]],interaction=[float(bb[-1]),float(np.sqrt(V[-1,-1]))]); print(f'   {y:3s} effect of isolation: slow (|dv|<0.4 v200) {a[0][1][0]:+.1f}±{a[0][1][1]:.1f} (n={a[1]}), fast {b[0][1][0]:+.1f}±{b[0][1][1]:.1f} (n={b[1]}); interaction {bb[-1]:+.2f}±{np.sqrt(V[-1,-1]):.2f} in log-odds')
json.dump(R,open(W+'interlopers.json','w'),indent=1,default=float)
