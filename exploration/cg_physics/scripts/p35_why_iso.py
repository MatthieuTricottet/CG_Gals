"""Probe 35 - why do isolated cores host fewer quenched low-mass satellites? Three readings tested:
(a) a smaller halo at fixed BGG luminosity, (b) less pre-processing: are the galaxies around the host (1-3 Mpc, other groups) also less quenched?
(c) later assembly: magnitude gap, BGG colour, BGG sSFR, segregation of the satellites."""
from base import *
from scipy.special import expit
from src.cores import hickson as H
from src.cores.models import glm, robust_cov

q=pd.read_pickle(W+'ext_q3.pkl'); x=pd.read_pickle(W+'ext.pkl'); bgg=x[x.rank_M==1].set_index('host'); second=x[x.rank_M==2].set_index('host').M_r
h=q.groupby('host')[['compact','iso','Nelig','zb','M_BGG','halo','r200','nin','nex','q_rg']].first(); h['gap']=second.reindex(h.index)-h.M_BGG; h['grB']=bgg.gr.reindex(h.index); h['lN']=np.log10(h.Nelig/6); h['zz']=(h.zb-.045)/.02; h['MB']=h.M_BGG+22.25; h['MB2']=h.MB**2
pc=load()['pc'].drop_duplicates('objid').set_index('objid'); h['ssfrB']=h.index.map(bgg.objid).map(pc.lssfr)
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def lin(v,y,c,show):
    v=v.dropna(subset=[y]); A=X(v,c); yy=v[y].to_numpy(float); b=glm(A,yy,np.ones(len(v)),False); V=robust_cov(A,yy,np.ones(len(v)),b,v.index.to_numpy() if 'host' not in v else v.host.to_numpy(),False); return '  '.join(f'{k} {b[1+c.index(k)]:+.3f}±{np.sqrt(V[1+c.index(k),1+c.index(k)]):.3f}' for k in show)+f'  n={len(v)}'
def ame(v,y,cols,flags):
    v=v.dropna(subset=[y]); A0=X(v,cols+flags); yy=v[y].to_numpy(float); w=np.ones(len(v)); b=glm(A0,yy,w); V=robust_cov(A0,yy,w,b,v.host.to_numpy(),True); o=[]
    for f in flags:
        j=1+len(cols)+flags.index(f); A=A0.copy(); A[:,j]=1; C_=A0.copy(); C_[:,j]=0; pa,pc_=expit(A@b),expit(C_@b); g=((pa*(1-pa))@A-(pc_*(1-pc_))@C_)/len(v); o.append(f'{f} {100*np.mean(pa-pc_):+5.1f}±{100*np.sqrt(g@V@g):.1f}')
    return '  '.join(o)+f'  n={len(v)}'
def slope(v,y,cols,k):      # mean derivative of the fraction (points per unit of k)
    v=v.dropna(subset=[y]); A=X(v,cols); yy=v[y].to_numpy(float); b=glm(A,yy,np.ones(len(v))); V=robust_cov(A,yy,np.ones(len(v)),b,v.host.to_numpy(),True); j=1+cols.index(k); p=expit(A@b); d=p*(1-p); g=((d*(1-2*p)*b[j])@A)/len(v); g[j]+=d.mean(); return 100*d.mean()*b[j],100*np.sqrt(g@V@g)
print('(a) HALO MASS'); low=q[q.m0<10].copy(); low['mm2']=low.mm**2; low['lr2']=np.maximum(low.lr,0); Bh=['mm','mm2','zz','lr','lr2']
for y in ('Qc','Q'): s1=slope(low,y,Bh+['halo'],'halo'); print(f'   {y}: quenched fraction per dex of Lim halo mass at fixed mass, z, R: {s1[0]:+.1f}±{s1[1]:.1f} points'); s2=slope(low,y,Bh+['MB','lNN'],'lNN'); print(f'      per dex of richness at fixed M_BGG: {s2[0]:+.1f}±{s2[1]:.1f}')
print('\n(b) SURROUNDINGS: galaxies of other Lim groups, same luminosity range, around each host')
lim=H.lim_catalogue(); L=pd.read_csv('data/SDSS(L) galaxy.dat',sep=r'\s+',comment='#',header=None,usecols=[1,13,14],names=['objid','limM','gr'],dtype={1:'int64'}).drop_duplicates('objid').set_index('objid'); tree=H._lim_tree(); nm=lim.groupby('limgroup').objid.transform('size').to_numpy(); C=299792.458; dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); rows=[]
for hh,d in dat.items():
    b=bgg.loc[hh]; idx=np.array(tree.query_ball_point(H._unit(b.RA,b.Dec),2*np.sin(np.deg2rad(min(5000/d['kpc']/3600,12))/2))); o=lim.iloc[idx]; R=np.hypot(*H.tangent(o.RA,o.Dec,b.RA,b.Dec).T)*d['kpc']; lb=float(np.log10(b.Lum)-0.32); dm=-2.5*(o.logL.to_numpy()-lb)+5*np.log10(o.z.to_numpy()/b.z); k=(o.limgroup.to_numpy()!=hh)&(np.abs(C*(o.z.to_numpy()-b.z)/(1+b.z))<500)&(dm<=3)&(R>1000)&(R<5000); rows.append(pd.DataFrame(dict(host=hh,objid=o.objid.to_numpy()[k],R=R[k],ng=nm[idx][k],zg=o.z.to_numpy()[k])))
e=pd.concat(rows); e['m0']=e.objid.map(L.limM)-.084; e['gr']=e.objid.map(L.gr); e=e[e.gr.between(0,1.4)&e.m0.between(8.5,12)]; e['red']=(e.gr>.76+.15*(e.m0+.084-10)).astype(float)
for c in ('compact','iso','Nelig','zz','MB','nin','nex'): e[c]=e.host.map(h[c])
e['mm']=e.m0-9.8; e['mm2']=e.mm**2; e['lN']=np.log10(e.Nelig/6); e['lRR']=np.log10(e.R/2000); e.to_pickle(W+'surround.pkl'); n3=e[e.R<3000].groupby('host').size().reindex(h.index).fillna(0); h['ln3']=np.log10(1+n3); lo=e[e.m0<10]
for a,b_ in [(1000,2000),(2000,3000),(3000,5000),(1000,3000)]:
    v=lo[lo.R.between(a,b_)]; print(f'   {a}-{b_} kpc, M<10^10: raw red fraction isolated {100*v[v.iso==1].red.mean():.1f}% vs {100*v[v.iso==0].red.mean():.1f}%;',ame(v,'red',['mm','mm2','zz','MB','lRR'],['compact','iso']),'| lone galaxies only (Lim group of 1):',ame(v[v.ng==1],'red',['mm','mm2','zz','MB','lRR'],['compact','iso']))
print('   number of such galaxies within 1-3 Mpc (log10(1+n)) at fixed M_BGG, z:',lin(h,'ln3',['MB','MB2','zz','compact','iso'],['compact','iso']))
low['red']=(low.gr>.76+.15*(low.m0+.084-10)).astype(float); fs=lo[lo.R.between(1000,3000)].groupby('host').red.agg(['mean','size']); low['fs']=low.host.map(fs['mean']); low['ns']=low.host.map(fs['size']); w=low[low.ns>=5]; print('   hosts with >=5 low-mass neighbours at 1-3 Mpc: isolation effect',ame(w,'Qc',Bh+['MB'],['compact','iso']),'| + red fraction of the surroundings',ame(w,'Qc',Bh+['MB','fs'],['compact','iso']),'| slope on the surroundings %+.1f±%.1f points for 0->100%%'%slope(w,'Qc',Bh+['MB','fs'],'fs'))
print('\n(c) ASSEMBLY'); 
for y in ('gap','grB','ssfrB'): print(f'   {y:6s} mean {h[y].mean():.3f}; at fixed M_BGG, z:',lin(h,y,['MB','MB2','zz','compact','iso'],['compact','iso']),'| + richness:',lin(h,y,['MB','MB2','zz','lN','compact','iso'],['compact','iso']))
h['big']=(h.gap>=2).astype(float); print('   fraction with gap>=2 by cell:',{k:f'{100*v.big.mean():.0f}±{100*np.sqrt(v.big.mean()*(1-v.big.mean())/len(v)):.0f}% ({len(v)})' for k,v in h.groupby(['compact','iso'])})
low['gap']=low.host.map(h.gap); low['grBc']=low.host.map(h.grB); print('   low-mass satellites, isolation effect:',ame(low,'Qc',Bh+['MB'],['compact','iso']),'| + gap, BGG colour',ame(low.dropna(subset=['gap','grBc']),'Qc',Bh+['MB','gap','grBc'],['compact','iso']),'| slopes: gap %+.1f±%.1f per mag, BGG colour %+.1f±%.1f per 0.1'%(*slope(low.dropna(subset=['gap','grBc']),'Qc',Bh+['MB','gap','grBc'],'gap'),*[.1*v for v in slope(low.dropna(subset=['gap','grBc']),'Qc',Bh+['MB','gap','grBc'],'grBc')]))
