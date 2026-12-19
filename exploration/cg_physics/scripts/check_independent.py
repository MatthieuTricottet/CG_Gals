"""Independent re-derivation of the central result (isolation, not compactness, goes with the quenched fraction of low-mass satellites).
Reads only the two public catalogues, shares no code with the probes: own geometry, own colour cut (van den Bosch et al. 2008), statsmodels fits."""
from base import *
import itertools, statsmodels.api as sm
from astropy.cosmology import FlatLambdaCDM
from sklearn.neighbors import BallTree
import ext
CC=299792.458; cosmo=FlatLambdaCDM(70,.3); RAD=np.pi/180
lt=pd.read_csv(ext.LIM_TEMPEL,usecols=['objid','Group','RA','Dec','z','rmag','M_r'],dtype={'objid':'int64'})
lim=pd.read_csv('data/SDSS(L) galaxy.dat',sep=r'\s+',comment='#',header=None,usecols=[1,2,3,4,7,12,13,14],names=['objid','lg','RA','Dec','z','logL','logM','gr'],dtype={1:'int64'}).drop_duplicates('objid')
lt=lt.merge(lim[['objid','logL','logM','gr']],on='objid',how='left').sort_values(['Group','M_r','objid'])
first=lt.groupby('Group').head(1).set_index('Group'); good=first[(first.rmag<=14.77)&first.z.between(.005,.09)].index; lt=lt[lt.Group.isin(good)].copy()
lt['MB']=lt.Group.map(first.M_r); lt=lt[lt.M_r<=lt.MB+3]; n=lt.groupby('Group').size(); lt=lt[lt.Group.isin(n[(n>=4)&(n<=250)].index)]
tree=BallTree(np.radians(lim[['Dec','RA']].to_numpy()),metric='haversine'); L=lim.reset_index(drop=True)
def flat(ra,dec,ra0,dec0): return np.c_[(np.asarray(ra)-ra0)*np.cos(dec0*RAD),np.asarray(dec)-dec0]*3600      # arcsec, small-angle
def circle(p):                                            # smallest circle containing the points: the smallest of all 2- and 3-point circles that holds them
    best=(None,np.inf)
    for i,j in itertools.combinations(range(len(p)),2):
        c=(p[i]+p[j])/2; r=np.linalg.norm(p[i]-c)
        if r<best[1] and (np.linalg.norm(p-c,axis=1)<=r*(1+1e-7)).all(): best=(c,r)
    for t in itertools.combinations(range(len(p)),3):
        a,b,d=p[list(t)]; A=2*np.array([b-a,d-a]); y=np.array([b@b-a@a,d@d-a@a])
        if abs(np.linalg.det(A))<1e-9: continue
        c=np.linalg.solve(A,y); r=np.linalg.norm(a-c)
        if r<best[1] and (np.linalg.norm(p-c,axis=1)<=r*(1+1e-7)).all(): best=(c,r)
    return best
rows=[]
for h,g in lt.groupby('Group'):
    b=g.iloc[0]; p=flat(g.RA,g.Dec,b.RA,b.Dec); d=np.hypot(*p.T); o=np.argsort(d); g=g.iloc[o]; p=p[o]; d=d[o]; kpc=cosmo.kpc_proper_per_arcmin(b.z).value/60
    c,r=circle(p[:4]); rb=g.rmag.iloc[:4].min(); cz=CC*g.z.to_numpy(); vm=np.median(cz[:4]); mu=-2.5*np.log10((10**(-.4*g.rmag.iloc[:4])).sum()/(np.pi*r*r))
    inn=((np.linalg.norm(p[4:]-c,axis=1)<3*r)&(g.rmag.to_numpy()[4:]<=rb+2.7)&(abs(cz[4:]-vm)<=1000)).sum()
    rad=max(3*r+np.hypot(*c),1000/kpc)/3600*RAD; k=tree.query_radius([[b.Dec*RAD,b.RA*RAD]],rad*1.02)[0]; e=L.iloc[k]; e=e[(e.lg!=h)&(abs(CC*e.z-vm)<=1000)]; dm=-2.5*(e.logL-b.logL)+5*np.log10(e.z/b.z); e=e[(dm<=2.7)]; q=flat(e.RA,e.Dec,b.RA,b.Dec)
    out=(np.linalg.norm(q-c,axis=1)<3*r).sum() if len(q) else 0; mpc=(np.hypot(*q.T)*kpc<1000).sum() if len(q) else 0
    for i in (1,2,3): rows.append((h,g.objid.iloc[i],d[i]*kpc,g.logM.iloc[i],g.gr.iloc[i],b.M_r,b.z,len(g),mu<=26.33,inn+out==0,inn,out,mpc+(d[4:]*kpc<1000).sum()))
s=pd.DataFrame(rows,columns='host objid R m gr MB z N compact iso nin nex n1'.split()).dropna(); s['red']=(s.gr>.76+.15*(s.m-10)).astype(float); s[['compact','iso']]=s[['compact','iso']].astype(float); s=s[s.gr.between(0,1.4)&(s.m>8.5)]
print('hosts',s.host.nunique(),'satellites',len(s),' cells of hosts (compact, isolated):',s.groupby('host')[['compact','iso']].first().value_counts().to_dict())
low=s[s.m-.084<10].copy(); low['lr']=np.log10(low.R.clip(lower=15)/120)
def fit(v,flags,extra=()):
    X_=sm.add_constant(np.column_stack([v.m-9.8,(v.m-9.8)**2,v.z,v.MB+22,v.lr,v.lr.clip(lower=0)]+[v[c] for c in extra]+[v[c] for c in flags])); X_=pd.DataFrame(X_,columns=['const','m','m2','z','MB','lr','lr2',*extra,*flags]); r=sm.Logit(v.red.to_numpy(),X_).fit(disp=0,cov_type='cluster',cov_kwds=dict(groups=v.host.to_numpy())); me=r.get_margeff(dummy=True); j=[list(X_.columns).index(c)-1 for c in flags]; return {c:(round(100*me.margeff[i],1),round(100*me.margeff_se[i],1)) for c,i in zip(flags,j)},len(v)
low['lN']=np.log10(low.N/6)
print('low mass, effect in points on the red fraction:',fit(low,['compact','iso']),'\n   at fixed richness:',fit(low,['compact','iso'],['lN'])); print('raw red fraction:',low.groupby(['compact','iso']).red.agg(['mean','size']).round(3).to_dict('index'))
low['fin']=(low.nin>0).astype(float); low['fex']=(low.nex>0).astype(float); print('at least one neighbour, same host / other group:',fit(low,['compact','fin','fex']))
w=low[low.R<300]; w=w.assign(b=pd.cut(w.n1,[-1,1,3,6,12,999],labels=['0-1','2-3','4-6','7-12','13+'])); print((100*w.groupby(['compact','b'],observed=True).red.mean()).round(1).unstack().to_string())
