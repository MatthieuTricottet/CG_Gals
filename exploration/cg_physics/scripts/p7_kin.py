"""Probe 7 - kinematics.  ML model for the line-of-sight velocities of eligible satellites
relative to the host mean velocity: v ~ N(0, s^2 + err^2), log10 s = linear model."""
from base import *
from scipy.optimize import minimize
C=299792.458
d=load(); pc=d['pc']; h=pd.read_pickle('host.pkl')
pc=pc[pc.eligible].copy()
g=pc.groupby('host'); zm=g.z.transform('mean'); n=g.z.transform('size')
pc['v']=C*(pc.z-zm)/(1+zm)
pc['vc']=pc.v*np.sqrt(n/(n-1))           # unbiased for the fitted mean
pc['cls']=pc.host.map(h.cls)
pc['R']=pc.r; pc['x']=pc.r/pc.r200
pc['incg']=pc.objid.isin(d['cg'].objid).astype(float); pc['incore']=pc.objid.isin(d['cores'].objid).astype(float)
def fit(df,cols,weights=None):
    X=np.column_stack([np.ones(len(df))]+[df[c].to_numpy(float) for c in cols]); v=df.vc.to_numpy(); w=np.ones(len(df)) if weights is None else weights
    def nll(b):
        s2=10**(2*np.clip(X@b,0.5,4))+30.**2
        return np.sum(w*(0.5*np.log(s2)+0.5*v**2/s2))
    b0=np.zeros(X.shape[1]); b0[0]=np.log10(np.std(v)); r=minimize(nll,b0,method='BFGS'); return r.x
def boot(df,cols,nb=300,seed=1):
    b=fit(df,cols); ids=df.host.unique(); pos=np.searchsorted(np.sort(ids),df.host); rng=np.random.default_rng(seed); out=[]
    for _ in range(nb):
        w=rng.multinomial(len(ids),np.ones(len(ids))/len(ids))[pos]; out.append(fit(df,cols,w))
    s=np.std(out,0); return b,s
df=pc.copy()
df['lN']=np.log10(df.Nelig/6.); df['lM']=df.halo-13.2; df['MB']=df.M_BGG+22.25; df['zc']=(df.z-0.035)/0.01
df['CG']=(df.cls=='CG75').astype(float); df['core']=(df.cls=='core138').astype(float); df['oth']=(df.cls=='hmcg_other').astype(float)
df['sat']=(df.rank_M>1).astype(float)
def show(cols,df,tag):
    b,s=boot(df,cols); print(tag,'n=',len(df),'hosts',df.host.nunique()); print('   ',' '.join(f"{c}={x:+.3f}±{e:.3f}" for c,x,e in zip(['const']+cols,b,s)))
show(['CG','core','oth'],df,'raw by class')
show(['lN','MB','CG','core','oth'],df,'richness + BGG lum')
show(['lN','lM','zc','CG','core','oth'],df,'richness + halo + z')
# inner and outer members of the hosts
df['lR']=np.log10(np.maximum(df.r,20)/150)
sat=df[df.sat==1]
for lab,s in [('inner R<200',sat[sat.r<200]),('outer R>200',sat[sat.r>=200]),('R<0.4 r200',sat[sat.x<0.4]),('R>0.4',sat[sat.x>=0.4])]:
    show(['lN','MB','CG','core','oth'],s,lab)
