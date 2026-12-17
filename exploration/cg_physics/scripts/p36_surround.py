"""Probe 36 - scrutiny of probe 35(b): are the galaxies around isolated cores really less often red? Background placebo, compact and loose hosts apart, richness, full neighbourhood."""
from base import *
from scipy.special import expit
from src.cores import hickson as H
from src.cores.models import glm, robust_cov

q=pd.read_pickle(W+'ext_q3.pkl'); x=pd.read_pickle(W+'ext.pkl'); bgg=x[x.rank_M==1].set_index('host'); h=q.groupby('host')[['compact','iso','Nelig','zb','M_BGG','nin','nex','q_rg','r200']].first(); h['zz']=(h.zb-.045)/.02; h['MB']=h.M_BGG+22.25; h['lN']=np.log10(h.Nelig/6)
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def ame(v,y,cols,flags):
    v=v.dropna(subset=[y]); A0=X(v,cols+flags); yy=v[y].to_numpy(float); w=np.ones(len(v)); b=glm(A0,yy,w); V=robust_cov(A0,yy,w,b,v.host.to_numpy(),True); o={'n':len(v)}
    for f in flags:
        j=1+len(cols)+flags.index(f); A=A0.copy(); A[:,j]=1; C_=A0.copy(); C_[:,j]=0; pa,pc_=expit(A@b),expit(C_@b); g=((pa*(1-pa))@A-(pc_*(1-pc_))@C_)/len(v); o[f]=(round(100*np.mean(pa-pc_),1),round(100*np.sqrt(g@V@g),1))
    return o
S=lambda o:'  '.join(f'{k} {v[0]:+5.1f}±{v[1]:.1f}' for k,v in o.items() if k!='n')+f"  n={o['n']}"
lim=H.lim_catalogue(); L=pd.read_csv('data/SDSS(L) galaxy.dat',sep=r'\s+',comment='#',header=None,usecols=[1,13,14],names=['objid','limM','gr'],dtype={1:'int64'}).drop_duplicates('objid').set_index('objid'); tree=H._lim_tree(); nm=lim.groupby('limgroup').objid.transform('size').to_numpy(); C=299792.458; dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); F,B=[],[]
for hh,d in dat.items():
    b=bgg.loc[hh]; idx=np.array(tree.query_ball_point(H._unit(b.RA,b.Dec),2*np.sin(np.deg2rad(min(5000/d['kpc']/3600,12))/2))); o=lim.iloc[idx]; R=np.hypot(*H.tangent(o.RA,o.Dec,b.RA,b.Dec).T)*d['kpc']; lb=float(np.log10(b.Lum)-0.32); dm=-2.5*(o.logL.to_numpy()-lb)+5*np.log10(o.z.to_numpy()/b.z); dv=np.abs(C*(o.z.to_numpy()-b.z)/(1+b.z)); base=(o.limgroup.to_numpy()!=hh)&(dm<=3)&(R<5000)
    for k,T in ((base&(dv<500),F),(base&(dv>3000)&(dv<6000),B)): T.append(pd.DataFrame(dict(host=hh,objid=o.objid.to_numpy()[k],R=R[k],ng=nm[idx][k],zg=o.z.to_numpy()[k])))
def prep(T):
    e=pd.concat(T); e['m0']=e.objid.map(L.limM)-.084; e['gr']=e.objid.map(L.gr); e=e[e.gr.between(0,1.4)&e.m0.between(8.5,12)].copy(); e['red']=(e.gr>.76+.15*(e.m0+.084-10)).astype(float)
    for c in h.columns: e[c]=e.host.map(h[c])
    e['mm']=e.m0-9.8; e['mm2']=e.mm**2; e['lRR']=np.log10(e.R.clip(lower=100)/2000); e['zg_']=(e.zg-.045)/.02; return e[e.m0<10]
f,b=prep(F),prep(B); BB=['mm','mm2','zz','MB','lRR']; Bb=['mm','mm2','zz','zg_','MB','lRR']; R={}
for a,c in [(1000,2000),(2000,3000),(1000,3000),(3000,5000)]:
    v=f[f.R.between(a,c)]; w=b[b.R.between(a,c)]; t=v[v.ng==1]; R[f'{a}-{c}']=dict(all=ame(v,'red',BB,['compact','iso']),rich=ame(v,'red',BB+['lN'],['compact','iso']),lone=ame(t,'red',BB,['compact','iso']),placebo=ame(w,'red',Bb,['compact','iso']),compact_only=ame(v[v.compact==1],'red',BB,['iso']),loose_only=ame(v[v.compact==0],'red',BB,['iso']))
    print(f'\n{a}-{c} kpc'); [print(f'   {k:13s}',S(o)) for k,o in R[f'{a}-{c}'].items()]
v=f[f.R.between(1000,3000)]; R['raw']={k:[round(100*g.red.mean(),1),len(g)] for k,g in (('iso',v[v.iso==1]),('non_iso',v[v.iso==0]))}; print('\nraw 1-3 Mpc',R['raw'])
big=v[v.q_rg*3<1000]; print('hosts with 3 theta_G < 1 Mpc only',S(ame(big,'red',BB,['compact','iso']))); R['small_circle']=ame(big,'red',BB,['compact','iso'])
# number of neighbours, 1-3 Mpc, at fixed M_BGG and z, concordant and background
for lab,T in (('concordant',f),('background',b)):
    for a,c in [(1000,3000),(3000,5000)]:
        n=T[T.R.between(a,c)].groupby('host').size().reindex(h.index).fillna(0); A=X(h.assign(MB2=h.MB**2,z2=h.zz**2),['MB','MB2','zz','z2','compact','iso']); y=n.to_numpy(float); beta=np.zeros(A.shape[1]); beta[0]=np.log(y.mean()+1e-9)
        for _ in range(50): mu=np.exp(A@beta); beta=beta+np.linalg.solve((A*mu[:,None]).T@A,A.T@(y-mu))
        mu=np.exp(A@beta); I=np.linalg.inv((A*mu[:,None]).T@A); V=I@((A*((y-mu)**2)[:,None]).T@A)@I; se=np.sqrt(np.diag(V)); print(f'number of low-mass neighbours {lab} {a}-{c} kpc: isolated hosts x{np.exp(beta[-1]):.2f} ({beta[-1]:+.3f}±{se[-1]:.3f} in ln), compact x{np.exp(beta[-2]):.2f} ({beta[-2]:+.3f}±{se[-2]:.3f})'); R[f'count_{lab}_{a}-{c}']=dict(iso=[round(float(np.exp(beta[-1])),3),round(float(se[-1]),3)],compact=[round(float(np.exp(beta[-2])),3),round(float(se[-2]),3)])
# does the emptiness of the surroundings account for the effect on the satellites?
n13=f[f.R.between(1000,3000)].groupby('host').size().reindex(h.index).fillna(0); low=q[q.m0<10].copy(); low['mm2']=low.mm**2; low['lr2']=np.maximum(low.lr,0); low['l13']=np.log10(1+low.host.map(n13)); B0=['mm','mm2','zz','MB','lr','lr2']; print('\nsatellites M<10^10: isolation',S(ame(low,'Qc',B0,['compact','iso'])),'| + neighbours at 1-3 Mpc',S(ame(low,'Qc',B0+['l13'],['compact','iso'])),'| + neighbours and richness',S(ame(low,'Qc',B0+['l13','lNN'],['compact','iso'])))
R['sat']=dict(base=ame(low,'Qc',B0,['compact','iso']),n13=ame(low,'Qc',B0+['l13'],['compact','iso']),n13rich=ame(low,'Qc',B0+['l13','lNN'],['compact','iso'])); json_=__import__('json'); json_.dump(R,open(W+'surround.json','w'),indent=1,default=float)
