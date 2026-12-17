"""Probe 38 - is the isolation effect produced by the few hosts that lie next to a massive cluster (objection raised against large-scale conformity)?"""
from base import *
from scipy.special import expit
from scipy.spatial import cKDTree
from src.cores.models import glm, robust_cov

g=pd.DataFrame([[float(v) for v in l.split()[:9]] for l in open('data/SDSS(L) group.dat') if l.split()[:1] and l.split()[0].isdigit()],columns=['gid','cen','RA','Dec','z','logMh','n','fedge','io']); g['gid']=g.gid.astype(int); g['logM']=g.logMh-np.log10(.7)   # Msun
print('groups >13.7:',(g.logM>13.7).sum(),' >14:',(g.logM>14).sum(),'z range',g.z.min(),g.z.max())
q=pd.read_pickle(W+'ext_q3.pkl'); dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); x=pd.read_pickle(W+'ext.pkl'); b=x[x.rank_M==1].set_index('host').loc[list(dat)]; u=lambda ra,de:np.column_stack([np.cos(np.radians(de))*np.cos(np.radians(ra)),np.cos(np.radians(de))*np.sin(np.radians(ra)),np.sin(np.radians(de))]); C=299792.458; near={}
for lim_ in (13.5,14.0):
    G=g[g.logM>lim_]; T=cKDTree(u(G.RA,G.Dec)); R=[]
    for h,r in b.iterrows():
        k=dat[h]['kpc']; i=T.query_ball_point(u(r.RA,r.Dec)[0] if np.ndim(r.RA) else u(np.array([r.RA]),np.array([r.Dec]))[0],2*np.sin(np.radians(min(5000/k/3600,12))/2)); o=G.iloc[i]; o=o[(o.gid!=h)&(np.abs(C*(o.z-r.z)/(1+r.z))<1500)]
        if len(o): s=np.degrees(2*np.arcsin(np.linalg.norm(u(o.RA,o.Dec)-u(np.array([r.RA]),np.array([r.Dec])),axis=1)/2))*3600*k; R.append(s.min())
        else: R.append(np.inf)
    near[lim_]=pd.Series(R,index=b.index); q[f'd{lim_}']=q.host.map(near[lim_])
RES=[]
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def ame(v,y,cols,flags):
    v=v.dropna(subset=[y]); A0=X(v,cols+flags); yy=v[y].to_numpy(float); w=np.ones(len(v)); bb=glm(A0,yy,w); V=robust_cov(A0,yy,w,bb,v.host.to_numpy(),True); o=[]
    for f in flags:
        j=1+len(cols)+flags.index(f); A=A0.copy(); A[:,j]=1; C_=A0.copy(); C_[:,j]=0; pa,pc_=expit(A@bb),expit(C_@bb); gr=((pa*(1-pa))@A-(pc_*(1-pc_))@C_)/len(v); o.append((f,round(100*float(np.mean(pa-pc_)),2),round(100*float(np.sqrt(gr@V@gr)),2)))
    RES.append(dict(y=y,n=len(v),hosts=int(v.host.nunique()),**{f:[a,e] for f,a,e in o})); return '  '.join(f'{f} {a:+5.1f}±{e:.1f}' for f,a,e in o)+f'  n={len(v)} hosts={v.host.nunique()}'
B=['mm','mm2','zz','MB','lr','lr2']; low=q[q.m0<10]; s=pd.read_pickle(W+'ext_s3.pkl'); pas=s[(s.Qc==1)&s.m0.between(9.3,11.3)]; c=np.polyfit(pas.m0,pas.M_r,1); q['Mp']=np.polyval(c,q.m0)-q.M_BGG; cp=q[q.Mp<2.8]
for lab,v in (('M<10^10',low),('passive-complete, all masses',cp)):
    print('\n'+lab,'\n   all hosts                                   ',ame(v,'Qc',B,['compact','iso']),'| MPA',ame(v,'Q',B,['compact','iso']))
    for m in (13.5,14.0):
        for d in (2000,5000): w=v[v[f'd{m}']>d]; print(f'   no group >10^{m} within {d/1000:.0f} Mpc            ',ame(w,'Qc',B,['compact','iso']),'| MPA',ame(w,'Q',B,['compact','iso']))
    w=v[v.halo<13.5]; print('   host itself below 10^13.5                   ',ame(w,'Qc',B,['compact','iso']),'| MPA',ame(w,'Q',B,['compact','iso'])); w=w[w['d13.5']>5000]; print('   both                                        ',ame(w,'Qc',B,['compact','iso']),'| MPA',ame(w,'Q',B,['compact','iso']))
lab=['all','13.5/2Mpc','13.5/5Mpc','14/2Mpc','14/5Mpc','host<13.5','both']; import json; json.dump({s_:{l:{RES[14*i+2*k+j]['y']:RES[14*i+2*k+j] for j in (0,1)} for k,l in enumerate(lab)} for i,s_ in enumerate(('M<10','complete'))},open(W+'clusters.json','w'),indent=1)
