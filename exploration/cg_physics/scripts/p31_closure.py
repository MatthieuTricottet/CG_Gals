"""Probe 31 - scrutiny of the isolation effect: background placebo, passive-complete subset, closure of the compact-group deficit on neighbour counts, scale."""
from base import *
from hcg import *
from scipy.spatial import cKDTree
from scipy.special import expit
from src.cores import hickson as H
from src.cores.common import COSMO
from src.cores.models import glm, robust_cov

dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); q=pd.read_pickle(W+'ext_q2.pkl'); q['mm2']=q.mm**2; q['lr2']=np.maximum(q.lr,0); n=pd.read_pickle(W+'ext_inout.pkl'); x=pd.read_pickle(W+'ext.pkl'); bgg=x[x.rank_M==1].set_index('host')
# placebo: galaxies of the Lim catalogue in the same angular region and magnitude range, displaced by 3000-6000 km/s
lim=H.lim_catalogue(); tree=H._lim_tree(); logl=lim.set_index('objid').logL; rows=[]
for h,d in dat.items():
    b=bgg.loc[h]; xy,mag,cz=d['p'],d['mag'],d['cz']; o=np.argsort(np.hypot(*xy.T)); xy,mag,cz=xy[o],mag[o],cz[o]; c,r=circles(xy[None,:4]); c,r=c[0],r[0]; rb=mag[:4].min(); vm=np.median(cz[:4])
    idx=tree.query_ball_point(H._unit(b.RA,b.Dec),2*np.sin(np.deg2rad(min(3000/d['kpc']/3600,8))/2)); o=lim.iloc[idx]; o=o[o.limgroup!=h]; dv=C*o.z.to_numpy()-vm; k=(np.abs(dv)>3000)&(np.abs(dv)<6000); o=o[k]
    if len(o)==0: rows.append((h,0,0)); continue
    # apparent magnitude difference with respect to the BGG from luminosities and redshifts
    lb=float(logl.get(b.objid,np.log10(b.Lum)-0.32)); dm=-2.5*(o.logL.to_numpy()-lb)+5*np.log10(o.z.to_numpy()/b.z); e=np.hypot(*(H.tangent(o.RA,o.Dec,b.RA,b.Dec)-c).T); f=dm<=(rb-mag.min())+2.7; rows.append((h,int((f&(e<3*r)).sum()),int((f&(e*d['kpc']<1000)).sum())))
pl=pd.DataFrame(rows,columns=['host','pl3','pl1000']).set_index('host'); pl.to_pickle(W+'ext_placebo.pkl')
for c in n.columns: q[c]=q.host.map(n[c])
q['pl']=q.host.map(pl.pl3); q['lpl']=np.log10(1+q.pl); q['fpl']=(q.pl>0).astype(float); q['lin']=np.log10(1+q.nin); q['lex']=np.log10(1+q.nex); q['ltot']=np.log10(1+q.nin+q.nex)
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def lo(v,y,cols,show):
    v=v.dropna(subset=[y]); A=X(v,cols); yy=v[y].to_numpy(float); b=glm(A,yy,np.ones(len(v))); V=robust_cov(A,yy,np.ones(len(v)),b,v.host.to_numpy(),True); p=expit(A@b); L=2*np.sum(yy*np.log(p)+(1-yy)*np.log(1-p)); return L,'  '.join(f'{k} {b[1+cols.index(k)]:+.2f}±{np.sqrt(V[1+cols.index(k),1+cols.index(k)]):.2f}' for k in show)+f' n={len(v)}'
def ame(v,y,cols,flags):
    v=v.dropna(subset=[y]); A0=X(v,cols+flags); yy=v[y].to_numpy(float); w=np.ones(len(v)); b=glm(A0,yy,w); V=robust_cov(A0,yy,w,b,v.host.to_numpy(),True); o=[]
    for f in flags:
        j=1+len(cols)+flags.index(f); A=A0.copy(); A[:,j]=1; C_=A0.copy(); C_[:,j]=0; pa,pc_=expit(A@b),expit(C_@b); g=((pa*(1-pa))@A-(pc_*(1-pc_))@C_)/len(v); o.append(f'{f} {100*np.mean(pa-pc_):+5.1f}±{100*np.sqrt(g@V@g):.1f}')
    return '  '.join(o)+f'  n={len(v)}'
B=['mm','mm2','zz','MB','lr','lr2']; low=q[q.m0<10]
print('placebo hosts with >=1 background neighbour: %.2f'%(pl.pl3>0).mean())
for y in ('Qc','Q'): print(f'  {y}: concordant and background neighbours together (log-odds per dex):',lo(low,y,B+['lrg','lin','lex','lpl'],['lin','lex','lpl'])[1],' | flags:',ame(low,y,B,['compact','iso','fpl']))
# passive-complete subset: luminosity of a passive galaxy at each stellar mass
s=pd.read_pickle(W+'ext_s3.pkl'); pas=s[(s.Qc==1)&s.m0.between(9.3,11.3)]; c=np.polyfit(pas.m0,pas.M_r,1); sc=(pas.M_r-np.polyval(c,pas.m0)).std(); q['Mpass']=np.polyval(c,q.m0); q['Mpass_rel']=q.Mpass-q.M_BGG; print(f'\npassive sequence M_r = {c[0]:.2f} (log M*) {c[1]:+.2f}, scatter {sc:.2f} mag')
for cut in (3.0,2.8,2.6):
    for lab,g in [('M<10',q[(q.m0<10)]),('10-10.5',q[q.m0.between(10,10.5)])]:
        w=g[g.Mpass_rel<cut]; print(f'  {lab}: passive galaxies of this mass brighter than M_BGG+{cut}: n={len(w)}',ame(w,'Qc',B,['compact','iso']),'|',ame(w,'Q',B,['compact','iso']))
# scale with all neighbours (host members + other groups) and compact versus loose
for a in (500,1000,1500,2000,3000): q[f't{a}']=np.log10(1+q[f'i{a}']+q[f'x{a}'])
low=q[q.m0<10]; L0=lo(low,'Qc',B,['mm'])[0]; L1=lo(low,'Q',B,['mm'])[0]; print('\nlikelihood gain, all concordant neighbours:',{a:(round(lo(low,'Qc',B+[f't{a}'],['mm'])[0]-L0,1),round(lo(low,'Q',B+[f't{a}'],['mm'])[0]-L1,1)) for a in (500,1000,1500,2000,3000)},' inside 3 theta_G (with size):',round(lo(low,'Qc',B+['lrg','ltot'],['mm'])[0]-L0,1),round(lo(low,'Q',B+['lrg','ltot'],['mm'])[0]-L1,1))
for a in (500,1000): print(f'  flags with all neighbours within {a} kpc controlled:',ame(low,'Qc',B+[f't{a}'],['compact','iso']),'|',ame(low,'Q',B+[f't{a}'],['compact','iso']))
low=low.assign(nt=low.i1000+low.x1000); print('\nraw quenched fraction versus all neighbours within 1 Mpc (R<300 kpc, M<10^10)')
for a,b in [(0,0),(1,1),(2,3),(4,6),(7,12),(13,200)]:
    w=low[low.nt.between(a,b)&(low.r<300)]; g=lambda v,y:f'{100*v[y].mean():.0f}±{100*np.sqrt(v[y].mean()*(1-v[y].mean())/max(v[y].notna().sum(),1)):.0f} ({v[y].notna().sum()})'; print(f'   {a}-{b}: compact {g(w[w.compact==1],"Qc")} loose {g(w[w.compact==0],"Qc")} | MPA compact {g(w[w.compact==1],"Q")} loose {g(w[w.compact==0],"Q")}')
# closure: compact-group satellites matched to ordinary satellites, adding the neighbour counts (host + outside) to the matching
s['cgl']=(s.set!='')|((s.rkR<=s.h_n-1)&(s.h_n>0)); RR={h:np.hypot(*d['p'].T)[1:]*d['kpc'] for h,d in dat.items()}
for a in (500,1000): s[f'it{a}']=[max((RR[h]<a).sum()-(r<a),0) if h in RR else np.nan for h,r in zip(s.host,s.r)]; s[f'tt{a}']=np.log10(1+s[f'it{a}']+s.host.map(n[f'x{a}']))
s=s.dropna(subset=['tt500']); s['lN_']=np.log10(s.Nelig); s['hz']=s.host.map(bgg.z)
def match(te,y,feats,o,k=10,rmax=2.5,kmin=3):
    te=te.dropna(subset=[y]); o=o.dropna(subset=[y]); F=lambda v:np.column_stack([v[c]/w for c,w in feats]); T=cKDTree(F(o)); D,I=T.query(F(te),k=k); ok=(D<rmax).sum(1)>=kmin; te=te[ok]; D,I=D[ok],I[ok]; yo=o[y].to_numpy(float); m=np.where(D<rmax,1.,0.); d=te[y].to_numpy(float)-(m*yo[np.minimum(I,len(yo)-1)]).sum(1)/m.sum(1); g=pd.DataFrame(dict(h=te.host.to_numpy(),d=d)).groupby('h').d.agg(['sum','size']); v=((g['sum']-d.mean()*g['size'])**2).sum()/len(d)**2
    # reuse of controls: add the variance of the weighted control mean by host
    W_=np.zeros(len(yo)); 
    for i in range(len(d)): j=I[i][D[i]<rmax]; W_[j]+=1/len(j)
    W_/=len(d); r=yo-np.average(yo,weights=np.maximum(W_,1e-12)); cv=pd.Series(W_*r).groupby(o.host.to_numpy()).sum(); return 100*d.mean(),100*np.sqrt(v+(cv**2).sum()),len(d)
s['lR_']=np.log10(s.r.clip(lower=15)); o=s[(~s.cgl)&(s.h_n==0)]; te=s[s.cgl&(s.m0<10)]; o=o[o.m0<10.3]; b=[('m0',.12),('lR_',.1),('M_BGG',.35),('zb',.007)]
for nm,f in [('mass, R, M_BGG, z',b),('+ N_elig',b+[('lN_',.1)]),('+ all neighbours <500 kpc',b+[('tt500',.12)]),('+ all neighbours <1 Mpc',b+[('tt1000',.12)]),('+ both',b+[('tt500',.15),('tt1000',.15)])]: print(f'   closure {nm:28s} colour {"%+.1f±%.1f (n=%d)"%match(te,"Qc",f,o)}   MPA {"%+.1f±%.1f (n=%d)"%match(te,"Q",f,o)}')
q.to_pickle(W+'ext_q3.pkl')
