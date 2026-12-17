"""Probe 30 - which neighbours matter for low-mass satellites: members of the host halo, or galaxies of other Lim groups?"""
from base import *
from hcg import *
from scipy.special import expit
from src.cores.models import glm, robust_cov

dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); q=pd.read_pickle(W+'ext_q2.pkl'); q['mm2']=q.mm**2; q['lr2']=np.maximum(q.lr,0)
AP=[500,1000,1500,2000,3000]; rows=[]
for h,d in dat.items():
    xy,mag,cz=d['p'],d['mag'],d['cz']; o=np.argsort(np.hypot(*xy.T)); xy,mag,cz=xy[o],mag[o],cz[o]; c,r=circles(xy[None,:4]); c,r=c[0],r[0]; rb=mag[:4].min(); vm=np.median(cz[:4])
    s=np.hypot(*(xy[4:]-c).T); k=(mag[4:]<=rb+2.7)&(np.abs(cz[4:]-vm)<=1000); nin=(k&(s<3*r)).sum()
    if len(d['ext']): e=np.hypot(*(d['ext']-c).T); ke=(d['edm']<=(rb-mag.min())+2.7)&(np.abs(d['ecz']-vm)<=1000); nex=(ke&(e<3*r)).sum(); R=np.hypot(*d['ext'].T)*d['kpc']; ka=(d['edm']<=2.7)&(np.abs(d['ecz']-cz[0])<=500); na=[(ka&(R<a)).sum() for a in AP]
    else: nex=0; na=[0]*len(AP)
    Ri=np.hypot(*xy[4:].T)*d['kpc']; ni=[(Ri<a).sum() for a in AP]; rows.append((h,nin,nex,*na,*ni,3*r*d['kpc']))
n=pd.DataFrame(rows,columns=['host','nin','nex']+[f'x{a}' for a in AP]+[f'i{a}' for a in AP]+['r3g']).set_index('host'); n.to_pickle(W+'ext_inout.pkl')
for c in n.columns: q[c]=q.host.map(n[c])
q['lin']=np.log10(1+q.nin); q['lex']=np.log10(1+q.nex); q['fin']=(q.nin>0).astype(float); q['fex']=(q.nex>0).astype(float)
for a in AP: q[f'lx{a}']=np.log10(1+q[f'x{a}']); q[f'li{a}']=np.log10(1+q[f'i{a}'])
print('hosts by type of disqualifying neighbour:',pd.crosstab(n.nin>0,n.nex>0).to_dict()); print('median 3 theta_G = %.0f kpc'%n.r3g.median())
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def ame(v,y,cols,flags):
    v=v.dropna(subset=[y]); A0=X(v,cols+flags); yy=v[y].to_numpy(float); w=np.ones(len(v)); b=glm(A0,yy,w); V=robust_cov(A0,yy,w,b,v.host.to_numpy(),True); o=[]
    for f in flags:
        j=1+len(cols)+flags.index(f); A=A0.copy(); A[:,j]=1; C_=A0.copy(); C_[:,j]=0; pa,pc_=expit(A@b),expit(C_@b); g=((pa*(1-pa))@A-(pc_*(1-pc_))@C_)/len(v); o.append(f'{f} {100*np.mean(pa-pc_):+5.1f}±{100*np.sqrt(g@V@g):.1f}')
    return '  '.join(o)+f'  n={len(v)}'
def lo(v,y,cols,show):
    v=v.dropna(subset=[y]); A=X(v,cols); yy=v[y].to_numpy(float); b=glm(A,yy,np.ones(len(v))); V=robust_cov(A,yy,np.ones(len(v)),b,v.host.to_numpy(),True); p=expit(A@b); L=2*np.sum(yy*np.log(p)+(1-yy)*np.log(1-p)); return L,'  '.join(f'{k} {b[1+cols.index(k)]:+.2f}±{np.sqrt(V[1+cols.index(k),1+cols.index(k)]):.2f}' for k in show)
B=['mm','mm2','zz','MB','lr','lr2']; B2=['mm','mm2','zz','MB','lr','lr2','lrg']
for lab,g in [('M<10^10',q[q.m0<10]),('10-10.5',q[q.m0.between(10,10.5)]),('M>10.5',q[q.m0>10.5])]:
    print('\n==',lab)
    for y in ('Qc','Q'):
        print('  ',y,'raw fractions (nin>0,nex>0):',{k:(round(100*a[y].mean(),1),int(a[y].notna().sum())) for k,a in g.groupby([g.nin>0,g.nex>0])})
        print('   ',y,'effect of at least one neighbour inside 3 theta_G: ',ame(g,y,B,['compact','fin','fex'])); print('   ',y,'   + log theta_G                               ',ame(g,y,B2,['compact','fin','fex'])); print('   ',y,'   + log N_elig                                ',ame(g,y,B+['lNN'],['compact','fin','fex']))
        print('   ',y,'log-odds per dex of (1+n): ',lo(g,y,B+['lrg','lin','lex'],['lin','lex'])[1]); L0=lo(g,y,B,['mm'])[0]
        print('   ',y,'fixed apertures, likelihood gain (external | internal):',{a:(round(lo(g,y,B+[f'lx{a}'],['mm'])[0]-L0,1),round(lo(g,y,B+[f'li{a}'],['mm'])[0]-L0,1)) for a in AP}); print('   ',y,'   jointly at 1 Mpc:',lo(g,y,B+['li1000','lx1000'],['li1000','lx1000'])[1],' ; at 3 Mpc external:',lo(g,y,B+['li1000','lx3000'],['li1000','lx3000'])[1])
low=q[q.m0<10]; print('\nhosts without any other eligible member within 3 theta_G: quenched fraction of M<10^10 satellites with and without an external neighbour')
for a,b in [(4,4),(5,6),(7,30)]: w=low[low.Nelig.between(a,b)&(low.nin==0)]; print(f'   N_elig {a}-{b}:',{bool(k):f'{100*v.Qc.mean():.0f}±{100*np.sqrt(v.Qc.mean()*(1-v.Qc.mean())/len(v)):.0f}% ({len(v)})' for k,v in w.groupby(w.nex>0)},' MPA',{bool(k):f'{100*v.Q.mean():.0f}% ({v.Q.notna().sum()})' for k,v in w.groupby(w.nex>0)})
