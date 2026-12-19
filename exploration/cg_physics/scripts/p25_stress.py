"""Probe 25 - stress tests of 'isolation, not compactness' for low-mass satellites."""
from base import *
sys.path.insert(0,str(HERE))
from scipy.special import expit
from src.cores.models import glm, robust_cov
from src.cores.common import hmcg_members

q=pd.read_pickle(W+'ext_q.pkl'); q['mm2']=q.mm**2; q['lr2']=np.maximum(q.lr,0); dat=pickle.load(open(W+'ext_hostdat.pkl','rb')); d=load()
RR={h:np.sort(np.hypot(*v['p'].T)[1:]*v['kpc']) for h,v in dat.items()}
q['nout1000']=[(RR[h][3:]<1000).sum() for h in q.host]; q['nout500']=[(RR[h][3:]<500).sum() for h in q.host]; q['lo1']=np.log10(1+q.nout1000); q['lo5']=np.log10(1+q.nout500); q['rg_small']=(q.q_rg<150).astype(float)
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def ame(v,y,cols,flags,w=None):
    v=v.dropna(subset=[y]); Z=X(v,cols+flags); yy=v[y].to_numpy(float); w=np.ones(len(v)) if w is None else w(v); b=glm(Z,yy,w); V=robust_cov(Z,yy,w,b,v.host.to_numpy(),True); out=[]
    for f in flags:
        j=1+len(cols)+flags.index(f); A=Z.copy(); A[:,j]=1; C_=Z.copy(); C_[:,j]=0; pa,pc_=expit(A@b),expit(C_@b); dd=100*np.average(pa-pc_,weights=w); g=100*((w*pa*(1-pa))@A-(w*pc_*(1-pc_))@C_)/w.sum(); out.append(f'{f} {dd:+5.1f}±{np.sqrt(g@V@g):.1f}')
    return '  '.join(out)+f'  n={len(v)}'
B=['mm','mm2','zz','MB','lr','lr2']; low=q[q.m0<10]
print('baseline (colour / MPA)'); print('  ',ame(low,'Qc',B,['compact','iso']),' | ',ame(low,'Q',B,['compact','iso']))
for nm,r in [('2 theta_G',2.),('3 theta_G',3.),('4 theta_G',4.),('5 theta_G',5.)]: low['isoX']=(low.q_near>=r).astype(float); print(f'   isolation at {nm}:',ame(low,'Qc',B,['compact','isoX']),' | ',ame(low,'Q',B,['compact','isoX']),' share isolated %.2f'%low.isoX.mean())
print('   compact = radius < 150 kpc      ',ame(low,'Qc',B,['rg_small','iso']),' | ',ame(low,'Q',B,['rg_small','iso']))
print('   equal weight per host           ',ame(low,'Qc',B,['compact','iso'],lambda v:1/v.groupby('host').host.transform('size').to_numpy()))
h764=set(d['pc'].host); print('   764 hosts of the paper          ',ame(low[low.host.isin(h764)],'Qc',B,['compact','iso']),' | ',ame(low[low.host.isin(h764)],'Q',B,['compact','iso'])); print('   other hosts only                ',ame(low[~low.host.isin(h764)],'Qc',B,['compact','iso']),' | ',ame(low[~low.host.isin(h764)],'Q',B,['compact','iso']))
for lab,v in [('N_elig=4',low[low.Nelig==4]),('N_elig 5-8',low[low.Nelig.between(5,8)]),('N_elig>8',low[low.Nelig>8]),('R<150 kpc',low[low.r<150]),('R 150-400',low[low.r.between(150,400)]),('z<0.03',low[low.zb<.03]),('z 0.03-0.0452',low[low.zb.between(.03,.0452)]),('z>0.0452',low[low.zb>.0452])]:
    try: print(f'   {lab:32s}',ame(v,'Qc',B,['compact','iso']))
    except Exception as ex: print('   ',lab,'failed',ex)
print('   with satellite colours of BGG    ',ame(low,'Qc',B+['grB'],['compact','iso']))
print('mass thresholds'); 
for a,b in [(9,9.5),(9.5,9.75),(9.75,10),(10,10.25),(10.25,10.5),(10.5,10.75),(10.75,11.2)]: v=q[q.m0.between(a,b)]; print(f'   {a}-{b}: ',ame(v,'Qc',['mm','zz','MB','lr','lr2'],['compact','iso']))
print('outer galaxies within 1 Mpc replace isolation'); print('   ',ame(low,'Qc',B+['lo1'],['compact','iso'])); print('   ',ame(low,'Q',B+['lo1'],['compact','iso'])); print('    +lo5',ame(low,'Qc',B+['lo5'],['compact','iso'])); 
print('raw quenched fraction (colour) versus outer galaxies within 1 Mpc, compact / non compact, M<10, R<300')
for a,b in [(0,0),(1,1),(2,3),(4,7),(8,200)]:
    w=low[low.nout1000.between(a,b)&(low.r<300)]; c_=w[w.compact==1].Qc; n_=w[w.compact==0].Qc; f=lambda s:f'{100*s.mean():.0f}±{100*np.sqrt(s.mean()*(1-s.mean())/max(len(s),1)):.0f}% ({len(s)})'; print(f'   {a}-{b}: compact {f(c_)}   loose {f(n_)}')
print('interloper test: |dv|/sigma_host of low-mass satellites by cell'); z=dict(zip(*[pd.read_pickle(W+"ext.pkl").pipe(lambda x:x[x.rank_M==1]).set_index("host").z.index,pd.read_pickle(W+"ext.pkl").pipe(lambda x:x[x.rank_M==1]).set_index("host").z])); low['dv']=299792.458*(low.z-low.host.map(z)).abs()/(1+low.zb); print(low.groupby(['compact','iso']).dv.describe()[['count','50%','75%']].round(0)); v200=np.sqrt(4.30091e-6*10**low.halo/low.r200); low['u']=low.dv/v200; low['slow']=(low.u<.8).astype(float); print('   dv<0.8 v200 only:',ame(low[low.slow==1],'Qc',B,['compact','iso']))
q.to_pickle(W+'ext_q2.pkl')
