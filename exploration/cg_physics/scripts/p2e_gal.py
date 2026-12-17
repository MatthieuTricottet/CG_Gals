"""Galaxy-level view of the orbit model: elapsed time, exposure, turnover, 3D depth; CGs vs size-matched cores."""
from base import *

t,res=pickle.load(open(W+'orbit.pkl','rb')); dt=t[1]-t[0]; nt=len(t); dat=pickle.load(open('hostdat.pkl','rb'))
rng=np.random.default_rng(4)
# counts scatter of model
F=np.array([[ (o['n']>0) for o in res[h]] for h in dat]); snap=F[:,:,::25].sum(0).ravel(); print('model count per synthetic sky: mean %.1f sd %.1f ; P(>=112) %.3f'%(snap.mean(),snap.std(),(snap>=112).mean()))
def extent3(x,y,z):
    P=np.stack([x,y,z],-1); i,j=np.triu_indices(len(x),1); return np.sqrt(((P[i]-P[j])**2).sum(1)).max()
rec=[]; hist=[]
k0=int(4/dt)
for h in dat:
    for o in res[h]:
        n=o['n']; n0=o['n0']; R=o['R']; r3=o['r3']; z=o['z']; order=np.argsort(R,1); rank=np.argsort(order,1)      # rank 0 = closest satellite
        inn=(rank<(n[:,None]-1))&(n[:,None]>0); in0=(rank<(n0[:,None]-1))&(n0[:,None]>0)
        cin=np.cumsum(inn,0); cdeep=np.cumsum(r3<200,0); cin0=np.cumsum(in0,0)
        for ti in range(k0,nt,50):
            f,f0=n[ti]>0,n0[ti]>0
            if not f0: continue
            sel=inn[ti] if f else in0[ti]; m=np.flatnonzero(sel); nn=len(m)+1; rad=o['rad'][ti] if f else o['rad0'][ti]
            # elapsed time since onset
            s=ti
            if f:
                while s>0 and n[s-1]>0: s-=1
            else:
                while s>0 and n0[s-1]>0: s-=1
            xy=o['xy'][ti,m]; zz=z[ti,m]; three=np.sort(r3[ti,m]); ext=extent3(np.r_[0,xy[:,0]],np.r_[0,xy[:,1]],np.r_[0,zz]); sperp=extent3(np.r_[0,xy[:,0]],np.r_[0,xy[:,1]],np.zeros(nn)); spar=np.ptp(np.r_[0,zz])
            rec.append((h,f,nn,rad,(ti-s)*dt,ext,sperp,spar,len(dat[h]['mag'])))
            for g in m:
                hist.append((h,f,nn,rad,R[ti,g],r3[ti,g],abs(z[ti,g]),
                    *[ (cin[ti,g]-cin[ti-int(X/dt),g])/int(X/dt) for X in (.5,1,2,4)],
                    *[ (cdeep[ti,g]-cdeep[ti-int(X/dt),g])/int(X/dt) for X in (.5,1,2,4)],
                    inn[ti-int(1/dt),g],inn[ti-int(2/dt),g],in0[ti-int(1/dt),g],in0[ti-int(2/dt),g],len(dat[h]['mag'])))
A=pd.DataFrame(rec,columns=['host','cg','n','rad','elapsed','ext3','sperp','spar','N']); G=pd.DataFrame(hist,columns=['host','cg','n','rad','R','r3','z','in05','in1','in2','in4','d05','d1','d2','d4','was1','was2','was1c','was2c','N'])
A.to_pickle(W+'orb_conf.pkl'); G.to_pickle(W+'orb_gal.pkl')
c=A[A.cg]; print('CG configurations',len(c),'radius median',c.rad.median().round(0),'kpc'); print('elapsed since onset: quartiles',c.elapsed.quantile([.16,.25,.5,.75,.84]).round(2).tolist(),' frac>1 Gyr',(c.elapsed>1).mean().round(3),' >2 Gyr',(c.elapsed>2).mean().round(3))
print('3D: median max separation',c.ext3.median().round(0),' projected',c.sperp.median().round(0),'; frac with 3D extent < 2x projected',(c.ext3<2*c.sperp).mean().round(3),'; <300 kpc',(c.ext3<300).mean().round(3),' <143 kpc(100/h)',(c.ext3<143).mean().round(3))
dgm=(c.ext3<143)|((c.ext3<286)&(c.spar/c.sperp<2)); print('DG&M10-like physically dense fraction (all members)',dgm.mean().round(3),'; chance alignment within the group (spar>2 sperp)',(c.spar>2*c.sperp).mean().round(3))
for lab,g in [('CG sats',G[G.cg]),('non-isolated compact sats',G[~G.cg])]:
    print(lab,len(g),'R med',g.R.median().round(0),'r3D med',g.r3.median().round(0),' frac r3D<200',(g.r3<200).mean().round(3),'; r3D>2R',(g.r3>2*g.R).mean().round(3),'; frac r3D>400',(g.r3>400).mean().round(3))
    print('   mean fraction of last 0.5/1/2/4 Gyr spent inside a CG:',g[['in05','in1','in2','in4']].mean().round(3).tolist(),' inside r3D<200 kpc:',g[['d05','d1','d2','d4']].mean().round(3).tolist())
    print('   same galaxy in a CG 1 Gyr ago',g.was1.mean().round(3),' 2 Gyr ago',g.was2.mean().round(3),' ; in a compact core (isolation ignored) 1/2 Gyr ago',g.was1c.mean().round(3),g.was2c.mean().round(3))
