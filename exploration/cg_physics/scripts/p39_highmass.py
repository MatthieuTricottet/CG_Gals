"""Probe 39 - the high-mass deficit of star formation of the 75 groups is absent from the other compact groups: is it because their BGGs are fainter? Same test in two ranges of BGG luminosity."""
from base import *
from scipy.spatial import cKDTree
from src.cores.common import hmcg_members

sp=pd.read_pickle(W+'ext_spec.pkl'); x=pd.read_pickle(W+'ext.pkl'); touch=set(x.host[x.eligible&x.objid.isin(hmcg_members().objid)]); sp['lR_']=np.log10(sp.r.clip(lower=15)); po=sp[~sp.host.isin(touch)&(sp.n_like==0)]; b=[('lgm',.12),('lR_',.1),('M_BGG',.35),('zb',.007)]
def match(te,o,y,k=10,rmax=2.5,kmin=3):
    te=te.dropna(subset=[y]); o=o.dropna(subset=[y]); F=lambda v:np.column_stack([v[c]/w for c,w in b]); D,I=cKDTree(F(o)).query(F(te),k=k); ok=(D<rmax).sum(1)>=kmin; te=te[ok]; D,I=D[ok],I[ok]; yo=o[y].to_numpy(float); m=(D<rmax).astype(float); c=(m*yo[I]).sum(1)/m.sum(1); d=te[y].to_numpy(float)-c
    g=pd.DataFrame(dict(h=te.host.to_numpy(),d=d)).groupby('h').d.agg(['sum','size']); v=((g['sum']-d.mean()*g['size'])**2).sum()/len(d)**2; w=np.zeros(len(yo)); np.add.at(w,I.ravel(),(m/m.sum(1)[:,None]).ravel()/len(d)); cv=pd.Series(w*(yo-(w@yo))).groupby(o.host.to_numpy()).sum(); return d.mean(),np.sqrt(v+(cv**2).sum()),len(d),te.host.nunique()
sets={'A (the 75)':sp.set=='A paper 75','other compact groups':sp.set.isin(['B HMCG outside volume','C CG-like, not in HMCG']),'   HMCG only (B)':sp.set=='B HMCG outside volume','   CG-like only (C)':sp.set=='C CG-like, not in HMCG'}
print('M_BGG quantiles',{k:sp[i].groupby('host').M_BGG.first().quantile([.16,.5,.84]).round(2).tolist() for k,i in sets.items()})
O=[]
for mlab,mm in (('M>=10^10',lambda v:v.lgm>=10),('M<10^10',lambda v:v.lgm<10)):
    for blab,bb in (('all BGGs',lambda v:v.M_BGG<0),('M_BGG<-21.81',lambda v:v.M_BGG<-21.81),('M_BGG>-21.81',lambda v:v.M_BGG>=-21.81)):
        for k,i in sets.items():
            t=sp[i&mm(sp)&bb(sp)]
            if len(t)<15: continue
            r={y:match(t,po[mm(po)],y) for y in ('Q','ha','mpa')}; O.append(dict(mass=mlab,bgg=blab,set=k.strip(),n=r['Q'][2],hosts=r['Q'][3],**{y:[round((100 if y!='mpa' else 1)*r[y][0],3),round((100 if y!='mpa' else 1)*r[y][1],3)] for y in r})); print(f"{mlab:9s} {blab:13s} {k:22s} n={r['Q'][2]:3d} hosts {r['Q'][3]:2d}  Q {100*r['Q'][0]:+6.1f}±{100*r['Q'][1]:.1f}  Ha {100*r['ha'][0]:+6.1f}±{100*r['ha'][1]:.1f}  sSFR {r['mpa'][0]:+.2f}±{r['mpa'][1]:.2f}")
import json; json.dump(O,open(W+'highmass.json','w'),indent=1)
a=[o for o in O if o['mass']=='M>=10^10' and o['bgg']=='all BGGs']; A_,B_=a[0],a[1]
for y in ('Q','ha','mpa'): d=A_[y][0]-B_[y][0]; e=np.hypot(A_[y][1],B_[y][1]); w=1/A_[y][1]**2,1/B_[y][1]**2; print(f'{y}: difference between the 75 and the others {d:+.2f}±{e:.2f} ({d/e:+.1f} sigma); weighted mean {(A_[y][0]*w[0]+B_[y][0]*w[1])/sum(w):+.2f}±{sum(w)**-.5:.2f}')
