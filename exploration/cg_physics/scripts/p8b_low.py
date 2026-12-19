"""Low-mass satellites: where does the deficit of quenched galaxies come from?"""
from base import *
from scipy.stats import fisher_exact
from src.cores import hickson as H, selection as S
d=load(); pc=d['pc']; h=pd.read_pickle('host.pkl'); fr=pd.read_pickle('fieldref.pkl').set_index('objid')
s=pc[pc.eligible&(pc.rank_M>1)&pc.mass.notna()&pc.Q.notna()].copy(); s['fq']=s.objid.map(fr.fq)
s['inp']=s.host.isin(d['pool'].host); s['incg']=s.objid.isin(d['cg'].objid)
low=s[s.mass<10]
def cnt(q): return f"{int(q.Q.sum()):3d}/{len(q):3d}={q.Q.mean() if len(q) else np.nan:.2f}"
print('low-mass satellites, ordinary hosts, by richness and radius')
for lo,hi in [(4,5),(6,7),(8,12),(13,200)]:
    q=low[low.inp&low.Nelig.between(lo,hi)]
    print(f"  Nelig {lo}-{hi}:",' | '.join(f"R {a}-{b}: {cnt(q[q.r.between(a,b)])}" for a,b in [(0,75),(75,150),(150,250),(250,400),(400,3000)]))
c=low[low.incg]
print('CG low-mass by richness:',' | '.join(f"N {a}-{b}: {cnt(c[c.Nelig.between(a,b)])}" for a,b in [(4,5),(6,7),(8,12),(13,200)]))
print('CG low-mass by radius:',' | '.join(f"R {a}-{b}: {cnt(c[c.r.between(a,b)])}" for a,b in [(0,75),(75,150),(150,250),(250,400)]))
iso=d['cg_iso'].objid; print('whole CG',cnt(c[c.objid.isin(iso)]),'embedded',cnt(c[~c.objid.isin(iso)]))
# isolated configurations of ordinary hosts (HMCG isolation), N<=6 under caps
cap=d['capped'][d['capped'].n<=6]; parts=[]
for k in (4,5,6):
    parts.append(H.measure(S.members_of(d['pool'],cap[cap.n==k]),pc))
fl=pd.concat(parts)[['host','n','isolated','hmcg_like','ratio_tol','mu']]
q=cap.merge(fl,on=['host','n']); q.to_pickle('capflags.pkl')
isoc=q[q.isolated].sort_values('n',ascending=False).drop_duplicates('host'); noc=q[~q.host.isin(isoc.host)].sort_values('n',ascending=False).drop_duplicates('host')
a=S.members_of(d['pool'],isoc[['host','n']]); b=S.members_of(d['pool'],noc[['host','n']])
for nm,x in [('isolated ordinary cores',a),('non-isolated ordinary cores',b)]:
    x=x[(x.sat==1)&x.Q.notna()&x.mass.notna()]
    print(nm,'hosts',x.host.nunique(),'low-mass',cnt(x[x.mass<10]),' 10-10.5',cnt(x[x.mass.between(10,10.5)]),' >10.5',cnt(x[x.mass>=10.5]), ' E: low',round(x[x.mass<10].E.mean(),2),'high',round(x[x.mass>=10].E.mean(),2))
x=c; print('CG 10-10.5',cnt(s[s.incg&s.mass.between(10,10.5)]),'>10.5',cnt(s[s.incg&(s.mass>=10.5)]),'E low',s[s.incg&(s.mass<10)].E.mean(),'high',s[s.incg&(s.mass>=10)].E.mean())
# phase space of low-mass satellites
C=299792.458
for nm,df in [('CG',d['cg']),('cores',d['cores'])]:
    g=df.groupby('unit'); df=df.copy(); df['zb']=g.z.transform('first'); df['dv']=np.abs(C*(df.z-df.zb)/(1+df.zb)); q=df[(df.sat==1)&df.mass.notna()&df.Q.notna()]
    for lab,k in [('low',q[q.mass<10]),('high',q[q.mass>=10])]:
        print(nm,lab,'n',len(k),'median R',round(k.R.median()),'|dv| med',round(k.dv.median()),'|dv|/v200',round((k.dv/np.sqrt(4.30091e-6*10**k.halo/k.r200)).median(),2),'R/r200',round((k.R/k.r200).median(),3),' SF: |dv|',round(k[k.Q==0].dv.median()),'Q:',round(k[k.Q==1].dv.median()))
