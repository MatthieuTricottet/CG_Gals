"""Probe 6 - triggered or merely un-quenched?  Offsets from the star-forming main sequence
of field centrals, and recent-burst/truncation indicators (HdA at fixed Dn4000)."""
from base import *
from src.cores import hickson as H
d=load(); pc=d['pc']; cg=d['cg']; co=d['cores']; h=pd.read_pickle('host.pkl')
# field centrals: Lim groups with one member, same redshift range and SDSS reference sample
ref=pd.read_pickle(REPO/'data/processed_sample.pkl')['SDSS_withAGN'].drop_duplicates('objid')
lim=H.lim_catalogue(); n=lim.groupby('limgroup').objid.transform('size'); lim=lim.assign(nm=n)
ref=ref.merge(lim[['objid','limgroup','nm','logL']],on='objid',how='left')
print(ref.columns.tolist()); print(len(ref),'with Lim id',ref.nm.notna().sum(),'field N=1',(ref.nm==1).sum())
f=ref[(ref.nm==1)].copy()
from src.cores.common import _ssfr_boundary
lim_=_ssfr_boundary(); f['Q']=np.where(f.sSFR.between(-25,-5)&f.lgm.between(5,14),(f.sSFR<=lim_(f.lgm)).astype(float),np.nan)
sf=f[(f.Q==0)&f.lgm.between(9,11.3)]
bins=np.arange(9,11.4,.2); c=.5*(bins[1:]+bins[:-1]); med=[sf[sf.lgm.between(a,b)].sSFR.median() for a,b in zip(bins[:-1],bins[1:])]; sd=[sf[sf.lgm.between(a,b)].sSFR.std() for a,b in zip(bins[:-1],bins[1:])]
print('MS field',np.round(med,2),'scatter',np.round(sd,2))
ms=lambda m: np.interp(m,c,med)
f.to_pickle('field.pkl')
rows=[]
for nm,df in [('CG',cg),('cores',co),('ordinary sats R<200',d['pool'][(d['pool'].r>0)&(d['pool'].r<200)]),('ordinary sats R>300',d['pool'][(d['pool'].r>300)])]:
    s=df[(df.rank_M>1)&df.Q.notna()].copy(); s['dms']=s.lssfr-ms(s.mass)
    for lab,q in [('M<10',s[s.mass<10]),('M>=10',s[s.mass>=10])]:
        a=q[q.Q==0].dms; print(f"{nm:22s}{lab:6s} n={len(q):4d} nSF={len(a):4d} dMS median {a.median():+.3f} mean {a.mean():+.3f} +- {a.std()/np.sqrt(max(len(a),1)):.3f} frac dMS>0.3 {np.mean(a>0.3):.2f} frac dMS<-0.3 {np.mean(a<-0.3):.2f}  fQ={q.Q.mean():.2f}")
