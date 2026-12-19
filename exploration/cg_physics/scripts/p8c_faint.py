"""Independent galaxies: host members fainter than 3 mag below the BGG (never used in the paper)."""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov
d=load(); pc=d['pc']; h=pd.read_pickle('host.pkl')
s=pc[(pc.rank_M>1)&pc.mass.notna()&pc.Q.notna()].copy(); s['cls']=s.host.map(h.cls); s['faint']=~s.eligible
s['inp']=s.host.isin(d['pool'].host); s['cgh']=s.host.isin(d['cg'].host); s['core']=s.host.isin(d['cores'].host)
cnt=lambda q: f"{int(q.Q.sum()):3d}/{len(q):4d}={q.Q.mean() if len(q) else np.nan:.2f}"
rm=d['cg'].groupby('host').rmax.first(); s['rcg']=s.r/s.host.map(rm)
print('faint members total',s.faint.sum(),' in CG hosts',(s.faint&s.cgh).sum(),' median mass',s[s.faint].mass.median())
for lab,mask in [('faint (dM>3), all',s.faint),('faint, M_r<=-18.81 (complete)',s.faint&(s.M_r<=-18.81)),('faint, mass 9-9.8',s.faint&s.mass.between(9,9.8))]:
    print(lab)
    for nm,k in [('CG hosts',s.cgh),('core138 hosts',s.core),('all ordinary hosts',s.inp)]:
        q=s[mask&k]; print(f"   {nm:20s}",' | '.join(f"R {a}-{b}: {cnt(q[q.r.between(a,b)])}" for a,b in [(0,75),(75,150),(150,250),(250,400),(400,3000)]))
# logistic model: faint satellites within 250 kpc
def test(q,cols,lab):
    q=q.dropna(subset=cols+['Q']); X=np.column_stack([np.ones(len(q)),q.cgh.astype(float)]+[(q[c]-q[c].mean())/q[c].std() for c in cols]); y=q.Q.to_numpy(float); w=np.ones(len(q)); b=glm(X,y,w); V=robust_cov(X,y,w,b,q.host.to_numpy(),True)
    print(f"   {lab:40s} n CG {int(q.cgh.sum())} ord {int((~q.cgh).sum())}  ln OR={b[1]:+.2f}±{np.sqrt(V[1,1]):.2f}  raw {q[q.cgh].Q.mean():.2f} vs {q[~q.cgh].Q.mean():.2f}")
s['lR']=np.log10(np.maximum(s.r,10)); s['lN']=np.log10(s.Nelig); s['dm3']=s.M_r
for rm_,nm in [((0,250),'R<250'),((75,250),'75-250'),((0,400),'R<400')]:
    b=s[s.faint&(s.cgh|s.inp)&s.r.between(*rm_)]
    test(b,['mass','M_r','lR','z'],nm+' faint: mass,Mr,R,z'); test(b,['mass','M_r','lR','z','lN','M_BGG'],nm+' faint + N, MBGG')
    b=s[(~s.faint)&(s.mass<10)&(s.cgh|s.inp)&s.r.between(*rm_)]
    test(b,['mass','M_r','lR','z','lN','M_BGG'],nm+' eligible M<10 + N, MBGG')
