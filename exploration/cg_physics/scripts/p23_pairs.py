"""Probe 23 - the scale of tidal triggering, as positive control for the null result in compact groups."""
from base import *
exec(open(HERE/'p22_fast.py').read().split("for lab,g in [('M<10',s[s.lgm<10]),('M>=10',s[s.lgm>=10])]:\n    print(lab,'main-sequence")[0].split("print('\\n--- scrutiny")[0].replace("print(f'  {lab:6s}","pass;(lambda *a:0)(f'  {lab:6s}").replace("print('mean main","(lambda *a:0)('mean main"))
src=open(HERE/'p22_fast.py').read(); blk="dat=pickle.load"+src.split("dat=pickle.load",1)[1].split("for lab,g in [('M<10',s[s.lgm<10]),('M>=10',s[s.lgm>=10])]:\n    print(lab,'main-sequence")[0]; exec(blk)
s['ew']=s.objid.map(P.h_alpha_eqw); s['lew']=np.where((s.Q==0)&(s.ew<-.5),np.log10(-s.ew.clip(upper=-.01)),np.nan); s['close']=(s.dnn<30).astype(float); s['mid']=s.dnn.between(30,60).astype(float); s['c100']=s.dnn.between(60,100).astype(float)
print('\nEnhancement relative to satellites whose nearest eligible galaxy is beyond 100 kpc (fixed mass, z, M_BGG, N, R)')
for lab,g in [('all',s),('M<10',s[s.lgm<10]),('M>=10',s[s.lgm>=10])]:
    for y,nm in (('dms','main-sequence offset'),('lew','log EW(Ha), SF galaxies')):
        b,e,n=fit(g,y,['mg','mg2','zz','MB','lNN','lr','c100','mid','close'],False); print(f'   {lab:6s} {nm:24s} n={n:4d}: <30 kpc {b[-1]:+.3f}±{e[-1]:.3f} | 30-60 {b[-2]:+.3f}±{e[-2]:.3f} | 60-100 {b[-3]:+.3f}±{e[-3]:.3f}')
    b,e,n=fit(g,'Q',['mg','mg2','zz','MB','lNN','lr','c100','mid','close'],True); print(f'   {lab:6s} quenched (log-odds)      n={n:4d}: <30 kpc {b[-1]:+.3f}±{e[-1]:.3f} | 30-60 {b[-2]:+.3f}±{e[-2]:.3f} | 60-100 {b[-3]:+.3f}±{e[-3]:.3f}')
d=load(); cg=d['cg']; cs=s[s.objid.isin(cg.objid)]; a75=pd.Series({k:a[0] for k,a in near.items()}).reindex(cg[cg.sat==1].objid).dropna(); print('\nnearest eligible neighbour of CG satellites: median %.0f kpc; fraction <30 kpc %.2f, <60 kpc %.2f, >100 kpc %.2f (n=%d)'%(a75.median(),(a75<30).mean(),(a75<60).mean(),(a75>100).mean(),len(a75)))
allcg=pd.concat([cs,s[s.set.isin(['B HMCG outside volume','C CG-like, not in HMCG'])]]); o=s[(s.set=='')]
print('ordinary satellites: median %.0f kpc, fraction <30 kpc %.3f'%(o.dnn.median(),(o.dnn<30).mean()))
# 3D: in the orbit model, how often is a CG satellite within 30 / 50 kpc of another member in 3D?
pickle.dump(near,open(W+'near.pkl','wb')); s.to_pickle(W+'ext_pairs.pkl')
