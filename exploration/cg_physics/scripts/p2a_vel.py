"""Observed stacked satellite kinematics in units of v200 (Lim halo mass), to calibrate the orbit model."""
from base import *
C=299792.458
d=load(); pc=d['pc']; e=pc[pc.eligible].copy()
zb=e[e.rank_M==1].set_index('host').z; zm=e.groupby('host').z.median()
s=e[e.rank_M>1].copy(); s['dv']=C*(s.z-s.host.map(zb))/(1+s.host.map(zb)); s['dvm']=C*(s.z-s.host.map(zm))/(1+s.host.map(zm))
s['v200']=np.sqrt(4.30091e-6*10**s.halo/s.r200); s['x']=s.r/s.r200
print('median v200',s.v200.median(),'r200',s.r200.median(),'halo',s.halo.median())
def mad(a): return 1.4826*np.median(np.abs(a-np.median(a)))
for lo,hi in [(0,.15),(.15,.3),(.3,.5),(.5,.8),(.8,1.2),(1.2,2.5),(0,2.5)]:
    g=s[s.x.between(lo,hi)]
    print(f"R/r200 {lo}-{hi}: n={len(g):4d} rms dv/v200 {np.sqrt(np.mean((g.dv/g.v200)**2)):.3f}  MAD {mad(g.dv/g.v200):.3f}  rms km/s {g.dv.std():.0f} | about group median rms {np.sqrt(np.mean((g.dvm/g.v200)**2)):.3f}")
for lo,hi in [(4,5),(6,8),(9,15),(16,200)]:
    g=s[s.Nelig.between(lo,hi)]; print(f"Nelig {lo}-{hi}: n={len(g)} rms/v200 {np.sqrt(np.mean((g.dv/g.v200)**2)):.3f} MAD {mad(g.dv/g.v200):.3f} v200 {g.v200.median():.0f} x50 {g.x.median():.2f}")
for lo,hi in [(12,12.95),(12.95,13.2),(13.2,13.5),(13.5,15)]:
    g=s[s.halo.between(lo,hi)]; print(f"halo {lo}-{hi}: n={len(g)} rms/v200 {np.sqrt(np.mean((g.dv/g.v200)**2)):.3f} MAD {mad(g.dv/g.v200):.3f} v200 {g.v200.median():.0f} x50 {g.x.median():.2f}")
