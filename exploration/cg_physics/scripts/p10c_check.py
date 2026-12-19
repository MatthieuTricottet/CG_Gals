"""Probe 10c - GZ1 versus automated classes on the same galaxies; azimuth placebo; GZ1 class coverage."""
from base import *
exec(open(HERE/'p10b_check.py').read().split("tr0['Z']=1")[0].split('"""',2)[2].replace('from base import *',''))
def z(v,y,cols,bi=True):
    b=fit(v,y,cols,bi); return f'{b[0][-1]:+.3f}±{b[1][-1]:.3f} (z={b[0][-1]/b[1][-1]:+.1f}, n={b[2]})'
both=hi.dropna(subset=['E','DS']); print('same galaxies (E and DS available): E',z(both,'E',flex+['ln150']),' DS',z(both,'DS',flex+['ln150']))
print('   tidal: E',z(both,'E',flex+['ltid']),' DS',z(both,'DS',flex+['ltid']))
noDS=hi[hi.DS.isna()]; print('galaxies without DS: E',z(noDS,'E',flex+['ln150']),' median r mag',noDS.rmag.median(),'with',both.rmag.median())
bs=hi.dropna(subset=['E','sersic']); print('same galaxies (E and Sersic): E',z(bs,'E',flex+['ln150']),' sersic',z(bs,'sersic',flex+['ln150']))
bc=hi.dropna(subset=['E','conc']).copy(); bc['conc']/=bc.conc.std(); print('same galaxies (E and conc): E',z(bc,'E',flex+['ln150']),' conc',z(bc,'conc',flex+['ln150'],False)); print('   tidal: E',z(bc,'E',flex+['ltid']),' conc',z(bc,'conc',flex+['ltid'],False)); print('   E at fixed concentration',z(bc,'E',flex+['conc','ln150']),' tidal',z(bc,'E',flex+['conc','ltid']))
both=both.copy(); both['dis']=((both.E==1)&(both.DS==0)).astype(float); both['dis2']=((both.E==0)&(both.DS==1)).astype(float); print('GZ1 E but DS S:',both.dis.mean().round(3),z(both,'dis',base_+['ln150']),'| GZ1 S but DS E/S0:',both.dis2.mean().round(3),z(both,'dis2',base_+['ln150']))
hi2=hi.copy(); hi2['miss']=hi2.E.isna().astype(float); print('missing GZ1 class vs neighbours',hi2.miss.mean().round(3),z(hi2,'miss',base_+['ln150']),' tidal',z(hi2,'miss',base_+['ltid']),' nearest',z(hi2,'miss',base_+['lds']))
for y in ('p_E','p_S'):
    q=hi2.dropna(subset=[y]).copy(); q[y]/=q[y].std(); print('  ',y,z(q,y,flex+['ln150'],False))
# the group luminosity range: bright/faint and redshift
for lab,v in [('z<0.03',hi[hi.z<.03]),('0.03-0.04',hi[hi.z.between(.03,.04)]),('z>0.04',hi[hi.z>.04]),('10-10.5',hi[hi.mass<10.5]),('>10.5',hi[hi.mass>=10.5]),('N<=8',hi[hi.Nelig<=8]),('N 9-20',hi[hi.Nelig.between(9,20)]),('N>20',hi[hi.Nelig>20])]: print(f'   {lab:10s} E {z(v,"E",base_+["ln150"])} | Q {z(v,"Q",base_+["ln150"])}')
# angular size effect: is the effect set by arcsec or kpc?  neighbours of any kind are closer in arcsec at high z
