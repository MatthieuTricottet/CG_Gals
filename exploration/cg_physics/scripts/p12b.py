from base import *
from src.cores import models as M
from src.cores.common import BASE
d=load(); cg=d['cg'].copy(); co=d['cores'].copy()
ms=4.68; ML50,ML84,ML95=0.2886,0.3643,0.4215
for df in (cg,co):
    df['lim']=(ms-(df.M_BGG+3))/2.5
    df['logLr']=(ms-df.M_r)/2.5
    df['dM']=df.M_r-df.M_BGG
u=M.panel(cg,co)
B=lambda y,ex=(): BASE+list(ex)
specs={'lssfr':('lssfr',[]),'dn4000':('dn4000',[]),'ha':('ha',['E','ap']),'Q':('Q',[]),'Q|E':('Q',['E']),'agn':('agn',[])}
def run(v,tag):
    for k,(y,ex) in specs.items():
        try:
            r=M.mass_interaction(v,y,B(y,ex)); print(f"  {tag:28s} {k:7s} n={r['n_cg']}/{r['n_ctrl']} slope={r['beta']:+.3f}+-{r['se']:.3f} p={r['p']:.2g}")
        except Exception as e: print('  ',tag,k,'fail',e)
print('ALL'); run(u,'published')
for lab,ml in [('M>Mlim(median M/L)',ML50),('M>Mlim(p84)',ML84),('M>Mlim(p95)',ML95)]:
    v=u[u.mass>u.lim+ml]; print(lab,len(v),'sat with mass<10:',((v.mass<10)&(v.cg==1)).sum(),((v.mass<10)&(v.cg==0)).sum()); run(v,lab)
# Control for the limit itself / position wrt the limit
for ex in (['lim'],['dM'],['logLr'],['lim','logLr']):
    for k,(y,e0) in specs.items():
        r=M.mass_interaction(u,y,BASE+e0+ex); print('  +',ex,k,f"slope={r['beta']:+.3f}+-{r['se']:.3f} p={r['p']:.2g}")
# contrast within mass ranges above completeness
print('mean contrasts')
for lab,v in [('all',u),('M<10',u[u.mass<10]),('M>=10',u[u.mass>=10]),('M<10 complete50',u[(u.mass<10)&(u.mass>u.lim+ML50)]),('M<10 incomplete50',u[(u.mass<10)&(u.mass<=u.lim+ML50)]),('complete50, 9.8-10.2',u[(u.mass.between(9.8,10.2))&(u.mass>u.lim+ML50)]),('complete84, <10.2',u[(u.mass<10.2)&(u.mass>u.lim+ML84)])]:
    for y,ex in [('lssfr',[]),('Q',[]),('dn4000',[]),('ha',['E','ap'])]:
        try:
            r=M.fit(v,y,BASE+ex,min_arm=10); print(f"  {lab:24s}{y:7s} n={r['n_cg']}/{r['n_ctrl']} raw {r['raw_cg']:.2f} vs {r['raw_ctrl']:.2f}  est {r['estimate']:+.3f} [{r['low']:+.3f},{r['high']:+.3f}] p={r['p']:.3g}")
        except Exception as e: print('  ',lab,y,'fail',e)
