"""Probe 42 - does the deficit of the compact groups themselves, against ordinary satellites, change with the luminosity of the BGG as the effect of isolation does (probe 40)?  Colour classes, satellites below 10^10 Msun, nearest neighbours in mass, projected distance and M_BGG."""
from base import *
import json
from scipy.spatial import cKDTree

s=pd.read_pickle(W+'ext_s3.pkl'); low=s[s.m0<10]; F=lambda v:np.column_stack([v.m0/.1,np.log10(v.r.clip(lower=15))/.12,v.M_BGG/.25]); o=low[~low.like]; T=cKDTree(F(o)); R={}
for lab,a,b in (('brighter than -22.5',-26,-22.5),('-22.5 to -21.8',-22.5,-21.8),('fainter than -21.8',-21.8,-17)):
    c=low[low.like&low.M_BGG.between(a,b)]; e=c.Qc.to_numpy()-np.nanmean(o.Qc.to_numpy()[T.query(F(c),k=10)[1]],1); u,k=np.unique(c.host,return_inverse=True); S=np.bincount(k,e); n=np.bincount(k); se=np.sqrt(np.sum((S-n*e.mean())**2)*len(u)/(len(u)-1))/len(e)
    R[lab]=[float(100*e.mean()),float(100*se),len(e)]; print(f'{lab:22s} compact groups {100*c.Qc.mean():.0f}% quenched, ordinary {100*(c.Qc.to_numpy()-e).mean():.0f}%, difference {100*e.mean():+.1f}±{100*se:.1f} (n={len(e)})')
json.dump(R,open(W+'bggcg.json','w'),indent=1)
