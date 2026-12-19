"""Probe 26 - line-of-sight velocities inside compact groups: transient configurations in the host halo versus bound dense systems."""
from base import *
C=299792.458
dat=pickle.load(open('hostdat.pkl','rb')); obs=pd.read_pickle('obsflag.pkl'); t,res=pickle.load(open(W+'orbit.pkl','rb')); rng=np.random.default_rng(3); h=pd.read_pickle('host.pkl')
err=30*np.sqrt(2)      # redshift errors of the two galaxies
O=[];M=[];Mb=[]
for hh,q in dat.items():
    n=int(obs.n[hh]); R=np.hypot(*q['p'].T)*q['kpc']; o=np.argsort(R); z0=q['cz'][0]/C; dv=(q['cz']-q['cz'][0])/(1+z0); v200=np.sqrt(4.30091e-6*10**q['halo']/q['r200'])
    if n>0: O+= [(hh,abs(dv[i]),R[i],v200,hh in set(h.index[h.cls=='CG75'])) for i in o[1:n]]
    for r in res[hh]:
        rk=np.argsort(np.argsort(r['R'],1),1)
        for ti in range(0,len(t),40):
            m=int(r['n'][ti])
            if m==0: continue
            k=np.flatnonzero(rk[ti]<m-1)
            for j in k:
                rr=r['R'][ti,j]; M.append((hh,abs(r['dv'][ti,j]+rng.normal(0,err)),rr,v200))
                # bound dense system: mass enclosed by the halo within 1.5 x the group radius plus the stars of the members; virial speed at that radius
                rad=max(float(r['rad'][ti]),30.); y=lambda a:np.log1p(5*a)-5*a/(1+5*a); Menc=10**q['halo']*y(rad/q['r200'])/y(1.); s1=np.sqrt(4.30091e-6*(Menc)/rad/3.); Mb.append((hh,abs(rng.normal(0,s1)+rng.normal(0,err)),rr,v200))
O=pd.DataFrame(O,columns=['h','dv','R','v200','cg']); M=pd.DataFrame(M,columns=['h','dv','R','v200']); B=pd.DataFrame(Mb,columns=['h','dv','R','v200'])
def st(v): 
    b=[np.median(v.dv.to_numpy()[rng.integers(0,len(v),len(v))]) for _ in range(500)]; return f'median |dv| {v.dv.median():.0f}±{np.std(b):.0f} km/s; rms {np.sqrt((v.dv**2).mean()):.0f}; median |dv|/v200 {(v.dv/v.v200).median():.3f} ; frac >400 km/s {(v.dv>400).mean():.3f} (n={len(v)})'
print('observed, 112 CG-like hosts :',st(O)); print('observed, the 75 CGs        :',st(O[O.cg])); print('model, transient in the halo:',st(M)); print('model, bound dense system   :',st(B))
from scipy.stats import ks_2samp
print('KS on |dv|/v200: observed vs transient',ks_2samp(O.dv/O.v200,M.dv/M.v200),'\n   observed vs bound',ks_2samp(O.dv/O.v200,B.dv/B.v200))
g=O.groupby('h'); print('group dispersion (gapper-like rms about BGG) observed median',np.sqrt(g.dv.apply(lambda v:(v**2).mean())).median().round(0),' model',np.sqrt(M.groupby(['h']).dv.apply(lambda v:(v**2).mean())).median().round(0))
