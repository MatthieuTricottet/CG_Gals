"""Host-level kinematics from all members of the Lim-Tempel host."""
from base import *
from utils.stats_utils import V_disp_gapper
C=299792.458
def gapper(v):
    v=np.sort(np.asarray(v,float)); n=len(v)
    if n<2: return np.nan
    i=np.arange(1,n); return np.sqrt(np.pi)/(n*(n-1))*np.sum(i*(n-i)*np.diff(v))
def add(d):
    pc=d['pc']; out=[]
    for h,g in pc.groupby('host'):
        b=g[g.rank_M==1].iloc[0]; z0=g.z.median()
        v=C*(g.z-z0)/(1+z0); vb=C*(g.z-b.z)/(1+b.z)
        e=g.eligible
        out.append(dict(host=h,sig_all=gapper(v),sig_el=gapper(v[e]),n_all=len(g),vb_off=float(C*(b.z-z0)/(1+z0)),
                        rms_bgg=float(np.sqrt(np.mean(vb[g.rank_M>1]**2)))))
    t=pd.DataFrame(out).set_index('host')
    return t
if __name__=='__main__':
    d=load(); t=add(d); pc=d['pc']
    h=pc.groupby('host').first()[['halo','r200','Nelig','Ntot','M_BGG','logLhost','z']].join(t)
    h['cls']='ordinary'
    h.loc[h.index.isin(d['cores'].host),'cls']='core138'
    tch=pc.groupby('host').touch_hmcg.first(); h.loc[tch[tch].index,'cls']='hmcg_other'
    h.loc[h.index.isin(d['cg'].host),'cls']='CG75'
    h['v200']=np.sqrt(4.30091e-6*10**h.halo/h.r200)
    h['sn']=h.sig_all/h.v200
    print(h.groupby('cls')[['halo','Nelig','Ntot','M_BGG','sig_all','sig_el','v200','sn','z']].median().round(3))
    print(h.cls.value_counts())
    h.to_pickle('host.pkl')
