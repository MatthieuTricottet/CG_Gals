"""Extended parent sample: every Lim-Tempel host with r_BGG <= 14.77 (so the 3-mag range is complete at any z),
N_elig >= 4 and z < 0.09, with Lim et al. stellar masses and 0.1(g-r) colours."""
from base import *
from src.cores.common import COSMO, projected_kpc, hmcg_members, hmcg_table
from src.cores import common as CM

LIM_TEMPEL=os.environ.get('LIM_TEMPEL','/Users/matt/Astrophysics/CG_Gals_old/data/Lim-Tempel_Gals.csv')
def build():
    lt=pd.read_csv(LIM_TEMPEL,dtype={'objid':'int64'}).rename(columns={'Group':'host'})
    lim=pd.read_csv('data/SDSS(L) galaxy.dat',sep=r'\s+',comment='#',header=None,usecols=[1,12,13,14],names=['objid','limL','limM','gr'],dtype={1:'int64'}).drop_duplicates('objid')
    lt=lt.merge(lim,on='objid',how='left'); lt=lt.sort_values(['host','M_r','objid']).reset_index(drop=True); g=lt.groupby('host')
    lt['rank_M']=g.cumcount()+1; lt['M_BGG']=g.M_r.transform('first'); lt['rb']=g.rmag.transform('first'); lt['zb']=g.z.transform('first'); lt['RA_BGG']=g.RA.transform('first'); lt['Dec_BGG']=g.Dec.transform('first')
    lt['eligible']=lt.M_r<=lt.M_BGG+3; lt['Nelig']=g.eligible.transform('sum'); lt['Ntot']=g.objid.transform('size')
    x=lt[(lt.rb<=14.77)&(lt.Nelig>=4)&lt.zb.between(.005,.09)].copy(); x['r']=projected_kpc(x.RA,x.Dec,x.RA_BGG,x.Dec_BGG,x.Yang_z_CMB_group)
    return x
if __name__=='__main__':
    x=build(); d=load(); pc=d['pc']
    m=x.merge(pc[['objid','r','halo','r200','mass','lssfr','Q','dn4000','eligible']],on='objid',suffixes=('','_pc')); print('overlap with paper parent',len(m),'r diff',(m.r-m.r_pc).abs().quantile([.5,.99]).tolist(),'halo-logM180',(m.halo-m.logM_180).describe().round(4).tolist())
    k=np.log10(m.r200/10**(m.halo/3)); print('log r200 - halo/3',k.mean(),k.std()); print('mass - limM',(m.mass-m.limM).describe().round(3).to_string())
    print('corr lssfr,gr',m[['lssfr','gr']].corr().iloc[0,1]); print('hosts',x.host.nunique(),'eligible sats',(x.eligible&(x.rank_M>1)).sum()); print('missing colour',x.gr.isna().mean())
    h=x[x.rank_M==1]; print(h.zb.describe()); print('in volume',((h.zb<CM.Z_MAX)&(h.M_BGG<CM.M_LIM)).sum())
    x.to_pickle(W+'ext.pkl')
