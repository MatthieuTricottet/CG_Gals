"""Probe 40 - independent galaxies for the isolation effect (host members fainter than BGG+3 mag, used neither in the paper nor in the other tests), and its dependence on the luminosity of the BGG."""
from base import *
from scipy.special import expit
from src.cores.models import glm, robust_cov
from src.cores.common import _ssfr_boundary

x=pd.read_pickle(W+'ext.pkl'); q=pd.read_pickle(W+'ext_q3.pkl'); s=pd.read_pickle(W+'ext_s3.pkl')
H=q.groupby('host')[['compact','iso','Nelig','M_BGG','zb']].first(); m=x[x.host.isin(H.index)&(x.rank_M>1)&x.gr.between(0,1.4)].copy(); m['m0']=m.limM-.084
for c in ('compact','iso'): m[c]=m.host.map(H[c]).astype(float)
P=pickle.load(open('data/processed_sample.pkl','rb'))['SDSS_withAGN'].drop_duplicates('objid').set_index('objid'); m['lgm']=m.objid.map(P.lgm); m['mpa']=m.objid.map(P.sSFR); m['ew']=m.objid.map(P.h_alpha_eqw); ok=m.lgm.between(7.5,12.5)&m.mpa.between(-25,-5)&(m.zb<=.0452)
m['Q']=np.where(ok,(m.mpa<=_ssfr_boundary()(m.lgm)).astype(float),np.nan); m['noHa']=np.where((m.ew>-9000)&(m.zb<=.0452),(m.ew>-3).astype(float),np.nan)
AQ=lambda v:np.column_stack([np.ones(len(v)),(v.gr-.85)/.15,((v.gr-.85)/.15)**2,v.m0-10,(v.m0-10)*(v.gr-.85)/.15]); c=m.dropna(subset=['Q']); bq=glm(AQ(c),c.Q.to_numpy(float),np.ones(len(c))); m['pQ']=expit(AQ(m)@bq); m['Qc']=(m.pQ>.5).astype(float); m['vdB']=(m.gr>0.76+0.15*(m.limM-10.0)).astype(float)
m['mm']=m.m0-9.6; m['mm2']=m.mm**2; m['zz']=(m.zb-.045)/.02; m['MB']=m.M_BGG+22.25; m['lr']=np.log10(m.r.clip(lower=15)/120); m['lr2']=np.maximum(m.lr,0); m['lN']=np.log10(m.Nelig/6)
pas=s[(s.Qc==1)&s.m0.between(9.3,11.3)]; k=np.polyfit(pas.m0,pas.M_r,1); m['Mpas']=np.polyval(k,m.m0); m['full']=m.Mpas<m.M_BGG+(17.77-m.rb)-.2
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[j] for j in c]).astype(float)
def ame(v,y,add=[],fl=['compact','iso']):
    v=v.dropna(subset=[y]); cols=['mm','mm2','zz','MB','lr','lr2']+add; cols=[c for c in cols if v[c].std()>1e-9 and not (c=='lr2' and v.r.min()>=119)]; A0=X(v,cols+fl); yy=v[y].to_numpy(float); w=np.ones(len(v)); b=glm(A0,yy,w); V=robust_cov(A0,yy,w,b,v.host.to_numpy(),True); o=[]
    for n_ in fl:
        j=1+len(cols)+fl.index(n_); A=A0.copy(); A[:,j]=1; C=A0.copy(); C[:,j]=0; pa,pp=expit(A@b),expit(C@b); g=((pa*(1-pa))@A-(pp*(1-pp))@C)/len(v); o.append((100*np.mean(pa-pp),100*np.sqrt(g@V@g)))
    return o,len(v),int(v.iso.sum())
out={}
def show(lab,v,ys=('Qc','Q')):
    for y in ys:
        L=[]
        for a,nm in (([],''),(['lN'],' + richness')):
            try: o,n,k_=ame(v,y,a)
            except Exception as e: L.append('not estimable'); n,k_=len(v),int(v.iso.sum()); continue
            out[lab+' | '+y+nm]=[*o[0],*o[1],n,k_]; L.append(f'compact {o[0][0]:+5.1f}±{o[0][1]:.1f} isolated {o[1][0]:+5.1f}±{o[1][1]:.1f}')
        print(f'{lab:62s} {y:4s} {L[0]} | + richness {L[1]} | n={n} ({k_} isolated)')
if __name__=='__main__':
    for nm,f in (('eligible',m.eligible&(m.m0<10)),('faint',~m.eligible&(m.m0<10))): v=m[f].dropna(subset=['Q']); print(nm,'classes against MPA: colour+mass',(v.Qc==v.Q).mean().round(3),' van den Bosch cut',(v.vdB==v.Q).mean().round(3),' quenched fractions MPA/colour',v.Q.mean().round(3),v.Qc.mean().round(3),len(v))
    fa=m[~m.eligible&m.m0.between(8.5,10)]; el=m[m.eligible&m.m0.between(8.5,10)]; al=m[m.m0.between(8.5,10)]
    print('faint members below 10^10:',len(fa),'median mass',fa.m0.median().round(2),' with MPA class',fa.Q.notna().sum(),' hosts',fa.host.nunique())
    for r0 in (300,500,1000): show(f'faint, R<{r0}',fa[fa.r<r0])
    print('same galaxies (MPA class available, z<=0.0452)')
    for r0 in (300,500,1000): show(f'faint with MPA, R<{r0}',fa[(fa.r<r0)&fa.Q.notna()],('Qc','vdB','Q','noHa'))
    show('eligible with MPA, R<300',el[(el.r<300)&el.Q.notna()],('Qc','vdB','Q','noHa'))
    print('by redshift, colour'); 
    for a,b in ((0,.03),(.03,.0452),(.0452,.06),(.06,.09)): show(f'faint, R<500, z {a}-{b}',fa[(fa.r<500)&fa.zb.between(a,b)],('Qc',))
    print('passive-complete'); 
    for r0 in (300,500,1000): show(f'faint, R<{r0}, passive-complete',fa[(fa.r<r0)&fa.full])
    print('all members below 10^10')
    for r0 in (300,500): show(f'all, R<{r0}',al[al.r<r0]); show(f'all, R<{r0}, passive-complete',al[(al.r<r0)&al.full])
    for a,b in ((300,600),(600,1000),(1000,3000)): show(f'all, {a}-{b} kpc',al[al.r.between(a,b)])
    print('by mass, faint, R<500')
    for a,b in ((8.5,9.3),(9.3,9.7),(9.7,10)): show(f'faint, R<500, mass {a}-{b}',fa[(fa.r<500)&fa.m0.between(a,b)])
    print('which property of the host carries the compactness term? (faint members, R<300 kpc)')
    Sg=pd.read_pickle(W+'ext_s3.pkl').groupby('host'); al['lN2']=al.lN**2; fa=al[~al.eligible]
    for y in ('Qc','Q'):
        for nm,a in (('base',[]),('+ richness',['lN']),('+ richness, squared',['lN','lN2'])):
            o,n,k_=ame(fa[fa.r<300],y,a); out[f'faint, R<300 | {y} {nm}']=[*o[0],*o[1],n,k_]; print(f'   {y:3s}{nm:22s} compact {o[0][0]:+5.1f}±{o[0][1]:.1f} isolated {o[1][0]:+5.1f}±{o[1][1]:.1f}')
        o,n,k_=ame(fa[(fa.r<300)&(fa.compact==0)],y,['lN'],['iso']); print(f'   {y:3s}loose cores only, + richness: isolated {o[0][0]:+5.1f}±{o[0][1]:.1f} n={n}'); o,n,k_=ame(fa[(fa.r<300)&(fa.compact==1)],y,['lN'],['iso']); print(f'   {y:3s}compact cores only, + richness: isolated {o[0][0]:+5.1f}±{o[0][1]:.1f} n={n}')
        o,n,k_=ame(fa[(fa.r<300)&(fa.iso==0)],y,['lN'],['compact']); print(f'   {y:3s}non-isolated cores only, + richness: compact {o[0][0]:+5.1f}±{o[0][1]:.1f} n={n}'); o,n,k_=ame(fa[(fa.r<300)&(fa.iso==1)],y,['lN'],['compact']); print(f'   {y:3s}isolated cores only, + richness: compact {o[0][0]:+5.1f}±{o[0][1]:.1f} n={n}')
    g=fa[fa.r<300]; print('raw quenched fractions of faint members, R<300 kpc:',{k:f'{100*v.Qc.mean():.1f}% ({len(v)})' for k,v in g.groupby(['compact','iso'])},' MPA',{k:f'{100*v.Q.mean():.1f}% ({v.Q.notna().sum()})' for k,v in g.groupby(['compact','iso'])})
    # does the isolation effect depend on the luminosity of the BGG?
    al=al[al.r<300].copy(); al['iM']=al.iso*al.MB; al['cM']=al.compact*al.MB; al['iz']=al.iso*al.zz; al['cz']=al.compact*al.zz; al['el']=al.eligible.astype(float); al['ei']=al.el*al.iso; al['ec']=al.el*al.compact
    def joint(v,y,extra):
        v=v.dropna(subset=[y]); cols=['mm','mm2','zz','MB','lr','lr2','compact','iso']+extra; A=X(v,cols); yy=v[y].to_numpy(float); b=glm(A,yy,np.ones(len(v))); V=robust_cov(A,yy,np.ones(len(v)),b,v.host.to_numpy(),True); return {c:(b[1+cols.index(c)],np.sqrt(V[1+cols.index(c),1+cols.index(c)])) for c in ['compact','iso']+extra}
    print('\ninteraction terms (log-odds, per magnitude of M_BGG), members below 10^10, R<300 kpc')
    for y in ('Qc','Q'):
        for nm,extra in (('bright/faint',['el','ec','ei']),('x M_BGG',['iM','cM']),('x M_BGG and x z',['iM','cM','iz','cz']),('x M_BGG and bright/faint',['iM','cM','el','ec','ei'])): r=joint(al,y,extra); out[f'joint {nm} | {y}']={k:list(v) for k,v in r.items()}; print(f'   {y:3s}{nm:26s}','  '.join(f'{k} {a:+.2f}±{e:.2f}' for k,(a,e) in r.items()))
    print('\nisolation effect by BGG luminosity, passive-complete members below 10^10, R<300 kpc')
    for a,b in ((-25,-22.4),(-22.4,-21.8),(-21.8,-18)):
        v=al[al.M_BGG.between(a,b)&al.full]; show(f'M_BGG {a} to {b}',v); show(f'M_BGG {a} to {b}, not passive-complete',al[al.M_BGG.between(a,b)]); print('     raw quenched fraction isolated/other, colour %.0f/%.0f%%, MPA %.0f/%.0f%%'%tuple(100*v[v.iso==i][y].mean() for y in ('Qc','Q') for i in (1,0)))
    h=m.groupby('host')[['M_BGG','zb','Nelig','iso']].first(); h['bin']=pd.cut(h.M_BGG,[-25,-22.4,-21.8,-18]).astype(str); print(h.groupby('bin').agg(hosts=('zb','size'),z=('zb','median'),Nelig=('Nelig','median'),isolated=('iso','sum')))
    print('\nfiner bins of M_BGG, linear probability model: isolated / compact (points), members below 10^10, R<300 kpc')
    import statsmodels.api as sm
    def lpm(v,y):
        c=['mm','mm2','zz','MB','lr','lr2','compact','iso']; f=sm.OLS(v[y].astype(float),sm.add_constant(v[c].astype(float))).fit(cov_type='cluster',cov_kwds={'groups':v.host}); return [float(100*k) for k in (f.params['iso'],f.bse['iso'],f.params['compact'],f.bse['compact'])]
    bins=[(-25,-22.8),(-22.8,-22.4),(-22.4,-22.1),(-22.1,-21.8),(-21.8,-21.4),(-21.4,-18)]
    for y in ('Qc','Q'):
        for nm,v in (('bright (within 3 mag)',al[al.eligible]),('faint',al[~al.eligible]),('all',al)):
            L=[]
            for a,b in bins:
                g=v[v.M_BGG.between(a,b)].dropna(subset=[y])
                if len(g)<60 or g.iso.sum()<12: L.append(f'n={len(g)}'); continue
                r=lpm(g,y); out[f'lpm {nm} | {y} | {a} to {b}']=r+[len(g),int(g.iso.sum())]; L.append('%+.0f±%.0f / %+.0f±%.0f (%d)'%(*r,len(g)))
            print(f'   {y:3s}{nm:22s}',' | '.join(f'{k:>24s}' for k in L))
    import json; json.dump(out,open(W+'faint.json','w'),indent=1)
