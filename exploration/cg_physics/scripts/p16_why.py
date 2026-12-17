"""Probe 16 - where does the low-mass deficit of quenched satellites come from?"""
from base import *
from scipy.spatial import cKDTree
from src.cores.common import _ssfr_boundary, hmcg_members

s=pd.read_pickle(W+'ext_s2.pkl'); f=pd.read_pickle(W+'ext_flags.pkl'); x=pd.read_pickle(W+'ext.pkl'); touch=set(x.host[x.eligible&x.objid.isin(hmcg_members().objid)])
P=pickle.load(open('data/processed_sample.pkl','rb'))['SDSS_withAGN'].drop_duplicates('objid').set_index('objid'); s['lgm']=s.objid.map(P.lgm); s['mpa']=s.objid.map(P.sSFR); g=s.lgm.between(8,12.5)&s.mpa.between(-25,-5); s['Q']=np.where(g,(s.mpa<=_ssfr_boundary()(s.lgm.clip(8,12.5))).astype(float),np.nan)
for c in ('n','n0','rg0','rg','sig','n150','n300','n500'): s['h_'+c]=s.host.map(f[c])
b=x[x.rank_M==1].set_index('host'); s['grB']=s.host.map(b.gr); s['dgrB']=s.grB-(0.95+0.02*(s.M_BGG+22)*-1)
s['like']=s.set!=''; s['comp0']=(~s.like)&(s.h_n0>0)&(s.h_n==0)&(s.rkR<=s.h_n0-1)&~s.host.isin(touch)
cgh=set(s.host[s.like]); s['outside']=s.host.isin(cgh)&~s.like
def feats(v,use):
    F=dict(m=v.m0/.12,Mr=v.M_r/.25,r=np.log10(v.r.clip(lower=15))/.1,N=np.log10(v.Nelig)/.1,MB=v.M_BGG/.35,z=v.zb/.007,grB=v.grB/.04,sig=np.log10(v.h_sig.clip(lower=40))/.12,n500=np.log10(1+v.h_n500)/.12,n300=np.log10(1+v.h_n300)/.12); return np.column_stack([F[k] for k in use])
def matched(te,ord_,use,ys=(('Qc',100),('ssfrp',1),('gr',1),('Q',100)),k=10,rmax=2.5):
    out=[]
    for y,sc in ys:
        o=ord_.dropna(subset=[y]); t2=te.dropna(subset=[y]); t=cKDTree(feats(o,use)); D,I=t.query(feats(t2,use),k=k,distance_upper_bound=rmax); g=np.isfinite(D).sum(1)>=3
        if g.sum()<5: out.append('   --   '); continue
        v=np.r_[o[y].to_numpy(float),np.nan]; c=np.nanmean(v[np.minimum(I,len(o))],1); d=sc*(t2[y].to_numpy(float)-c)[g]; h=t2.host.to_numpy()[g]; u,kk=np.unique(h,return_inverse=True); S=np.bincount(kk,d); n=np.bincount(kk); e=np.sqrt(np.sum((S-n*d.mean())**2)*len(u)/(len(u)-1))/len(d); out.append((f'{d.mean():+6.1f}±{e:4.1f}' if sc==100 else f'{d.mean():+.3f}±{e:.3f}')+f'({len(d)})')
    return ' | '.join(out)
plain=s[~s.host.isin(touch)&(s.h_n==0)]; noc=plain[~plain.comp0]
low=lambda v:v[v.m0<10]
print('columns: colour class | sSFR proxy | g-r | MPA quenched'); B=['m','r','z','MB']
print('0) all CG sets, baseline                ',matched(low(s[s.like]),low(plain),B)); print('   + richness                           ',matched(low(s[s.like]),low(plain),B+['N']))
print('1) at fixed luminosity instead of mass  ',matched(low(s[s.like]),plain[plain.m0<10.6],['Mr','r','z','MB'])); ml=s[s.like&(s.M_r>-19.8)]; print('   satellites fainter than M_r=-19.8     ',matched(ml,plain,['Mr','r','z','MB'])); ml=s[s.like&(s.M_r>-19.8)&(s.M_r<s.M_BGG+2.6)]; print('   same, 0.4 mag above the limit         ',matched(ml,plain,['Mr','r','z','MB']))
print('2) + BGG colour                         ',matched(low(s[s.like]),low(plain),B+['grB'])); print('3) + host velocity dispersion           ',matched(low(s[s.like]),low(plain),B+['sig'])); print('4) + galaxies within 500 kpc            ',matched(low(s[s.like]),low(plain),B+['n500'])); print('   + galaxies within 300 kpc            ',matched(low(s[s.like]),low(plain),B+['n300'])); print('   + richness and sigma                  ',matched(low(s[s.like]),low(plain),B+['N','sig']))
print('5) same hosts, satellites outside the CG',matched(low(s[s.outside]),low(plain),B)); print('   + richness                           ',matched(low(s[s.outside]),low(plain),B+['N']))
print('6) compact but NOT isolated cores       ',matched(low(s[s.comp0]),low(noc),B)); print('   + richness                           ',matched(low(s[s.comp0]),low(noc),B+['N']),' N_elig median',s[s.comp0].Nelig.median(),'R',s[s.comp0].r.median())
print('7) CG vs compact-not-isolated           ',matched(low(s[s.like]),low(s[s.comp0]),B,rmax=3.5)); print('   + richness                           ',matched(low(s[s.like]),low(s[s.comp0]),B+['N'],rmax=4))
print('8) BGG colour offset CG hosts vs others at fixed M_BGG, z, N'); bb=b.loc[b.index.isin(s.host.unique())].copy(); bb['like']=bb.index.isin(cgh); bb['plain']=bb.index.isin(plain.host); A=bb[bb.plain]; F=lambda v:np.column_stack([v.M_BGG/.2,v.zb/.007,np.log10(v.Nelig)/.1]); D,I=cKDTree(F(A)).query(F(bb[bb.like]),k=10); d=bb[bb.like].gr.to_numpy()-A.gr.to_numpy()[I].mean(1); print('   ',d.mean().round(4),'±',(d.std()/np.sqrt(len(d))).round(4),len(d))
print('9) by class of host'); 
for lab,q in [('whole (N_elig = n)',s[s.like&(s.Nelig==s.h_n)]),('embedded N_elig 5-8',s[s.like&(s.Nelig>s.h_n)&(s.Nelig<=8)]),('embedded N_elig >8',s[s.like&(s.Nelig>s.h_n)&(s.Nelig>8)])]: print(f'   {lab:24s}',matched(low(q),low(plain),B+['N']))
for lab,q in [('M_BGG fainter than -21.8',s[s.like&(s.M_BGG>-21.8)]),('M_BGG -22.5..-21.8',s[s.like&s.M_BGG.between(-22.5,-21.8)]),('M_BGG brighter than -22.5',s[s.like&(s.M_BGG<-22.5)])]: print(f'   {lab:24s}',matched(low(q),low(plain),B+['N']))
for lab,q in [('R<75',s[s.like&(s.r<75)]),('R 75-125',s[s.like&s.r.between(75,125)]),('R 125-200',s[s.like&s.r.between(125,200)]),('R>200',s[s.like&(s.r>200)])]: print(f'   {lab:24s}',matched(low(q),low(plain),B+['N']))
for lab,a,c in [('M 9-9.5',9,9.5),('M 9.5-9.75',9.5,9.75),('M 9.75-10',9.75,10),('M 10-10.25',10,10.25),('M 10.25-10.5',10.25,10.5),('M 10.5-11',10.5,11)]: print(f'   {lab:24s}',matched(s[s.like&s.m0.between(a,c)],plain,B+['N']))
s.to_pickle(W+'ext_s3.pkl')
