"""Collects every number quoted in the report into results.json, from the caches written by the probes."""
from base import *
import json
from scipy.spatial import cKDTree
from scipy.special import expit
from scipy.stats import fisher_exact
from src.cores.models import glm, robust_cov
from src.cores.common import hmcg_members
R={}; r3=lambda v:round(float(v),4)
# ---------- common estimators
def X(v,c): return np.column_stack([np.ones(len(v))]+[v[k] for k in c]).astype(float)
def ame(v,y,cols,flags):
    v=v.dropna(subset=[y]); A0=X(v,cols+flags); yy=v[y].to_numpy(float); w=np.ones(len(v)); b=glm(A0,yy,w); V=robust_cov(A0,yy,w,b,v.host.to_numpy(),True); o={'n':len(v)}
    for f in flags:
        j=1+len(cols)+flags.index(f); A=A0.copy(); A[:,j]=1; C_=A0.copy(); C_[:,j]=0; pa,pc_=expit(A@b),expit(C_@b); g=((pa*(1-pa))@A-(pc_*(1-pc_))@C_)/len(v); o[f]=[r3(100*np.mean(pa-pc_)),r3(100*np.sqrt(g@V@g))]
    return o
def lodds(v,y,cols,show):
    v=v.dropna(subset=[y]); A=X(v,cols); yy=v[y].to_numpy(float); b=glm(A,yy,np.ones(len(v))); V=robust_cov(A,yy,np.ones(len(v)),b,v.host.to_numpy(),True); return {k:[r3(b[1+cols.index(k)]),r3(np.sqrt(V[1+cols.index(k),1+cols.index(k)]))] for k in show}|{'n':len(v)}
def match(te,o,y,feats,k=10,rmax=2.5,kmin=3):
    """Mean difference with the k nearest controls; host-clustered errors for both sides."""
    te=te.dropna(subset=[y]); o=o.dropna(subset=[y]); F=lambda v:np.column_stack([v[c]/w for c,w in feats]); D,I=cKDTree(F(o)).query(F(te),k=k); ok=(D<rmax).sum(1)>=kmin; te=te[ok]; D,I=D[ok],I[ok]; yo=o[y].to_numpy(float); m=(D<rmax).astype(float); c=(m*yo[I]).sum(1)/m.sum(1); d=te[y].to_numpy(float)-c
    g=pd.DataFrame(dict(h=te.host.to_numpy(),d=d)).groupby('h').d.agg(['sum','size']); v=((g['sum']-d.mean()*g['size'])**2).sum()/len(d)**2; w=np.zeros(len(yo)); np.add.at(w,I.ravel(),(m/m.sum(1)[:,None]).ravel()/len(d)); cv=pd.Series(w*(yo-(w@yo))).groupby(o.host.to_numpy()).sum()
    return dict(diff=r3(100*d.mean()),err=r3(100*np.sqrt(v+(cv**2).sum())),n=len(d),test=r3(100*te[y].mean()),control=r3(100*c.mean()))
# ---------- 1 abundance
obs,A,B=pickle.load(open(W+'ext_abund.pkl','rb')); line=lambda hh:dict(hosts=len(hh),obs=int((obs.n.reindex(hh)>0).sum()),exp=r3((B[hh]>0).sum(1).mean()),err=r3((B[hh]>0).sum(1).std()),az=r3((A[hh]>0).sum(1).mean()),azerr=r3((A[hh]>0).sum(1).std()))
al=obs.index; R['abund']=dict(all=line(al),byN={f'{a}-{b}':line(al[obs.N.between(a,b)]) for a,b in [(4,4),(5,5),(6,7),(8,10),(11,15),(16,30),(31,250)]},mult={k:dict(obs=int((obs.n==k).sum()),exp=r3((B==k).sum(1).mean()),err=r3((B==k).sum(1).std())) for k in (4,5,6,7,8)})
M=np.load(W+'ext_null.npy'); r1=M[:,0]/M[:,1]; r2=M[:,0]/M[:,2]; R['abund']['null']=dict(universes=len(M),incl=[r3(r1.mean()),r3(r1.std())],excl=[r3(r2.mean()),r3(r2.std())],real_ratio=r3(R['abund']['all']['obs']/R['abund']['all']['exp']),p_incl=r3((r1>=R['abund']['all']['obs']/R['abund']['all']['exp']).mean())); R['abund']['extra95']=r3(100*(R['abund']['all']['obs']/R['abund']['all']['exp']+1.96*r1.std()-1))
touch=set(pd.read_pickle(W+'ext.pkl').pipe(lambda x:x.host[x.eligible&x.objid.isin(hmcg_members().objid)])); R['abund']['no_hmcg']=int(((obs.n>0)&~obs.index.isin(touch)).sum()); cgx=pd.read_pickle(W+'ext_cg.pkl'); R['abund']['aligned_hmcg']=[int((obs.n.reindex(cgx.host)>0).sum()),len(cgx)]
# ---------- 2 orbit model (speeds calibrated on ordinary satellites)
z=np.load(W+'orb_vs.npz'); S=pd.read_pickle(W+'orb_vs_sat.pkl'); L=z['L']; o=np.argsort(L); w=np.cumsum(L[o])/L.sum(); wl=lambda p:r3(L[o][np.searchsorted(w,p)]); age=z['age']; c=S[S.cg]; v=pd.read_csv(W+'orb_variants.csv')
R['orbit']=dict(ncg=r3(z['duty'].sum()),age=[r3(np.quantile(age,p)) for p in (.16,.5,.84)],dur=[wl(.16),wl(.5),wl(.84)],older1=r3(100*(age>1).mean()),older2=r3(100*(age>2).mean()),r3d=r3(c.r3.median()),R=r3(c.R.median()),r3_2R=r3(100*(c.r3>2*c.R).mean()),r3_400=r3(100*(c.r3>400).mean()),speed=[r3(x) for x in z['F']],variants={t.tag:dict(ncg=r3(t.ncg),dur=r3(t.lw50),age=r3(t.age50)) for t in v.itertuples()})
qq=S[S.inq]; Xm=np.column_stack([np.ones(len(qq)),qq.comp.astype(float),(qq.nb==0).astype(float),np.log10(qq.N)]+[np.log10(qq.R.clip(lower=15))**k for k in (1,2,3)]); R['orbit']['exposure']={x:r3(x*np.linalg.lstsq(Xm,qq[c_],rcond=None)[0][1]) for c_,x in (('c1',1),('c2',2),('c4',4))}
s=pd.read_pickle(W+'ext_s3.pkl'); x=pd.read_pickle(W+'ext.pkl'); bz=x[x.rank_M==1].set_index('host').z; s['dv']=299792.458*(s.z-s.host.map(bz))/(1+s.host.map(bz)); s['v200']=np.sqrt(4.30091e-6*10**s.halo/s.r200); s['cgl']=(s.set!='')|((s.rkR<=s.h_n-1)&(s.h_n>0)); R['orbit']['dv']=dict(model=r3(c.adv.median()),observed=r3(s[s.cgl].dv.abs().median()),model_v200=r3((c.adv/c.v200).median()),observed_v200=r3((s[s.cgl].dv.abs()/s[s.cgl].v200).median()))
# ---------- 3 two-by-two design and neighbours
q=pd.read_pickle(W+'ext_q3.pkl'); q['lNN']=np.log10(q.Nelig/6); Bc=['mm','mm2','zz','MB','lr','lr2']; fm=dict(tous=q.m0>0,bas=q.m0<10,moyen=q.m0.between(10,10.5),haut=q.m0>10.5); R['cells']={'hosts':q.groupby('host')[['compact','iso']].first().value_counts().pipe(lambda v:{f'{int(a)}{int(b)}':int(n) for (a,b),n in v.items()})}
R['two']={k:{y:dict(base=ame(q[m],y,Bc,['compact','iso']),rich=ame(q[m],y,Bc+['lNN'],['compact','iso'])) for y in ('E','Q','Qc')} for k,m in fm.items()}
low=q[q.m0<10]; R['raw_cells']={y:{f'{int(a)}{int(b)}':[r3(100*g[y].mean()),int(g[y].notna().sum())] for (a,b),g in low.groupby(['compact','iso'])} for y in ('Q','Qc')}
pas=s[(s.Qc==1)&s.m0.between(9.3,11.3)]; cp=np.polyfit(pas.m0,pas.M_r,1); q['Mp']=np.polyval(cp,q.m0)-q.M_BGG; R['complete']={k:{y:ame(q[m&(q.Mp<2.8)],y,Bc,['compact','iso']) for y in ('Q','Qc')} for k,m in (('bas',q.m0<10),('moyen',q.m0.between(10,10.5)))}
cq=q[q.Mp<2.8]; R['redshift']={k:{y:ame(cq[m(cq)],y,Bc,['compact','iso']) for y in (('Qc','Q') if k=='z<=0.0452' else ('Qc',))} for k,m in (('tous',lambda v:v.zb>0),('z<=0.0452',lambda v:v.zb<=.0452),('z>0.0452',lambda v:v.zb>.0452))}; R['redshift']['complete_pct_below10']={f'{a}-{b}':r3(100*(q[(q.m0<10)&q.zb.between(a,b)].Mp<2.8).mean()) for a,b in ((0,.03),(.03,.0452),(.0452,.06),(.06,.09))}; R['redshift']['rich']={k:ame(cq[m(cq)],'Qc',Bc+['lNN'],['compact','iso']) for k,m in (('tous',lambda v:v.zb>0),('z<=0.0452',lambda v:v.zb<=.0452),('z>0.0452',lambda v:v.zb>.0452))}
low=q[q.m0<10]; R['placebo']={y:lodds(low,y,Bc+['lrg','lin','lex','lpl'],['lin','lex','lpl']) for y in ('Q','Qc')}
low=low.assign(nt=low.i1000+low.x1000,lt=np.log10(1+low.i1000+low.x1000)); R['nbins']=[]
for a,b in [(0,1),(2,3),(4,6),(7,12),(13,400)]:
    for y in ('Qc','Q'):
        for k in (1,0): g=low[low.nt.between(a,b)&(low.r<300)&(low.compact==k)].dropna(subset=[y]); p=g[y].mean(); h=g.groupby('host')[y].agg(['sum','size']); R['nbins'].append(dict(a=a,b=b,y=y,compact=k,n=len(g),f=r3(100*p),e=r3(100*np.sqrt(((h['sum']-p*h['size'])**2).sum())/len(g)),x=r3(g.nt.mean())))
R['nbr_test']={y:lodds(low[low.r<300],y,Bc+['lt','compact'],['lt','compact']) for y in ('Q','Qc')}
R['stress']={}; 
for nm,g,y in [('reference',low,'Qc'),('reference (MPA)',low,'Q')]: R['stress'][nm]=ame(g,y,Bc,['compact','iso'])
h764=set(load()['pc'].host); low=low.assign(u=299792.458*(low.z-low.host.map(bz)).abs()/(1+low.zb)/np.sqrt(4.30091e-6*10**low.halo/low.r200))
for nm,g in [('764 hotes du papier',low[low.host.isin(h764)]),('autres hotes',low[~low.host.isin(h764)]),('R<150 kpc',low[low.r<150]),('N=4',low[low.Nelig==4]),('N=5-8',low[low.Nelig.between(5,8)]),('N>8',low[low.Nelig>8]),('z<0.03',low[low.zb<.03]),('0.03<z<0.0452',low[low.zb.between(.03,.0452)]),('z>0.0452',low[low.zb>.0452]),('dv<0.8 v200',low[low.u<.8])]: R['stress'][nm]=ame(g,'Qc',Bc,['compact','iso'])
for a in (2,3,4,5): low[f'i{a}t']=(low.q_near>=a).astype(float); R['stress'][f'isolement {a} theta_G']=ame(low,'Qc',Bc,['compact',f'i{a}t'])
# ---------- 4 replication and closure by matching
f=q.groupby('host')[['compact','iso']].first(); s['compact']=s.host.map(f.compact); s['iso']=s.host.map(f.iso); s['lR_']=np.log10(s.r.clip(lower=15)); s['lN_']=np.log10(s.Nelig); b=[('m0',.12),('lR_',.1),('M_BGG',.35),('zb',.007)]; plain=s[~s.host.isin(touch)&(s.h_n==0)]
sets={'A':s.set=='A paper 75','B':s.set=='B HMCG outside volume','C':s.set=='C CG-like, not in HMCG','B+C':s.set.isin(['B HMCG outside volume','C CG-like, not in HMCG']),'A+B+C':s.set!=''}; mb=[('bas',lambda v:v.m0<10),('moyen',lambda v:v.m0.between(10,10.5,inclusive='left')),('haut',lambda v:v.m0>=10.5)]
R['repl']={k:{m:{y:match(s[i&g(s)],plain[g(plain)],y,b) for y in ('Q','Qc')} for m,g in mb} for k,i in sets.items()}; R['repl_rich']={m:{y:match(s[(s.set!='')&g(s)],plain[g(plain)],y,b+[('lN_',.1)]) for y in ('Q','Qc')} for m,g in mb}; R['sets']={k:[int(s[i].host.nunique()),int(i.sum())] for k,i in sets.items()}
b2=[('m0',.12),('lR_',.12),('M_BGG',.4),('zb',.008)]; inn=(~s.cgl)&(s.h_n==0)&(s.rkR<=3); G=dict(CG=s.cgl,iso_lache=inn&(s.iso==1)&(s.compact==0),non_iso_lache=inn&(s.iso==0)&(s.compact==0),compact_non_iso=inn&(s.iso==0)&(s.compact==1)); R['closure']={f'{a} vs {c_}':{y:match(s[G[a]&(s.m0<10)],s[G[c_]&(s.m0<10)],y,b2) for y in ('Q','Qc')} for a,c_ in [('CG','iso_lache'),('CG','non_iso_lache'),('CG','compact_non_iso'),('iso_lache','non_iso_lache'),('compact_non_iso','non_iso_lache')]}

# ---------- 4b mass dependence of the star-formation contrasts in independent groups
sp=pd.read_pickle(W+'ext_spec.pkl'); sp['lR_']=np.log10(sp.r.clip(lower=15)); sp['m0_']=sp.lgm; ds=load()['pc'].drop_duplicates('objid').set_index('objid'); po=sp[~sp.host.isin(touch)&(sp.n_like==0)]; bm=[('m0_',.12),('lR_',.1),('M_BGG',.35),('zb',.007)]; ss={'A':sp.set=='A paper 75','B+C':sp.set.isin(['B HMCG outside volume','C CG-like, not in HMCG'])}
def mlin(te,y):
    v=pd.concat([po.assign(g=0.),te.assign(g=1.)]).dropna(subset=[y]); v['gm']=v.g*(v.lgm-10); v['mm']=v.lgm-10; v['mm2']=v.mm**2; v['lr']=np.log10(v.r.clip(lower=15)/120); v['lr2']=np.maximum(v.lr,0); v['zz']=(v.zb-.03)/.01; v['MB']=v.M_BGG+22.25; c=['mm','mm2','zz','MB','lr','lr2','g','gm']; bi=y!='mpa'; A0=X(v,c); yy=v[y].to_numpy(float); b_=glm(A0,yy,np.ones(len(v)),bi); V=robust_cov(A0,yy,np.ones(len(v)),b_,v.host.to_numpy(),bi); return [r3(b_[-1]),r3(np.sqrt(V[-1,-1])),int((v.g==1).sum())]
def mcont(te,o):   # continuous outcome
    r=match(te.assign(y_=te.mpa/100),o.assign(y_=o.mpa/100),'y_',bm); return dict(diff=r['diff'],err=r['err'],n=r['n'])
R['slopes']={k:{y:mlin(sp[i],y) for y in ('mpa','Q','ha','E')} for k,i in ss.items()}
R['spec']={k:{m:{y:match(sp[i&g(sp)],po[g(po)],y,bm) for y in ('Q','ha','E')}|{'ssfr':mcont(sp[i&g(sp)],po[g(po)])} for m,g in (('bas',lambda v:v.lgm<10),('haut',lambda v:v.lgm>=10))} for k,i in ss.items()}
R['spec_hosts']={k:{m:[int(sp[i&g(sp)].host.nunique()),int((i&g(sp)).sum())] for m,g in (('tous',lambda v:v.lgm>0),('bas',lambda v:v.lgm<10),('haut',lambda v:v.lgm>=10))} for k,i in ss.items()}
# ---------- 5 scale
t=pd.read_csv(W+'scale_all.csv'); R['scale']=t.replace({np.nan:None}).to_dict('records')
# ---------- 6 neighbours and tides
R['tide']={}; e=pd.read_pickle(W+'ext_pairs.pkl'); Bt=['mg','mg2','zz','MB','lNN','lr','c100','mid','close']
def lin(v,y): v=v.dropna(subset=[y]); A0=X(v,Bt); yy=v[y].to_numpy(float); b_=glm(A0,yy,np.ones(len(v)),False); V=robust_cov(A0,yy,np.ones(len(v)),b_,v.host.to_numpy(),False); return {'n':len(v)}|{k:[r3(b_[i]),r3(np.sqrt(V[i,i]))] for k,i in (('<30',-1),('30-60',-2),('60-100',-3))}
R['tide']['dms']=lin(e,'dms'); R['tide']['lew']=lin(e,'lew'); nn=pd.read_pickle(W+'enc_nn.pkl'); c=nn[nn.cg]; R['tide']['model']=dict(proj=r3(c.nn2.median()),d3=r3(c.nn3.median()),f30p=r3(100*(c.nn2<30).mean()),f30=r3(100*(c.nn3<30).mean()),f50=r3(100*(c.nn3<50).mean()),true50=r3(100*(c[c.nn2<30].nn3<50).mean())); near=pickle.load(open(W+'near.pkl','rb')); cg=load()['cg']; a75=pd.Series({k:a[0] for k,a in near.items()}).reindex(cg[cg.sat==1].objid).dropna(); R['tide']['cg75']=dict(n=len(a75),med=r3(a75.median()),f30=r3(100*(a75<30).mean()),f60=r3(100*(a75<60).mean()))
gx=list(range(0,401,5)); cd=lambda a:[r3(100*(np.asarray(a,float)<=v).mean()) for v in gx]; R['tide']['cdf']=dict(x=gx,near75=cd(a75),proj=cd(c.nn2),d3=cd(c.nn3))
rs=q[q.m0<10].groupby('host').r200.first(); rc=s[s.h_n>0].groupby('host').h_rg.first(); R['sizes']=dict(r200=[r3(v) for v in rs.quantile([.16,.5,.84])],cg=[r3(v) for v in rc.quantile([.16,.5,.84])])
# ---------- 6b surroundings of isolated cores
R['surround']=json.load(open(W+'surround.json')); R['clusters']=json.load(open(W+'clusters.json')); R['highmass']=json.load(open(W+'highmass.json')); R['faint']=json.load(open(W+'faint.json')); R['interlopers']=json.load(open(W+'interlopers.json')); R['bggcg']=json.load(open(W+'bggcg.json'))
# ---------- 7 density
d=load(); cf=pd.read_pickle(W+'ext_conf.pkl'); rq=cf[cf.n==4].set_index('host').rg; rr=cf.set_index(['host','n']).rg; nv=lambda n,r:np.log10(n/(4/3*np.pi*(r/1000)**3)); br=d['broad']; br=br[br.sat==1].copy() if 'sat' in br else br[br.rank_M>1].copy(); br['ln']=nv(4,br.host.map(rq)); R['dens']=dict(bins=[],pts={})
def frac(v): v=v.dropna(subset=['E']); p=v.E.mean(); h=v.groupby('host').E.agg(['sum','size']); return [r3(100*p),r3(100*np.sqrt(((h['sum']-p*h['size'])**2).sum())/len(v)),len(v)]
for a,b_ in [(0,1),(1,1.5),(1.5,2),(2,2.5),(2.5,3.5)]: w=br[br.ln.between(a,b_)]; R['dens']['bins'].append([r3(w.ln.median())]+frac(w))
for k,t_ in (('CG',d['cg']),('coeurs',d['cores'])): sv=t_[t_.rank_M>1] if 'rank_M' in t_ else t_[t_.sat==1]; hn=t_.groupby('host').n.first(); dn=np.array([nv(n,rr.get((h,n),np.nan)) for h,n in hn.items()]); R['dens']['pts'][k]=[r3(np.nanmedian(dn))]+frac(sv)
# ---------- 8 the paper's own samples
cc=d['core_configs'].merge(pd.read_pickle('capflags.pkl')[['host','n','isolated','hmcg_like']],on=['host','n'],how='left'); iso=set(cc.host[cc.isolated.astype(bool)]); co=d['cores']; co=co[co.rank_M>1]; g=d['cg']; g=g[g.sat==1]; fr=lambda v:[int(v.Q.sum()),int(v.Q.notna().sum())]; R['paper']=dict(iso=len(iso),like=int(cc.hmcg_like.sum()),CG=fr(g[g.mass<10]),cores_iso=fr(co[co.host.isin(iso)&(co.mass<10)]),cores_non=fr(co[~co.host.isin(iso)&(co.mass<10)]))
json.dump(R,open(ROOT/'results.json','w'),indent=1,ensure_ascii=False); print(json.dumps({k:R[k] for k in ('abund','orbit','cells','raw_cells','complete','placebo','nbr_test','sets','paper','dens','tide')},indent=None,ensure_ascii=False)[:9000])
