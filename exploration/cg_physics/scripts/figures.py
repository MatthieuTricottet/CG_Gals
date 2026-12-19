"""Figures of the physics report, drawn from results.json only."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter
W=Path(__file__).resolve().parent.parent; OUT=W/'figures'; OUT.mkdir(exist_ok=True); R=json.load(open(W/'results.json'))
CG,CO,BL,GR='#B2182B','#C88A00','#0072B2','#009E73'; INK,SEC,GRID,AX='#191919','#555555','#e7e7e7','#b0b0b0'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica Neue','Arial','DejaVu Sans'],'font.size':8.5,'axes.titlesize':9,'axes.titleweight':'bold','axes.titlelocation':'left','axes.labelsize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.edgecolor':AX,'axes.linewidth':.7,'axes.labelcolor':INK,'text.color':INK,'xtick.color':SEC,'ytick.color':SEC,'xtick.major.size':0,'ytick.major.size':0,'xtick.minor.size':0,'ytick.minor.size':0,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':.6,'axes.axisbelow':True,'legend.frameon':False,'savefig.dpi':200,'pdf.fonttype':42,'axes.unicode_minus':True,'mathtext.fontset':'custom','mathtext.rm':'Helvetica Neue','mathtext.it':'Helvetica Neue:italic','mathtext.bf':'Helvetica Neue:bold','mathtext.fallback':'stixsans'})
fr=lambda x,d=0:f'{x:.{d}f}'.replace('.',',').replace('-','−')
comma=FuncFormatter(lambda v,_:f'{v:g}'.replace('.',',').replace('-','−')); sgn=FuncFormatter(lambda v,_:(f'{v:+g}' if v else '0').replace('.',',').replace('-','−'))
def save(fig,name): fig.savefig(OUT/f'{name}.png',bbox_inches='tight',pad_inches=.06,facecolor='white'); fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight',pad_inches=.06); plt.close(fig)
def pt(ax,x,y,e,c,m,horizontal=False,open_=False,ms=6.5,**k):
    ax.errorbar(x,y,**({'xerr':e} if horizontal else {'yerr':e}),fmt=m,ms=ms,color=c,mfc='white' if open_ else c,mec=c if open_ else 'white',mew=1.3 if open_ else .8,elinewidth=1.4,capsize=0,zorder=3,**k)
# ---- Fig. 2 : abundance
A=R['abund']; fig,ax=plt.subplots(1,2,figsize=(7.1,2.75),gridspec_kw=dict(width_ratios=[1.55,1],wspace=.24))
lab=['4','5','6–7','8–10','11–15','16–30','≥ 31']; v=list(A['byN'].values()); x=np.arange(len(v))
for i,d in enumerate(v): ax[0].bar(i,2*d['err'],bottom=d['exp']-d['err'],width=.56,color='#cfd3d8',zorder=1); ax[0].plot([i-.28,i+.28],[d['exp']]*2,color=SEC,lw=1.4,zorder=2)
ax[0].plot(x,[d['obs'] for d in v],'o',ms=7.5,color=CG,mec='white',mew=1,zorder=3); ax[0].set_xticks(x,lab); ax[0].set_ylim(0,108); ax[0].set_xlabel("Nombre de membres éligibles de l'hôte"); ax[0].set_ylabel('Groupes hébergeant une\nconfiguration de type Hickson'); ax[0].grid(axis='x',visible=False)
ax[0].set_title(f"a  Au total : {A['all']['obs']} observés, {fr(A['all']['exp'])} ± {fr(A['all']['err'])} attendus")
ax[0].plot([],[],'o',ms=7.5,color=CG,mec='white',label='observés'); ax[0].bar(0,0,color='#cfd3d8',label='attendus par tirage au hasard (± 1σ)'); ax[0].legend(loc='upper right',handlelength=1.2,borderaxespad=0)
m=A['mult']; k=list(m); 
for i,n in enumerate(k): d=m[n]; ax[1].bar(i,2*d['err'],bottom=max(d['exp']-d['err'],.12),width=.56,color='#cfd3d8',zorder=1) if d['exp']-d['err']>.12 else ax[1].bar(i,d['exp']+d['err']-.12,bottom=.12,width=.56,color='#cfd3d8',zorder=1); ax[1].plot([i-.28,i+.28],[d['exp']]*2,color=SEC,lw=1.4,zorder=2)
ax[1].plot(range(len(k)),[m[n]['obs'] for n in k],'o',ms=7.5,color=CG,mec='white',mew=1,zorder=3); ax[1].set_yscale('log'); ax[1].set_ylim(.5,500); ax[1].yaxis.set_major_formatter(comma); ax[1].yaxis.set_minor_formatter(NullFormatter()); ax[1].set_xticks(range(len(k)),k); ax[1].set_xlabel('Multiplicité de la configuration'); ax[1].set_title('b  Par multiplicité'); ax[1].grid(axis='x',visible=False); save(fig,'fig2_abondance')
# ---- Fig. 3 : time scales
O=R['orbit']; fig,ax=plt.subplots(figsize=(7.1,3.0)); rows=[('Temps écoulé depuis le début de la phase',O['age'][0],O['age'][1],O['age'][2],CG),('Durée totale de la phase',O['dur'][0],O['dur'][1],O['dur'][2],CG),None,('Attente avant extinction d’un satellite',2,None,4,BL),('Extinction proprement dite',None,.8,None,BL),('Fusion avec la BGG (paires majeures)',1.5,3.5,6.4,BL),None,('Mémoire de Hα',.003,None,.01,SEC),('Mémoire de D$_n$4000',1,None,2,SEC)]
y=0; yt=[];yl=[]
for r in rows:
    if r is None: y-=.55; continue
    n,a,c,b,col=r
    if a is None: ax.annotate('',xy=(c*.36,y),xytext=(c,y),arrowprops=dict(arrowstyle='-|>',color=col,lw=2,shrinkA=0,shrinkB=0)); ax.plot([c,c],[y-.2,y+.2],color=col,lw=2); t='< 0,8 Gyr'; xe=c
    else:
        ax.plot([a,b],[y,y],color=col,lw=6,alpha=.32 if c else .55,solid_capstyle='butt'); xe=b
        if c: ax.plot(c,y,'o',ms=8,color=col,mec='white',mew=1)
        t=(f'{fr(c,1 if c>=1 else 2)} Gyr' if c else {'Mémoire de Hα':'$\\lesssim$ 10 Myr'}.get(n,f'{fr(a)}–{fr(b)} Gyr'))
    ax.text(xe*1.12,y,t,va='center',fontsize=8,color=INK); yt.append(y); yl.append(n); y-=1
ax.set_yticks(yt,yl,color=INK); ax.set_xscale('log'); ax.set_xlim(.0025,22); ax.set_xticks([.01,.1,1,10]); ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:{.01:'10 Myr',.1:'100 Myr',1:'1 Gyr',10:'10 Gyr'}.get(round(v,3),''))); ax.xaxis.set_minor_formatter(NullFormatter()); ax.grid(axis='y',visible=False); ax.set_ylim(y+.4,.9); ax.spines['left'].set_visible(False)
for yy,tt,cc in ((.62,'PHASE COMPACTE (modèle d’orbites)',CG),(yt[2]+.62,'TRANSFORMATIONS',BL),(yt[5]+.62,'TRACEURS',SEC)): ax.text(.0027,yy-.02,tt,fontsize=7.5,fontweight='bold',color=INK,va='center'); ax.plot([.00252,.00252],[yy-.17,yy+.13],color=cc,lw=3,clip_on=False)
save(fig,'fig3_horloges')
# ---- Fig. 4 : compactness or isolation
fig,ax=plt.subplots(2,2,figsize=(7.2,6.0),gridspec_kw=dict(wspace=.34,hspace=.42)); ax=ax.ravel(); T=R['two']
items=[('Éteints, couleur\n< 10¹⁰ M$_\\odot$',T['bas']['Qc']['base']),('Éteints, spectres\n< 10¹⁰ M$_\\odot$',T['bas']['Q']['base']),('Classe E\n< 10¹⁰ M$_\\odot$',T['bas']['E']['base']),('Éteints, spectres\ntoutes masses',T['tous']['Q']['base']),('Classe E\ntoutes masses',T['tous']['E']['base'])]
for i,(n,d) in enumerate(items): pt(ax[0],[d['compact'][0]],[-i+.13],[d['compact'][1]*1.96],CO,'^',True); pt(ax[0],[d['iso'][0]],[-i-.13],[d['iso'][1]*1.96],GR,'D',True,ms=5.5)
ax[0].axvline(0,color=SEC,lw=1); ax[0].set_yticks(-np.arange(len(items)),[a for a,_ in items],color=INK); ax[0].set_ylim(-4.6,.8); ax[0].set_xlabel('Effet sur la fraction (points)'); ax[0].xaxis.set_major_formatter(sgn); ax[0].grid(axis='y',visible=False); ax[0].set_title('a  Deux critères, deux effets')
ax[0].text(.5,.42,'être compact',ha='left',fontsize=8); ax[0].text(items[0][1]['iso'][0],.16,'être isolé',ha='center',fontsize=8)
b=[r for r in R['nbins'] if r['y']=='Qc']; xl=['0–1','2–3','4–6','7–12','≥ 13']
for k,c,mk,dx,nm in ((1,CO,'^',-.09,'cœurs compacts'),(0,BL,'s',.09,'cœurs lâches')): w=[r for r in b if r['compact']==k]; xx=np.arange(5)+dx; ax[1].plot(xx,[r['f'] for r in w],color=c,lw=1.4,alpha=.7,zorder=2); pt(ax[1],xx,[r['f'] for r in w],[r['e'] for r in w],c,mk,label=nm)
ax[1].set_xticks(range(5),xl); ax[1].set_ylim(0,72); ax[1].set_xlabel('Voisins brillants à moins de 1 Mpc'); ax[1].set_ylabel('Satellites éteints (%), < 10¹⁰ M$_\\odot$'); ax[1].grid(axis='x',visible=False); ax[1].legend(loc='upper left',handletextpad=.3,borderaxespad=0); ax[1].set_title('b  Compact ou non, même loi')
P=R['placebo']['Qc']; P2=R['placebo']['Q']
for i,(k,n) in enumerate((('lin','du même hôte'),('lex',"d'un autre groupe"),('lpl','d’arrière-plan\n(placebo)'))): pt(ax[2],[i-.1],[P[k][0]],[P[k][1]*1.96],BL if k!='lpl' else SEC,'o'); pt(ax[2],[i+.1],[P2[k][0]],[P2[k][1]*1.96],BL if k!='lpl' else SEC,'o',open_=True)
ax[2].axhline(0,color=SEC,lw=1); ax[2].set_xticks(range(3),['même\nhôte','autre\ngroupe','arrière-\nplan']); ax[2].set_xlim(-.5,2.5); ax[2].set_ylabel('Effet des voisins (log-cotes par dex)'); ax[2].yaxis.set_major_formatter(sgn); ax[2].grid(axis='x',visible=False); ax[2].set_title('c  Quels voisins ?'); ax[2].plot([],[],'o',color=SEC,ms=6,label='couleurs'); ax[2].plot([],[],'o',color=SEC,mfc='white',mew=1.3,ms=6,label='spectres'); ax[2].legend(loc='lower left',handletextpad=.1,borderaxespad=0)
F=R['faint']; bins=['-25 to -22.4','-22.4 to -21.8','-21.8 to -18']
for i,k in enumerate(bins):
    c_,q_=F[f'M_BGG {k} | Qc'],F[f'M_BGG {k} | Q']; pt(ax[3],[i-.25],[c_[2]],[c_[3]*1.96],GR,'D',ms=5.5); pt(ax[3],[i-.1],[q_[2]],[q_[3]*1.96],GR,'D',open_=True,ms=5.5); pt(ax[3],[i+.1],[c_[0]],[c_[1]*1.96],CO,'^'); pt(ax[3],[i+.25],[q_[0]],[q_[1]*1.96],CO,'^',open_=True)
ax[3].axhline(0,color=SEC,lw=1); ax[3].set_xticks(range(3),['brillante\n(< −22,4)','moyenne','peu lumineuse\n(> −21,8)']); ax[3].set_xlim(-.55,2.55); ax[3].set_ylim(-36,38); ax[3].yaxis.set_major_formatter(sgn); ax[3].grid(axis='x',visible=False); ax[3].set_ylabel('Effet sur les éteints (points)'); ax[3].set_xlabel('Magnitude absolue de la BGG'); ax[3].set_title('d  Surtout autour des BGG peu lumineuses')
ax[3].plot([],[],'^',color=CO,ms=6.5,label='être compact'); ax[3].plot([],[],'D',color=GR,ms=5.5,label='être isolé'); ax[3].legend(loc='upper left',handletextpad=.2,borderaxespad=0,ncol=2,columnspacing=1.2); save(fig,'fig4_isolement')
# ---- Fig. 5 : scales
fig,ax=plt.subplots(1,3,figsize=(7.9,3.0),gridspec_kw=dict(width_ratios=[1.55,.9,1.05],wspace=.46)); t=pd.DataFrame(R['scale'])
for (mm,yy),c,ls,n in ((('M<10','Qc'),CG,'-','< 10¹⁰, couleurs'),(('M<10','Q'),CG,'--','< 10¹⁰, spectres'),(('10-10.5','Qc'),BL,'-','10¹⁰–10¹⁰·⁵'),(('M>10.5','Qc'),SEC,'-','> 10¹⁰·⁵')): w=t[(t['mass']==mm)&(t['y']==yy)]; ax[0].plot(w.a,w['all'],color=c,lw=1.9,ls=ls,label=n)
ax[0].axvspan(R['sizes']['cg'][0],R['sizes']['cg'][2],color='#f3d9dc',alpha=.7,lw=0,zorder=0); ax[0].axvspan(R['sizes']['r200'][0],R['sizes']['r200'][2],color='#d8e6f2',alpha=.8,lw=0,zorder=0); ax[0].text(108,97,'taille\nd’un CG',ha='center',va='top',fontsize=7.5); ax[0].text(432,97,'rayon\ndu halo',ha='center',va='top',fontsize=7.5); ax[0].set_xscale('log'); ax[0].set_xlim(71,3300); ax[0].set_ylim(0,100); ax[0].set_xticks([100,300,1000,3000],['0,1','0,3','1','3']); ax[0].xaxis.set_minor_formatter(NullFormatter()); ax[0].set_xlabel('Rayon où l’on compte les voisins (Mpc)'); ax[0].set_ylabel('Pouvoir prédictif (gain 2Δln L)'); ax[0].set_title('a  Extinction : le halo'); ax[0].legend(loc='upper right',bbox_to_anchor=(1.03,1.0),fontsize=7,handlelength=1.5,labelspacing=.3,borderaxespad=0,handletextpad=.5)
D=R['tide']['dms']; D2=R['tide']['lew']
for i,k in enumerate(('<30','30-60','60-100')): pt(ax[1],[i-.1],[D[k][0]],[D[k][1]*1.96],BL,'o'); pt(ax[1],[i+.1],[D2[k][0]],[D2[k][1]*1.96],BL,'o',open_=True)
ax[1].axhline(0,color=SEC,lw=1); ax[1].set_xticks(range(3),['< 30','30–60','60–100']); ax[1].set_xlim(-.5,2.5); ax[1].yaxis.set_major_formatter(sgn); ax[1].set_xlabel('Plus proche voisin projeté (kpc)'); ax[1].set_ylabel('Excès de formation stellaire (dex)'); ax[1].set_title('b  Marées : < 60 kpc'); ax[1].grid(axis='x',visible=False); ax[1].plot([],[],'o',color=BL,ms=6,label='sSFR'); ax[1].plot([],[],'o',color=BL,mfc='white',mew=1.3,ms=6,label='EW(Hα)'); ax[1].legend(loc='upper right',handletextpad=.1,borderaxespad=0)
cdf=R['tide']['cdf']
for k,col,ls,n in (('near75',CG,'-','projeté, 75 CG'),('proj',SEC,'--','projeté, modèle'),('d3',BL,'-','réel (3D), modèle')): ax[2].plot(cdf['x'],cdf[k],color=col,ls=ls,lw=1.9,label=n)
ax[2].axvspan(0,60,color='#e9edf0',lw=0,zorder=0); ax[2].set_xlim(0,400); ax[2].set_ylim(0,100); ax[2].set_xlabel('Plus proche voisin (kpc)'); ax[2].set_ylabel('Satellites de CG plus proches (%)'); ax[2].set_title('c  Peu de vrais voisins'); ax[2].legend(loc='lower right',fontsize=7.5,handlelength=1.6,borderaxespad=.2); save(fig,'fig5_echelles')
# ---- Fig. 1 : replication of the star-formation contrasts
fig,ax=plt.subplots(1,3,figsize=(7.2,2.65),gridspec_kw=dict(wspace=.42)); Sx=R['spec']
for j,(y,n,f) in enumerate((('Q','Satellites éteints (points)',1),('ha','Hα fort (points)',1),('ssfr','log sSFR (dex)',1))):
    for i,m in enumerate(('bas','haut')):
        a,b_=Sx['A'][m][y],Sx['B+C'][m][y]; pt(ax[j],[i-.11],[a['diff']],[a['err']*1.96],CG,'o',ms=7); pt(ax[j],[i+.11],[b_['diff']],[b_['err']*1.96],CG,'o',open_=True,ms=6.5)
    ax[j].axhline(0,color=SEC,lw=1); ax[j].set_xlim(-.5,1.5); ax[j].set_xticks([0,1],['< 10¹⁰ M$_\\odot$','≥ 10¹⁰ M$_\\odot$']); ax[j].set_ylabel('CG − satellites ordinaires' if j==0 else ''); ax[j].yaxis.set_major_formatter(sgn); ax[j].grid(axis='x',visible=False); ax[j].set_title('abc'[j]+'  '+n)
ax[0].plot([],[],'o',color=CG,ms=7,label='groupes compacts du papier'); ax[0].plot([],[],'o',color=CG,mfc='white',mew=1.3,ms=6.5,label=f"{R['spec_hosts']['B+C']['tous'][0]} autres groupes compacts"); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncols=2,bbox_to_anchor=(.5,1.08)); save(fig,'fig1_replication')
# ---- Fig. 6 : morphology-density
fig,ax=plt.subplots(figsize=(4.6,3.0)); d=R['dens']; b=np.array(d['bins'],float); ax.plot(b[:,0],b[:,1],color=BL,lw=1.4,alpha=.6); pt(ax,b[:,0],b[:,1],b[:,2],BL,'s',label='quartets ordinaires (622 hôtes)'); p=d['pts']; pt(ax,[p['coeurs'][0]+.045],[p['coeurs'][1]],[p['coeurs'][2]],CO,'^',ms=8,label='138 cœurs appariés'); pt(ax,[p['CG'][0]-.045],[p['CG'][1]],[p['CG'][2]],CG,'o',ms=8,label='75 groupes compacts'); ax.set_xlabel('log densité apparente (Mpc⁻³), comme si le groupe était sphérique'); ax.set_ylabel('Satellites de classe E (%)'); ax.set_ylim(25,65); ax.xaxis.set_major_formatter(comma); ax.legend(loc='upper left',handletextpad=.4); save(fig,'fig6_densite')
print('figures written to',OUT)
