"""2x2 design: for the innermost quartet..octet of every host, is it compact (mu<=26.33)? is it isolated (3 theta_G)?"""
from base import *
sys.path.insert(0,str(HERE))
from hcg import *
import multiprocessing as mp

def job(a):
    h,q=a; xy=q['p']; mag=q['mag']; cz=q['cz']; R=np.hypot(*xy.T); o=np.argsort(R); xy,mag,cz=xy[o],mag[o],cz[o]; out=[]
    for n in range(4,min(len(mag),8)+1):
        P=xy[None,:n]; c,r=circles(P); c=c[0]; r=r[0]; rb=mag[:n].min(); vm=np.median(cz[:n]); mu=-2.5*np.log10(np.sum(10**(-.4*mag[:n]))/(np.pi*r**2)); conc=np.abs(cz[:n]-vm).max()<=1000
        nb=0; near=np.inf
        if len(mag)>n:
            s=np.hypot(*(xy[n:]-c).T); k=(mag[n:]<=rb+2.7)&(np.abs(cz[n:]-vm)<=1000); nb+=(k&(s<3*r)).sum(); near=min(near,s[k].min()/r if k.any() else np.inf)
        if len(q['ext']):
            s=np.hypot(*(q['ext']-c).T); k=(q['edm']<=(rb-mag.min())+2.7)&(np.abs(q['ecz']-vm)<=1000); nb+=(k&(s<3*r)).sum(); near=min(near,s[k].min()/r if k.any() else np.inf)
        out.append((h,n,r*q['kpc'],mu,conc,nb,near,(mag[:n].max()<=rb+3.05)))
    return out
if __name__=='__main__':
    dat=pickle.load(open(W+'ext_hostdat.pkl','rb'))
    with mp.get_context('spawn').Pool(10) as p: R=sum(p.map(job,list(dat.items()),chunksize=20),[])
    f=pd.DataFrame(R,columns=['host','n','rg','mu','conc','nb','near','mag3']); f.to_pickle(W+'ext_conf.pkl'); q=f[f.n==4]; print('quartets: compact',(q.mu<=26.33).sum(),' isolated',(q.nb==0).sum(),' both',((q.mu<=26.33)&(q.nb==0)).sum()); print(pd.crosstab(q.mu<=26.33,q.nb==0)); print(q.groupby([q.mu<=26.33,q.nb==0]).rg.median())
