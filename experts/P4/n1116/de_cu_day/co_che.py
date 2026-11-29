import sys,os,pickle,numpy as np
sys.path.insert(0,'.')
from experts.P4 import common as C
from experts.P4.n1116.de_cu_day import chan as CH, day as DY
G=DY.tep_goc(); R=CH.nap_luoi(); H=pickle.load(open(os.path.join(C.OOF_DIR,'h6i8f_vft4v.pkl'),'rb'))
for lg in ('vi','en'):
    S=CH.z_fold(R,G,[0,1,2],lg)
    that=[i for i in S if G[i]['real'] and not (lg=='vi' and G[i]['meta'].get('source')=='vss')]
    mx=np.array([S[i].max() for i in that]); tS=np.quantile(mx,0.995,method='higher')
    off=[];top=[]
    for i in that:
        ts,_=R[i]; k=int(S[i].argmax()); h=np.asarray(H[i],np.float32)[:,1]; t=ts[k]
        hv=h[max(0,t-5):t+6].max(); off.append(hv<0.02)
    off=np.array(off); q=mx>=np.quantile(mx,0.9)
    print(lg, f"tep that {len(that)}: vi tri max S khong co ung vien cu (h<0.02 +-0,1s): tat ca {off.mean():.3f}, top 10% max S {off[q].mean():.3f}")
