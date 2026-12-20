"""h20: luoc histogram cuc bo + buoc DC tai moi noi vs tep that cung vi tri. Tham do, khong phai so chinh thuc."""
import json, os, sys, numpy as np, soundfile as sf, random, pickle
from fs import comb
from sklearn.metrics import roc_auc_score
from helpers import *
cfg=sys.argv[1] if len(sys.argv)>1 else 'goc'; N=int(sys.argv[2]) if len(sys.argv)>2 else 100
random.seed(1); out={}
for s in ['natvi','naten']:
    m=[i for i in json.load(open(f'{B}/data_labels/v6/{s}/manifest.json')) if not i['meta'].get('lockbox') and i['cfg']==cfg]
    real=[i for i in m if i['kind']=='nguyen_ban']; random.shuffle(real); real=real[:250]
    R=[]
    for i in real:
        y=load(i); c=wins(y)
        if len(c)==0: continue
        R.append((len(y)/SR, c, rel(c), y))
    rmax=[np.nanmax(r) if not np.all(np.isnan(r)) else 0 for _,_,r,_ in R]
    thr=np.nanpercentile(rmax,99.5)
    print(f'== {s} cfg={cfg}: that n={len(R)}; nguong luoc_rel(max tep) 99,5% = {thr:.2f}')
    for grp in ['ghep_thay','ghep_chen','xoa_loi']:
        for lv in ['', '_ky', '_vung']:
            it=[i for i in m if i['kind']==grp+lv]; random.shuffle(it)
            P=[];C=[];hit=[];Dp=[];Dc=[];fmax=[]
            for i in it[:N]:
                y=load(i); c=wins(y)
                if len(c)==0: continue
                r=rel(c); e=i['meta']['edits'][0]
                ts=[e['joint']] if grp=='xoa_loi' else [e['start'],e['end']]
                a,b=min(ts)-0.5,max(ts)+0.5
                v=span_max(c,r,a,b); P.append(v)
                hit.append(v>thr if v==v else False)
                for t in ts: Dp.append(dct(y,t))
                # doi chung: tep that ngau nhien du dai, cung vi tri
                cand=[x for x in R if x[0]>b+0.3]
                if cand:
                    L,cc,rr,yy=random.choice(cand)
                    C.append(span_max(cc,rr,a,b))
                    for t in ts: Dc.append(dct(yy,t))
            dthr=np.nanpercentile(Dc,99.5) if len(Dc) else np.nan
            print(f'  {grp+lv:15s} n={len(P):3d} luoc AUC={auc(P,C):.3f} bat@99,5%tep={np.mean(hit):.3f} | DC t-step AUC={auc(Dp,Dc):.3f} >p99,5 doichung={np.nanmean(np.array(Dp)>dthr):.3f}')
            out[(s,grp+lv)]=dict(P=P,C=C,Dp=Dp,Dc=Dc)
pickle.dump(out,open(f'local2_{cfg}.pkl','wb'))
