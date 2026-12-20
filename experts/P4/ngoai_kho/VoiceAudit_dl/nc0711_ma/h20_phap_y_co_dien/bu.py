"""Luoc cuc bo co bu cho verify_v1 khong? (ghep thuong / vung, natvi+naten goc). Nguong xap xi: p99,5 max tep that (nguyen_ban goc, moi fold)."""
import json, os, numpy as np, pickle, random
from helpers import load, wins, rel, span_max, B
import warnings; warnings.filterwarnings('ignore')
V=pickle.load(open(B+'/experts/P4/verify_v1/oof_verify_v1.pkl','rb'))
random.seed(2)
for s in ['natvi','naten']:
    m=[i for i in json.load(open(f'{B}/data_labels/v6/{s}/manifest.json')) if not i['meta'].get('lockbox') and i['cfg']=='goc']
    real=[i for i in m if i['kind']=='nguyen_ban' and i['id'] in V]
    vthr=np.percentile([float(np.max(V[i['id']][:,0])) for i in real],99.5)
    rs=random.sample(real,min(300,len(real))); rm=[]
    for i in rs:
        c=wins(load(i)); r=rel(c); rm.append(np.nanmax(r) if not np.all(np.isnan(r)) else 0)
    cthr=np.nanpercentile(rm,99.5)
    for kinds in [('ghep_thay','ghep_chen'),('ghep_thay_vung','ghep_chen_vung')]:
        it=[i for i in m if i['kind'] in kinds and i['id'] in V]; it=random.sample(it,min(300,len(it)))
        vh=[];ch=[]
        for i in it:
            e=i['meta']['edits'][0]; a,b=e['start']-0.5,e['end']+0.5
            p=V[i['id']][:,0].astype(float); t=(np.arange(len(p))+0.5)*0.02
            k=(t>=a)&(t<=b); vh.append(bool(k.any() and p[k].max()>vthr))
            c=wins(load(i)); r=rel(c); v=span_max(c,r,a,b); ch.append(bool(v==v and v>cthr))
        vh=np.array(vh); ch=np.array(ch)
        print(f'{s} {kinds[0]:15s} n={len(it)} verify_v1 bat={vh.mean():.3f}  luoc bat={ch.mean():.3f}  luoc bat & verify truot={np.mean(ch&~vh):.3f}  OR={np.mean(ch|vh):.3f}')
