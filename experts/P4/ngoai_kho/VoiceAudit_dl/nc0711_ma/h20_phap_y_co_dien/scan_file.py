import json, os, sys, numpy as np, soundfile as sf, random
from fs import comb, odd_frac
B='/data/work/longvnm/local/VoiceAudit_longvnm'
V4=B+'/data_labels/realistic_v4'
random.seed(0)
kinds=['nguyen_ban','nguyen_ban_vsasv','xoa_loi','xoa_loi_ky','xoa_loi_vung','ghep_thay','ghep_thay_ky','ghep_thay_vung','ghep_chen','nen_toan_cuc']
out={}
for s in ['natvi','naten']:
    m=json.load(open(f'{B}/data_labels/v6/{s}/manifest.json'))
    m=[i for i in m if not i['meta'].get('lockbox')]
    for k in kinds:
        it=[i for i in m if i['kind']==k and i['cfg']=='goc']
        random.shuffle(it)
        rows=[]
        for i in it[:60]:
            y,_=sf.read(os.path.normpath(os.path.join(V4,i['wav'])),dtype='int16')
            pk=np.abs(y.astype(int)).max()
            rows.append((comb(y), pk, abs(float(y.mean())), odd_frac(y), (y==0).mean()))
        a=np.array(rows,dtype=float)
        if len(a)==0: continue
        c=a[:,0]
        print(f"{s:6s} {k:17s} n={len(a):3d} comb med={np.nanmedian(c):.2f} p90={np.nanpercentile(c,90):.2f} frac>2={np.nanmean(c>2):.2f}  peak med={np.median(a[:,1]):.0f} p10={np.percentile(a[:,1],10):.0f}  |DC| med={np.median(a[:,2]):.2f}  odd={np.mean(a[:,3]):.3f} zero%={100*np.mean(a[:,4]):.2f}")
