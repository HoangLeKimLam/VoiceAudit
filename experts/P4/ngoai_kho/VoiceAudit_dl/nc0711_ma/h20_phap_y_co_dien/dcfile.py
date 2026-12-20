"""Bay bo sinh: |DC| ca tep, tep 'ky' vs tep that (goc). Tham do."""
import json, os, random, numpy as np, soundfile as sf
from helpers import B, V4, auc
random.seed(4)
for s in ['natvi','naten']:
    m=[i for i in json.load(open(f'{B}/data_labels/v6/{s}/manifest.json')) if not i['meta'].get('lockbox') and i['cfg']=='goc']
    def dc(k):
        it=[i for i in m if i['kind'] in k]; random.shuffle(it)
        return [abs(float(sf.read(os.path.normpath(os.path.join(V4,i['wav'])),dtype='int16')[0].astype(float).mean())) for i in it[:150]]
    r=dc(('nguyen_ban',)); 
    for k in [('xoa_loi_ky','ghep_thay_ky','ghep_chen_ky'),('xoa_loi','ghep_thay','ghep_chen')]:
        e=dc(k); thr=np.percentile(r,99.5)
        print(f'{s} {k[0]:11s}.. |DC| AUC vs that={auc(e,r):.3f}  >p99,5 that={np.mean(np.array(e)>thr):.3f}')
