# Tham do 3: bo sinh CUA NHOM (natvi/naten xoa_loi*, cfg goc, khong VSS) va bo noi khop p4_xoakhop_mophong do bang CUNG dau hieu khong hoc cua tham do 2
import json, os, sys, numpy as np, soundfile as sf, collections
sys.argv=['x']; exec(open('/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h16_bo_sinh_thuc_te/p2_thang_kho.py').read().split("rows={s:[]")[0])
from sklearn.metrics import roc_auc_score
neg=[]; 
for s,n in (('natvi',130),('naten',130)):
    for e in pick(s,n):
        x,sr=sf.read(os.path.normpath(V4+e['wav']),dtype='float32')
        for p in pauses(x): neg.append(cues(x,int((p[0]+p[1])/2*SR)))
neg=np.array(neg)
def lvl(k): return 'ky' if k.endswith('_ky') else 'vung' if k.endswith('_vung') else 'thuong'
grp=collections.defaultdict(list); lev=collections.defaultdict(list)
for s in ('natvi','naten'):
    m=[e for e in json.load(open(B+f'data_labels/v6/{s}/manifest.json')) if e['kind'].startswith('xoa_loi') and e['cfg']=='goc' and e['meta'].get('source')!='vss' and 'lockbox' not in e['meta']]
    rng.shuffle(m)
    for e in m[:260]:
        x,sr=sf.read(os.path.normpath(V4+e['wav']),dtype='float32')
        d=fr_db(x); ref=np.quantile(d,0.95)
        for ed in e['meta']['edits']:
            if ed.get('sub')!='cat_bo': continue
            i=int(ed['joint']*SR); key=(lvl(e['kind']),ed.get('fade_ms'))
            grp[key].append(cues(x,i)); lev[key].append(d[min(len(d)-1,int(ed['joint']/0.01))]-ref)
mx=json.load(open(B+'data_labels/v6/p4_xoakhop_mophong/manifest.json'))
for e in mx:
    if 'lockbox' in e['meta']: continue
    for ed in e['meta'].get('edits',[]):
        if ed.get('sub')=='cat_bo':
            x,sr=sf.read(os.path.normpath(os.path.join(B,'data_labels/v6/p4_xoakhop_mophong',e['wav'])) if not os.path.isabs(e['wav']) else e['wav'],dtype='float32') if os.path.exists(os.path.normpath(os.path.join(B,'data_labels/v6/p4_xoakhop_mophong',e['wav']))) else sf.read(os.path.normpath(V4+e['wav']),dtype='float32')
            d=fr_db(x); key=('xoakhop_mophong','sox'); grp[key].append(cues(x,int(ed['joint']*SR))); lev[key].append(d[min(len(d)-1,int(ed['joint']/0.01))]-np.quantile(d,0.95))
for key in sorted(grp,key=str):
    P=np.array(grp[key]); X=np.r_[P,neg]; Y=np.r_[np.ones(len(P)),np.zeros(len(neg))]
    au=[roc_auc_score(Y,X[:,k]*(-1 if k==0 else 1)) for k in range(5)]
    pr=cross_val_predict(LogisticRegression(max_iter=2000,class_weight='balanced'),(X-X.mean(0))/X.std(0),Y,cv=5,method='predict_proba')[:,1]
    print(f'{str(key):28s} n={len(P):3d} muc_tai_moi(trung vi,dB so p95)={np.median(lev[key]):6.1f} '+' '.join(f'{c}={v:.3f}' for c,v in zip(CN,au))+f' | logistic AUC={roc_auc_score(Y,pr):.3f} TPR@0.5%={np.mean(pr[Y==1]>=np.quantile(pr[Y==0],0.995)):.2f}')
