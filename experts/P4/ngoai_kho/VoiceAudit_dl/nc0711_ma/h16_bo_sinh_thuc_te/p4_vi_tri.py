# Tham do 4: moi noi xoa cua bo sinh nhom nam trong khoang lang hay trong dong loi? (muc lon nhat +-60 ms quanh moi, dB so p95 cua tep)
import json, os, numpy as np, soundfile as sf, collections
B='/data/work/longvnm/local/VoiceAudit_longvnm/'; V4=B+'data_labels/realistic_v4/'
def fr_db(x,h=160):
    n=len(x)//h; return 20*np.log10(np.sqrt((x[:n*h].reshape(n,h)**2).mean(1))+1e-7)
def lvl(k): return 'ky' if k.endswith('_ky') else 'vung' if k.endswith('_vung') else 'thuong'
rng=np.random.default_rng(3); R=collections.defaultdict(list)
for s in ('natvi','naten'):
    m=[e for e in json.load(open(B+f'data_labels/v6/{s}/manifest.json')) if e['cfg']=='goc' and e['meta'].get('source')!='vss' and 'lockbox' not in e['meta']
       and (e['kind'].startswith('xoa_loi') or e['kind'].startswith('ghep_thay') or e['kind'].startswith('ghep_chen'))]
    rng.shuffle(m)
    for e in m[:400]:
        x,_=sf.read(os.path.normpath(V4+e['wav']),dtype='float32'); d=fr_db(x); ref=np.quantile(d,0.95)
        for ed in e['meta']['edits']:
            if not ed.get('level2','').startswith('03') or ed.get('kind')!='segment': continue
            ts=[ed['joint']] if ed.get('sub')=='cat_bo' else [ed['start'],ed['end']]
            for t in ts:
                k=int(t/0.01); w=d[max(0,k-6):k+7]; R[(s[3:],e['kind'].split('_')[0]+'_'+e['kind'].split('_')[1],lvl(e['kind']))].append(w.max()-ref)
mx=json.load(open(B+'data_labels/v6/p4_xoakhop_mophong/manifest.json'))
for e in mx[:200]:
    p=os.path.normpath(os.path.join(B,'data_labels/v6/p4_xoakhop_mophong',e['wav']))
    if not os.path.exists(p): p=os.path.normpath(V4+e['wav'])
    x,_=sf.read(p,dtype='float32'); d=fr_db(x); ref=np.quantile(d,0.95)
    for ed in e['meta'].get('edits',[]):
        if ed.get('kind')!='segment': continue
        ts=[ed['joint']] if ed.get('sub')=='cat_bo' else [ed['start'],ed['end']]
        for t in ts:
            k=int(t/0.01); w=d[max(0,k-6):k+7]; R[('xoakhop',ed['op'],'sox')].append(w.max()-ref)
print('nhom | n moi | % moi co +-60 ms toan duoi -25 dB (nam trong lang) | % duoi -15 dB | trung vi max dB')
for k in sorted(R):
    v=np.array(R[k]); print(k, len(v), f'{np.mean(v<-25):.2f}', f'{np.mean(v<-15):.2f}', f'{np.median(v):.1f}')
