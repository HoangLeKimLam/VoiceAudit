# Tham do 1b: (i) TPR o FPR 0,5/1/2/5 % (bat bien voi bien doi don dieu) ; (ii) dinh max cua tep that dau bang nam o cho lang hay trong loi
import json, pickle, numpy as np, soundfile as sf, os
B='/data/work/longvnm/local/VoiceAudit_longvnm/'
V4=B+'data_labels/realistic_v4/'
arms={'verify_v1':B+'experts/P4/verify_v1/oof_verify_v1.pkl','kpcombo':B+'experts/P4/oof/kpcombo.pkl'}
man={}
for s in ('natvi','naten'):
    for e in json.load(open(B+f'data_labels/v6/{s}/manifest.json')):
        e['_lang']=s[3:]; man[e['id']]=e
O={k:pickle.load(open(p,'rb')) for k,p in arms.items()}
ids=[i for i in man if all(i in O[k] for k in O)]
def eng(i,t):
    x,sr=sf.read(os.path.normpath(V4+man[i]['wav']),dtype='float32')
    h=int(0.02*sr); fr=np.array([np.sqrt(np.mean(x[k:k+h]**2)+1e-12) for k in range(0,len(x)-h,h)])
    db=20*np.log10(fr); ref=np.quantile(db,0.95); k=min(int(t/0.02),len(db)-1)
    return db[max(0,k-2):k+3].mean()-ref
for lang in ('vi','en'):
  real=[i for i in ids if man[i]['_lang']==lang and man[i]['cfg']=='goc' and not man[i]['meta'].get('edits') and man[i]['kind'].startswith('nguyen_ban') and man[i]['meta'].get('source')!='vss']
  pos=[(i,ed) for i in ids if man[i]['_lang']==lang and man[i]['cfg']=='goc' and man[i]['meta'].get('source')!='vss' for ed in man[i]['meta'].get('edits',[]) if ed.get('level2','').startswith('03') and ed.get('kind')=='segment' and ed.get('sub')!='cat_bo']
  for k in O:
    mx=np.array([float(np.asarray(O[k][i],np.float32)[:,0].max()) for i in real])
    v=np.array([max(float(np.asarray(O[k][i],np.float32)[max(0,int((t-0.5)/0.02)):int((t+0.5)/0.02)+1,0].max()) for t in (ed['start'],ed['end'])) for i,ed in pos])
    tp=' '.join(f'FPR{f*100:g}%:{np.mean(v>=np.quantile(mx,1-f)):.2f}' for f in (0.005,0.01,0.02,0.05,0.2))
    auc=(v[:,None]>mx[None,:]).mean()
    top=np.argsort(-mx)[:max(10,int(0.03*len(mx)))]
    lv=[]
    for j in top:
        i=real[j]; P=np.asarray(O[k][i],np.float32)[:,0]; t=int(P.argmax())*0.02
        lv.append(eng(i,t))
    lv=np.array(lv)
    print(f'{lang} ghep {k:9s} n_that={len(real)} n_moi={len(v)} AUC={auc:.3f} {tp} | top{len(top)} tep that: dinh o cho lang(<-30dB)={np.mean(lv<-30):.2f} trung vi muc={np.median(lv):.1f}dB')
