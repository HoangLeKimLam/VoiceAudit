# Tham do 1: phan ra thiet hai kpcombo = (nguong dich len vi tep that) + (diem tai moi noi tut). Chi doc OOF co san.
import json, pickle, sys, numpy as np, collections
B='/data/work/longvnm/local/VoiceAudit_longvnm/'
arms={'verify_v1':B+'experts/P4/verify_v1/oof_verify_v1.pkl','kpcombo':B+'experts/P4/oof/kpcombo.pkl','fuse1':B+'.tmp_v6/cache/boundary_oof_fuse1.pkl'}
man={}
for s in ('natvi','naten'):
    for e in json.load(open(B+f'data_labels/v6/{s}/manifest.json')):
        e['_lang']=s[3:]; man[e['id']]=e
O={k:pickle.load(open(p,'rb')) for k,p in arms.items()}
for k in O: print(k,len(O[k]),type(next(iter(O[k].values()))), np.asarray(next(iter(O[k].values()))).shape)
ids=[i for i in man if all(i in O[k] for k in O)]
print('chung',len(ids))
def lvl(kind):
    return 'ky' if kind.endswith('_ky') else 'vung' if kind.endswith('_vung') else 'thuong'
res=collections.defaultdict(dict)
for drop_vss in (False,True):
  for lang in ('vi','en'):
    real=[i for i in ids if man[i]['_lang']==lang and man[i]['cfg']=='goc' and not man[i]['meta'].get('edits') and man[i]['kind'].startswith('nguyen_ban')
          and not (drop_vss and man[i]['meta'].get('source')=='vss')]
    pos=[i for i in ids if man[i]['_lang']==lang and man[i]['cfg']=='goc' and any(ed.get('level2','').startswith('03') for ed in man[i]['meta'].get('edits',[]))
          and not (drop_vss and man[i]['meta'].get('source')=='vss')]
    for k in ('fuse1','verify_v1','kpcombo'):
      for c,name in ((0,'ghep'),(1,'xoa')):
        mx=np.array([float(np.asarray(O[k][i],np.float32)[:,c].max()) for i in real])
        th=np.quantile(mx,0.995)
        # diem tai moi noi (+-500 ms) theo bac
        sc=collections.defaultdict(list)
        for i in pos:
          P=np.asarray(O[k][i],np.float32)[:,c]
          for ed in man[i]['meta']['edits']:
            if not ed.get('level2','').startswith('03') or ed.get('kind')!='segment': continue
            isx=ed.get('sub')=='cat_bo'
            if (c==1)!=isx: continue
            ts=[ed['joint']] if isx else [ed['start'],ed['end']]
            v=max(float(P[max(0,int((t-0.5)/0.02)):int((t+0.5)/0.02)+1].max()) for t in ts)
            sc[lvl(man[i]['kind'])].append(v)
        res[(drop_vss,lang,name)][k]=(th,mx,{l:np.array(v) for l,v in sc.items()})
for key,d in res.items():
  dv,lang,name=key
  print(f'\n== {"bo VSS" if dv else "co VSS"} {lang} {name}: n_that={len(d["verify_v1"][1])}')
  thv=d['verify_v1'][0]
  for k,(th,mx,sc) in d.items():
    line=f'{k:10s} nguong99.5={th:.3f} p90_that={np.quantile(mx,0.9):.3f} p99_that={np.quantile(mx,0.99):.3f}'
    for l in ('thuong','ky','vung'):
      if l in sc:
        v=sc[l]
        # AUC moi-noi vs max tep that (khong phu thuoc nguong)
        auc=(v[:,None]>mx[None,:]).mean()+0.5*(v[:,None]==mx[None,:]).mean()
        line+=f' | {l} n{len(v)} bat@nguong_rieng={np.mean(v>=th):.2f} bat@nguong_v1={np.mean(v>=thv):.2f} AUC={auc:.3f}'
    print(line)
