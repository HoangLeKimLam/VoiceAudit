"""Thong ke luoc histogram cuc bo + buoc DC tai moi noi; so voi tep that (nguyen_ban) cung bo. Tham do h20."""
import json, os, sys, numpy as np, soundfile as sf, random, pickle
from fs import comb
from sklearn.metrics import roc_auc_score
B='/data/work/longvnm/local/VoiceAudit_longvnm'
V4=B+'/data_labels/realistic_v4'
SR=16000; W=SR; H=SR//2
random.seed(1)
def wins(y):
    """luoc theo cua 1 s buoc 0,5 s -> (t_giua, comb)"""
    r=[]
    for a in range(0, max(1,len(y)-W+1), H):
        r.append((a/SR+0.5, comb(y[a:a+W], A=600)))
    return np.array(r)
def rel(c):
    med=np.nanmedian(c[:,1]); return c[:,1]/max(med,1e-6)
def dcstep(y,t,L=0.25):
    i=int(t*SR); n=int(L*SR)
    if i-n<0 or i+n>len(y): return np.nan
    return abs(float(y[i-n:i].mean())-float(y[i:i+n].mean()))
cfg=sys.argv[1] if len(sys.argv)>1 else 'goc'
res={}
for s in ['natvi','naten']:
    m=[i for i in json.load(open(f'{B}/data_labels/v6/{s}/manifest.json')) if not i['meta'].get('lockbox') and i['cfg']==cfg]
    real=[i for i in m if i['kind']=='nguyen_ban']; random.shuffle(real)
    real_max=[]; real_dc=[]
    for i in real[:250]:
        y,_=sf.read(os.path.normpath(os.path.join(V4,i['wav'])),dtype='int16'); y=y.astype(np.int64)
        c=wins(y)
        if len(c)==0 or np.all(np.isnan(c[:,1])): continue
        real_max.append(np.nanmax(rel(c)))
        # DC tai cho lang tu nhien: khung 20 ms nang luong thap nhat (giong 'cat o cho lang')
        f=y[:len(y)//320*320].reshape(-1,320).astype(float); e=(f**2).mean(1)
        for j in np.argsort(e)[:3]:
            real_dc.append(dcstep(y,(j+0.5)*0.02))
    thr=np.nanpercentile(real_max,99.5)
    print(f'== {s} cfg={cfg}: tep that n={len(real_max)}, nguong luoc_rel 99,5% = {thr:.2f}; DC that n={len(real_dc)}')
    for grp in ['ghep_thay','ghep_chen','xoa_loi']:
        for lv in ['', '_ky', '_vung']:
            it=[i for i in m if i['kind']==grp+lv]; random.shuffle(it)
            sc=[]; hit=[]; dcs=[]; lech=[]
            for i in it[:120]:
                y,_=sf.read(os.path.normpath(os.path.join(V4,i['wav'])),dtype='int16'); y=y.astype(np.int64)
                c=wins(y)
                if len(c)==0 or np.all(np.isnan(c[:,1])): continue
                r=rel(c); e=i['meta']['edits'][0]
                if grp=='xoa_loi': a,b=e['joint']-0.5,e['joint']+0.5
                else: a,b=e['start']-0.5,e['end']+0.5
                k=(c[:,0]>=a)&(c[:,0]<=b)
                v=np.nanmax(r[k]) if k.any() and not np.all(np.isnan(r[k])) else np.nan
                sc.append(v); hit.append(v>thr if v==v else False)
                lech.append(any('lech_am_luong' in t or 'khop_am_luong' in t for t in i['meta'].get('thu_thuat',[])) or lv=='')
                if grp=='xoa_loi': dcs.append(dcstep(y,e['joint']))
                else: dcs+= [dcstep(y,e['start']), dcstep(y,e['end'])]
            sc=np.array(sc,float); ok=~np.isnan(sc)
            auc=roc_auc_score(np.r_[np.ones(ok.sum()),np.zeros(len(real_max))], np.r_[sc[ok],real_max]) if ok.sum()>5 else np.nan
            dcs=np.array(dcs,float); rd=np.array(real_dc,float); dcs=dcs[~np.isnan(dcs)]; rd=rd[~np.isnan(rd)]
            aucdc=roc_auc_score(np.r_[np.ones(len(dcs)),np.zeros(len(rd))], np.r_[dcs,rd]) if len(dcs)>5 else np.nan
            dthr=np.percentile(rd,99.5)
            print(f'  {grp+lv:15s} n={len(sc):3d} luoc AUC={auc:.3f} bat@99,5%={np.mean(hit):.3f}   DC-step AUC={aucdc:.3f} bat@99,5%={np.mean(dcs>dthr):.3f}')
            res[(s,cfg,grp+lv)]=dict(sc=sc,dc=dcs)
    res[(s,cfg,'real')]=dict(sc=np.array(real_max),dc=np.array(real_dc))
pickle.dump(res,open(f'local_{cfg}.pkl','wb'))
