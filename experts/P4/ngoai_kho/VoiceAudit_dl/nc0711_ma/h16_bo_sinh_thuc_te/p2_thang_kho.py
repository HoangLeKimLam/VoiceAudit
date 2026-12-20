# Tham do 2: thang kho cua bo mo phong sua. Tu sinh xoa loi tu tep nguyen_ban natvi/naten (khong VSS, khong lockbox) theo 6 kieu noi,
# do dau hieu KHONG HOC tai moi noi so voi tam khoang lang tu nhien cua chinh tep goc -> AUC tung dau hieu + logistic CV (chi de xem tin hieu con hay mat).
import json, os, numpy as np, soundfile as sf
from scipy.signal import stft
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
B='/data/work/longvnm/local/VoiceAudit_longvnm/'; V4=B+'data_labels/realistic_v4/'
OUT='/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/h16_bo_sinh_thuc_te/'
rng=np.random.default_rng(7); SR=16000
def pick(s,n):
    m=[e for e in json.load(open(B+f'data_labels/v6/{s}/manifest.json')) if e['kind']=='nguyen_ban' and e['cfg']=='goc' and not e['meta'].get('edits')
       and e['meta'].get('source')!='vss' and 'lockbox' not in e['meta']]
    rng.shuffle(m); return m[:n]
def fr_db(x,h=160):
    n=len(x)//h; return 20*np.log10(np.sqrt((x[:n*h].reshape(n,h)**2).mean(1))+1e-7)
def pauses(x):
    d=fr_db(x); thr=max(np.quantile(d,0.10)+10, np.quantile(d,0.95)-35); q=d<thr
    out=[]; k=0
    while k<len(q):
        if q[k]:
            j=k
            while j<len(q) and q[j]: j+=1
            if j-k>=15 and k*0.01>0.3 and j*0.01<len(x)/SR-0.3: out.append((k*0.01,j*0.01))
            k=j
        else: k+=1
    return out
def zc(x,i,w=160):          # diem qua 0 di len gan nhat trong +-10 ms
    lo,hi=max(1,i-w),min(len(x)-1,i+w); s=np.flatnonzero((x[lo-1:hi-1]<=0)&(x[lo:hi]>0))+lo
    return int(s[np.argmin(np.abs(s-i))]) if len(s) else i
def quietest(x,a,b):        # tam 10 ms nang luong thap nhat trong [a,b] (giay)
    ia,ib=int(a*SR),int(b*SR); h=160; e=[np.mean(x[k:k+h]**2) for k in range(ia,ib-h,40)]
    return ia+40*int(np.argmin(e))+h//2
def fade(y,n,side):
    y=y.copy(); r=np.linspace(0,1,n,dtype=np.float32)
    if side=='out': y[-n:]*=r[::-1]
    else: y[:n]*=r
    return y
def edit(x,p1,p2,style):
    c1=int((p1[0]+p1[1])/2*SR); c2=int((p2[0]+p2[1])/2*SR)
    if style=='S0_nhom_fade20':   L,R=fade(x[:c1],320,'out'),fade(x[c2:],320,'in'); return np.concatenate([L,R]),len(L)
    if style=='S1_cat_cung_tam':  return np.concatenate([x[:c1],x[c2:]]),c1
    if style=='S2_cat_cung_qua0': a,b=zc(x,c1),zc(x,c2); return np.concatenate([x[:a],x[b:]]),a
    if style=='S3_lang_nhat_qua0':a,b=zc(x,quietest(x,*p1)),zc(x,quietest(x,*p2)); return np.concatenate([x[:a],x[b:]]),a
    if style=='S4_xfade10_congsuat':
        a,b=quietest(x,*p1),quietest(x,*p2); n=160; w=np.linspace(0,np.pi/2,n)
        mid=x[a-n//2:a+n//2]*np.cos(w)+x[b-n//2:b+n//2]*np.sin(w); return np.concatenate([x[:a-n//2],mid,x[b+n//2:]]),a
    if style=='S5_lem_vao_tu':    # vung: cat 30 ms truoc mep khoang lang (vao loi)
        a=int((p1[0]-0.03)*SR); b=int((p2[1]-0.0)*SR)-int(0.03*SR); return np.concatenate([x[:a],x[b:]]),a
STY=['S0_nhom_fade20','S1_cat_cung_tam','S2_cat_cung_qua0','S3_lang_nhat_qua0','S4_xfade10_congsuat','S5_lem_vao_tu']
def cues(y,i):
    w=lambda a,b: y[max(0,a):min(len(y),b)]
    ctx=w(i-2400,i+2400); h=32
    r2=lambda z: np.sqrt((z[:len(z)//h*h].reshape(-1,h)**2).mean(1))+1e-7
    dip=20*np.log10(np.quantile(r2(w(i-240,i+240)),0.1)/np.median(r2(ctx)))
    dx=np.abs(np.diff(ctx)); click=np.log((np.abs(np.diff(w(i-80,i+80))).max()+1e-7)/(np.median(dx)+1e-7))
    f,t,Z=stft(w(i-1280,i+1280),SR,nperseg=256,noverlap=192); P=np.log(np.abs(Z)**2+1e-10); m=P.shape[1]//2
    hf=f>=3400; L,R=P[:,max(0,m-10):m-1],P[:,m+2:m+11]
    hfstep=abs(L[hf].mean()-R[hf].mean()); sl,sr_=L.mean(1),R.mean(1)
    shape=1-np.dot(sl-sl.mean(),sr_-sr_.mean())/(np.linalg.norm(sl-sl.mean())*np.linalg.norm(sr_-sr_.mean())+1e-9)
    trans=(P[:,m-1:m+2].mean()-0.5*(L.mean()+R.mean()))                # nang luong khung giua vs hai ben (vet thoang qua)
    return [dip,click,hfstep,shape,trans]
CN=['dip(-)','click','hf_step','spec_shape','transient']
rows={s:[] for s in STY}; neg=[]; negq=[]; nege=[]; meta=[]
for s,n in (('natvi',130),('naten',130)):
    for e in pick(s,n):
        x,sr=sf.read(os.path.normpath(V4+e['wav']),dtype='float32')
        if sr!=SR or x.ndim>1: continue
        ps=pauses(x)
        if len(ps)<2: continue
        for p in ps:
            neg.append(cues(x,int((p[0]+p[1])/2*SR))); negq.append(cues(x,zc(x,quietest(x,*p)))); nege.append(cues(x,int((p[0]-0.03)*SR)))
        cand=[(a,b) for a in range(len(ps)) for b in range(a+1,len(ps)) if 0.3<=(ps[b][0]+ps[b][1])/2-(ps[a][0]+ps[a][1])/2<=2.5]
        if not cand: continue
        a,b=cand[rng.integers(len(cand))]
        for st in STY:
            y,j=edit(x,ps[a],ps[b],st); rows[st].append(cues(y,j))
        meta.append(s)
neg=np.array(neg); NEG={'tam':neg,'lang_nhat':np.array(negq),'mep_loi':np.array(nege)}; MATCH={'S0_nhom_fade20':'tam','S1_cat_cung_tam':'tam','S2_cat_cung_qua0':'tam','S3_lang_nhat_qua0':'lang_nhat','S4_xfade10_congsuat':'lang_nhat','S5_lem_vao_tu':'mep_loi'}; print('tep co moi noi:',len(meta),'| khoang lang tu nhien (am):',len(neg))
res={}
for st in STY:
  for nm in ('tam',MATCH[st]) if MATCH[st]!='tam' else ('tam',):
    ng=NEG[nm]; P=np.array(rows[st]); X=np.r_[P,ng]; Y=np.r_[np.ones(len(P)),np.zeros(len(ng))]
    au=[roc_auc_score(Y,X[:,k]*(-1 if k==0 else 1)) for k in range(5)]
    pr=cross_val_predict(LogisticRegression(max_iter=2000,class_weight='balanced'),(X-X.mean(0))/X.std(0),Y,cv=5,method='predict_proba')[:,1]
    lr=roc_auc_score(Y,pr); thr=np.quantile(pr[Y==0],0.995); tpr=np.mean(pr[Y==1]>=thr)
    res[st+'|'+nm]=dict(n=len(P),auc=dict(zip(CN,[round(v,3) for v in au])),logit_auc=round(lr,3),tpr_fpr05=round(float(tpr),3))
    print(f'{st:22s} am={nm:9s} n={len(P)} '+' '.join(f'{c}={v:.3f}' for c,v in zip(CN,au))+f' | logistic5cv AUC={lr:.3f} TPR@FPR0.5%={tpr:.2f}')
json.dump(res,open(OUT+'p2_res.json','w'),indent=1)
