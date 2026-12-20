"""Mo phong cach phan mem xuat tep sau khi doi am luong mot doan (khop am luong khi ghep) tren tep that nguyen_ban.
Duong xuat: A lam tron int16 khong dither (ffmpeg/pydub), B dither TPDF ca tep (gan Audacity mac dinh sau hieu ung), C = A roi AAC 64k (ffmpeg).
So luoc histogram cuc bo trong doan vs cung vi tri tren ban doi chung qua CUNG duong xuat."""
import json, os, random, subprocess, tempfile, numpy as np, soundfile as sf
from helpers import B, V4, SR, wins, rel, span_max, auc
import warnings; warnings.filterwarnings('ignore')
rng=np.random.default_rng(3); random.seed(3)
TMP=tempfile.mkdtemp(dir='.')
def aac(y, br='64k'):
    i,o=os.path.join(TMP,'i.wav'),os.path.join(TMP,'o.m4a')
    sf.write(i,y.astype(np.int16),SR,subtype='PCM_16')
    subprocess.run(['ffmpeg','-v','quiet','-y','-threads','1','-i',i,'-c:a','aac','-b:a',br,o],check=True)
    d,_=sf.read(i,dtype='int16') if False else (None,None)
    subprocess.run(['ffmpeg','-v','quiet','-y','-threads','1','-i',o,'-ar',str(SR),'-ac','1','-sample_fmt','s16',i],check=True)
    z,_=sf.read(i,dtype='int16'); return z.astype(np.int64)[:len(y)]
def export(x, path):
    if path=='A': return np.round(x).astype(np.int64)
    if path=='B': return np.round(x+rng.triangular(-1,0,1,len(x))).astype(np.int64)
    if path=='C': return aac(np.round(x))
items=[]
for s in ['natvi','naten']:
    m=[i for i in json.load(open(f'{B}/data_labels/v6/{s}/manifest.json')) if not i['meta'].get('lockbox') and i['cfg']=='goc' and i['kind']=='nguyen_ban']
    random.shuffle(m); items+= [(s,i) for i in m[:100]]
res={}
for gdb_lo,gdb_hi,lab in [(1,6,'1-6dB'),(0.5,1.5,'0,5-1,5dB')]:
  for path in ['A','B','C']:
    if path=='C' and lab!='1-6dB': continue
    P=[];C=[];Fm=[];Em=[]
    for s,i in items:
        y,_=sf.read(os.path.normpath(os.path.join(V4,i['wav'])),dtype='int16'); y=y.astype(float)
        if len(y)<3*SR: continue
        L=rng.uniform(0.5,min(3,len(y)/SR-1)); t0=rng.uniform(0.3,len(y)/SR-L-0.3)
        g=10**(rng.choice([-1,1])*rng.uniform(gdb_lo,gdb_hi)/20)
        env=np.ones(len(y)); a,b=int(t0*SR),int((t0+L)*SR); f=int(0.02*SR)
        env[a:b]=g; env[a:a+f]=np.linspace(1,g,f); env[b-f:b]=np.linspace(g,1,f)
        e=export(y*env,path); c0=export(y,path) if path!='A' else y.astype(np.int64)
        ce,cc=wins(e),wins(c0); re,rc=rel(ce),rel(cc)
        P.append(span_max(ce,re,t0-0.5,t0+L+0.5)); C.append(span_max(cc,rc,t0-0.5,t0+L+0.5))
        Fm.append(np.nanmax(rc) if not np.all(np.isnan(rc)) else 0); Em.append(P[-1])
    thr=np.nanpercentile(Fm,99.5); hit=np.nanmean(np.array(Em)>thr)
    print(f'gain {lab:10s} duong {path}: n={len(P)} AUC={auc(P,C):.3f}  bat@p99,5 (max tep doi chung)={hit:.3f}')
