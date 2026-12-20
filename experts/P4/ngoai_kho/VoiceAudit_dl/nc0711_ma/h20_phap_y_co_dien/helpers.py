import os, numpy as np, soundfile as sf
from fs import comb
from sklearn.metrics import roc_auc_score
B='/data/work/longvnm/local/VoiceAudit_longvnm'
V4=B+'/data_labels/realistic_v4'
SR=16000; W=SR; H=SR//2
def load(i):
    y,_=sf.read(os.path.normpath(os.path.join(V4,i['wav'])),dtype='int16'); return y.astype(np.int64)
def wins(y):
    return np.array([(a/SR+0.5, comb(y[a:a+W], A=600)) for a in range(0, max(1,len(y)-W+1), H)])
def rel(c): return c[:,1]/max(np.nanmedian(c[:,1]),1.3)
def span_max(c,r,a,b):
    k=(c[:,0]>=a)&(c[:,0]<=b)&~np.isnan(r)
    return np.max(r[k]) if k.any() else np.nan
def dct(y,t,L=0.25):
    i=int(t*SR); n=int(L*SR)
    if i-n<0 or i+n>len(y): return np.nan
    l,r=y[i-n:i].astype(float),y[i:i+n].astype(float)
    return abs(l.mean()-r.mean())/np.sqrt((l.var()+r.var())/n+1e-9)   # t-thong ke buoc DC
def auc(p,n):
    p=np.asarray(p,float); n=np.asarray(n,float); p=p[~np.isnan(p)]; n=n[~np.isnan(n)]
    return roc_auc_score(np.r_[np.ones(len(p)),np.zeros(len(n))],np.r_[p,n]) if len(p)>5 and len(n)>5 else np.nan
