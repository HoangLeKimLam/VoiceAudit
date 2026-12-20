# gia tri gia tang tren verify_v1: cung doan (that / gia), so LR(verify) voi LR(verify + dau hieu ABA), OOF theo fold nguoi noi
import pickle, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
d = pickle.load(open("ana_out.pkl", "rb")); F, keys, meta = d["F"], d["keys"], d["meta"]
V = pickle.load(open("/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/verify_v1/oof_verify_v1.pkl", "rb"))
ok = np.array([m["id"] in V for m in meta]); print("co verify:", ok.sum(), "/", len(meta))
def vmax(m):
    z = V[m["id"]][:, 0].astype(float); a, b = max(0, int((m["s"] - 0.5) / 0.02)), int((m["t"] + 0.5) / 0.02) + 1
    return np.log(z[a:b].max() + 1e-4) - np.log(1 - z[a:b].max() + 1e-4)
vm = np.array([vmax(m) if o else np.nan for m, o in zip(meta, ok)])
y = np.array([m["y"] for m in meta]); G = np.array([m["fold"] for m in meta]); lang = np.array([m["lang"] for m in meta])
def cv(X, sel):
    X = X[sel]; miss = np.isnan(X).astype(float); X = np.c_[np.where(np.isnan(X), np.nanmedian(X, 0), X), miss]; ys, gs = y[sel], G[sel]; p = np.zeros(len(ys))
    for g in np.unique(gs):
        tr, te = gs != g, gs == g
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)).fit(X[tr], ys[tr]).predict_proba(X[te])[:, 1]
    return p
for L in ("vi", "en"):
    sel = ok & (lang == L)
    for name, X in (("verify_v1 (max cot ghep quanh doan)", vm[:, None]), ("verify_v1 + ABA tat ca", np.c_[vm, F])):
        p = cv(X, sel); yy = y[sel]; neg = p[yy == 0]
        print(f"{L} {name:36s} AUC {roc_auc_score(yy, p):.3f} TPR@FPR1% {np.mean(p[yy==1] > np.quantile(neg, .99)):.3f} @5% {np.mean(p[yy==1] > np.quantile(neg, .95)):.3f} (n+ {yy.sum()}, n- {(1-yy).sum()})")
