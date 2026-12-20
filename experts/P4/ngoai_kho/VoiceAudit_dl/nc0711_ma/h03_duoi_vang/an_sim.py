import pickle, os, sys, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat import NAMES
D = os.path.dirname(os.path.abspath(__file__))
rows = pickle.load(open(os.path.join(D, sys.argv[1] if len(sys.argv) > 1 else "sim_rows.pkl"), "rb"))

def cvauc(X, y, g):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500)).fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, p), p

def fpr_at(p, y, q=0.995):
    thr = np.quantile(p[y == 0], q); return float((p[y == 1] > thr).mean())

for v in ("D", "B", "A"):
    for sub, f in (("tat ca", lambda r: True), ("cat cung", lambda r: not r[4]), ("fade 10ms", lambda r: r[4]),
                   ("RT<=0.5", lambda r: r[3] <= 0.5), ("RT>0.5", lambda r: r[3] > 0.5)):
        R = [r for r in rows if r[0] == v and f(r)]
        X = np.nan_to_num(np.array([r[5] for r in R], float)); y = np.array([r[2] for r in R]); g = np.array([r[1] for r in R])
        a = [roc_auc_score(y, X[:, k]) for k in range(X.shape[1])]
        ca, p = cvauc(X, y, g)
        print(f"{v} {sub:10s} n+={y.sum():3d} n-={(1-y).sum():4d} CV-AUC={ca:.3f} bat@0.5%={fpr_at(p,y):.2f} @5%={fpr_at(p,y,0.95):.2f} | " +
              " ".join(f"{n}={x:.2f}" for n, x in zip(NAMES, a)))
    R = [r for r in rows if r[0] == v]
    lv = np.array([r[5][3] for r in R if r[2] == 1]); lc = np.array([r[5][3] for r in R if r[2] == 0])
    print(f"   {v}: muc diem cat tren san (dB) moc med {np.median(lv):.1f} | doi chung med {np.median(lc):.1f} | moc >=6 dB: {np.mean(lv>=6):.2f}, >=10 dB: {np.mean(lv>=10):.2f}")
print("--- muc tep: nguong = phan vi max(diem doi chung) moi tep (proxy tep that, chi cham tai min khoang lang)")
import collections
for v in ("D", "B", "A"):
    for sub, f in (("cat cung", lambda r: not r[4]), ("fade 10ms", lambda r: r[4]), ("cat cung RT>0.5", lambda r: (not r[4]) and r[3] > 0.5)):
        R = [r for r in rows if r[0] == v and f(r)]
        X = np.nan_to_num(np.array([r[5] for r in R], float)); y = np.array([r[2] for r in R]); g = np.array([r[1] for r in R])
        _, p = cvauc(X, y, g)
        mx = collections.defaultdict(lambda: -1.0); jp = {}
        for gi, yi, pi in zip(g, y, p):
            if yi == 0: mx[gi] = max(mx[gi], pi)
            else: jp[gi] = pi
        M = np.array(list(mx.values())); J = np.array(list(jp.values()))
        print(f"{v} {sub:16s} tep={len(J)} so diem doi chung/tep TB={np.mean([np.sum((g==k)&(y==0)) for k in jp]):.1f} | bat @FPR tep 5%={np.mean(J > np.quantile(M, .95)):.2f} @1%={np.mean(J > np.quantile(M, .99)):.2f}")
