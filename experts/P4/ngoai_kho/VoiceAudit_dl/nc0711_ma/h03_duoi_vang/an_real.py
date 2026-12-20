import pickle, os, sys, numpy as np, collections
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat import NAMES
D = os.path.dirname(os.path.abspath(__file__))
rows = pickle.load(open(os.path.join(D, "real_rows.pkl"), "rb"))
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
SHAPE = [0, 1, 4, 5, 6, 7, 8]          # bo dac trung chi hinh dang (khong muc tuyet doi so san)

def cv(X, y, g):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=800)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p

def rec(p, y, q=0.995):
    return float((p[y == 1] > np.quantile(p[y == 0], q)).mean())

for name in ("natvi", "naten", "amilong"):
    for ctl, jsel in (("U (bat ky)", lambda r: True), ("G (trong khoang lang)", lambda r: r[4]), ("M (min khoang lang)", lambda r: r[4])):
        c0 = ctl[0]
        R = [r for r in rows if r[0] == name and ((r[2] == 1 and jsel(r)) or (r[2] == 0 and r[3] == c0))]
        X = np.nan_to_num(np.array([r[6] for r in R], float)); y = np.array([r[2] for r in R]); g = np.array([r[1] for r in R])
        s = np.array([r[5] for r in R])
        if y.sum() < 8: continue
        pt = cv(X, y, g); ps = cv(X[:, SHAPE], y, g); pc = cv(np.c_[X, lg(s)], y, g); pcs = cv(np.c_[X[:, SHAPE], lg(s)], y, g)
        thr_s, thr_t = np.quantile(s[y == 0], 0.995), np.quantile(pt[y == 0], 0.995)
        miss = (y == 1) & (s <= thr_s)
        print(f"{name:8s} {ctl:22s} n+={y.sum():3d} n-={(1-y).sum():4d} | fuse1 {roc_auc_score(y, s):.3f}/{rec(s, y):.2f} | duoi {roc_auc_score(y, pt):.3f}/{rec(pt, y):.2f} | duoi-hinh {roc_auc_score(y, ps):.3f}/{rec(ps, y):.2f} | fuse1+duoi {roc_auc_score(y, pc):.3f}/{rec(pc, y):.2f} | fuse1+hinh {roc_auc_score(y, pcs):.3f}/{rec(pcs, y):.2f} | fuse1 sot {miss.sum()}, duoi cuu {np.mean(pt[miss] > thr_t) if miss.sum() else float('nan'):.2f}")
