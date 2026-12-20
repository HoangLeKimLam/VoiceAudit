# HGB hoc tren bo TU SINH (own, cat o diem lang nhat) + lang tep that, OOF theo fold nguoi; cham own / xk / mt o ngan sach 0,5 % / tep that.
import pickle, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
d = pickle.load(open("pauses.pkl", "rb")); meta, res = d["meta"], {r["id"]: r for r in d["res"]}
X, Y, FO, FID, ST = [], [], [], [], []
for i, m in meta.items():
    if i not in res or m["set"] not in ("own", "xk", "mt") and not m["real"]:
        continue
    for (s, e, _), f in zip(res[i]["P"], res[i]["F"]):
        X.append(f); Y.append(int(any(s - 0.02 <= t <= e + 0.02 for t, _ in m["js"]))); FO.append(m["fold"]); FID.append(i); ST.append("real" if m["real"] else m["set"])
X, Y, FO, FID, ST = map(np.array, (X, Y, FO, FID, ST))
S = np.zeros(len(Y))
for f in range(5):
    tr = (FO != f) & np.isin(ST, ["own", "real"])
    S[FO == f] = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(X[tr], Y[tr]).predict_proba(X[FO == f])[:, 1]
for lg in ("vi", "en"):
    L = np.array([meta[i]["lang"] == lg for i in FID]); V = np.array([meta[i]["source"] == "vss" for i in FID])
    real = (ST == "real") & L & ~V
    fm = {}
    for i, s in zip(FID[real], S[real]): fm[i] = max(fm.get(i, 0), s)
    th = np.quantile(list(fm.values()), 0.995)
    out = []
    for st in ("own", "xk", "mt"):
        pos = (ST == st) & L & (Y == 1)
        auc = roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(real.sum())], np.r_[S[pos], S[real]])
        out.append(f"{st}: n {pos.sum()} AUC {auc:.2f} bat {np.mean(S[pos] >= th):.0%}")
    print(lg, f"nguong {th:.3f}", " | ".join(out))
