import pickle, os, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
R = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_recs.pkl"), "rb"))
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))

def cv(X, y, fold, C=1.0):
    s = np.zeros(len(y))
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        if len(np.unique(y[tr])) < 2:
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[tr], y[tr])
        s[te] = m.decision_function(X[te])
    return roc_auc_score(y, s)

def boot(y, s, n=1000, seed=0):
    r = np.random.default_rng(seed); a = []
    for _ in range(n):
        k = r.integers(0, len(y), len(y))
        if len(np.unique(y[k])) == 2:
            a.append(roc_auc_score(y[k], s[k]))
    return np.percentile(a, [2.5, 97.5])

for c, name in ((1, "xoa"), (0, "ghep"), (None, "chung")):
    S = [r for r in R if c is None or r["c"] == c]
    y = np.array([r["y"] for r in S]); fold = np.array([r["fold"] for r in S])
    pv = lg(np.array([r["pv"] for r in S], float))
    Fm = np.stack([r["f"] for r in S]); Fz = np.stack([r["fz"] for r in S]); V = np.stack([r["vec"] for r in S]).astype(np.float32)
    lo, hi = boot(y, pv)
    out = [f"{name}: n={len(y)} (duong {y.sum()}, am tep that {len(y)-y.sum()})",
           f"  verify_v1 OOF AUC {roc_auc_score(y, pv):.3f} [{lo:.3f}, {hi:.3f}]",
           f"  PCA64 L12 (3 so: cos, L2, buoc nhay) AUC {cv(Fz, y, fold):.3f}",
           f"  XLS-R day du tang 2..12 (18 so) AUC {cv(Fm, y, fold):.3f}",
           f"  |L-R| 1024 x tang 4/8/12 (3072 chieu, C=0,01) AUC {cv(V, y, fold, 0.01):.3f}",
           f"  verify + 18 so AUC {cv(np.c_[pv, Fm], y, fold):.3f}",
           f"  verify + 3072 chieu AUC {cv(np.c_[pv * 10, V], y, fold, 0.01):.3f}"]
    for L, j in zip((2, 4, 6, 8, 10, 12), range(0, 18, 3)):
        out.append(f"    tang {L}: cos AUC {roc_auc_score(y, Fm[:, j]):.3f}  buoc nhay AUC {roc_auc_score(y, Fm[:, j+2]):.3f}")
    print("\n".join(out))
    if c == 1:
        ky = np.array(["ky" in r["kind"] for r in S])
        m = (~(y == 1)) | ky
        if (y[m] == 1).sum() >= 8:
            print(f"  xoa KY (duong {int((y[m]==1).sum())}) vs am: verify {roc_auc_score(y[m], pv[m]):.3f}; tang 8 cos {roc_auc_score(y[m], Fm[m, 9]):.3f}; tang 4 cos {roc_auc_score(y[m], Fm[m, 3]):.3f}")
