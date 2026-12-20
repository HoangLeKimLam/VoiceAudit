import json, sys, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

rows = json.load(open(sys.argv[1]))
y = np.array([r["y"] for r in rows]); g = np.array([r["person"] for r in rows])
WH = np.array([r["wh"] for r in rows]); XL = np.array([r["xl"] for r in rows])
op = np.array(["xoa" if r["op"].startswith("xoa") else "ghep" for r in rows]); lang = np.array([r["lang"] for r in rows])
V1 = np.array([r["v1x"] if o == "xoa" else r["v1g"] for r, o in zip(rows, op)])


def tpr(s, yy, f):
    th = np.quantile(s[yy == 0], 1 - f); return (s[yy == 1] > th).mean()


def oof(X, mask):
    Xm, ym, gm = X[mask], y[mask], g[mask]; p = np.zeros(len(ym))
    for tr, te in GroupKFold(5).split(Xm, ym, gm):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(Xm[tr], ym[tr]); p[te] = m.predict_proba(Xm[te])[:, 1]
    return p


print("n dong", len(rows), "cap", (y == 1).sum())
for name, mask in [("xoa vi", (op == "xoa") & (lang == "vi")), ("xoa en", (op == "xoa") & (lang == "en")),
                   ("ghep vi", (op == "ghep") & (lang == "vi")), ("ghep en", (op == "ghep") & (lang == "en")), ("tat ca", np.ones(len(y), bool))]:
    yy = y[mask]
    if len(set(yy)) < 2: continue
    aj = [roc_auc_score(yy, WH[mask, 2 * l]) for l in range(13)]; at = [roc_auc_score(yy, WH[mask, 2 * l + 1]) for l in range(13)]
    bl = int(np.argmax(aj))
    line = (f"{name:8s} n+={yy.sum():3d} | v1 AUC {roc_auc_score(yy, V1[mask]):.3f} TPR@5% {tpr(V1[mask], yy, .05):.2f} | "
            f"XLS-R L12 jump {roc_auc_score(yy, XL[mask, 0]):.3f} trace {roc_auc_score(yy, XL[mask, 1]):.3f} | "
            f"Whisper jump tang tot nhat L{bl} {aj[bl]:.3f} (L0 {aj[0]:.3f} L6 {aj[6]:.3f} L12 {aj[12]:.3f}) trace max {max(at):.3f}")
    print(line)
    if mask.sum() >= 60:
        pw = oof(WH, mask); px = oof(XL, mask); pv = oof(np.c_[V1, WH], mask); pv1 = oof(V1[:, None], mask)
        print(f"         LR GroupKFold(5, nguoi): Whisper 26 dt {roc_auc_score(yy, pw):.3f} TPR@5% {tpr(pw, yy, .05):.2f} | XLS-R 2 dt {roc_auc_score(yy, px):.3f} | "
              f"v1 {roc_auc_score(yy, pv1):.3f} | v1+Whisper {roc_auc_score(yy, pv):.3f} TPR@5% {tpr(pv, yy, .05):.2f} (v1 rieng {tpr(pv1, yy, .05):.2f})")
print("Whisper jump AUC theo tang (tat ca):", " ".join(f"{roc_auc_score(y, WH[:, 2 * l]):.2f}" for l in range(13)))
