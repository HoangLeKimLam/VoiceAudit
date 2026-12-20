import json, numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
rows = json.load(open("rows_nat_vang.json"))
y = np.array([r["y"] for r in rows]); g = np.array([r["person"] for r in rows]); lang = np.array([r["lang"] for r in rows])
WH, WV, XL = (np.array([r[k] for r in rows]) for k in ("wh", "wh_vang", "xl")); V1 = np.array([r["v1x"] for r in rows])
fade = np.array([r["fade"] or 0 for r in rows])
def tpr(s, yy, f=.05): return (s[yy == 1] > np.quantile(s[yy == 0], 1 - f)).mean()
def oof(Xtr, Xte, m_):
    p = np.zeros(m_.sum()); yy, gg = y[m_], g[m_]
    for tr, te in GroupKFold(5).split(Xtr[m_], yy, gg):
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(Xtr[m_][tr], yy[tr]); p[te] = mdl.predict_proba(Xte[m_][te])[:, 1]
    return p
for name, m_ in [("vi", lang == "vi"), ("en", lang == "en"), ("ca hai", np.ones(len(y), bool))]:
    yy = y[m_]
    aj = np.array([roc_auc_score(yy, WH[m_, 2*l]) for l in range(13)]); av = np.array([roc_auc_score(yy, WV[m_, 2*l]) for l in range(13)])
    print(f"{name:6s} cap {yy.sum()} | v1 sach AUC {roc_auc_score(yy, V1[m_]):.3f} TPR@5% {tpr(V1[m_], yy):.2f} | XLS-R L12 jump sach {roc_auc_score(yy, XL[m_,0]):.3f}"
          f" | Whisper jump sach L0 {aj[0]:.3f} max {aj.max():.3f}(L{aj.argmax()}) -> vang L0 {av[0]:.3f} max {av.max():.3f}(L{av.argmax()})")
    ps, pv = oof(WH, WH, m_), oof(WH, WV, m_); pvv = oof(WV, WV, m_)
    print(f"       LR Whisper 26 dt: sach {roc_auc_score(yy, ps):.3f} (TPR@5% {tpr(ps, yy):.2f}) | hoc sach -> cham vang {roc_auc_score(yy, pv):.3f} | hoc+cham vang {roc_auc_score(yy, pvv):.3f} (TPR@5% {tpr(pvv, yy):.2f})")
print("fade_ms cap duong:", np.unique(np.round(fade[y == 1]), return_counts=True))
print("Whisper jump AUC theo tang sach:", " ".join(f"{roc_auc_score(y, WH[:, 2*l]):.2f}" for l in range(13)))
print("Whisper jump AUC theo tang vang:", " ".join(f"{roc_auc_score(y, WV[:, 2*l]):.2f}" for l in range(13)))
