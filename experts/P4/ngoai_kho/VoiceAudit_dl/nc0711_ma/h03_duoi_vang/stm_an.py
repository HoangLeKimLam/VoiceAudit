import pickle, os, sys, numpy as np, collections, json
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D = os.path.dirname(os.path.abspath(__file__)); R = pickle.load(open(os.path.join(D, "stm_rows.pkl"), "rb"))
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
fade = {e["id"]: e["meta"]["edits"][0].get("fade_ms") for e in json.load(open(os.path.join(BASE, "data_labels/v6/p4_suatay_mophong/manifest.json")))}
def cv(X, y, g):
    o = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        o[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=800)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return o
for kind in ("xoa", "ghep"):
    for fs_name, cols in (("tat ca 9", list(range(9))), ("bo dip/muc (chi hinh: jump,shape,slope,decay_after_up)", [0, 5, 6, 7, 8])):
        S = [r for r in R if r[2] in (kind, "M")]
        X = np.nan_to_num(np.array([r[5] for r in S], float))[:, cols]; y = np.array([r[3] for r in S]); g = np.array([r[0] for r in S]); s = np.array([r[4] for r in S])
        p = cv(X, y, g)
        mxp, mxs = collections.defaultdict(lambda: -1.0), collections.defaultdict(lambda: -1.0); jp, js = collections.defaultdict(lambda: -1.0), collections.defaultdict(lambda: -1.0)
        for gi, yi, pi, si in zip(g, y, p, s):
            if yi == 0: mxp[gi] = max(mxp[gi], pi); mxs[gi] = max(mxs[gi], si)
            else: jp[gi] = max(jp[gi], pi); js[gi] = max(js[gi], si)
        Mp, Ms = np.array(list(mxp.values())), np.array(list(mxs.values())); ids = list(jp)
        Jp, Js = np.array([jp[i] for i in ids]), np.array([js[i] for i in ids])
        fb = collections.defaultdict(list)
        for i, a in zip(ids, Jp > np.quantile(Mp, .99)): fb[round(fade[i] / 10) * 10].append(a)
        print(f"{kind} [{fs_name}] AUC diem={roc_auc_score(y, p):.3f} | muc tep (null = max diem M moi tep, {len(Mp)} tep): duoi bat @5%={np.mean(Jp > np.quantile(Mp, .95)):.2f} @1%={np.mean(Jp > np.quantile(Mp, .99)):.2f} | fuse1 @5%={np.mean(Js > np.quantile(Ms, .95)):.2f} @1%={np.mean(Js > np.quantile(Ms, .99)):.2f} | duoi@1% theo fade: " + " ".join(f"{k}ms:{np.mean(v):.2f}(n{len(v)})" for k, v in sorted(fb.items())))
