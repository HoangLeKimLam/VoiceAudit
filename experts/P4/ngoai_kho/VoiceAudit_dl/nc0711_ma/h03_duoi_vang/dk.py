# h03 tham do C: p4_dieukien truc vang (vang SAU khi sua) - moc xoa vs diem min khoang lang cung tep; kem fuse1 neu co
import json, os, sys, numpy as np, soundfile as sf, collections
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat import env, file_stats, point_feats, gaps, SR, NAMES
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, BASE)
from experts.P4 import common as C
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
rng = np.random.default_rng(5)
m = json.load(open(os.path.join(BASE, "data_labels/v6/p4_dieukien/manifest.json")))
by = collections.defaultdict(list)
for e in m:
    c = e["meta"].get("cond", {})
    if c.get("truc") == "vang" and e["kind"].startswith("xoa_loi") and not e["meta"].get("lockbox"):
        by[c["gia_tri"]].append(e)
for rt, L in sorted(by.items()):
    rng.shuffle(L); R = []
    for e in L[:90]:
        w = os.path.normpath(os.path.join(V4, e["wav"]))
        if not os.path.exists(w): continue
        x, _ = sf.read(w, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
        E, bb, tc = env(x); st = file_stats(E, bb); G = gaps(bb, tc); dur = len(x) / SR
        xj = C.joints2(e["meta"])[1]; allj = [t for t, _ in C.D.joints(e["meta"])]
        for t in xj:
            if 0.2 < t < dur - 0.2: R.append((e["id"], 1, point_feats(E, bb, tc, st, t)))
        for t in rng.uniform(0.2, dur - 0.2, 24):
            if min([abs(t - u) for u in allj] + [9]) >= 0.5: R.append((e["id"], 0, point_feats(E, bb, tc, st, t)))
    X = np.nan_to_num(np.array([r[2] for r in R], float)); y = np.array([r[1] for r in R]); g = np.array([r[0] for r in R])
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=800)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    print(f"vang {rt}: n+={y.sum()} n-={(1-y).sum()} CV-AUC duoi={roc_auc_score(y, p):.3f} bat@0.5%={(p[y==1] > np.quantile(p[y==0], .995)).mean():.2f} | " + " ".join(f"{n}={roc_auc_score(y, X[:, k]):.2f}" for k, n in enumerate(NAMES)))
