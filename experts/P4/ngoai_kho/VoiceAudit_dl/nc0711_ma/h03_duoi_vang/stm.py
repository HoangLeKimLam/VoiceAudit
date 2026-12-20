# h03 tham do D: p4_suatay_mophong (cat o bien khoang lang VAD, fade-out -> fade-in 10-50 ms) - moc xoa + bien ghep vs diem U / M cung tep; fuse1 tai cung diem
import json, os, sys, pickle, numpy as np, soundfile as sf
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
f1 = pickle.load(open(os.path.join(C.OOF_DIR, "fuse1_p4_suatay_mophong.pkl"), "rb"))
rng = np.random.default_rng(9)
m = json.load(open(os.path.join(BASE, "data_labels/v6/p4_suatay_mophong/manifest.json")))
R = []
for e in m:
    if e["id"] not in f1 or e["meta"].get("lockbox"): continue
    w = os.path.normpath(os.path.join(V4, e["wav"]))
    x, _ = sf.read(w, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
    E, bb, tc = env(x); st = file_stats(E, bb); G = gaps(bb, tc); dur = len(x) / SR
    J = C.D.joints(e["meta"]); allj = [t for t, _ in J]; p = f1[e["id"]].astype(np.float32)
    fs = lambda t, ch: float(p[max(0, int(t / C.DT) - 2):int(t / C.DT) + 3, ch].max())
    sp = [(ed["start"], ed["end"]) for ed in e["meta"]["edits"] if ed.get("start") is not None]
    ok = lambda t: min([abs(t - u) for u in allj] + [9]) >= 0.5 and not any(a - 0.3 <= t <= b + 0.3 for a, b in sp) and 0.2 < t < dur - 0.2
    for t, c in J:
        if 0.2 < t < dur - 0.2 and c in (1, 2): R.append((e["id"], e["meta"]["lang"], "xoa" if c == 2 else "ghep", 1, fs(t, c - 1), point_feats(E, bb, tc, st, t)))
    for t in [t for t in rng.uniform(0, dur, 40) if ok(t)][:10]: R.append((e["id"], e["meta"]["lang"], "U", 0, max(fs(t, 0), fs(t, 1)), point_feats(E, bb, tc, st, t)))
    for t in [g[2] for g in G if ok(g[2])][:10]: R.append((e["id"], e["meta"]["lang"], "M", 0, max(fs(t, 0), fs(t, 1)), point_feats(E, bb, tc, st, t)))
pickle.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stm_rows.pkl"), "wb"))
lg = lambda q: np.log(np.clip(q, 1e-4, 1 - 1e-4) / (1 - np.clip(q, 1e-4, 1 - 1e-4)))
def cv(X, y, g):
    o = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        o[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=800)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return o
rec = lambda s, y: float((s[y == 1] > np.quantile(s[y == 0], .995)).mean())
for kind in ("xoa", "ghep"):
    for ctl in ("U", "M"):
        S = [r for r in R if r[2] in (kind, ctl)]
        X = np.nan_to_num(np.array([r[5] for r in S], float)); y = np.array([r[3] for r in S]); g = np.array([r[0] for r in S]); s = np.array([r[4] for r in S])
        pt = cv(X, y, g); pc = cv(np.c_[X, lg(s)], y, g)
        print(f"{kind} vs {ctl}: n+={y.sum()} n-={(1-y).sum()} | fuse1 {roc_auc_score(y, s):.3f}/{rec(s, y):.2f} | duoi {roc_auc_score(y, pt):.3f}/{rec(pt, y):.2f} | fuse1+duoi {roc_auc_score(y, pc):.3f}/{rec(pc, y):.2f} | " + " ".join(f"{n}={roc_auc_score(y, X[:, k]):.2f}" for k, n in enumerate(NAMES)))
