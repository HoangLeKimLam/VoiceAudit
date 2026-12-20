# AUC mối nối vs cùng vị trí trên tệp gốc: độ bất ngờ XLS-R (đầu tiền huấn luyện) so với verify_v1 / fuse1 tại cùng điểm.
import sys, json, pickle, numpy as np
from sklearn.metrics import roc_auc_score
B = "/data/work/longvnm/local/VoiceAudit_longvnm/"
r = [json.loads(l) for l in open(sys.argv[1])]
V = {**pickle.load(open(B + "experts/P4/oof/fcombo_v_vbal.pkl", "rb")), **pickle.load(open(B + "experts/P4/oof/fcombo_p4_xoakhop_mophong.pkl", "rb"))}
F = {**pickle.load(open(B + ".tmp_v6/cache/boundary_oof_fuse1.pkl", "rb")), **pickle.load(open(B + "experts/P4/oof/fuse1_p4_xoakhop_mophong.pkl", "rb"))}


def near(d, i, t, col):
    a = d[i].astype(np.float32); f = int(round(t / 0.02)); return float(a[max(0, f - 12): f + 13, col].max())


for x in r:
    col = 1 if x["kind"] == "xoa_loi" else 0
    x["verify"] = near(V, x["hid"], x["t"], col); x["fuse1"] = near(F, x["hid"], x["t"], col); x["neg_cos"] = -x["cos"]
KEYS = ("s_mean", "s_max", "neg_cos", "z", "rank", "verify", "fuse1")


def auc(pos, neg, k):
    y = [1] * len(pos) + [0] * len(neg); s = [p[k] for p in pos] + [p[k] for p in neg]
    return roc_auc_score(y, s) if len(set(y)) == 2 else float("nan")


by = {}
for x in r: by.setdefault(x["id"], {})[x["role"]] = x
for kind in ("xoa_loi", "ghep_chen"):
    for lang in ("vi", "en", "all"):
        g = [v for v in by.values() if "host" in v and any(k.startswith("seam") for k in v)
             and next(iter(v.values()))["kind"] == kind and (lang == "all" or next(iter(v.values()))["lang"] == lang)]
        pos = [s for v in g for k, s in v.items() if k.startswith("seam")]; neg = [v["host"] for v in g]
        if not g: continue
        row = {k: round(auc(pos, neg, k), 3) for k in KEYS}
        win = np.mean([s["s_mean"] > v["host"]["s_mean"] for v in g for k, s in v.items() if k.startswith("seam")])
        print(f"{kind:9s} {lang:3s} n_cap={len(g):3d} n_seam={len(pos):3d}  AUC {row}  thang_cap(s_mean)={win:.2f}")
# tương quan với verify_v1 trên mối nối: bổ sung hay trùng?
pos = [s for v in by.values() if "host" in v for k, s in v.items() if k.startswith("seam")]
if len(pos) > 5:
    from scipy.stats import spearmanr
    print("spearman(s_mean, verify) tren moi noi:", round(spearmanr([p["s_mean"] for p in pos], [p["verify"] for p in pos])[0], 3),
          " s_mean trung vi seam/host:", round(np.median([p["s_mean"] for p in pos]), 2),
          round(np.median([v["host"]["s_mean"] for v in by.values() if "host" in v]), 2))
