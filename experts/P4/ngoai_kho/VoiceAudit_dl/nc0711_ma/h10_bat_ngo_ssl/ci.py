# CI bootstrap theo cặp (tệp) cho AUC mối nối vs gốc cùng vị trí; thêm tổ hợp hạng fuse1 + (-cos).
import json, numpy as np, runpy, sys
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
sys.argv = ["x", "res_xlsr.jsonl"]; g = runpy.run_path("phan_tich.py")
by = g["by"]; rng = np.random.default_rng(0)
for kind in ("xoa_loi", "ghep_chen"):
    P = [v for v in by.values() if "host" in v and len(v) > 1 and v["host"]["kind"] == kind]
    def auc(ps, k):
        pos = [s[k] for v in ps for r, s in v.items() if r.startswith("seam")]; neg = [v["host"][k] for v in ps]
        return roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg)
    rows = [s for v in P for s in v.values()]
    for k in ("neg_cos", "fuse1"):
        r = rankdata([x[k] for x in rows]) / len(rows)
        for x, q in zip(rows, r): x["r_" + k] = q
    for x in rows: x["comb"] = x["r_neg_cos"] + x["r_fuse1"]
    for k in ("s_max", "neg_cos", "fuse1", "comb"):
        bs = [auc([P[i] for i in rng.integers(0, len(P), len(P))], k) for _ in range(2000)]
        print(kind, k, round(auc(P, k), 3), "CI95", np.percentile(bs, [2.5, 97.5]).round(3))
