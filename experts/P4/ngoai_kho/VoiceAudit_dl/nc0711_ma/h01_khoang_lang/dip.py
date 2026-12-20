# luat 1 dac trung: min dip / tep (khoang lang sau nhat). Nguong = phan vi 0,5 % cua min-dip tep that cung ngon ngu (khong VSS).
import pickle, numpy as np
from sklearn.metrics import roc_auc_score
d = pickle.load(open("pauses.pkl", "rb")); meta, res = d["meta"], {r["id"]: r for r in d["res"]}
K = 2                                                   # cot dip
def fmin(i): F = res[i]["F"]; return F[:, K].min() if len(F) else 0.0
for lg in ("vi", "en"):
    rv = np.array([fmin(i) for i, m in meta.items() if m["real"] and m["lang"] == lg and m["source"] != "vss" and i in res])
    vs = np.array([fmin(i) for i, m in meta.items() if m["real"] and m["lang"] == lg and m["source"] == "vss" and i in res])
    th = np.quantile(rv, 0.005)
    print(f"{lg}: nguong dip {th:.1f} dB (that n {len(rv)}, trung vi {np.median(rv):.1f}); VSS vuot nguong {np.mean(vs <= th) if len(vs) else float('nan'):.1%} / {len(vs)}")
    for name, sel in (("own xoa fade10", lambda i, m: m["set"] == "own" and "xoa" in i and i.endswith("_m")), ("own xoa cat cung", lambda i, m: m["set"] == "own" and "xoa" in i and i.endswith("_c")),
                      ("own chen fade10", lambda i, m: m["set"] == "own" and "chen" in i and i.endswith("_m")), ("own chen cat cung", lambda i, m: m["set"] == "own" and "chen" in i and i.endswith("_c")),
                      ("xk (noi khop)", lambda i, m: m["set"] == "xk"), ("mt (fade ra-vao 10-50)", lambda i, m: m["set"] == "mt"),
                      ("nat xoa", lambda i, m: m["set"] in ("natvi", "naten") and m["kind"].startswith("xoa")), ("nat ghep", lambda i, m: m["set"] in ("natvi", "naten") and m["kind"].startswith("ghep"))):
        ids = [i for i, m in meta.items() if not m["real"] and m["lang"] == lg and i in res and sel(i, m)]
        jp, tep = [], []
        for i in ids:
            P, F = res[i]["P"], res[i]["F"]
            q = [n for n, (s, e, _) in enumerate(P) if any(s - 0.02 <= t <= e + 0.02 for t, _ in meta[i]["js"])]
            if q: jp.append(F[q, K].min() <= th)
            tep.append(fmin(i) <= th)
        if ids:
            print(f"  {name}: tep {len(ids)}, bao tep {np.mean(tep):.0%}, moc-trong-lang bat dung cho {np.mean(jp) if jp else float('nan'):.0%} (n {len(jp)})")
