# -*- coding: utf-8 -*-
"""h18 C2: fuse1 'chi cham tai khoang lang' (giam T huu hieu) GOP voi fuse1 khung, chia ngan sach -> bat TAT CA moc (trong + ngoai lang).
Tep ngan natvi/naten goc + xk + mt. Nguong: luoi ti le chia a2/(a1+a2); vu oan hop tren tep that khong VSS <= 0,5 %."""
import os, pickle, sys
import numpy as np
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, BASE)
from experts.P4 import common as C  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
d = pickle.load(open(os.path.join(os.path.dirname(HERE), "h01_khoang_lang", "pauses.pkl"), "rb")); meta, res = d["meta"], {r["id"]: r for r in d["res"]}
f1 = C.fuse1()
for s in ("p4_xoakhop_mophong", "p4_suatay_mophong"):
    f1.update(pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{s}.pkl"), "rb")))
DT = C.DT
ids = [i for i in meta if i in res and i in f1]
FR, PA, JT = {}, {}, []                     # max khung / max khoang lang theo cot; moc
for i in ids:
    p = f1[i][:, :2].astype(np.float32); FR[i] = p.max(0)
    U = [p[max(0, int((s - .04) / DT)):int(np.ceil((e + .04) / DT))].max(0) for s, e, _ in res[i]["P"]]
    PA[i] = np.max(U, 0) if U else np.zeros(2)
    m = meta[i]
    for t, cj in m["js"]:
        c = 0 if cj == 1 else 1
        fw = p[max(0, int((t - .1) / DT)):int((t + .1) / DT) + 1, c].max()
        q = [k for k, (s, e, _) in enumerate(res[i]["P"]) if s - .02 <= t <= e + .02]
        pw = U[q[0]][c] if q else -1.0
        g = f"{m['set']}:{m['lang']}:{'xoa' if c else 'ghep'}"
        JT.append((g, c, m["lang"], fw, pw, bool(q)))
real = {lg: [i for i in ids if meta[i]["real"] and meta[i]["lang"] == lg and meta[i]["source"] != "vss"] for lg in ("vi", "en")}
vss = [i for i in ids if meta[i]["real"] and meta[i]["source"] == "vss"]
J = np.array([(fw, pw) for _, _, _, fw, pw, _ in JT]); JG = np.array([g for g, *_ in JT]); JC = np.array([c for _, c, *_ in JT]); JIN = np.array([x[5] for x in JT])


def thr(lg, c, w):
    """thong ke thu tu: K = 0,5 % * n tep that; khung bat k1 = floor(K(1-w)) tep, khoang lang k2 = floor(K w) tep; tra (t1, t2, vu oan hop thuc)."""
    fr = np.sort([FR[i][c] for i in real[lg]]); pa = np.sort([PA[i][c] for i in real[lg]]); K = 0.005 * len(fr)
    k1, k2 = int(np.floor(K * (1 - w) + 1e-9)), int(np.floor(K * w + 1e-9))
    t1 = fr[-(k1 + 1)] if w < 1 else np.inf; t2 = pa[-(k2 + 1)] if w > 0 else np.inf
    frr = np.array([FR[i][c] for i in real[lg]]); paa = np.array([PA[i][c] for i in real[lg]])
    return t1, t2, np.mean((frr > t1) | (paa > t2))


for lg in ("vi", "en"):
    for c in (0, 1):
        fr = np.array([FR[i][c] for i in real[lg]]); pa = np.array([PA[i][c] for i in real[lg]])
        print(lg, c, len(fr), "top6 khung", np.sort(fr)[-6:], "top6 lang", np.sort(pa)[-6:])
print("| nhom | n moc (trong lang) | fuse1 khung, 0,5 % | chi khoang lang, 0,5 % | hop, chia 50/50 | hop, chia 75/25 (lang/khung) | vu oan VSS khung / hop 50 / hop 75 |")
for g in sorted(set(JG)):
    lg = g.split(":")[1]; c = 0 if g.endswith("ghep") else 1
    w0 = JG == g
    if w0.sum() < 20:
        continue
    cells = []
    for w in (0.0, 1.0, 0.5, 0.75):
        t1, t2, fa = thr(lg, c, w)
        hit = (J[w0, 0] > t1) | (J[w0, 1] > t2)
        cells.append(f"{hit.mean():.0%} (vo {fa:.2%})")
    vs = []
    for w in (0.0, 0.5, 0.75):
        t1, t2, _ = thr("vi", c, w)
        vs.append(f"{np.mean([(FR[i][c] > t1) or (PA[i][c] > t2) for i in vss]):.1%}")
    print(f"| {g} | {w0.sum()} ({JIN[w0].mean():.0%}) | " + " | ".join(cells) + " | " + " / ".join(vs) + " |")
