# -*- coding: utf-8 -*-
"""h01 bao cao tham do tu pauses.pkl (CPU)."""
import os, pickle, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe import FN  # noqa: E402

d = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pauses.pkl"), "rb"))
meta, res, pk = d["meta"], {r["id"]: r for r in d["res"]}, d["pk"]


def grp(i):
    m = meta[i]
    if m["set"] in ("natvi", "naten"):
        k = m["kind"]
        lv = "ky" if k.endswith("_ky") else "vung" if k.endswith("_vung") else "thuong"
        return f"{m['set']}:{'xoa' if k.startswith('xoa') else 'ghep'}:{lv}"
    return f"{m['set']}:{m['lang']}:{'xoa' if 'xoa' in m['kind'] else 'ghep'}"


# 1. phu ung vien
rows = {}
for i, m in meta.items():
    if m["real"] or i not in res:
        continue
    P = res[i]["P"]
    for t, c in m["js"]:
        inp = any(s - 0.02 <= t <= e + 0.02 for s, e, _ in P)
        pc = any(s - 0.1 <= t <= e + 0.1 for s, e, _ in P)
        f = bool(i in pk and np.any(np.abs(pk[i][0 if c == 1 else 1] - t) <= 0.1)) if i in pk else None
        rows.setdefault(grp(i), []).append((inp, pc, f))
print("## 1. Phu moc: trong khoang lang / ung vien khoang lang (+-100 ms) / fuse1 top-8 (+-100 ms) / fuse1 | trong lang / fuse1 | ngoai lang / hop")
print("| nhom | n moc | trong lang | ung vien lang | fuse1 | fuse1 khi trong lang | fuse1 khi ngoai | hop fuse1+lang |")
for g in sorted(rows):
    a = np.array([(x, y, -1 if z is None else z) for x, y, z in rows[g]], float)
    hasf = a[:, 2] >= 0
    fi = a[(a[:, 0] == 1) & hasf, 2]; fo = a[(a[:, 0] == 0) & hasf, 2]
    print(f"| {g} | {len(a)} | {a[:,0].mean():.0%} | {a[:,1].mean():.0%} | {a[hasf,2].mean() if hasf.any() else float('nan'):.0%} | "
          f"{fi.mean() if len(fi) else float('nan'):.0%} (n {len(fi)}) | {fo.mean() if len(fo) else float('nan'):.0%} (n {len(fo)}) | "
          f"{np.mean(np.maximum(a[hasf,1], a[hasf,2])) if hasf.any() else float('nan'):.0%} |")
for lg in ("vi", "en"):
    rr = [res[i] for i, m in meta.items() if m["real"] and m["lang"] == lg and i in res]
    print(f"tep that {lg}: {len(rr)} tep, khoang lang / s = {sum(len(r['P']) for r in rr) / sum(r['dur'] for r in rr):.2f}, / tep trung vi {np.median([len(r['P']) for r in rr]):.0f}")

# 2. bang dac trung: moi khoang lang
X, Y, G, L, FO, FID, VSS = [], [], [], [], [], [], []
for i, m in meta.items():
    if i not in res or not len(res[i]["P"]):
        continue
    for (s, e, _), f in zip(res[i]["P"], res[i]["F"]):
        lab = 0
        for t, c in m["js"]:
            if s - 0.02 <= t <= e + 0.02:
                lab = c
        X.append(f); Y.append(lab); G.append("real" if m["real"] else grp(i)); L.append(m["lang"]); FO.append(m["fold"]); FID.append(i)
        VSS.append(m["source"] == "vss")
X, Y, G, L, FO, FID, VSS = np.array(X), np.array(Y), np.array(G), np.array(L), np.array(FO), np.array(FID), np.array(VSS)
print("\n## 2. AUC tung dac trung: khoang lang chua moc vs khoang lang tep that cung ngon ngu (khong VSS); >0,5 = lon hon o moc")
tests = [("natvi:xoa", "vi"), ("natvi:ghep", "vi"), ("naten:xoa", "en"), ("naten:ghep", "en"), ("xk:vi:xoa", "vi"), ("xk:en:xoa", "en"), ("xk:vi:ghep", "vi"),
         ("xk:en:ghep", "en"), ("mt:vi:xoa", "vi"), ("mt:en:xoa", "en"), ("own:vi:xoa", "vi"), ("own:en:xoa", "en"), ("own:vi:ghep", "vi"), ("own:en:ghep", "en")]
print("| nhom | n | " + " | ".join(FN) + " |")
for pre, lg in tests:
    pos = np.array([g.startswith(pre) for g in G]) & (Y > 0)
    neg = (G == "real") & (L == lg) & ~VSS
    if pos.sum() < 10:
        continue
    au = []
    for k in range(len(FN)):
        v = np.r_[X[pos, k], X[neg, k]]; y = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
        ok = ~np.isnan(v)
        au.append(roc_auc_score(y[ok], v[ok]))
    print(f"| {pre} | {pos.sum()} | " + " | ".join(f"{a:.2f}" for a in au) + " |")

# 3. HGB OOF theo fold nguoi, hoc chi tren natvi/naten (moc vs moi khoang lang khac), cham o ngan sach 0,5 % / tep that
print("\n## 3. HGB tren 9 dac trung khoang lang, OOF 5 fold theo nguoi (hoc natvi/naten). Nguong = phan vi 99,5 % max diem / tep that cung ngon ngu (khong VSS), gop fold")
tr = np.array([g == "real" or g.startswith("nat") for g in G])
S = np.full(len(Y), np.nan)
for f in range(5):
    mt = tr & (FO != f)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(X[mt], (Y[mt] > 0).astype(int))
    S[FO == f] = clf.predict_proba(X[FO == f])[:, 1]
fmax = {}
for i, s in zip(FID, S):
    fmax[i] = max(fmax.get(i, 0), s)
for lg in ("vi", "en"):
    rv = [fmax[i] for i in fmax if meta[i]["real"] and meta[i]["lang"] == lg and meta[i]["source"] != "vss"]
    rvv = [fmax[i] for i in fmax if meta[i]["real"] and meta[i]["lang"] == lg and meta[i]["source"] == "vss"]
    th = np.quantile(rv, 0.995)
    print(f"\n{lg}: nguong {th:.3f} (n that {len(rv)}; vu oan VSS o nguong nay {np.mean(np.array(rvv) >= th) if rvv else float('nan'):.1%} / {len(rvv)})")
    print("| nhom | n moc trong lang | AUC moc vs lang that | bat o ngan sach | bat khi fuse1 KHONG de cu | n |")
    for pre, l2 in tests:
        if l2 != lg:
            continue
        pos = np.array([g.startswith(pre) for g in G]) & (Y > 0)
        neg = (G == "real") & (L == lg) & ~VSS
        if pos.sum() < 10:
            continue
        auc = roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[S[pos], S[neg]])
        hit = S[pos] >= th
        mm = []                                   # moc trong lang ma fuse1 khong de cu: lang co bat khong
        for i in set(FID[pos]):
            P = res[i]["P"]; sc = S[FID == i]
            for t, c in meta[i]["js"]:
                q = [n for n, (s, e, _) in enumerate(P) if s - 0.02 <= t <= e + 0.02]
                if not q or i not in pk:
                    continue
                f1 = np.any(np.abs(pk[i][0 if c == 1 else 1] - t) <= 0.1)
                if not f1:
                    mm.append(sc[q[0]] >= th)
        print(f"| {pre} | {pos.sum()} | {auc:.2f} | {np.mean(hit):.0%} | {np.mean(mm) if mm else float('nan'):.0%} | {len(mm)} |")
