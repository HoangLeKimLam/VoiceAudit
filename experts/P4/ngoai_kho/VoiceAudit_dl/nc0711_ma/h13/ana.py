# phan tich res_*.pkl: AUC dau hieu "doan khac hai ben" (ABA), theo muc / nguon donor / do dai, bo sung cho verify_v1.
import os, sys, pickle
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.dirname(os.path.abspath(__file__))
res = pickle.load(open(os.path.join(OUT, sys.argv[1]), "rb"))
it = pickle.load(open(os.path.join(OUT, "items.pkl"), "rb"))
SC = ["lev", "tilt", "f0m", "f0r", "rate", "dec", "nf"]

def cos(a, b): return 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
def dist(k, a, b):
    if a is None or b is None: return None
    if k == "ltas": return float(np.sqrt(np.mean((a["ltas"] - b["ltas"]) ** 2)))
    if a[k] is None or b[k] is None: return None
    return abs(a[k] - b[k])

rows, meta = [], []
for r in res:
    if r["M"] is None or (r["L"] is None and r["R"] is None): continue
    f = {}
    for k in SC + ["ltas"]:
        dl, dr, dlr = dist(k, r["M"], r["L"]), dist(k, r["M"], r["R"]), dist(k, r["L"], r["R"])
        ds = [d for d in (dl, dr) if d is not None]
        f[k + "_min"] = min(ds) if ds else np.nan
        f[k + "_aba"] = (min(ds) - dlr) if (len(ds) == 2 and dlr is not None) else np.nan
    X = r["X"]
    if X[1] is not None:
        ds = [cos(X[1], x) for x in (X[0], X[2]) if x is not None]
        f["xlsr_min"] = min(ds) if ds else np.nan
        f["xlsr_aba"] = min(ds) - cos(X[0], X[2]) if (len(ds) == 2) else np.nan
    else: f["xlsr_min"] = f["xlsr_aba"] = np.nan
    f["ldur"] = np.log(r["t"] - r["s"])
    v = it[r["id"]]; e = [x for x in v["meta"].get("edits", []) if x.get("kind") == "segment"]
    kind = v["kind"]; lvl = "ky" if kind.endswith("_ky") else "vung" if kind.endswith("_vung") else "thuong"
    rows.append(f); meta.append(dict(id=r["id"], y=int(r["tag"] == "pos"), lang=v["meta"]["lang"], fold=v["fold"], lvl=lvl if r["tag"] == "pos" else "-",
                                     donor=(e[0].get("donor_where") if e and r["tag"] == "pos" else "-"), op=(e[0]["op"] if e and r["tag"] == "pos" else "-"),
                                     dur=r["t"] - r["s"], s=r["s"], t=r["t"], nM=r["M"]["n"]))
keys = list(rows[0].keys())
F = np.array([[rw[k] for k in keys] for rw in rows], float)
y = np.array([m["y"] for m in meta]); lang = np.array([m["lang"] for m in meta])
print(f"n doan: duong {y.sum()} / am {(1-y).sum()} (bo {len(res)-len(rows)} doan thieu loi trong doan / hai ben)")
print("do dai doan (s) duong / am median:", np.median([m['dur'] for m in meta if m['y']]).round(2), np.median([m['dur'] for m in meta if not m['y']]).round(2))

def auc(sel, col):
    x = F[sel, col]; yy = y[sel]; ok = ~np.isnan(x)
    if yy[ok].min() == yy[ok].max(): return np.nan, ok.sum()
    return roc_auc_score(yy[ok], x[ok]), ok.sum()

print("\n== AUC tung dau hieu (duong = doan dan that, am = doan gia o cuc tieu nang luong tren tep that) ==")
print("dau hieu      | vi     | en     | n(vi/en)")
for j, k in enumerate(keys):
    a1, n1 = auc(lang == "vi", j); a2, n2 = auc(lang == "en", j)
    print(f"{k:13s} | {a1:.3f} | {a2:.3f} | {n1}/{n2}")

# ket hop: LR theo fold nguoi noi (fold khac), NaN -> trung vi + co thieu
G = np.array([m["fold"] for m in meta])
def cv_lr(sel, cols):
    Xs = F[sel][:, cols]; ys = y[sel]; gs = G[sel]
    miss = np.isnan(Xs).astype(float); med = np.nanmedian(Xs, 0); Xs = np.where(np.isnan(Xs), med, Xs); Xs = np.c_[Xs, miss]
    p = np.zeros(len(ys))
    for g in np.unique(gs):
        tr, te = gs != g, gs == g
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(Xs[tr], ys[tr]); p[te] = m.predict_proba(Xs[te])[:, 1]
    return p
P = np.zeros(len(y))
groups = {"muc+LTAS+san": [k for k in keys if k.split("_")[0] in ("lev", "ltas", "tilt", "nf")],
          "F0+toc do+vang": [k for k in keys if k.split("_")[0] in ("f0m", "f0r", "rate", "dec")],
          "XLS-R": ["xlsr_min", "xlsr_aba"], "tat ca": keys}
print("\n== LR ket hop (OOF theo fold nguoi noi) ==")
allp = {}
for gname, ks in groups.items():
    cols = [keys.index(k) for k in ks if k in keys] + ([keys.index("ldur")] if "ldur" not in ks else [])
    out = []
    for L in ("vi", "en"):
        sel = lang == L; p = cv_lr(sel, cols); allp[(gname, L)] = (np.where(sel)[0], p)
        a = roc_auc_score(y[sel], p); neg = np.sort(p[y[sel] == 0])
        t1, t5 = np.quantile(neg, 0.99), np.quantile(neg, 0.95)
        out.append(f"{L}: AUC {a:.3f}, TPR@FPR1% {np.mean(p[y[sel]==1] > t1):.2f}, @5% {np.mean(p[y[sel]==1] > t5):.2f}")
    print(f"{gname:16s}", " | ".join(out))

# chi dung do dai (doi chung: do dai co lech giua duong / am khong)
for L in ("vi", "en"):
    sel = lang == L; print(f"chi log do dai {L}: AUC {roc_auc_score(y[sel], F[sel, keys.index('ldur')]):.3f}")

# theo nhom va bo sung verify_v1
V = pickle.load(open(os.path.join(BASE, "experts/P4/verify_v1/oof_verify_v1.pkl"), "rb"))
real = [i for i, v in it.items() if v.get("real") and i in V and v["set"] in ("v6natvi", "v6naten")]
mx = {}
for i in real: mx.setdefault((it[i]["meta"]["lang"], it[i]["fold"]), []).append(float(np.max(V[i][:, 0])))
def th(L, f): return np.quantile(sum([v for (l, g), v in mx.items() if l == L and g != f], []), 0.995)
TH = {(L, f): th(L, f) for L in ("vi", "en") for f in range(5)}
print("\n== theo nhom (LR 'tat ca'); bat = > nguong FPR doan gia 1 % / 5 % cung ngon ngu; verify bat = max cot ghep verify_v1 trong [s-0,5; t+0,5] >= nguong 0,5 % tep that fold khac ==")
for L in ("vi", "en"):
    idx, p = allp[("tat ca", L)]; neg = p[y[idx] == 0]; t1, t5 = np.quantile(neg, 0.99), np.quantile(neg, 0.95)
    rows_ = []
    for kk, ii in zip(idx, range(len(idx))):
        m = meta[kk]
        if not m["y"]: continue
        vb = None
        if m["id"] in V:
            z = V[m["id"]][:, 0].astype(float); a, b = max(0, int((m["s"] - 0.5) / 0.02)), int((m["t"] + 0.5) / 0.02) + 1
            vb = z[a:b].max() >= TH[(L, m["fold"])]
        rows_.append((m, p[ii], vb))
    def rep(name, f):
        R_ = [(pp, vb) for m, pp, vb in rows_ if f(m)]
        if not R_: return
        pp = np.array([a for a, _ in R_]); vb = np.array([b for _, b in R_], dtype=object)
        miss = vb == False  # noqa: E712
        au = roc_auc_score(np.r_[np.ones(len(pp)), np.zeros(len(neg))], np.r_[pp, neg])
        print(f"{L} {name:22s} n {len(pp):4d} AUC {au:.3f} bat@1% {np.mean(pp > t1):.2f} @5% {np.mean(pp > t5):.2f} | verify bat {np.mean(vb == True):.2f} | trong ca verify truot (n {miss.sum()}): bat@1% {np.mean(pp[miss] > t1) if miss.sum() else float('nan'):.2f} @5% {np.mean(pp[miss] > t5) if miss.sum() else float('nan'):.2f}")  # noqa: E712
    rep("tat ca", lambda m: True)
    for lv in ("thuong", "ky", "vung"): rep("muc " + lv, lambda m, lv=lv: m["lvl"] == lv)
    for d in ("cung_ban_ghi", "ban_ghi_khac"): rep("donor " + d, lambda m, d=d: m["donor"] == d)
    for op in ("ghep_thay", "ghep_chen"): rep(op, lambda m, op=op: m["op"] == op)
    rep("doan < 0,5 s", lambda m: m["dur"] < 0.5); rep("doan 0,5-1,5 s", lambda m: 0.5 <= m["dur"] < 1.5); rep("doan >= 1,5 s", lambda m: m["dur"] >= 1.5)
pickle.dump(dict(F=F, keys=keys, meta=meta, allp=allp), open(os.path.join(OUT, "ana_out.pkl"), "wb"))
