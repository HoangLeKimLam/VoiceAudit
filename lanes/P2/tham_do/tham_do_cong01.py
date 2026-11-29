# -*- coding: utf-8 -*-
"""THAM DO (P2, 12/11): so do nhanh tren OOF natvi / naten de cac huong de xuat co can cu. KHONG phai ket qua nop.
So trong lanes/P2/BAO_CAO_1211.md muc 3 (cong 01 tham do) lay tu day.
  A. Vu oan o ngan sach 3 %: ai bi vu oan (nguon, nguoi noi, do dai, kenh).
  B. Cong 01 tham do: hoi quy logistic tren [max 6 kenh + 3 dau] (baseline de xuat trong P2/CLAUDE §4), 5 fold nguoi noi,
     roi mo phong cam cong: tep duoi nguong cong -> 01. Bien the: them thong ke quy dao diem + do dai; vector gop XLS-R.
Chay (tu goc kho): bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/tham_do/tham_do_cong01.py"""
import os
import sys
import warnings
from collections import Counter, defaultdict

warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from v6.boundary import detect as D  # noqa: E402
from v6.boundary import fuse9 as F9  # noqa: E402
from v6.boundary import fusion as F  # noqa: E402
from v6.boundary import heads2 as H2  # noqa: E402
from v6.natural import req_check as RC  # noqa: E402

OP = dict(f03=0.005, freg=0.005, fh=0.0025, ftts=0.0)
EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, np.float32), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


ctx = F9.Ctx9("fuse1", "fuse1", "h2", F.NAT_SETS)
recs = ctx.records(**OP)
R = {r["id"]: r for r in recs}
ids = [r["id"] for r in recs]
it = ctx.items
real = [i for i in ids if R[i]["expected"] == "01"]
edit = [i for i in ids if R[i]["expected"] != "01"]
print(f"tep cham: {len(ids)} · tep that {len(real)} · tep sua {len(edit)}")

# ---------- A. ai bi vu oan ----------
print("\n== A. VU OAN O NGAN SACH 3 % (OOF) ==")
fa = lambda i: R[i]["final"] in ("02", "03")  # noqa: E731
for lg in ("vi", "en"):
    rl = [i for i in real if ctx.lang[i] == lg]
    goc = [i for i in rl if not it[i]["meta"].get("edits_khong_tinh")]
    chuyen = [i for i in rl if it[i]["meta"].get("edits_khong_tinh")]
    for ten, g in (("tat ca tep that", rl), ("01 goc", goc), ("vua chuyen 01 (WebRTC<=2)", chuyen)):
        k = sum(map(fa, g))
        lo, hi = wilson(k, len(g))
        print(f"  {lg} {ten:28s} {k:3d}/{len(g):4d} = {k / max(len(g), 1):.3f} [{lo:.3f}-{hi:.3f}]")
    by = defaultdict(lambda: [0, 0])
    for i in goc:
        s = str(it[i]["meta"].get("source"))
        by[s][0] += fa(i); by[s][1] += 1
    print("     01 goc theo nguon:", {s: f"{a}/{b}={a / b:.3f}" for s, (a, b) in sorted(by.items())})
    pp = Counter(it[i]["meta"].get("person") for i in goc if fa(i))
    nper = len({it[i]["meta"].get("person") for i in goc})
    tot = sum(pp.values())
    top = pp.most_common(5)
    print(f"     nguoi noi: {nper} nguoi co tep 01 goc; {len(pp)} nguoi co vu oan; 5 nguoi dau chiem {sum(c for _, c in top)}/{tot}: {top}")
    byf = defaultdict(lambda: [0, 0])
    for i in goc:
        byf[ctx.fold[i]][0] += fa(i); byf[ctx.fold[i]][1] += 1
    print("     theo fold:", {f: f"{a}/{b}" for f, (a, b) in sorted(byf.items())})
    kc = Counter()
    for i in goc:
        if fa(i):
            for lv in {x["level2"] + ("/toan" if x.get("kind") == "global" else "") + ("|" + str(x.get("via")) if x.get("via") else "") for x in R[i]["rows"]}:
                kc[lv] += 1
    print("     kenh gay vu oan (01 goc):", dict(kc.most_common()))
    dur = np.array([len(ctx.PB[i]) * D.DT for i in goc])
    f_ = np.array([fa(i) for i in goc])
    qs = np.quantile(dur, [0, 0.33, 0.66, 1])
    print("     theo do dai:", [f"{qs[j]:.1f}-{qs[j + 1]:.1f}s: {f_[(dur >= qs[j]) & (dur <= qs[j + 1])].mean():.3f}" for j in range(3)])


# ---------- B. cong 01 tham do ----------
print("\n== B. CONG 01 THAM DO (hoc: tep sua vs tep that, 5 fold nguoi noi) ==")
y = np.array([0 if R[i]["expected"] == "01" else 1 for i in ids])
fold = np.array([ctx.fold[i] for i in ids])
lang = np.array([ctx.lang[i] for i in ids])


def traj(i):
    P = np.concatenate([ctx.PB[i][:, :2], ctx.PR[i][:, 2:]], 1) if ctx.PR is not ctx.PB else ctx.PB[i]
    T = len(P)
    k = max(1, int(0.25 / D.DT))                           # 0,25 s cao nhat
    srt = np.sort(P, 0)[::-1]
    return np.concatenate([logit(srt[0]), logit(srt[:k].mean(0)), logit(np.median(P, 0)), (P > 0.5).mean(0), [np.log(T * D.DT)]])


Xa = np.stack([np.concatenate([logit(ctx.PB[i].max(0)), logit(ctx.HP[i])]) for i in ids])          # baseline: max 6 kenh + 3 dau
Xb = np.stack([np.concatenate([traj(i), logit(ctx.HP[i])]) for i in ids])                            # + thong ke quy dao + do dai
pool = np.stack([np.load(os.path.join(H2.POOL, i + ".npy")).astype(np.float32) for i in ids])
print("  dac trung: A", Xa.shape, "· B", Xb.shape, "· vector gop", pool.shape)


def oof(X, pca=0, C=1.0):
    p = np.zeros(len(ids), np.float32)
    for f in range(5):
        tr, te = fold != f, fold == f
        steps = [StandardScaler()] + ([PCA(pca, random_state=0)] if pca else []) + [LogisticRegression(C=C, max_iter=2000, class_weight="balanced")]
        m = make_pipeline(*steps).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def danh_gia(ten, p):
    out = [f"  {ten:34s}"]
    final = {}
    for lg in ("vi", "en"):
        m = lang == lg
        auc = roc_auc_score(y[m], p[m])
        thr = {}
        for f in range(5):                                  # nguong cong: <= 10 % tep that (fold khac, cung ngon ngu) bi bao "co dau vet"
            thr[f] = np.quantile(p[m & (y == 0) & (fold != f)], 0.90)
        passed = np.array([p[j] >= thr[fold[j]] for j in np.where(m)[0]])
        yy = y[m]
        out.append(f"{lg}: AUC {auc:.3f} · that bi bao {passed[yy == 0].mean():.3f} · sua qua cong {passed[yy == 1].mean():.3f}")
        for j, ok in zip(np.where(m)[0], passed):
            final[ids[j]] = ok
    print(" | ".join(out))
    return final


def he_thong(ten, gate=None):
    rs = []
    for r in recs:
        r2 = dict(r)
        if gate is not None and not gate[r["id"]] and r["final"] in ("02", "03"):
            r2 = F.make_record(r["id"], it[r["id"]], [], "01", [])
        rs.append(r2)
    line = [f"  {ten:34s}"]
    for s in ("v6natvi", "v6naten"):
        m = RC.metrics([r for r in rs if r["set"] == s])
        line.append(f"{s[-2:]}: Req1 {m['1']:.3f} Req2 {m['2']:.3f} Req3 {m['3']:.3f} Req4 {m['4']:.3f}")
    print(" | ".join(line))


variants = {"A max 6 kenh + 3 dau (baseline)": oof(Xa), "B quy dao diem + do dai": oof(Xb),
            "C vector gop XLS-R (PCA 128)": oof(pool, pca=128, C=0.1)}
variants["D = B + C (trung binh logit)"] = 1 / (1 + np.exp(-(logit(variants["B quy dao diem + do dai"]) + logit(variants["C vector gop XLS-R (PCA 128)"])) / 2))
gates = {k: danh_gia(k, p) for k, p in variants.items()}
print("\n  He thong o ngan sach 3 % truoc / sau khi cam cong (tep duoi nguong cong -> 01):")
he_thong("khong cong (baseline)")
for k, g in gates.items():
    he_thong(k, g)

# cong chi can chan "tep that bi vu oan": trong so tep that bi vu oan, cong chan duoc bao nhieu?
print("\n  Trong so tep THAT dang bi vu oan, cong tra ve 01 bao nhieu:")
for k, g in gates.items():
    for lg in ("vi", "en"):
        v = [i for i in real if ctx.lang[i] == lg and fa(i)]
        print(f"    {k:34s} {lg}: {sum(not g[i] for i in v)}/{len(v)}")
