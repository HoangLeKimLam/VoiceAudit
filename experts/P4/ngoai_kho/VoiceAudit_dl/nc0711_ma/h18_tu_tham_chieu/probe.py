# -*- coding: utf-8 -*-
"""h18 tham do: tu tham chieu trong tep = khoang lang tu nhien cua chinh tep lam phan phoi nen.
Doc pauses.pkl cua h01 (9 dac trung / khoang lang) + fuse1 OOF. CPU. Chi ghi o thu muc nay.
A. dac trung vat ly: tho vs z LOO theo khoang lang cua tep vs xep hang conformal; HGB tho / z / tho+z.
B. diem fuse1 tai khoang lang: tho vs z LOO vs khoang cach toi khoang lang 'la nhat' con lai (top1 - top2).
D. hai mau: muc nen cac khoang lang TRONG doan dan vs NGOAI (ghep co 2 moc)."""
import os, pickle, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, BASE)
from experts.P4 import common as C  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
H01 = os.path.join(os.path.dirname(HERE), "h01_khoang_lang", "pauses.pkl")
FN = ["dur", "dur_rel", "dip", "fdiff", "fdiff_hi", "fsign", "disc", "flux", "level"]
d = pickle.load(open(H01, "rb")); meta, res = d["meta"], {r["id"]: r for r in d["res"]}


def grp(i):
    m = meta[i]
    if m["real"]:
        return "real"
    if m["set"] in ("natvi", "naten"):
        return f"{m['set']}:{'xoa' if m['kind'].startswith('xoa') else 'ghep'}"
    return f"{m['set']}:{m['lang']}:{'xoa' if 'xoa' in m['kind'] else 'ghep'}"


def loo(f, floor):
    """z LOO: (f_i - median_{j!=i}) / max(1,4826 MAD_{j!=i}, floor); va ti le j!=i co f_j >= f_i (xep hang conformal)."""
    n = len(f); z = np.full(n, np.nan); cr = np.full(n, np.nan)
    if n < 5:
        return z, cr
    for i in range(n):
        o = np.delete(f, i); o = o[~np.isnan(o)]
        if len(o) < 4 or np.isnan(f[i]):
            continue
        md = np.median(o); s = 1.4826 * np.median(np.abs(o - md))
        z[i] = (f[i] - md) / max(s, floor); cr[i] = np.mean(o >= f[i])
    return z, cr


# ---------- bang khoang lang
R = []
for i, m in meta.items():
    if i not in res or not len(res[i]["P"]):
        continue
    for k, ((s, e, mm), f) in enumerate(zip(res[i]["P"], res[i]["F"])):
        lab = 0
        for t, c in m["js"]:
            if s - 0.02 <= t <= e + 0.02:
                lab = c
        R.append((i, k, s, e, lab, grp(i), m["lang"], m["fold"], m["source"] == "vss", len(res[i]["P"])))
FID = np.array([r[0] for r in R]); KK = np.array([r[1] for r in R]); Y = np.array([r[4] for r in R]); G = np.array([r[5] for r in R])
L = np.array([r[6] for r in R]); FO = np.array([r[7] for r in R]); VSS = np.array([r[8] for r in R]); NP = np.array([r[9] for r in R])
X = np.concatenate([res[i]["F"] for i in dict.fromkeys(FID)])
assert len(X) == len(R)
realn = (G == "real") & ~VSS
# huong: dau sao cho AUC tho >= 0,5 tren gop own+xk+mt (1 bit / dac trung, ghi ro trong bao cao)
tgt = np.array([g.split(":")[0] in ("own", "xk", "mt") for g in G]) & (Y > 0)
SG = np.ones(len(FN))
for k in range(len(FN)):
    v = np.r_[X[tgt, k], X[realn, k]]; ok = ~np.isnan(v)
    SG[k] = 1 if roc_auc_score(np.r_[np.ones(tgt.sum()), np.zeros(realn.sum())][ok], v[ok]) >= 0.5 else -1
XO = X * SG
floor = 0.25 * 1.4826 * np.nanmedian(np.abs(XO[realn] - np.nanmedian(XO[realn], 0)), 0)
Z = np.full_like(XO, np.nan); CR = np.full_like(XO, np.nan)
start = 0
for i in dict.fromkeys(FID):
    n = len(res[i]["P"])
    for k in range(len(FN)):
        Z[start:start + n, k], CR[start:start + n, k] = loo(XO[start:start + n, k], floor[k])
    start += n
print(f"khoang lang: {len(R)}; tep that khong VSS {len(set(FID[realn]))}; so khoang lang / tep that trung vi {np.median([len(res[i]['P']) for i in set(FID[realn])]):.0f}")
print("huong dac trung (1 = lon hon o moc):", dict(zip(FN, SG.astype(int))))

GROUPS = [("natvi:xoa", "vi"), ("natvi:ghep", "vi"), ("naten:xoa", "en"), ("naten:ghep", "en"), ("xk:vi:xoa", "vi"), ("xk:en:xoa", "en"),
          ("xk:vi:ghep", "vi"), ("xk:en:ghep", "en"), ("mt:vi:ghep", "vi"), ("mt:en:ghep", "en"), ("own:vi:xoa", "vi"), ("own:en:xoa", "en"),
          ("own:vi:ghep", "vi"), ("own:en:ghep", "en")]


def budget(S, lg):
    """nguong = phan vi 99,5 % cua max diem / tep that khong VSS cung ngon ngu; tra (nguong, vu oan VSS)."""
    fm, fv = {}, {}
    for i, s, r, v in zip(FID, S, G == "real", VSS):
        if not r or meta[i]["lang"] != lg or np.isnan(s):
            continue
        (fv if v else fm)[i] = max((fv if v else fm).get(i, -np.inf), s)
    th = np.quantile(list(fm.values()), 0.995)
    return th, np.mean(np.array(list(fv.values())) >= th) if fv else np.nan


def table(name, cols):
    print(f"\n### {name}: AUC khoang lang co moc vs khoang lang tep that (khong VSS) | bat o ngan sach 0,5 %/tep")
    print("| nhom | n | " + " | ".join(c for c, _ in cols) + " |")
    ths = {lg: {c: budget(S, lg) for c, S in cols} for lg in ("vi", "en")}
    for pre, lg in GROUPS:
        pos = np.array([g.startswith(pre) for g in G]) & (Y > 0); neg = realn & (L == lg)
        if pos.sum() < 10:
            continue
        cells = []
        for c, S in cols:
            v = np.r_[S[pos], S[neg]]; ok = ~np.isnan(v)
            au = roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())][ok], v[ok])
            cells.append(f"{au:.2f} / {np.mean(np.nan_to_num(S[pos], nan=-np.inf) >= ths[lg][c][0]):.0%}")
        print(f"| {pre} | {pos.sum()} | " + " | ".join(cells) + " |")
    print("| vu oan VSS (vi) | | " + " | ".join(f"{ths['vi'][c][1]:.1%}" for c, _ in cols) + " |")


# ---------- A1. tung dac trung: tho vs z
for k in (0, 2, 3, 4, 7):
    table(f"A1 {FN[k]}", [("tho", XO[:, k]), ("z LOO", Z[:, k]), ("tho+z (tong hang)", None)][:2])

# ---------- A2. dinh vi: moc co phai khoang lang la nhat cua tep (theo tho / z)?
print("\n### A2 dinh vi trong tep: moc la khoang lang top-1 cua tep (theo tung cot) | ngau nhien = 1/n")
print("| nhom | n tep | 1/n TB | " + " | ".join(f"{FN[k]} tho / z" for k in (0, 2, 3, 7)) + " |")
for pre, lg in GROUPS:
    ids = sorted(set(FID[np.array([g.startswith(pre) for g in G]) & (Y > 0)]))
    if len(ids) < 10:
        continue
    out, chance = [], []
    for k in (0, 2, 3, 7):
        h_r, h_z = [], []
        for i in ids:
            w = FID == i; yy = Y[w] > 0
            for S, h in ((XO[w, k], h_r), (Z[w, k], h_z)):
                if np.all(np.isnan(S)):
                    continue
                h.append(bool(yy[np.nanargmax(S)]))
            if k == 0:
                chance.append(yy.sum() / w.sum())
        out.append(f"{np.mean(h_r):.0%} / {np.mean(h_z):.0%}")
    print(f"| {pre} | {len(ids)} | {np.mean(chance):.0%} | " + " | ".join(out) + " |")

# ---------- A3. HGB hoc tren own + lang tep that khong VSS, OOF theo fold nguoi
def hgb(F):
    S = np.zeros(len(Y)); tr0 = np.isin([g.split(":")[0] for g in G], ["own", "real"]) & ~VSS
    for f in range(5):
        tr = tr0 & (FO != f)
        S[FO == f] = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(
            F[tr], (Y[tr] > 0).astype(int)).predict_proba(F[FO == f])[:, 1]
    return S
NPf = NP[:, None].astype(float)
table("A3 HGB (hoc own + lang that, OOF theo nguoi)", [("tho 9", hgb(XO)), ("z 9", hgb(np.c_[Z, NPf])), ("tho+z 18", hgb(np.c_[XO, Z, NPf]))])

# ---------- B. fuse1 tai khoang lang
f1 = C.fuse1()
for s in ("p4_xoakhop_mophong", "p4_suatay_mophong"):
    f1.update(pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{s}.pkl"), "rb")))
DT = C.DT
U = np.full((len(R), 2), np.nan)
for n, r in enumerate(R):
    i, s, e = r[0], r[2], r[3]
    if i in f1:
        p = f1[i].astype(np.float32); a = max(0, int((s - 0.04) / DT)); b = min(len(p), int(np.ceil((e + 0.04) / DT)))
        U[n] = p[a:b, :2].max(0)
U = np.log(np.clip(U, 1e-5, 1 - 1e-5) / (1 - np.clip(U, 1e-5, 1 - 1e-5)))
UZ = np.full_like(U, np.nan); GAP = np.full_like(U, np.nan)
fl = 0.25 * 1.4826 * np.nanmedian(np.abs(U[realn] - np.nanmedian(U[realn], 0)), 0)
for i in dict.fromkeys(FID):
    w = np.where(FID == i)[0]
    for c in (0, 1):
        UZ[w, c], _ = loo(U[w, c], fl[c])
        u = U[w, c]
        if len(u) >= 2 and not np.isnan(u).all():
            srt = np.sort(u)
            GAP[w, c] = u - np.where(u == srt[-1], srt[-2], srt[-1])        # u_i - max_{j!=i} u_j
# fuse1 tho toan tep (khung): diem moc = max khung trong +-100 ms; diem tep = max khung
print(f"\n### B fuse1 tai khoang lang (chi moc nam trong khoang lang). Cot 0 = ghep, 1 = xoa. Moi o: AUC (khoang lang moc vs khoang lang tep that) / bat o ngan sach 0,5 %/tep")
for c, cn in ((0, "ghep"), (1, "xoa")):
    th0 = {}
    for lg in ("vi", "en"):
        fm = [f1[i][:, c].astype(float).max() for i in set(FID[realn & (L == lg)]) if i in f1]
        fv = [f1[i][:, c].astype(float).max() for i in set(FID[(G == "real") & VSS & (L == lg)]) if i in f1]
        t = np.quantile(fm, 0.995); th0[lg] = (t, np.mean(np.array(fv) >= t) if fv else np.nan)
    cols = [("tho (khoang lang)", U[:, c]), ("z LOO", UZ[:, c]), ("top1-top2", GAP[:, c])]
    ths = {lg: {nm: budget(S, lg) for nm, S in cols} for lg in ("vi", "en")}
    print(f"\n**cot {cn}** | nguong fuse1 toan tep vi {th0['vi'][0]:.3f} (vu oan VSS {th0['vi'][1]:.1%}), en {th0['en'][0]:.3f}")
    print("| nhom | n moc trong lang | fuse1 khung toan tep (bat) | " + " | ".join(nm for nm, _ in cols) + " |")
    cc = 1 if cn == "ghep" else 2
    for pre, lg in GROUPS:
        pos = np.array([g.startswith(pre) for g in G]) & (Y == cc) & ~np.isnan(U[:, c]); neg = realn & (L == lg) & ~np.isnan(U[:, c])
        if pos.sum() < 10:
            continue
        hit0 = []
        for n in np.where(pos)[0]:
            i = FID[n]; p = f1[i][:, c].astype(float)
            ts = [t for t, cj in meta[i]["js"] if cj == cc and R[n][2] - 0.02 <= t <= R[n][3] + 0.02]
            hit0.append(any(p[max(0, int((t - 0.1) / DT)):int((t + 0.1) / DT) + 1].max() >= th0[lg][0] for t in ts))
        cells = [f"{np.mean(hit0):.0%}"]
        for nm, S in cols:
            au = roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[S[pos], S[neg]])
            cells.append(f"{au:.2f} / {np.mean(np.nan_to_num(S[pos], nan=-np.inf) >= ths[lg][nm][0]):.0%}")
        print(f"| {pre} | {pos.sum()} | " + " | ".join(cells) + " |")
    print("| vu oan VSS (vi) | | " + f"{th0['vi'][1]:.1%} | " + " | ".join(f"{ths['vi'][nm][1]:.1%}" for nm, _ in cols) + " |")

# ---------- D. hai mau: muc nen khoang lang trong doan dan vs ngoai (ghep co >= 2 moc)
print("\n### D hai mau muc nen (level) khoang lang TRONG doan [moc1, moc2] vs NGOAI; tep that: doan ngau nhien cung do dai. AUC |t| (Welch)")
rng = np.random.default_rng(0)
def tstat(lv, inside):
    a, b = lv[inside], lv[~inside]
    if len(a) < 1 or len(b) < 2:
        return np.nan
    sb = np.std(b, ddof=1) if len(b) > 1 else 0
    return abs(a.mean() - b.mean()) / np.sqrt(sb ** 2 / len(b) + (np.std(a, ddof=1) ** 2 if len(a) > 1 else sb ** 2) / len(a) + 1e-6)
for lg in ("vi", "en"):
    real_ids = sorted(set(FID[realn & (L == lg)]))
    for pre in ("natvi:ghep" if lg == "vi" else "naten:ghep", f"xk:{lg}:ghep", f"mt:{lg}:ghep", f"own:{lg}:ghep"):
        ids = sorted({i for i in set(FID[np.array([g.startswith(pre) for g in G])]) if sum(c == 1 for _, c in meta[i]["js"]) >= 2})
        if len(ids) < 10:
            continue
        pos_t, lens = [], []
        for i in ids:
            t = sorted(tt for tt, c in meta[i]["js"] if c == 1)[:2]
            mid = np.array([(s + e) / 2 for s, e, _ in res[i]["P"]]); lv = res[i]["F"][:, 8]
            ins = (mid > t[0] + 0.05) & (mid < t[1] - 0.05)
            pos_t.append(tstat(lv, ins)); lens.append(t[1] - t[0])
        neg_t = []
        for i in real_ids:
            mid = np.array([(s + e) / 2 for s, e, _ in res[i]["P"]]); lv = res[i]["F"][:, 8]; dur = res[i]["dur"]
            for _ in range(3):
                ln = lens[rng.integers(len(lens))]
                if dur - ln < 0.6:
                    continue
                a0 = rng.uniform(0.3, dur - ln - 0.3)
                neg_t.append(tstat(lv, (mid > a0 + 0.05) & (mid < a0 + ln - 0.05)))
        pos_t, neg_t = np.array(pos_t), np.array(neg_t)
        ok_p, ok_n = ~np.isnan(pos_t), ~np.isnan(neg_t)
        au = roc_auc_score(np.r_[np.ones(ok_p.sum()), np.zeros(ok_n.sum())], np.r_[pos_t[ok_p], neg_t[ok_n]])
        print(f"{pre}: n {ok_p.sum()} (co >=1 khoang lang trong doan) / {len(ids)}, do dai doan TV {np.median(lens):.1f} s, AUC {au:.2f}, "
              f"bat o FPR 0,5 % {np.mean(pos_t[ok_p] >= np.quantile(neg_t[ok_n], 0.995)):.0%}")
