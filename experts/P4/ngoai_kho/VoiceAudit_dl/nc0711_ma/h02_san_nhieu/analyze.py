# -*- coding: utf-8 -*-
import os, pickle, sys
import numpy as np
from collections import Counter, defaultdict
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

OUT = os.path.dirname(os.path.abspath(__file__))
FN = ["lvl", "|lvl|", "hb", "|hb|", "dpsd", "|dflat|", "dIS", "spike", "dip", "nen_dB", "n_s"]
rows = pickle.load(open(os.path.join(OUT, "rows.pkl"), "rb"))
print("so dong", len(rows))
# ti le moc nam trong khoang lang
cnt = defaultdict(lambda: [0, 0])
for bo, lab, lang, g, f, vd, vsc in rows:
    cnt[(bo, lang)][0] += 1; cnt[(bo, lang)][1] += f is not None
for k in sorted(cnt):
    print(f"{k[0]:28s} {k[1]} n={cnt[k][0]:5d} trong_lang={cnt[k][1]:5d} ({cnt[k][1] / cnt[k][0]:.0%})")

USE = ["|lvl|", "|hb|", "dpsd", "|dflat|", "dIS", "spike", "dip"]
ui = [FN.index(u) for u in USE]


def mat(sel):
    X = np.array([np.r_[np.array(f)[ui], np.log1p(vd)] for bo, lab, lang, g, f, vd, vsc in sel], float)
    return X


for lang in ("vi", "en"):
    neg = [r for r in rows if r[1] == 0 and r[2] == lang and r[4] is not None]
    Xn = mat(neg)
    nen = np.array([r[4][FN.index("nen_dB")] for r in neg])
    print(f"\n=== {lang}: am (khoang lang tu nhien) n={len(neg)} tu {len(set(r[3] for r in neg))} tep; nen trung vi {np.median(nen):.1f} dBFS")
    print("bo".ljust(28), "n".rjust(5), " ".join(f"{u:>7s}" for u in USE + ["vdisc"]), "  LR-cv  TPR@1%  TPR@0.1%")
    for bo in sorted(set(r[0] for r in rows if r[1] == 1 and r[2] == lang)):
        pos = [r for r in rows if r[0] == bo and r[2] == lang and r[4] is not None]
        if len(pos) < 8:
            continue
        Xp = mat(pos)
        aucs = []
        for k in range(Xp.shape[1]):
            yv = np.r_[np.zeros(len(Xn)), np.ones(len(Xp))]; s = np.r_[Xn[:, k], Xp[:, k]]
            a = roc_auc_score(yv, s) if k != USE.index("dip") else roc_auc_score(yv, -s)   # dip: am hon = nghi
            aucs.append(a)
        # LR 5-fold theo tep (nhom) tren dac trung lang + vdisc
        X = np.r_[Xn, Xp]; yv = np.r_[np.zeros(len(Xn)), np.ones(len(Xp))]
        grp = np.array([r[3] for r in neg] + [r[3] for r in pos])
        ug = np.unique(grp); fold = {g: i % 5 for i, g in enumerate(np.random.default_rng(1).permutation(ug))}
        fo = np.array([fold[g] for g in grp]); sc = np.zeros(len(yv))
        for f in range(5):
            tr, te = fo != f, fo == f
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)).fit(X[tr], yv[tr])
            sc[te] = m.decision_function(X[te])
        auc = roc_auc_score(yv, sc)
        sn, sp = sc[yv == 0], sc[yv == 1]
        t1, t01 = np.quantile(sn, 0.99), np.quantile(sn, 0.999)
        print(f"{bo:28s} {len(pos):5d} " + " ".join(f"{a:7.3f}" for a in aucs) + f"  {auc:.3f}  {np.mean(sp > t1):5.1%}  {np.mean(sp > t01):5.1%}")

# rieng ca verify_v1 bo sot: diem verify_v1 (max +-0,5 s cot xoa) duoi phan vi 99,5 % cua diem am cung ngon ngu
print("\n=== ca verify_v1 bo sot (xap xi: diem v1 tai moc < p99.5 diem v1 tai khoang lang tu nhien tep that, gop fold)")
for lang in ("vi", "en"):
    neg = [r for r in rows if r[1] == 0 and r[2] == lang and r[4] is not None and np.isfinite(r[6])]
    thv = np.quantile([r[6] for r in neg], 0.995)
    print(lang, "nguong v1 tai khoang lang ~", round(thv, 4))
    for bo in sorted(set(r[0] for r in rows if r[1] == 1 and r[2] == lang and np.isfinite(r[6]))):
        pos = [r for r in rows if r[0] == bo and r[2] == lang and r[4] is not None and np.isfinite(r[6])]
        if len(pos) < 8:
            continue
        miss = [r for r in pos if r[6] < thv]
        Xn = mat(neg); Xm = mat(miss) if miss else None
        out = []
        for k, u in enumerate(USE):
            if Xm is None or len(miss) < 5:
                break
            yv = np.r_[np.zeros(len(Xn)), np.ones(len(Xm))]; s = np.r_[Xn[:, k], Xm[:, k]]
            out.append(f"{u}={roc_auc_score(yv, s if u != 'dip' else -s):.2f}")
        print(f"  {bo:28s} trong_lang {len(pos):4d}, v1 bat {len(pos) - len(miss):4d} ({1 - len(miss) / len(pos):.0%}); AUC tren ca bo sot: {' '.join(out)}")

# theo nguon am (vss / khong)
print("\n=== AUC tung dac trung theo nen dB cua khoang lang (am vs tusinh_cung + tusinh_khop), ca 2 ngon ngu")
neg = [r for r in rows if r[1] == 0 and r[4] is not None]
pos = [r for r in rows if r[0] in ("tusinh_cung", "tusinh_khop", "tusinh_xf10") and r[4] is not None]
qs = np.quantile([r[4][FN.index("nen_dB")] for r in neg], [1 / 3, 2 / 3])
for lo, hi, name in ((-200, qs[0], "nen thap"), (qs[0], qs[1], "nen vua"), (qs[1], 0, "nen cao")):
    nn = [r for r in neg if lo <= r[4][FN.index("nen_dB")] < hi]; pp = [r for r in pos if lo <= r[4][FN.index("nen_dB")] < hi]
    if len(pp) < 8:
        continue
    Xn, Xp = mat(nn), mat(pp)
    yv = np.r_[np.zeros(len(Xn)), np.ones(len(Xp))]
    au = [roc_auc_score(yv, np.r_[Xn[:, k], Xp[:, k]] * (-1 if USE[k] == "dip" else 1) if k < len(USE) else np.r_[Xn[:, k], Xp[:, k]]) for k in range(Xn.shape[1])]
    print(f"  {name:9s} [{lo:6.1f},{hi:6.1f}) am {len(nn):5d} duong {len(pp):4d}: " + " ".join(f"{u}={a:.2f}" for u, a in zip(USE + ["vdisc"], au)))
print("nguon am:", Counter(r[0] for r in rows if r[1] == 0 and r[4] is not None))
