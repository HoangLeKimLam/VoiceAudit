# -*- coding: utf-8 -*-
"""Đọc rows.pkl -> AUC (thăm dò). P1: cặp tự nhiên vs cặp ghép (L_i, R_j) trên nguyen_ban, HGB OOF theo fold.
P2: tệp xoa_loi / xoa_loi_ky: mối thật vs cực tiểu tự nhiên khác cùng tệp, mô hình học trên cặp P1 của fold khác."""
import os, pickle, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score as auc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe import pair_feats

OUT = os.path.dirname(os.path.abspath(__file__))
res = pickle.load(open(f"{OUT}/rows.pkl", "rb"))
rng = np.random.default_rng(1)
BINS = [(0, .05), (.05, .15), (.15, .30), (.30, 9)]
MODELS = {}
SETS = {"B": slice(0, 14), "C": slice(14, 60), "B+C": slice(0, 60)}


def vec(L, R):
    B, C = pair_feats(L, R)
    return np.r_[B, C]


def hgb():
    return HGB(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)


for lang, files in res.items():
    X, y, fo, gap = [], [], [], []
    for fid, kind, fold, person, joints, rows in files:
        if kind != "nguyen_ban" or len(rows) < 2:
            continue
        ts = np.array([r["t"] for r in rows])
        for i, r in enumerate(rows):
            ok = np.where((np.abs(ts - ts[i]) >= 0.5) & (np.abs(ts - ts[i]) <= 5))[0]
            if not len(ok):
                continue
            j = rng.choice(ok)
            for lab, RR in ((0, r["R"]), (1, rows[j]["R"])):
                X.append(vec(r["L"], RR)); y.append(lab); fo.append(fold); gap.append(r["gap"])
    X, y, fo, gap = np.array(X), np.array(y), np.array(fo), np.array(gap)
    print(f"\n== {lang}: P1 n cặp {len(y)} ({(y == 0).sum()} tự nhiên), khe trũng tự nhiên: "
          + " ".join(f"{a:.2f}-{b:.2f}s {np.mean((gap[y == 0] >= a) & (gap[y == 0] < b)):.0%}" for a, b in BINS))
    print("   đơn lẻ không học: |ΔMFCC| AUC %.3f · |Δmức| %.3f · cos(dốc trái, Δ) %.3f · cos(dốc phải, Δ) %.3f · cos formant trái %.3f"
          % (auc(y, X[:, 0]), auc(y, X[:, 1]), auc(y, -X[:, 14]), auc(y, -X[:, 15]),
             auc(y[np.isfinite(X[:, 57])], -X[np.isfinite(X[:, 57]), 57])))
    P = {}
    for name, sl in SETS.items():
        p = np.zeros(len(y))
        for f in np.unique(fo):
            m = fo == f
            p[m] = hgb().fit(X[~m, sl], y[~m]).predict_proba(X[m, sl])[:, 1]
        P[name] = p
        print(f"   HGB {name:4s} AUC {auc(y, p):.3f} | theo khe: " + " ".join(
            f"{a:.2f}-{b:.2f}s {auc(y[(gap >= a) & (gap < b)], p[(gap >= a) & (gap < b)]):.3f}(n{((gap >= a) & (gap < b)).sum()})" for a, b in BINS))
    # P2: tệp xoá của bộ sinh nhóm
    for kinds in (("xoa_loi",), ("xoa_loi_ky",)):
        S = {k: [] for k in SETS}; lab, top1, cov, n = [], {k: 0 for k in SETS}, 0, 0
        for fid, kind, fold, person, joints, rows in files:
            if kind not in kinds or not rows or not joints or joints[0] is None:
                continue
            n += 1
            ts = np.array([r["t"] for r in rows]); d = np.abs(ts - joints[0])
            if d.min() > 0.06:
                continue
            cov += 1
            V = np.array([vec(r["L"], r["R"]) for r in rows]); l = (np.arange(len(rows)) == d.argmin()).astype(int)
            m = fo != fold
            for k, sl in SETS.items():
                if (lang, k, fold) not in MODELS:
                    MODELS[(lang, k, fold)] = hgb().fit(X[m, sl], y[m])
                s = MODELS[(lang, k, fold)].predict_proba(V[:, sl])[:, 1]
                S[k] += list(s); top1[k] += int(s.argmax() == d.argmin())
            lab += list(l)
        lab = np.array(lab)
        print(f"   P2 {kinds[0]}: {n} tệp, mối thật trùng cực tiểu ±60 ms: {cov} ({cov / max(n, 1):.0%}); ứng viên/tệp {len(lab) / max(cov, 1):.1f} | "
              + " · ".join(f"{k} AUC {auc(lab, np.array(S[k])):.3f} top1 {top1[k] / max(cov, 1):.0%}" for k in SETS))
