# -*- coding: utf-8 -*-
"""de_cu_day CHAN DOAN (cong G1 / G2 dat truoc o BAO_de_cu_day.md §1): diem day S tren luoi 40 ms vs cot xoa hien tai h (oof/h6i8f_<nen>.pkl cot 1).
  python experts/P4/n1116/de_cu_day/chan.py [--nen vft4v] [--tv a2z x1x x1g]"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1116.de_cu_day import day as DY  # noqa: E402

TV = ("a2z", "x1x", "x1g")


def nap_luoi(tag: str = "") -> dict:
    R = {}
    for f in range(5):
        fn = os.path.join(DY.CD, f"luoi_f{f}{tag}.pkl")
        if os.path.exists(fn):
            R.update(pickle.load(open(fn, "rb")))
    return R


def z_fold(R, G, cols, lg) -> dict:
    """z tung thanh vien, hang so (trung vi, p99) tren diem luoi tep THAT ngon ngu lg (vi: bo VSS) cua fold KHAC; tra {id: S = TB z}."""
    ref = {f: [] for f in range(5)}
    for i, (ts, o) in R.items():
        it = G[i]
        if it["meta"]["lang"] == lg and it["real"] and not (lg == "vi" and it["meta"].get("source") == "vss"):
            ref[it["fold"]].append(np.asarray(o, np.float32)[::4, cols])           # 1/4 diem du cho phan vi
    k = {}
    for f in range(5):
        r = np.concatenate([np.concatenate(ref[g]) for g in range(5) if g != f and ref[g]])
        md, p9 = np.median(r, 0), np.percentile(r, 99, 0); k[f] = (md, p9 - md)
    return {i: ((np.asarray(o, np.float32)[:, cols] - k[G[i]["fold"]][0]) / k[G[i]["fold"]][1]).mean(1)
            for i, (ts, o) in R.items() if G[i]["meta"]["lang"] == lg}


def tau(v, q=0.995) -> float:
    return float(np.quantile(np.asarray(v), q, method="higher"))


def auc(pos, neg) -> float:
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--nen", default="vft4v"); ap.add_argument("--tv", nargs="*", default=list(TV))
    ap.add_argument("--tag", default="")
    ap.add_argument("--bo_vss", type=int, default=1)                 # vi: tep that VSS ra khoi mau so nguong (tau_h vi ra 0,983 nhu BRIEF)
    a = ap.parse_args()
    G = DY.tep_goc(); R = nap_luoi(a.tag); H = pickle.load(open(os.path.join(C.OOF_DIR, f"h6i8f_{a.nen}.pkl"), "rb"))
    cols = [TV.index(t) for t in a.tv]
    print(f"luoi: {len(R)} / {len(G)} tep goc; thanh vien {a.tv}; cot hien tai h6i8f_{a.nen}:1")
    for lg in ("vi", "en"):
        S = z_fold(R, G, cols, lg); ids = [i for i in S if i in H]
        that = [i for i in ids if G[i]["real"] and not (lg == "vi" and a.bo_vss and G[i]["meta"].get("source") == "vss")]
        mS = {i: float(S[i].max()) for i in ids}; mH = {i: float(np.asarray(H[i], np.float32)[:, 1].max()) for i in ids}
        tS, tH = tau([mS[i] for i in that]), tau([mH[i] for i in that])
        tS2, tH2 = tau([mS[i] for i in that], 0.9975), tau([mH[i] for i in that], 0.9975)
        rows = []                                     # moi moi xoa: (S max +-0,1 s, h max +-0,1 s, h max +-0,5 s, h max +-0,5 s cho phat hien)
        for i in ids:
            _, xo = C.joints2(G[i]["meta"])
            if not xo:
                continue
            ts, _ = R[i]; tt = ts * C.DT; h = np.asarray(H[i], np.float32)[:, 1]; th = np.arange(len(h)) * C.DT
            for j in xo:
                w = np.abs(tt - j) <= C.TOL; w5 = np.abs(th - j) <= 0.5
                rows.append((S[i][w].max() if w.any() else -np.inf, h[np.abs(th - j) <= C.TOL].max(initial=0), h[w5].max(initial=0)))
        r = np.array(rows); s, h1, h5 = r.T; ko = h5 < 0.02
        neg = np.concatenate([S[i][::2] for i in that])
        bS, bH = s > tS, h5 > tH
        orr = (s > tS2) | (h5 > tH2)
        fa_or = np.mean([(mS[i] > tS2) or (mH[i] > tH2) for i in that])
        print(f"\n== {lg}: {len(r)} moi xoa, {len(that)} tep that; tau_h {tH:.3f} (0,9975: {tH2:.3f}), tau_S {tS:.3f} (0,9975: {tS2:.3f})")
        print(f"  khong ung vien (h max +-0,5 s < 0,02): {ko.mean():.3f} ({ko.sum()})")
        print(f"  h mot minh @0,5 %: recall {bH.mean():.3f}  | S mot minh @0,5 %: recall {bS.mean():.3f}")
        print(f"  G1  S @0,5 % tren moi KHONG ung vien: {bS[ko].mean():.3f} ({bS[ko].sum()}/{ko.sum()})   [qua >= 0,10]")
        print(f"      S @0,5 % tren moi CO ung vien ma h bo lo: {bS[~ko & ~bH].mean():.3f} ({(bS & ~ko & ~bH).sum()}/{(~ko & ~bH).sum()})")
        print(f"  G2  HOAC chia doi ngan sach: recall {orr.mean():.3f} vs h {bH.mean():.3f} -> Delta {orr.mean() - bH.mean():+.3f}; "
              f"vu oan tep that {fa_or:.4f}   [qua >= +0,03]")
        print(f"  AUC diem (moi max +-0,1 s vs diem luoi tep that): tat ca {auc(s, neg):.3f}, khong ung vien {auc(s[ko], neg):.3f}")
        q = [0.5, 0.9, 0.99]
        print(f"  phan vi S: diem that {np.quantile(neg, q).round(2)}, max tep that {np.quantile([mS[i] for i in that], q).round(2)}, "
              f"moi khong ung vien {np.quantile(s[ko], q).round(2)}, moi co ung vien {np.quantile(s[~ko], q).round(2)}")


if __name__ == "__main__":
    main()
