# -*- coding: utf-8 -*-
"""B3 (lanes/P4/moi_1116/BAO_B3.md): gop 3 seed LoRA cua W6B2 thanh MOT thanh vien _w6b2m3 (trung binh logit).
  gop_oof : cache/n1118_vong/ft8/oof_ft_w6b2{,_s1,_s2}.npy -> oof_ft_w6b2m3.npy (TB logit; hang nao thieu seed -> TB cac seed co)
  gop_day : cache/n1116_thuc_te/ft/day_ft_w6b2{,_s1,_s2}_<bo>.pkl -> day_ft_w6b2m3_<bo>.pkl (TB logit theo khung, cat theo do dai ngan nhat)
  python experts/P4/n1118/b2/b3.py gop_oof | gop_day --bo B1 B2 ..."""
import argparse
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
FT8 = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong", "ft8"); TT = os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te", "ft")
TAGS = ("_w6b2", "_w6b2_s1", "_w6b2_s2"); RA = "_w6b2m3"


def gop_oof(a) -> None:
    X = [np.load(os.path.join(FT8, f"oof_ft{t}.npy")) for t in TAGS]
    n = min(len(x) for x in X); M = np.nanmean(np.stack([x[:n] for x in X]), 0)
    r = [np.corrcoef(X[i][:n][~np.isnan(X[i][:n]) & ~np.isnan(X[j][:n])], X[j][:n][~np.isnan(X[i][:n]) & ~np.isnan(X[j][:n])])[0, 1] for i, j in ((0, 1), (0, 2), (1, 2))]
    p = os.path.join(FT8, f"oof_ft{RA}.npy"); np.save(p + ".tmp.npy", M); os.replace(p + ".tmp.npy", p)
    print(f"gop_oof: {n} hang, NaN {int(np.isnan(M).sum())}; tuong quan logit giua seed {np.round(r, 3).tolist()} -> {p}")


def gop_day(a) -> None:
    for b in a.bo:
        D = [pickle.load(open(os.path.join(TT, f"day_ft{t}_{b}.pkl"), "rb")) for t in TAGS]
        ids = set(D[0]).intersection(*D[1:]); out = {}
        for i in ids:
            v = [np.asarray(d[i], np.float32) for d in D]; m = min(len(x) for x in v)
            out[i] = np.mean([x[:m] for x in v], 0).astype(np.float16)
        p = os.path.join(TT, f"day_ft{RA}_{b}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"gop_day {b}: {len(out)} tep (thieu so voi seed 0: {len(D[0]) - len(out)})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gop_oof", "gop_day"]); ap.add_argument("--bo", nargs="+", default=[])
    a = ap.parse_args(); {"gop_oof": gop_oof, "gop_day": gop_day}[a.cmd](a)
