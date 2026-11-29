# -*- coding: utf-8 -*-
"""Xem nhanh (chi bao, khong phai thuoc cuoi): recall moi xoa (max cot 1 trong +-0,5 s > tau) o tau = phan vi 0,995 max tep that (vi bo VSS) cho tung oof.
  python experts/P4/n1116/de_cu_day/nhanh.py h6i8f dcdx1 dcdn dcdq --s vft4v"""
import argparse
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1116.de_cu_day import day as DY  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("ra", nargs="+"); ap.add_argument("--s", default="vft4v"); a = ap.parse_args()
G = DY.tep_goc()
for ra in a.ra:
    O = pickle.load(open(os.path.join(C.OOF_DIR, f"{ra}_{a.s}.pkl"), "rb")); row = [ra]
    for lg in ("vi", "en"):
        ids = [i for i in O if i in G and G[i]["meta"]["lang"] == lg]
        that = [i for i in ids if G[i]["real"] and not (lg == "vi" and G[i]["meta"].get("source") == "vss")]
        tau = np.quantile([float(np.asarray(O[i], np.float32)[:, 1].max()) for i in that], 0.995, method="higher")
        hit = []
        for i in ids:
            c = np.asarray(O[i], np.float32)[:, 1]; th = np.arange(len(c)) * C.DT
            hit += [c[np.abs(th - j) <= 0.5].max(initial=0) > tau for j in C.joints2(G[i]["meta"])[1]]
        row.append(f"{lg}: tau {tau:.3f} recall {np.mean(hit):.3f} ({sum(hit)}/{len(hit)})")
    print(" | ".join(row), flush=True)
