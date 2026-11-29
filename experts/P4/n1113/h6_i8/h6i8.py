# -*- coding: utf-8 -*-
"""H6 tren NEN INT8 (CONTEXT #261/#263): cot xoa tep vi = cong thuc H6 (l2.cot1_vi: z TB cua a2z, x1x, x1g; lam 1,0 CO DINH)
ap tren dinh cot 1 cua nen int8 (q06i8d_zw_<s>q), dinh lech bang ung vien fp -> khop +-1 / +-2 khung (nhu q06 day.ap). En giu X0 int8.
Cot ghep = h32f3b_<s> (nhu LAI_G32X8). --g: cong p nen >= g (0 = nhu H6 fp; 0.1 = nhu q06 day).
  python experts/P4/n1113/h6_i8/h6i8.py --g 0.0 --ra h6i8g0   -> oof/<ra>_<s>.pkl (cot 0 = h32f3b, cot 1 = moi)"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.q03_xoa_tvien import x0 as X0, x1 as X1  # noqa: E402

LAM, VI = 1.0, ("a2z", "x1x", "x1g")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")


def nguon(tab):
    PR = np.load(os.path.join(X0.CD, "pred.npz")); g = np.full(len(tab["id"]), np.nan)
    for f in range(5):
        x = np.load(os.path.join(X1.CD, f"pred_f{f}.npy")); g[x[:, 0].astype(int)] = x[:, 2]
    return {"a2z": PR["a2z"], "x1x": X1.nap_pred(""), "x1g": g}


def cot1(c0, D, i, key, add, ok, g, n):
    nc = c0.copy(); Ds = set(D.tolist())
    for t in D:
        k = key.get((i, int(t))); lech = 0
        for d in (1, -1, 2, -2):
            if k is not None:
                break
            k = key.get((i, int(t) + d)); lech = abs(d)
        if k is None or not ok[k]:
            n["thieu"] += 1; continue
        if c0[t] < g:
            n["cong_bo"] += 1; continue
        n["khop1" if lech == 1 else "khop2" if lech == 2 else "thay"] += 1
        p = 1 / (1 + np.exp(-(X0.lg(np.array([c0[t]]))[0] + add[k]))); nc[t] = p
        for d in (-1, 1):
            if 0 <= t + d < len(nc) and (t + d) not in Ds:
                nc[t + d] = min(c0[t + d] * p / c0[t], p)
    return nc


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--g", type=float, default=0.0); ap.add_argument("--ra", required=True)
    a = ap.parse_args()
    tab = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); SRC = nguon(tab)
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    L = tab["vi"]; vids = set(tab["id"][L].tolist())
    for s in SEEDS:
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_zw_{s}q.pkl"), "rb"))
        dep = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_{s}.pkl"), "rb"))
        gh = pickle.load(open(os.path.join(C.OOF_DIR, f"h32f3b_{s}.pkl"), "rb"))
        pv = np.array([float(v[i][t, 1]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        lv = X0.lg(pv); ref = tab["real"] & (pv >= X0.SAN) & L & ~tab["vss"]
        Z = np.nanmean([X0.z_theo_fold(SRC[k], lv, ref, tab["fold"]) for k in VI], 0)
        add, ok = LAM * Z, ~np.isnan(Z)
        n = dict(thay=0, khop1=0, khop2=0, cong_bo=0, thieu=0); out = {}
        for i, d in dep.items():
            P = np.asarray(d, np.float32)[:, :2].copy()
            if i in gh:
                G = np.asarray(gh[i], np.float32); m = min(len(P), len(G)); P[:m, 0] = G[:m, 0]
            if i in vids and i in v:
                c0 = np.asarray(v[i], np.float32)[:, 1].copy(); c = cot1(c0, X0.dinh(c0), i, key, add, ok, a.g, n)
                m = min(len(P), len(c)); P[:m, 1] = c[:m]
            out[i] = P
        print(f"{a.ra}_{s}: g {a.g}, vi {n} ->", C.save_oof(f"{a.ra}_{s}", out), flush=True)


if __name__ == "__main__":
    main()
