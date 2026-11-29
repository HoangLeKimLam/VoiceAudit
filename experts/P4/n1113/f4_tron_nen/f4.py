# -*- coding: utf-8 -*-
"""F4 (HUONG_FABLE_1311, CONTEXT #252): tron CA CHONG cua nhieu seed nen (q02_zwx cot ghep + q03x0 cot xoa) CO CAN DINH:
moi seed loc max +-2 khung (dinh lech 1-2 khung khong triet tieu nhau) roi TB logit. k10 tron thang tung khung -> lo -0,018.
Do bang Danh (Ctx9 fuse1 bo VSS, khong giai ma A1 / A2X; chi doc Delta) o thuoc HIEN HANH va thuoc CUOI (higher + tach-xoa).
Cong (dat truoc): Delta 7a vi (b) cua ban tron so voi TB cac ban don cung nhom >= +0,004 o ca 3 cap (s0+s1, s0+s2, s1+s2); bao kem bo ba.
  python experts/P4/n1113/f4_tron_nen/f4.py --md experts/P4/dem/N1113_F4.md   (nang vua: run_serial)"""
from __future__ import annotations

import argparse
import itertools
import os
import pickle
import sys

import numpy as np
from scipy.ndimage import maximum_filter1d

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1011", "k10_nguong"))
OOF = os.path.join(KHO, "experts", "P4", "oof")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")


def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def nap(s):
    g = pickle.load(open(os.path.join(OOF, f"q02_zwx_{s}.pkl"), "rb")); x = pickle.load(open(os.path.join(OOF, f"q03x0_{s}.pkl"), "rb"))
    out = {}
    for i in g:
        if i in x:
            n = min(len(g[i]), len(x[i])); out[i] = np.stack([np.asarray(g[i], np.float32)[:n, 0], np.asarray(x[i], np.float32)[:n, 1]], 1)
    return out


def tron(Ps: list) -> dict:
    out = {}
    for i in Ps[0]:
        if not all(i in P for P in Ps):
            continue
        T = min(len(P[i]) for P in Ps)
        L = [lg(maximum_filter1d(P[i][:T], size=5, axis=0, mode="nearest")) for P in Ps]
        out[i] = (1 / (1 + np.exp(-np.mean(L, 0)))).astype(np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--md", required=True)
    a = ap.parse_args()
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from danh_gia import Danh
    P = {s: nap(s) for s in SEEDS}
    R = {}
    for thuoc, (pv, tx) in (("hien_hanh", ("linear", False)), ("cuoi", ("higher", True))):
        F9.PHAN_VI, F.TACH_XOA = pv, tx
        D = Danh()
        def do(c):
            D.dat(c); r = D.do(0.005); return {k: r[k] for k in ("vi7a", "vi7b", "fa", "en7a", "en7b")}
        for s in SEEDS:
            R[(thuoc, s)] = do(P[s])
        for k in (2, 3):
            for g in itertools.combinations(SEEDS, k):
                R[(thuoc, "+".join(g))] = do(tron([P[s] for s in g]))
        del D
        print(thuoc, {k[1]: round(v["vi7a"], 4) for k, v in R.items() if k[0] == thuoc}, flush=True)
    L = ["# N1113 F4 — trộn cả chồng nhiều seed nền, căn đỉnh (lọc max ±2 khung rồi TB logit); Danh (không giải mã A1 / A2X — chỉ đọc Δ)", "",
         "| thước | bản | 7a vi (b) | Δ so TB bản đơn cùng nhóm | 7b vi | vu oan / 570 | 7a en | 7b en |", "|---|---|---|---|---|---|---|---|"]
    ok = True
    for thuoc in ("hien_hanh", "cuoi"):
        for key in [s for s in SEEDS] + ["+".join(g) for k in (2, 3) for g in itertools.combinations(SEEDS, k)]:
            r = R[(thuoc, key)]
            if "+" in key:
                base = np.mean([R[(thuoc, s)]["vi7a"] for s in key.split("+")]); d = r["vi7a"] - base
                if thuoc == "cuoi" and key.count("+") == 1:
                    ok &= d >= 0.004
                ds = f"{d:+.4f}"
            else:
                ds = "—"
            L.append(f"| {thuoc} | {key} | {r['vi7a']:.4f} | {ds} | {r['vi7b']:.4f} | {r['fa']} | {r['en7a']:.4f} | {r['en7b']:.4f} |")
    L += ["", f"**Cổng (thước cuối, 3 cặp đều Δ ≥ +0,004):** {'ĐẠT' if ok else 'BẠI'}"]
    s = "\n".join(L); print(s)
    open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    main()
