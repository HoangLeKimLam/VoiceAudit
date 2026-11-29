# -*- coding: utf-8 -*-
"""Cham lai cac ban theo THUOC GHEP CUOI cua P0 (thu 12/11: A4 phan vi "higher", A5 tach dong xoa / ghep; ma P0 chep 13/11, CONTEXT #248).
Bound co san (khong chay lai ghep_thu): chi doi F9.PHAN_VI / F.TACH_XOA trong process roi wx.do_bound (giai ma A2X, @ 0,5 %, vi = (b), en = naten).
Ba thuoc: hien hanh (linear, gop dong) | tach (linear + tach-xoa) | cuoi (higher + tach-xoa).
  python experts/P4/n1112/thuoc_cuoi/tc.py --arms REF_fp=gt_p4_q02_zwxx0_{s}_ns005 C4_fp=gt_p4_q14_c4_{s}_ns005 ... --md experts/P4/dem/N1113_THUOC_CUOI.md"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1113_thuoc_cuoi")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
THUOC = {"hien_hanh": ("linear", False), "tach": ("linear", True), "cuoi": ("higher", True)}
MET = (("7a", "vi"), ("7b", "vi"), ("10g", "vi"), ("10x", "vi"), ("vg", "vi"), ("7a", "en"), ("7b", "en"), ("10g", "en"), ("10x", "en"))


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--arms", nargs="+", required=True); ap.add_argument("--md", required=True)
    ap.add_argument("--thuoc", nargs="+", default=list(THUOC))
    a = ap.parse_args()
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4.n1111.q02_req10_en import wx
    wx.BAND = ()
    arms = [x.split("=", 1) for x in a.arms]
    os.makedirs(CD, exist_ok=True)
    R = {}
    for th in a.thuoc:
        F9.PHAN_VI, F.TACH_XOA = THUOC[th]
        for nm, pat in arms:
            for s in SEEDS:
                b = pat.format(s=s); p = os.path.join(CD, f"{th}_{b}.json")
                if not os.path.exists(p):
                    r = wx.do_bound(b, {"A2X"})
                    json.dump({lg: {k: v for k, v in r[("A2X", 0.005, lg)].items() if k != "per"} for lg in ("vi", "en")}, open(p, "w"))
                R[(th, nm, s)] = json.load(open(p))
                print(th, nm, s, "7a vi", R[(th, nm, s)]["vi"].get("7a"), flush=True)
    L = ["# N1113 — các bản theo thước ghép cuối của P0 (giải mã A2X, @ 0,5 %/kênh, vi = (b) không VSS, en = naten)", "",
         "Thước: **hiện hành** = phân vị linear, gộp dòng xoá / ghép; **tách** = linear + tách dòng xoá (P0 bật lúc ghép cuối); **cuối** = phân vị higher + tách (đúng thước P0 dùng lúc ghép cuối).", "",
         "| thước | bản | " + " | ".join(f"{k} {lg}" for k, lg in MET) + " | 7a vi (b) theo seed | seed ≥ 0,80 |",
         "|---|---|" + "---|" * len(MET) + "---|---|"]
    for th in a.thuoc:
        for nm, _ in arms:
            v = [R[(th, nm, s)] for s in SEEDS]
            cell = []
            for k, lg in MET:
                xs = [x[lg].get(k) for x in v]
                cell.append(f"{np.sum(xs):.0f}" if k == "vg" else f"{np.mean(xs):.4f}")
            sv = [x["vi"].get("7a") for x in v]
            L.append(f"| {th} | {nm} | " + " | ".join(cell) + f" | {' / '.join(f'{x:.3f}' for x in sv)} | {sum(x >= 0.80 for x in sv)}/3 |")
    L += ["", "Cột «vg vi» = tổng 3 seed số tệp thật (b) có dòng ghép (vu oan kênh ghép)."]
    s = "\n".join(L); print(s)
    open(os.path.join(KHO, a.md), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    main()
