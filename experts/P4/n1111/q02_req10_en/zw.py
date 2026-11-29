# -*- coding: utf-8 -*-
"""Coordinator 12/11 03:00: chong DAY DU = Zipformer+whisper (vi, m01 A2Z zipwh) + W (en) + X0 (cot xoa q03x0) + giai ma A1/A2 + X.
  zipwh chi doi tep vi, q02_wx chi doi tep en (kiem 12/11: roi nhau) -> q02_zwx_<s> = q02_wx, thay dong vi bang zipwh.
  python -m experts.P4.n1111.q02_req10_en.zw gop | bao --out <md>"""
import argparse
import os
import pickle
import sys

import numpy as np

from experts.P4 import common as C
from experts.P4.n1111.q02_req10_en import wx

wx.ARMS = (("STACK", "gt_p4_m01_nen_vi_{s}_ns005", "A2"), ("X0+W+X", "gt_p4_q02_wxx0_{s}_ns005", "A2X"),
           ("ZW", "gt_p4_m01_a2z_zipwh_{s}_ns005", "A2"), ("ZW+X0+W+X", "gt_p4_q02_zwxx0_{s}_ns005", "A2X"))
_bd = wx.ba_dong
wx.ba_dong = lambda b, g, f, langs=("vi", "en"): _bd(b, g, f, ("vi", "en"))


def gop() -> None:
    it = C.items_nat()
    for s in wx.SEEDS:
        w = pickle.load(open(os.path.join(C.OOF_DIR, f"q02_wx_{s}.pkl"), "rb"))
        z = pickle.load(open(os.path.join(C.OOF_DIR, f"m01_a2z_zipwh_{s}.pkl"), "rb"))
        n = 0
        for i in w:
            if (it.get(i) or {}).get("meta", {}).get("lang") == "vi" and not np.array_equal(np.asarray(w[i]), np.asarray(z[i])):
                w[i] = z[i]; n += 1
        print(f"gop zwx {s}: thay {n} tep vi -> {C.save_oof(f'q02_zwx_{s}', w)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "gop":
        gop(); sys.exit(0)
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--seeds", nargs="+", default=list(wx.SEEDS)); ap.add_argument("--khong-3dong", dest="ba", action="store_false")
    a = ap.parse_args(); a.dai = False
    wx.bao(a)
    t = open(a.out, encoding="utf-8").read().replace("# N1111 Q02 — W + X chính thức trên STACK", "# N1111 chồng ĐẦY ĐỦ — Zipformer+whisper (vi) + W + X0 + X, 3 seed @ 0,5 %", 1)
    open(a.out, "w", encoding="utf-8").write(t)
