# -*- coding: utf-8 -*-
"""r4_suatay cong nhan A1-r4: dung lai wx.bao (khong sua wx.py) voi 2 arm: STACK = NEN ZW+X0+W+X (gt_p4_q02_zwxx0), A1r4; giai ma A2X ca hai; 3 dong vi + en.
  python experts/P4/n1112/r4_suatay/bao.py --out <md>"""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4.n1111.q02_req10_en import wx  # noqa: E402

wx.ARMS = (("STACK", "gt_p4_q02_zwxx0_{s}_ns005", "A2X"), ("A1r4", "gt_p4_n1112_r4_a1r4_{s}_ns005", "A2X"))
_bd = wx.ba_dong
wx.ba_dong = lambda b, g, f, langs=("vi", "en"): _bd(b, g, f, ("vi", "en"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    a = ap.parse_args(); a.dai, a.ba, a.limit, a.smoke, a.seeds = False, True, 0, False, list(wx.SEEDS)
    wx.bao(a)
    t = open(a.out, encoding="utf-8").read().replace("# N1111 Q02 — W + X chính thức trên STACK", "# N1112 r4_suatay — A1-r4 so NỀN ZW+X0+W+X (arm STACK = NỀN)", 1)
    open(a.out, "w", encoding="utf-8").write(t)
