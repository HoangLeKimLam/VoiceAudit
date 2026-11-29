# -*- coding: utf-8 -*-
"""q02 + q03 X0 (coordinator 12/11): chong STACK + X0 (cot xoa q03x0) + W + X. Bound (ghep_thu trong run_x0.sh):
  gt_p4_q02_x0_<s>_ns005   = ghep m01_nen_vi_<s>:0 + xoa q03x0_<s>:1     (STACK + X0)
  gt_p4_q02_wxx0_<s>_ns005 = ghep q02_wx_<s>:0     + xoa q03x0_<s>:1     (X0 + W; giai ma A2X -> X0 + W + X)
Dung lai wx.bao (khong sua wx.py): doi ARMS, 3 dong vi + en cho MOI arm (X0 doi tep vi). Khong do tep dai (khong co X0 tren bo tep dai).
  python -m experts.P4.n1111.q02_req10_en.x0 --out <md>"""
import argparse
import sys

from experts.P4.n1111.q02_req10_en import wx

wx.ARMS = (("STACK", "gt_p4_m01_nen_vi_{s}_ns005", "A2"), ("STACK+X0", "gt_p4_q02_x0_{s}_ns005", "A2"),
           ("X0+W", "gt_p4_q02_wxx0_{s}_ns005", "A2"), ("X0+W+X", "gt_p4_q02_wxx0_{s}_ns005", "A2X"))
_bd = wx.ba_dong
wx.ba_dong = lambda b, g, f, langs=("vi", "en"): _bd(b, g, f, ("vi", "en"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--seeds", nargs="+", default=list(wx.SEEDS)); ap.add_argument("--khong-3dong", dest="ba", action="store_false")
    a = ap.parse_args(); a.dai = False
    wx.bao(a)
    t = open(a.out, encoding="utf-8").read().replace("# N1111 Q02 — W + X chính thức trên STACK", "## Phụ lục X0 — chồng STACK + X0 (cột xoá q03x0) + W + X", 1)
    open(a.out, "w", encoding="utf-8").write(t)
