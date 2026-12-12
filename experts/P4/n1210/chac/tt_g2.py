# -*- coding: utf-8 -*-
"""10/12 CHAC2-TT (CONTEXT #569): bo thuc te cho ban en g2x5 = cot ghep en ngan sach 0,2 % (A2X: q - 0,003 o moi lan goi th("b0"), vi giu y nguyen),
con lai y het du.py tt --a2x (9b_tt_94). Chay trong cay VA_i8du:  python tt_g2.py tt --a2x <za1> --ten w6b2m3du_a2x_eng2 --md M"""
import os, runpy, sys
DU = "/data/work/longvnm/local/VA_i8du"; sys.path.insert(0, DU)
from v6.boundary import fuse9 as F9  # noqa: E402
th0 = F9.Ctx9.th


def th(self, key, vals, q):
    out = th0(self, key, vals, q)
    if key == "b0":
        en = th0(self, key, vals, max(0.0, round(q - 0.003, 9)))
        out = {k: (en[k] if k[0] == "en" else v) for k, v in out.items()}
    return out


F9.Ctx9.th = th
P = "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1205/tt_du/du.py"; sys.argv = [P] + sys.argv[1:]
runpy.run_path(P, run_name="__main__")
