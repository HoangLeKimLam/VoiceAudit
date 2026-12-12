# -*- coding: utf-8 -*-
"""10/12 CHAC4 (CONTEXT #574): ngan sach kenh 03 NANG len 0,7 / 1,0 / 1,5 / 2,0 % (doi thu P0 co dinh — Long cho lam truoc, xin sau).
Dung lai chac.py: rec (cay VA_i8du) / cham --lg vi|en / bang --md out/chac4.md"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chac as C
C.FS = (5, 7, 10, 15, 20); C.RS = ("R1",)
C.VA = C.VA.replace("n1210_chac", "n1210_chac4"); C.CD = C.CD.replace("n1210_chac", "n1210_chac4")
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["rec", "cham", "bang"]); ap.add_argument("--lg", default="vi")
    ap.add_argument("--B", type=int, default=500); ap.add_argument("--md", default=os.path.join(C.KHO, "experts/P4/n1210/chac/out/chac4.md"))
    a = ap.parse_args(); {"rec": C.rec, "cham": C.cham, "bang": C.bang}[a.cmd](a)
