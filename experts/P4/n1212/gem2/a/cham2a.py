# -*- coding: utf-8 -*-
"""12/12 GEM2-A: them LEN cho records chuoi T (cay VA_i8du cache/n1212_gem2a/rec_<T>_<s>.pkl) dung nhu n1211/w/w4b.py cham
(vi LEN7V-R1 QTH 1,0, PB mac dinh nhu nen W45; en LEN2 R0 QTH 0,995) -> experts/P4/cache/n1212_gem2a/<T>/rec_<lg>_<T>_<R>_<s>.pkl.
  len --tag T --lg vi|en     (vi / en PHAI la tien trinh rieng)"""
import argparse, os, sys
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path[:0] = [KHO, os.path.join(KHO, "experts/P4/n1210/chac")]
VA = "/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1212_gem2a"


def len_(a):
    import chac as CH
    CH.CD = os.path.join(KHO, "experts/P4/cache/n1212_gem2a", a.tag)
    CH.variants = lambda lg: [(a.tag, 1.0 if lg == "vi" else 0.995, ("R1",) if lg == "vi" else ("R0",), lambda s: os.path.join(VA, f"rec_{a.tag}_{s}.pkl"))]
    CH.cham(a)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["len"]); ap.add_argument("--tag", required=True); ap.add_argument("--lg", default="vi"); a = ap.parse_args()
    len_(a)
