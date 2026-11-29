# -*- coding: utf-8 -*-
"""mep_ghep: bang giai phau 11g tu cache/n1116_mep_ghep/gp_<bound>.pkl (gp.py).
  python experts/P4/n1116/mep_ghep/an.py gt_p4_tr3_{s}_ns005 [--lg vi]"""
from __future__ import annotations

import os
import pickle
import sys
from collections import Counter

import numpy as np

CD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cache", "n1116_mep_ghep")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
TOL = 0.5          # dinh >= tau trong +-0,5 s quanh mep that = "dinh co"


def mep_xau(o: dict) -> str:
    """IoU < 0,8: sua RIENG mep nao thi dat 0,8."""
    L, R = o["iou_L"] >= .8, o["iou_R"] >= .8
    return "trai" if L and not R else "phai" if R and not L else "mot_trong_hai" if L and R else "ca_hai"


def nguyen_nhan(o: dict, m: str) -> str:
    """mep m ('s' | 't') cua thao tac o, dong giao tot nhat co mep rm ('rs' | 'rt')."""
    e = abs(o["es" if m == "s" else "et"]); pk = o["pkd" + m]; on = o["pk_r" + m] <= 0.03    # mep dong nam tren dinh >= tau
    if pk > TOL:
        return "thieu_dinh"                     # khong dinh >= tau trong +-0,5 s quanh mep that
    if e > TOL:
        return "nham_cap" if on else "dinh_co_mep_khac"   # dinh dung co, dong lay mep o dinh khac / A1 chon de cu khac
    return "dinh_lech" if on else "mep_khong_dinh"     # mep dong <= 0,5 s nhung khong khop (dinh lech 0,1-0,5 s)


def bang(bounds: list, lg: str) -> list:
    L = []
    rows = []
    for b in bounds:
        O = pickle.load(open(os.path.join(CD, f"gp_{b}.pkl"), "rb"))
        H = [o for o in O if o["lg"] == lg and o["hit"]]
        iou = np.array([o["iou"] for o in H]); bad = [o for o in H if o["iou"] < .8]
        c = Counter(mep_xau(o) for o in bad)
        nn = Counter()
        for o in bad:
            k = mep_xau(o)
            ms = ("s",) if k == "trai" else ("t",) if k == "phai" else ("s", "t")
            for m in ms:
                nn[nguyen_nhan(o, m)] += 1
        via = Counter(("cap" if o["cap"] else "cap2dinh" if o["rlen"] > .55 else "A1/don") for o in bad)
        viaa = Counter(("cap" if o["cap"] else "cap2dinh" if o["rlen"] > .55 else "A1/don") for o in H)
        lost = (0.8 - iou[iou < .8]).sum() / len(iou)      # dong gop vao thieu hut so 0,8 (chi tham khao)
        rows.append(dict(b=b, n=len(H), m=iou.mean(), bad=len(bad), c=c, nn=nn, via=via, viaa=viaa,
                         q=np.percentile(iou, [10, 25, 50]), lt=[(iou < x).mean() for x in (.2, .5, .8)],
                         sai=np.array([abs(o["es"]) if mep_xau(o) == "trai" else abs(o["et"]) for o in bad if mep_xau(o) in ("trai", "phai")]),
                         loss=sum(.8 - o["iou"] for o in bad) / len(H),
                         loss_cap=sum(1 - o["iou"] for o in H) / len(H)))
    return rows


def main() -> None:
    pat = sys.argv[1]; lg = sys.argv[sys.argv.index("--lg") + 1] if "--lg" in sys.argv else "vi"
    R = bang([pat.format(s=s) for s in SEEDS], lg)
    for r in R:
        print(f"\n## {r['b']} {lg}: {r['n']} thao tac co dong giao, 11g {r['m']:.4f}; IoU p10/p25/p50 {np.round(r['q'], 3)}; <0,2/<0,5/<0,8 {np.round(r['lt'], 3)}")
        print(f"  IoU<0,8: {r['bad']} ({r['bad'] / r['n']:.1%}); mep xau {dict(r['c'])}; nguyen nhan (theo mep) {dict(r['nn'])}")
        print(f"  dong (IoU<0,8) {dict(r['via'])} | moi dong giao {dict(r['viaa'])}")
        s = r["sai"]
        print(f"  |sai| mep xau (mot mep): trung vi {np.median(s):.2f}s, <=0,1 {np.mean(s <= .1):.2f}, <=0,3 {np.mean(s <= .3):.2f}, <=0,5 {np.mean(s <= .5):.2f}, >1 {np.mean(s > 1):.2f}")


if __name__ == "__main__":
    main()
