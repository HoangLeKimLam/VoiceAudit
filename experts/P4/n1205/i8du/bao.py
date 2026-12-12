# -*- coding: utf-8 -*-
"""05/12 i8du (CHAY TRONG CAY VA_i8du): bang so sanh ung vien FBGME3_W6B2M3 dung lai tren nen int8 DU TEP (DU) vs OOF CU cham lai CUNG nhan 01/12
+ ma hien tai (CU), thuoc cuoi @ 0,5 %: giai ma GOC (tc.py) va A1R (gmh hoc + do; CU: n1126_gmh/cu). Cot «cong bo 26/11» = so cu (nhan cu), chi tham khao.
  python experts/P4/n1205/i8du/bao.py > BAO.md"""
from __future__ import annotations

import json
import os

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
GOC = os.path.dirname(os.path.realpath(os.path.join(KHO, ".venv")))
S3 = ("vft4v", "vft4vs1", "vft4vs2")
K = ("7a", "7b", "10g", "10x", "11g", "4")
TC, GM = "experts/P4/cache/n1113_thuoc_cuoi", "experts/P4/cache/n1126_gmh"


def doc(goc, rel, f):
    return [json.load(open(os.path.join(goc, rel, f.format(s=s)))) for s in S3]


def main() -> None:
    nh = {"GOC (tc.py)": (doc(KHO, TC, "cuoi_gt_p4_cuw6b2m3_{s}_ns005.json"), doc(KHO, TC, "cuoi_gt_p4_w6b2m3_{s}_ns005.json"),
                          doc(GOC, TC, "cuoi_gt_p4_w6b2m3_{s}_ns005.json")),
          "A1R (gmh)": (doc(KHO, GM + "/cu", "cuoi_A1R_{s}.json"), doc(KHO, GM, "cuoi_A1R_{s}.json"), doc(GOC, GM, "cuoi_A1R_{s}.json"))}
    print("# N1205 i8du — FBGME3_W6B2M3 dựng lại trên nền int8 ĐỦ TỆP (thư P0 04/12)\n")
    print("CU = OOF cũ chấm lại với nhãn 01/12 + mã hiện tại; DU = cả chuỗi dựng lại trên nền int8 đủ tệp (cùng nhãn, cùng mã). "
          "Δ = DU − CU (TB 3 nền). «công bố 26/11» = số cũ với nhãn cũ, chỉ tham khảo.\n")
    for ten, (cu, du, cb) in nh.items():
        print(f"## {ten}\n\n| lg | chỉ số | CU | DU | Δ | Δ theo nền | công bố 26/11 |\n|---|---|---|---|---|---|---|")
        for lg in ("vi", "en"):
            for k in K:
                a, b, c = (np.array([r[lg][k] for r in x]) for x in (cu, du, cb))
                print(f"| {lg} | {k} | {a.mean():.4f} | {b.mean():.4f} | {b.mean() - a.mean():+.4f} | {' / '.join(f'{v:+.3f}' for v in b - a)} | {c.mean():.4f} |")
            for k in ("vg", "v03"):
                a, b, c = (sum(r[lg][k] for r in x) for x in (cu, du, cb))
                print(f"| {lg} | {k} (tổng 3 nền) | {a} | {b} | {b - a:+d} | | {c} |")
        print()


if __name__ == "__main__":
    main()
