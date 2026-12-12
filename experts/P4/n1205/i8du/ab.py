# -*- coding: utf-8 -*-
"""05/12 A/B SACH chi-int8: cung ma, cung nhan 01/12, cung buoc hoc lai (verify, MEPD, A1R) — chi khac nen OOF FT-4v:
  FP = cay VA_fpdu (nen CU: 3 086 tep con fp32), DU = cay VA_i8du (int8 du tep, thu P0 04/12); CU = OOF cu ghep lai (VA_i8du, khong dung lai chuoi).
Delta DU − FP = tac dong RIENG cua int8 du tep; FP − CU = tac dong cua dung lai chuoi (hoc lai + nhan) tren nen cu.
  python experts/P4/n1205/i8du/ab.py > dem/N1205_AB_INT8.md   (chay tu kho goc, chi doc 2 cay)"""
from __future__ import annotations

import json
import os

import numpy as np

I8, FP = "/data/work/longvnm/local/VA_i8du", "/data/work/longvnm/local/VA_fpdu"
S3 = ("vft4v", "vft4vs1", "vft4vs2")
K = ("7a", "7b", "10g", "10x", "11g", "4")
TC, GM = "experts/P4/cache/n1113_thuoc_cuoi", "experts/P4/cache/n1126_gmh"


def doc(cay, rel, f):
    return [json.load(open(os.path.join(cay, rel, f.format(s=s)))) for s in S3]


def bang(ten, cu, fp, du):
    print(f"## {ten}\n\n| lg | chỉ số | CU | FP (nền cũ, dựng lại) | DU (int8 đủ tệp) | **DU − FP** | DU − FP theo nền | FP − CU |\n|---|---|---|---|---|---|---|---|")
    for lg in ("vi", "en"):
        for k in K:
            a, b, c = (np.array([r[lg][k] for r in x]) for x in (cu, fp, du))
            print(f"| {lg} | {k} | {a.mean():.4f} | {b.mean():.4f} | {c.mean():.4f} | **{c.mean() - b.mean():+.4f}** | "
                  f"{' / '.join(f'{v:+.3f}' for v in c - b)} | {b.mean() - a.mean():+.4f} |")
        for k in ("vg", "v03"):
            a, b, c = (sum(r[lg][k] for r in x) for x in (cu, fp, du))
            print(f"| {lg} | {k} (tổng 3 nền) | {a} | {b} | {c} | **{c - b:+d}** | | {b - a:+d} |")
    print()


def main() -> None:
    print("# N1205 A/B sạch: int8 đủ tệp (DU) vs nền cũ còn fp32 (FP) — cùng mã, cùng nhãn 01/12, cùng bước học lại\n")
    print("Thước cuối @ 0,5 %, TB 3 nền. **DU − FP** = tác động RIÊNG của việc chuyển 3 086 tệp OOF FT-4v sang int8 (thư P0 04/12). "
          "FP − CU = tác động của dựng lại chuỗi (học lại verify / MEPD / A1R + nhãn) trên nền cũ.\n")
    bang("TR3 (cột 0 h32tr3 + cột 1 h6i8f), giải mã GOC", doc(I8, TC, "cuoi_gt_p4_cutr3_{s}_ns005.json"),
         doc(FP, TC, "cuoi_gt_p4_tr3_{s}_ns005.json"), doc(I8, TC, "cuoi_gt_p4_tr3_{s}_ns005.json"))
    bang("FBGME3_W6B2M3, giải mã GOC", doc(I8, TC, "cuoi_gt_p4_cuw6b2m3_{s}_ns005.json"),
         doc(FP, TC, "cuoi_gt_p4_w6b2m3_{s}_ns005.json"), doc(I8, TC, "cuoi_gt_p4_w6b2m3_{s}_ns005.json"))
    bang("FBGME3_W6B2M3 + A1R (ứng viên)", doc(I8, GM + "/cu", "cuoi_A1R_{s}.json"), doc(FP, GM, "cuoi_A1R_{s}.json"), doc(I8, GM, "cuoi_A1R_{s}.json"))


if __name__ == "__main__":
    main()
