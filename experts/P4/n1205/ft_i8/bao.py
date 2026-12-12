# -*- coding: utf-8 -*-
"""05/12 i8g (thu P0 05/12 muc 2): gia cua DAU GHEP FT-4v chay INT8 tren ung vien FBGME3_W6B2M3 (+ A1R), thuoc cuoi @ 0,5 %.
DU  = cay VA_i8du (int8 du tep; cot ghep qua dau FT-4v fp32 = ban hien hanh);
I8G = cay VA_i8g  (cung ma / nhan / buoc hoc lai; nen h = dau FT-4v INT8 cua VA_i8du; cot xoa = h6w6b2m3 cua VA_i8du) -> Δ = I8G − DU = gia rieng dau ghep int8.
CONG DAT TRUOC (CONTEXT #468, tren A1R = giai ma chinh thuc, TB 3 nen):
  G1 7a vi I8G >= 0,80 (P0: duoi 0,80 thi bao P0 truoc khi chon ban); G2 Δ 10g vi >= −0,005;
  G3 tep that: v03 vi / en va vg vi / en (tong 3 nen) I8G <= DU.  Dat ca 3 -> NHAN dau ghep int8.
  python experts/P4/n1205/ft_i8/bao.py [--rtf experts/P4/cache/n1205_ft_i8/rtf.json] > experts/P4/dem/N1205_I8_GHEP.md   (chay tu kho goc, chi doc 2 cay)"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

I8, G8 = "/data/work/longvnm/local/VA_i8du", "/data/work/longvnm/local/VA_i8g"
S3 = ("vft4v", "vft4vs1", "vft4vs2")
K = ("7a", "7b", "10g", "10x", "11g", "4")
TC, GM = "experts/P4/cache/n1113_thuoc_cuoi", "experts/P4/cache/n1126_gmh"


def doc(cay, rel, f):
    return [json.load(open(os.path.join(cay, rel, f.format(s=s)))) for s in S3]


def bang(ten, du, g8):
    print(f"## {ten}\n\n| lg | chỉ số | DU (ghép fp32) | I8G (ghép int8) | **Δ** | Δ theo nền | vft4v DU → I8G |\n|---|---|---|---|---|---|---|")
    for lg in ("vi", "en"):
        for k in K:
            a, b = (np.array([r[lg][k] for r in x]) for x in (du, g8))
            print(f"| {lg} | {k} | {a.mean():.4f} | {b.mean():.4f} | **{b.mean() - a.mean():+.4f}** | {' / '.join(f'{v:+.3f}' for v in b - a)} | {a[0]:.4f} → {b[0]:.4f} |")
        for k in ("vg", "v03"):
            a, b = (sum(r[lg][k] for r in x) for x in (du, g8))
            print(f"| {lg} | {k} (tổng 3 nền) | {a} | {b} | **{b - a:+d}** | | {du[0][lg][k]} → {g8[0][lg][k]} |")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--rtf", default=""); a = ap.parse_args()
    print("# N1205 i8g — giá của đầu GHÉP FT-4v chạy INT8 (thư P0 05/12 mục 2)\n")
    print("Thước cuối @ 0,5 %, vi = (b) không VSS, en = naten. DU = chuỗi dựng lại trên nền int8 đủ tệp, cột ghép qua đầu FT-4v **fp32** (bản hiện hành); "
          "I8G = cùng mã / nhãn / bước học lại (verify, F3, TR3, bg, MEPD, A1R), cột ghép qua đầu FT-4v **int8**; cột xoá giống hệt (h6w6b2m3 của DU). "
          "**Δ = I8G − DU** = giá riêng của đầu ghép int8.\n")
    du_g, g8_g = doc(I8, TC, "cuoi_gt_p4_w6b2m3_{s}_ns005.json"), doc(G8, TC, "cuoi_gt_p4_w6b2m3_{s}_ns005.json")
    du_a, g8_a = doc(I8, GM, "cuoi_A1R_{s}.json"), doc(G8, GM, "cuoi_A1R_{s}.json")
    bang("FBGME3_W6B2M3 + A1R (ứng viên, giải mã chính thức)", du_a, g8_a)
    bang("FBGME3_W6B2M3, giải mã GOC (tham khảo)", du_g, g8_g)
    m = lambda x, lg, k: float(np.mean([r[lg][k] for r in x]))  # noqa: E731
    t = lambda x, lg, k: int(sum(r[lg][k] for r in x))  # noqa: E731
    g1 = m(g8_a, "vi", "7a") >= 0.80
    g2 = m(g8_a, "vi", "10g") - m(du_a, "vi", "10g") >= -0.005
    g3 = all(t(g8_a, lg, k) <= t(du_a, lg, k) for lg in ("vi", "en") for k in ("v03", "vg"))
    ok = lambda b: "✅" if b else "❌"  # noqa: E731
    print("## Cổng đặt trước (CONTEXT #468; A1R, TB 3 nền)\n")
    print(f"- G1 7a vi I8G ≥ 0,80: {m(g8_a, 'vi', '7a'):.4f} {ok(g1)}" + ("" if g1 else " ⇒ **BÁO P0 trước khi chọn bản**"))
    print(f"- G2 Δ 10g vi ≥ −0,005: {m(g8_a, 'vi', '10g') - m(du_a, 'vi', '10g'):+.4f} {ok(g2)}")
    print(f"- G3 tệp thật không tăng (v03 / vg vi + en, tổng 3 nền): "
          + ", ".join(f"{k} {lg} {t(du_a, lg, k)} → {t(g8_a, lg, k)}" for lg in ("vi", "en") for k in ("v03", "vg")) + f" {ok(g3)}")
    print(f"\n⇒ **Đầu ghép int8: {'NHẬN' if g1 and g2 and g3 else 'KHÔNG NHẬN'}**\n")
    if a.rtf and os.path.exists(a.rtf):
        r = json.load(open(a.rtf))
        print("## RTF (CPU, 1 luồng torch, đầu FT-4v 12 tầng trên hs[0] có sẵn)\n")
        print(f"{r['n']} tệp, {r['giay']:.0f} s âm: đầu fp32 {r['t_h']:.1f} s (RTF {r['t_h'] / r['giay']:.4f}), đầu int8 {r['t_q']:.1f} s (RTF {r['t_q'] / r['giay']:.4f}). "
              f"Sản phẩm hiện chạy CẢ HAI (fp32 cho ghép, int8 cho xoá) ⇒ bỏ đầu fp32 tiết kiệm **RTF {r['t_h'] / r['giay']:.4f}**; "
              f"|Δp| cột ghép int8 − fp32 trên khung: p50 {r['dp50']:.4f}, p95 {r['dp95']:.4f}, max {r['dpmax']:.4f}.\n")


if __name__ == "__main__":
    main()
