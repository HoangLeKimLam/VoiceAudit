# -*- coding: utf-8 -*-
"""05/12 toi (reopen dieu kien 3 cua #474): MULCQG dung lai tren nen int8 DU TEP (cay VA_i8du). CHAY TRONG CAY (job chep file nay + cuc_bo.py vao cay,
cd cay qua experts/P4/n1205/i8du/mt.sh). Luat GIU NGUYEN cuc_bo.dung --mu --z0q 0.99 --bo_ghep --lam 1 (4 gia thuyet codec, +-0,5 s, Z0 = p99 theo fold
tren tep that fold khac, bo neu cot ghep nen +-0,5 s >= b0 thuoc cuoi). Chi doi theo nen: bang ung vien H6 (cache/n1113_h6i8/ung.pkl cua cay),
OOF h6w6b2m3_<s> / fbgme3_<s> cua cay, bound nen de lay cot ghep + b0 = gt_p4_w6b2m3_<s>_ns005 (DU; ban CU dung ten "w6b2m3re"). z luoi chi phu thuoc am
-> dung lai cache/n1205_luoimu (lien ket toi kho goc).
  dung                 -> oof/h6w6b2m3mulcqg_<s>.pkl (cay)
  dem                  -> bang moi xoa vi bat / tep that bao (cuc_bo.dem) cho nen DU + MULCQG DU, 3 seed
  a1r --s S            -> giai_ma_hoc.hoc tren gt_p4_w6b2m3mulcqg_<S>_ns005 + gmh.do (GOC, A1R) -> cache/n1126_gmh/mulcqg/cuoi_<NHANH>_<S>.json
  bao --dem LOG        -> bang + cong dat truoc (N1205_LUOI_DU.md muc 2)"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, KHO); sys.path.insert(0, HERE)
import cuc_bo as CB  # noqa: E402

CB.MU = True
S3 = CB.SEEDS
NEN, RA = "gt_p4_w6b2m3_{s}_ns005", "gt_p4_w6b2m3mulcqg_{s}_ns005"
GM = os.path.join(KHO, "experts", "P4", "cache", "n1126_gmh"); TC = os.path.join(KHO, "experts", "P4", "cache", "n1113_thuoc_cuoi")


def nguong_ghep(s: str):
    """= cuc_bo.nguong_ghep, chi doi ten bound nen sang DU."""
    from v6.boundary import fuse9 as F9, fusion as F
    F9.PHAN_VI, F.TACH_XOA = "higher", True
    ctx = F9.Ctx9(NEN.format(s=s), NEN.format(s=s), "h2", F.NAT_SETS, drop_real_src=("vss",))
    th = ctx.th("b0", {i: ctx.mb[i][0] for i in ctx.real}, 0.005)
    return {i: ctx.PB[i][:, 0] for i in ctx.ids}, {i: ctx.t(th, i) for i in ctx.ids}


def dung(a) -> None:
    CB.nguong_ghep = nguong_ghep
    CB.dung(argparse.Namespace(lam=1.0, z0q=0.99, loai=False, bo_ghep=True))


def dem(a) -> None:
    CB.dem(argparse.Namespace(bound=[b.format(s=s) for s in S3 for b in (NEN, RA)]))


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    gmh.bnd = lambda s: RA.format(s=s); gmh.CD = os.path.join(GM, "mulcqg")
    print("A1R ->", GH.hoc(RA.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["GOC", "A1R"]))


def bao(a) -> None:
    D = {}
    for ln in open(a.dem, encoding="utf-8"):
        m = re.match(r"\| (gt_\S+) \| (\d+) / (\d+) \| (\d+) \| (\d+) \|", ln)
        if m:
            D[m.group(1)] = tuple(int(x) for x in m.groups()[1:])
    nen = {"A2X (GOC, tc.py)": [json.load(open(os.path.join(TC, f"cuoi_{NEN.format(s=s)}.json"))) for s in S3],
           "A2X + A1R": [json.load(open(os.path.join(GM, f"cuoi_A1R_{s}.json"))) for s in S3]}
    ra = {"A2X (GOC, tc.py)": [json.load(open(os.path.join(TC, f"cuoi_{RA.format(s=s)}.json"))) for s in S3],
          "A2X + A1R": [json.load(open(os.path.join(GM, "mulcqg", f"cuoi_A1R_{s}.json"))) for s in S3]}
    L = ["## 2b. Kết quả natvi (tự sinh, `luoi_du.py bao`)", "", "Đếm trên đúng tập định giá lưới (natvi gốc không VSS; `cuc_bo.dem`):", "",
         "| seed | mối xoá vi bắt: nền DU → MULCQG DU (thêm) | tệp thật bị báo: nền → MULCQG | tệp thật có dòng xoá |", "|---|---|---|---|"]
    g1 = g2 = True
    for s in S3:
        b0, b1 = D[NEN.format(s=s)], D[RA.format(s=s)]; g1 &= b1[2] <= b0[2]; g2 &= b1[0] - b0[0] >= 40
        L.append(f"| {s} | {b0[0]} → {b1[0]} / {b0[1]} (+{b1[0] - b0[0]}) | {b0[2]} → {b1[2]} | {b0[3]} → {b1[3]} |")
    g3 = {}
    for nh in nen:
        L += ["", f"Thước cuối, giải mã {nh}, TB 3 seed (Δ theo seed):", "", "| lg | chỉ số | nền DU | MULCQG DU | Δ | Δ theo seed |", "|---|---|---|---|---|---|"]
        for lg in ("vi", "en"):
            for k in ("7a", "7b", "10g", "10x", "11g", "4"):
                x, y = (np.array([r[lg][k] for r in v[nh]]) for v in (nen, ra))
                L.append(f"| {lg} | {k} | {x.mean():.4f} | {y.mean():.4f} | {y.mean() - x.mean():+.4f} | {' / '.join(f'{d:+.3f}' for d in y - x)} |")
                if lg == "vi" and k in ("7a", "10g"):
                    g3[(nh, k)] = y.mean() - x.mean()
            for k in ("vg", "v03"):
                x, y = (sum(r[lg][k] for r in v[nh]) for v in (nen, ra))
                L.append(f"| {lg} | {k} (tổng 3 seed) | {x} | {y} | {y - x:+d} | |")
        s7 = [" / ".join(f"{r['vi']['7a']:.3f}" for r in v[nh]) for v in (nen, ra)]
        L.append(f"\n7a vi theo seed (sàn P0 ≥ 0,80): nền {s7[0]}; MULCQG {s7[1]}")
    ok3 = all(v >= -0.005 for v in g3.values())
    L += ["", "**Cổng natvi (đặt trước, mục 2a):**", "",
          f"- C1 Req 4 vi — tệp thật bị báo không tăng ở cả 3 seed: {'ĐẠT' if g1 else 'TRƯỢT'}",
          f"- C2 bắt thêm ≥ +40 mối xoá vi ở cả 3 seed: {'ĐẠT' if g2 else 'TRƯỢT'}",
          f"- C3 7a vi / 10g vi (TB 3 seed) không tụt quá −0,005, cả A2X lẫn A2X + A1R: {'ĐẠT' if ok3 else 'TRƯỢT'} ("
          + "; ".join(f"{nh} {k} {v:+.4f}" for (nh, k), v in g3.items()) + ")",
          "", f"⇒ **MULCQG DU natvi: {'QUA' if g1 and g2 and ok3 else 'TRƯỢT'}**", ""]
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dung", "dem", "a1r", "bao"]); ap.add_argument("--s", default="vft4v"); ap.add_argument("--dem")
    a = ap.parse_args(); {"dung": dung, "dem": dem, "a1r": a1r, "bao": bao}[a.cmd](a)
