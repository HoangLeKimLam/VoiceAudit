# -*- coding: utf-8 -*-
"""GMH (lanes/P4/moi_1116/BAO_GMH.md, 26/11): HOC LAI bo chon mep dong ghep tren NEN HIEN TAI (ung vien W6B2M3, cot ghep fbgme3).
Bo dang dung (A2X = patch_a1 + patch_x) chon de cu bang HGB hoc 10/11 tren gt_p4_vft4v_ns004 (cot ghep cu, 0,4 %).
  hoc --s S : giai_ma_hoc.hoc (IoU, A1R) + k07 req10.hoc (P(Req 10), A1R10) tren gt_p4_w6b2m3_<S>_ns005 @ 0,5 %
  do  --s S : thuoc cuoi (higher + tach xoa, A2X @ 0,5 %) cho 3 nhanh: GOC (ZA1 cu: phai KHOP cuoi_gt_p4_w6b2m3), A1R, A1R10
              -> cache/n1126_gmh/cuoi_<NHANH>_<S>.json
  cong --md M : cong dat truoc (BAO_GMH.md) -> M, cache/n1126_gmh/{QUA|TRUOT}_<NHANH>
Chi doc bound / OOF co san; khong them / bo dong (tep bi bao, vu oan khong doi theo cau tao)."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1126_gmh"); TC = os.path.join(KHO, "experts", "P4", "cache", "n1113_thuoc_cuoi")
S3 = ("vft4v", "vft4vs1", "vft4vs2"); NHANH = ("GOC", "A1R", "A1R10")


def bnd(s):
    return f"gt_p4_w6b2m3_{s}_ns005"


def hoc(a) -> None:
    from experts.P4 import giai_ma_hoc as GH
    from experts.P4.n1011.k07_req10 import req10 as R10
    p1 = GH.hoc(bnd(a.s), 0.005); p2 = R10.hoc(bnd(a.s), 0.005)
    print("A1R ->", p1, "| A1R10 ->", p2)


def do(a) -> None:
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from experts.P4 import common as C
    from experts.P4.n1011.k07_req10 import req10 as R10
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    wx.BAND = (); F9.PHAN_VI, F.TACH_XOA = "higher", True; os.makedirs(CD, exist_ok=True)
    za1_goc = KCD.ZA1_PKL; za1_moi = os.path.join(C.P4, "cache", f"giai_ma_hoc_{bnd(a.s).replace('gt_p4_', '')}.pkl")
    z10 = os.path.join(R10.CACHE, f"req10_{bnd(a.s).replace('gt_p4_', '')}.pkl"); goc_patch = KCD.patch_a1
    for nh in a.nhanh:
        if nh == "GOC":
            KCD.ZA1_PKL, KCD.patch_a1 = za1_goc, goc_patch
        elif nh == "A1R":
            KCD.ZA1_PKL, KCD.patch_a1 = za1_moi, goc_patch
        else:
            ZA1, Z10 = pickle.load(open(za1_moi, "rb")), pickle.load(open(z10, "rb"))
            KCD.patch_a1 = lambda ZA1=ZA1, Z10=Z10: R10.patch(Z10, ZA1, v="g", che_do="oof", diem="pi")
        r = wx.do_bound(bnd(a.s), {"A2X"})
        out = {lg: {k: v for k, v in r[("A2X", 0.005, lg)].items() if k != "per"} for lg in ("vi", "en")}
        p = os.path.join(CD, f"cuoi_{nh}_{a.s}.json"); json.dump(out, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
        print(nh, a.s, "10g vi", round(out["vi"]["10g"], 4), "7a vi", round(out["vi"]["7a"], 4), flush=True)
    KCD.ZA1_PKL, KCD.patch_a1 = za1_goc, goc_patch


def cong(a) -> None:
    U = {s: json.load(open(os.path.join(TC, f"cuoi_{bnd(s)}.json"))) for s in S3}
    m = lambda R, lg, k: float(np.mean([R[s][lg][k] for s in S3]))  # noqa: E731
    vu = lambda R, lg: sum(R[s][lg]["vg"] + R[s][lg]["v03"] for s in S3)  # noqa: E731
    G = {s: json.load(open(os.path.join(CD, f"cuoi_GOC_{s}.json"))) for s in S3}
    lech = max(abs(G[s][lg][k] - U[s][lg][k]) for s in S3 for lg in ("vi", "en") for k in ("7a", "7b", "10g", "10x", "11g"))
    L = ["", "**Cổng GMH (đặt trước, BAO_GMH.md): bộ chọn mép học lại trên nền hiện tại − ứng viên W6B2M3** (thước cuối 3 nền)", "",
         f"- Kiểm mã: nhánh GOC dựng lại ứng viên, lệch tối đa {lech:.2e} {'✅' if lech < 1e-9 else '❌ (mã chấm không khớp: KHÔNG dùng kết quả)'}", ""]
    K = (("vi", "7a"), ("en", "7a"), ("vi", "11g"), ("en", "11g"), ("en", "10g"), ("vi", "7b"), ("en", "7b"))
    for nh in NHANH[1:]:
        R = {s: json.load(open(os.path.join(CD, f"cuoi_{nh}_{s}.json"))) for s in S3}
        d = [R[s]["vi"]["10g"] - U[s]["vi"]["10g"] for s in S3]
        ok = [("1. 10g vi TB ≥ ứng viên + 0,02 VÀ dương cả 3 nền", m(R, "vi", "10g") - m(U, "vi", "10g") >= 0.02 and all(x > 0 for x in d),
               f"{m(U, 'vi', '10g'):.4f} → {m(R, 'vi', '10g'):.4f}; theo nền " + " / ".join(f"{x:+.3f}" for x in d)),
              ("2. 7a vi / en, 11g vi / en, 10g en, 7b vi / en ≥ −0,005", min(m(R, lg, k) - m(U, lg, k) for lg, k in K) >= -0.005,
               ", ".join(f"{k} {lg} {m(R, lg, k) - m(U, lg, k):+.4f}" for lg, k in K)),
              ("3. vu oan vi / en (vg + v03, tổng 3 nền) ≤ +0", all(vu(R, lg) - vu(U, lg) <= 0 for lg in ("vi", "en")),
               ", ".join(f"{lg} {vu(U, lg)} → {vu(R, lg)}" for lg in ("vi", "en")))]
        qua = all(o for _, o, _ in ok) and lech < 1e-9
        L += [f"**{nh}**", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + \
             [f"- (báo thêm) 10x vi {m(R, 'vi', '10x') - m(U, 'vi', '10x'):+.4f}; 10g vi theo nền " + " / ".join(f"{R[s]['vi']['10g']:.4f}" for s in S3), "",
              f"⇒ **{nh}: {'QUA natvi → chạy bộ thực tế' if qua else 'TRƯỢT'}**", ""]
        for f in (f"QUA_{nh}", f"TRUOT_{nh}"):
            if os.path.exists(os.path.join(CD, f)):
                os.remove(os.path.join(CD, f))
        open(os.path.join(CD, f"{'QUA' if qua else 'TRUOT'}_{nh}"), "w").write("\n".join(L))
    open(a.md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["hoc", "do", "cong"]); ap.add_argument("--s", default="vft4v")
    ap.add_argument("--nhanh", nargs="+", default=list(NHANH)); ap.add_argument("--md", default="")
    a = ap.parse_args(); {"hoc": hoc, "do": do, "cong": cong}[a.cmd](a)
