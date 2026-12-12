# -*- coding: utf-8 -*-
"""05/12 (Long «giai phau tep mat 7a di»): luoi cuc bo lam 7a vi (F1 bat GHEP) tut ~0,01 du Z0 cao / giu loai. So TUNG TEP vi (b) khong VSS giua
nen (gt_p4_w6b2m3re_<s>) va ban luoi (mac dinh mulcq = MULCQ99, khong giu loai) o thuoc cuoi (higher + tach xoa, giai ma A2X, @ 0,5 %).
7a = F1(P = tp / (tp + fp) dong ghep, R = hr / nr moc ghep). Moi moc ghep MAT (nen trung, ban moi truot) duoc xep vao:
  doi_loai : cho do gio co dong XOA trung moc (seg_match theo kieu ghep)       -> loai dong doi
  lech     : van co dong ghep chong len moc nhung khong con seg_match          -> mep dong doi (gop / tach dong)
  mat_dong : khong con dong ghep nao chong len moc                            -> dong bi bo (nguong / nms / ngan sach tep)
va: tep co bi cong diem luoi (h6 cot 1 khac nen) khong, final cu / moi. Dem ca dong ghep FP them / bot.
  python experts/P4/n1205/luoi_codec/giai_phau_7a.py [--ban mulcq] > experts/P4/dem/N1205_GIAI_PHAU_7A.md"""
from __future__ import annotations

import argparse
import collections
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

SEEDS = ("vft4v", "vft4vs1", "vft4vs2")


def recs(bound: str) -> dict:
    from v6.boundary import fuse9 as F9, fusion as F
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True; wx.BAND = ()
    ctx = F9.Ctx9(bound, bound, "h2", F.NAT_SETS, drop_real_src=("vss",)); u = wx.giai_ma("A2X")
    try:
        R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
    finally:
        u()
    src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
    th = {k: v for k, v in ctx._th.items()}
    return {i: R[i] for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"}, th


def ov(e, x) -> bool:
    return x["start"] < e["end"] + 0.25 and x["end"] > e["start"] - 0.25


def main() -> None:
    from v6.natural import req_check as RC
    ap = argparse.ArgumentParser(); ap.add_argument("--ban", default="mulcq"); a = ap.parse_args()
    print(f"# N1205 giải phẫu 7a vi (F1 ghép): nền `w6b2m3re` vs lưới `w6b2m3{a.ban}` — thước cuối, A2X, @ 0,5 %, vi (b) không VSS\n")
    T = collections.Counter(); vd = []
    for s in SEEDS:
        A, tha = recs(f"gt_p4_w6b2m3re_{s}_ns005"); B, thb = recs(f"gt_p4_w6b2m3{a.ban}_{s}_ns005")
        o0 = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); o1 = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3{a.ban}_{s}.pkl"), "rb"))
        cong = {i for i in o1 if i in o0 and not np.array_equal(np.asarray(o0[i]), np.asarray(o1[i]))}
        dth = {k: (round(tha[k][kk], 4), round(thb[k][kk], 4)) for k in tha if k in thb for kk in tha[k] if kk[0] == "vi" and abs(tha[k][kk] - thb[k][kk]) > 1e-6}
        print(f"## {s}\n\nNgưỡng vi đổi (khoá, fold): {dth if dth else 'không'}\n")
        t = collections.Counter()
        for i in A:
            ra, rb = A[i], B[i]
            if RC.constraint_reasons(ra) is not None or RC.constraint_reasons(rb) is not None:
                continue
            ca, cb = RC.contrib(ra), RC.contrib(rb)
            for k in ("tp_ghep", "fp_ghep", "hr_ghep", "nr_ghep", "tp_xoa", "fp_xoa", "hr_xoa", "nr_xoa"):
                t[k + "_A"] += ca[k]; t[k + "_B"] += cb[k]
            if cb["fp_ghep"] != ca["fp_ghep"]:
                t["fp_ghep_tep_tang" if cb["fp_ghep"] > ca["fp_ghep"] else "fp_ghep_tep_giam"] += 1
                t["fp_ghep_tang_o_tep_cong"] += int(i in cong and cb["fp_ghep"] > ca["fp_ghep"])
            if cb["hr_ghep"] >= ca["hr_ghep"]:
                if cb["hr_ghep"] > ca["hr_ghep"]:
                    t["tep_duoc_ghep"] += 1
                continue
            rows_a, rows_b = RC.live_rows(ra), RC.live_rows(rb)
            ga = [x for x in rows_a if RC.row_type(x) == "ghep" and RC.is_segment(x)]
            gb = [x for x in rows_b if RC.row_type(x) == "ghep" and RC.is_segment(x)]
            xb = [x for x in rows_b if RC.row_type(x) == "xoa" and RC.is_segment(x)]
            for e in (ra["_m"].get("edits") or []):
                if not (RC.is_segment(e) and RC.edit_type(e) == "ghep"):
                    continue
                if any(RC.seg_match(e, x, "ghep") for x in ga) and not any(RC.seg_match(e, x, "ghep") for x in gb):
                    k = "doi_loai" if any(RC.seg_match(e, x, "ghep") or ov(e, x) for x in xb) else ("lech" if any(ov(e, x) for x in gb) else "mat_dong")
                    t["mat_" + k] += 1; t["mat_tep_cong" if i in cong else "mat_tep_khong_cong"] += 1
                    t[f"mat_final_{ra['final']}->{rb['final']}"] += 1
                    if len(vd) < 12:
                        vd.append((s, i, k, ra["final"], rb["final"], len(ga), len(gb), len(xb), round(e["start"], 2), round(e["end"], 2), i in cong))
        for k in sorted(t):
            T[k] += t[k]
        pa, pb = t["tp_ghep_A"] / max(t["tp_ghep_A"] + t["fp_ghep_A"], 1), t["tp_ghep_B"] / max(t["tp_ghep_B"] + t["fp_ghep_B"], 1)
        print(f"ghép: P {pa:.4f} → {pb:.4f} (tp {t['tp_ghep_A']:.0f} → {t['tp_ghep_B']:.0f}, fp {t['fp_ghep_A']:.0f} → {t['fp_ghep_B']:.0f}); "
              f"R {t['hr_ghep_A'] / max(t['nr_ghep_A'], 1):.4f} → {t['hr_ghep_B'] / max(t['nr_ghep_B'], 1):.4f} (hr {t['hr_ghep_A']:.0f} → {t['hr_ghep_B']:.0f} / {t['nr_ghep_A']:.0f})")
        print(f"xoá: tp {t['tp_xoa_A']:.0f} → {t['tp_xoa_B']:.0f}, fp {t['fp_xoa_A']:.0f} → {t['fp_xoa_B']:.0f}, hr {t['hr_xoa_A']:.0f} → {t['hr_xoa_B']:.0f} / {t['nr_xoa_A']:.0f}")
        print("mất mốc ghép: " + ", ".join(f"{k[4:]} {v}" for k, v in sorted(t.items()) if k.startswith("mat_")) +
              f"; tệp được thêm mốc ghép {t['tep_duoc_ghep']}; tệp fp ghép tăng {t['fp_ghep_tep_tang']} (trong đó tệp có cộng lưới {t['fp_ghep_tang_o_tep_cong']}) / giảm {t['fp_ghep_tep_giam']}\n")
    print("## Tổng 3 nền\n")
    print(", ".join(f"{k} {v:.0f}" for k, v in sorted(T.items()) if not k.startswith("_")))
    print("\n## Ví dụ mốc ghép mất\n\n| nền | tệp | kiểu | final cũ → mới | dòng ghép cũ / mới | dòng xoá mới | mốc (s) | tệp có cộng lưới |\n|---|---|---|---|---|---|---|---|")
    for s, i, k, fa, fb, na, nb, nx, e0, e1, cg in vd:
        print(f"| {s} | {i} | {k} | {fa} → {fb} | {na} / {nb} | {nx} | {e0}–{e1} | {cg} |")


if __name__ == "__main__":
    main()
