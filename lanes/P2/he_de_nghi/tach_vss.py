# -*- coding: utf-8 -*-
"""P2 (THAM DO, GPU fp32) — TIENG VIET, TACH NGUON VSS: gan het tep that VSS trong natvi la mot kenh, o fold 0, va gay phan lon vu oan natvi,
nen rang buoc Req 4 <= 3 % ep moi diem van hanh tieng Viet rat chat. Neu luat chon va quan the nguong khong tinh VSS thi he moi co loi cho tieng Viet khong?
Luat chon nhu he.py (Req 4 tu nhien <= 3 %, vu oan bo cao cu <= 8 %, trung binh Req 2 cao nhat), chi doi quan the tu nhien: bo moi tep nguon vss.
KHONG sua so cong bo: luon bao kem vu oan tren chinh VSS va Req 4 ca bo. Quyet dinh tach VSS la cua P0 (0312, cau 3).

  PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/he_de_nghi/tach_vss.py"""
from __future__ import annotations

import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import he as HE  # noqa: E402

CV, HC, MP = HE.CV, HE.HC, HE.MP
OUT_MD = os.path.join(HERE, "KET_QUA_TACH_VSS.md")


def chay() -> None:
    import giu_rieng as GR
    from v6.boundary import fusion as F
    from v6.product import calib as CB
    sys.stdout.reconfigure(encoding="utf-8")
    with open(os.path.join(MP.RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    with open(HE.DAU_PKL, "rb") as fh:
        D3 = pickle.load(fh)
    calib = CB.load("h2")
    ng0 = CV.nap_ngoai(MP.nap_cao()[0], GR.la_giu_rieng)
    ctx = MP.tao_ctx()
    HP0, real0 = ctx.HP, list(ctx.real)
    HP3 = {i: np.array([D3["tu_nhien"]["nen"][i], D3["tu_nhien"]["giong"][i], HP0[i][2]], np.float32) for i in ctx.ids}
    K = {}
    for d, HP in (("goc", HP0), ("cap_3t", HP3)):
        ctx.HP, ctx.real = HP, real0
        tn = CV.nap_tn(ctx)                                                        # nhan cong: VSS that van la tep that khi HOC
        vss = np.array([str(ctx.items[i]["meta"].get("source")) == "vss" for i in tn.ids])
        bo = {i for i, v in zip(tn.ids, vss) if v}
        ctx.real = [i for i in real0 if i not in bo]                                # nguong kenh / dau khong tinh VSS
        ts = ng0.teps if d == "goc" else HE.thay_dau(ng0.teps, D3["diem"])
        K[d] = HE.Kho(ctx, tn, HE.xay_ng(ts, ng0.moi), lencal, calib, HP, y_nguong=np.where(vss, 1, tn.y))
    ng = K["goc"].ng
    exp = np.array([F.expected_of(ctx.items[i]["meta"]) for i in tn.ids])
    y, dung = (exp != "01").astype(int), np.isin(exp, ("01",) + HC.ED) & (tn.lang == "vi")
    a, ca, v01 = dung & ~vss, dung, dung & vss & (exp == "01")
    b = np.isin([t.bo for t in ng.teps], ("scrapevi", "p2x_caovi", "p2x_caovisua"))
    pc = HE.pc
    L = ["# Tiếng Việt khi tách nguồn VSS — THĂM DÒ (GPU fp32)", "",
         "Sinh bởi `lanes/P2/he_de_nghi/tach_vss.py`. Cùng luật chọn và cùng lưới với `KET_QUA_HE.md`, nhưng mọi tệp nguồn VSS (thật và sửa) không vào quần thể đặt ngưỡng, ràng buộc Req 4 và Req 2 của luật chọn. Cổng và các đầu vẫn học cả VSS. "
         f"VSS: {int(v01.sum())} tệp thật trên {int((dung & (exp == '01')).sum())} tệp 01 tiếng Việt.", "",
         "**Không phải cách làm đẹp số:** cột «vu oan VSS» và «Req 4 cả bộ» cho thấy cái giá thật nếu P0 chấp nhận tách.", "",
         "## 1. Điểm chọn", "", "| Họ | Điểm chọn | Req 4 (bỏ VSS) | Req 2 (bỏ VSS) | Vu oan cào | Bắt cào | Req 4 cả bộ | Vu oan VSS | Req 2 cả bộ |", "|---|---|---|---|---|---|---|---|---|"]
    M = ["", "## 2. Chọn lồng theo fold (số đáng tin hơn; tiếng Việt không có tập sạch)", "", "| Họ | Req 4 (bỏ VSS) | Req 2 (bỏ VSS) | Vu oan cào | Bắt cào | Fold không có điểm |", "|---|---|---|---|---|---|"]
    for ho, (d, pv) in HE.HO.items():
        co = {c: K[d].co_diem(c) for c in HE.luoi(pv)}
        do = lambda c, ma, mb: (*HE.chi_so(co[c][0], y, ma), *HE.chi_so(co[c][1], ng.y, mb))                        # noqa: E731
        dev = {c: do(c, a, b) for c in co}
        c = HE.tot_nhat(dev)
        long_, thieu = HE.chon_long(co, do, a, b, tn.fold, ng.fold, y, ng.y)
        M.append(f"| {ho} | " + " | ".join(pc(x) for x in long_) + f" | {thieu or '—'} |")
        if c is None:
            L.append(f"| {ho} | không có" + " | —" * 7 + " |")
            continue
        r4, r2 = HE.chi_so(co[c][0], y, ca)
        L.append(f"| {ho} | {HE.ten_c(c)} | " + " | ".join(pc(x) for x in (*dev[c], r4, float(co[c][0][v01].mean()), r2)) + " |")
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L + M + [""]))
    print("\n".join(L + M))


if __name__ == "__main__":
    chay()
