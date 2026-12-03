# -*- coding: utf-8 -*-
"""P2 — QUET ngan sach lien tuc, co / khong cong 01: duong danh doi Req 4 (vu oan) – Req 2 (bat sua).
Cau hoi: o CUNG muc vu oan, cam cong co bat duoc nhieu hon chi ha ngan sach kenh khong?

Ngan sach theo duong hinh hoc qua ns3 (t = 0) va F (t = 1): ns(t) = ns3^(1-t) * F^t, tung kenh.
Cong: diem OOF trong .tmp_v6/cache/p2_cong01_oof.pkl (hoc_cong.py), luat P0 (phan vi 90 % tep that tu nhien, fold khac).
Tap tu nhien: Ctx9.records (OOF). Ngoai doi: giai ma lai diem e2e GPU (mo_phong), nhom khong giu rieng; nguong kenh 'tn_hc' va 'max_diem'.
Ra: lanes/P2/cong01/QUET_CONG01.md, .tmp_v6/cache/p2_cong01_quet.pkl
Chay: bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/cong01/quet.py   (selftest: ... quet.py selftest)"""
from __future__ import annotations

import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hoc_cong as HC  # noqa: E402  (dat sys.path cho BASE va nguong_gop)
import numpy as np  # noqa: E402

T_QUET = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
CONG = ("A_kenh_tn_lr", "C_kenh_tnngoai_mlp", "D_kenhgop_tnngoai_mlp")
CHE_DO = ("tn_hc", "max_diem")
MUC_VU_OAN = (0.02, 0.03, 0.05)
OUT_MD = os.path.join(HERE, "QUET_CONG01.md")
OUT_PKL = os.path.join(HC.CACHE, "p2_cong01_quet.pkl")


def ngan_sach(t: float) -> dict:
    """Ham thuan: noi suy hinh hoc tung kenh giua ns3 (t=0) va F (t=1)."""
    a, b = HC.NS["ns3"], HC.NS["F"]
    return {k: (a[k] ** (1 - t)) * (b[k] ** t) if a[k] > 0 else 0.0 for k in a}


def noi_suy(diem: list[tuple[float, float]], muc: float) -> float:
    """Req 2 tai Req 4 = muc tren duong (Req4, Req2) (bao trai: Req 2 lon nhat trong cac diem co Req 4 <= muc, noi suy tuyen tinh
    giua hai diem lien ke). nan neu khong diem nao <= muc. Ham thuan."""
    d = sorted(diem)
    if not d or d[0][0] > muc:
        return float("nan")
    best = max(r2 for r4, r2 in d if r4 <= muc)
    for (x0, y0), (x1, y1) in zip(d, d[1:]):
        if x0 <= muc <= x1 and x1 > x0:
            best = max(best, y0 + (y1 - y0) * (muc - x0) / (x1 - x0))
    return best


class _Doc(pickle.Unpickler):
    """hoc_cong chay nhu __main__ nen Bo duoc luu la __main__.Bo -> tro ve hoc_cong.Bo."""

    def find_class(self, module: str, name: str):
        if module == "__main__" and name == "Bo":
            return HC.Bo
        return super().find_class(module, name)


def nap_oof() -> dict:
    with open(HC.OUT_PKL, "rb") as fh:
        return _Doc(fh).load()


def cong_tu_oof() -> dict:
    Z = nap_oof()
    tn, ng = Z["tn"], Z["ngoai"]
    out = {}
    for ten in CONG:
        s_tn, s_ng = Z["S"][ten]
        th = HC.nguong_cong(tn, s_tn)
        out[ten] = {**HC.bao(tn, s_tn, th), **HC.bao(ng, s_ng, th)}
    return out


def chay() -> None:
    import mo_phong as MP
    from v6.boundary import fuse9 as F9  # noqa: F401
    from v6.product import calib as CB
    sys.stdout.reconfigure(encoding="utf-8")
    G = cong_tu_oof()
    with open(os.path.join(MP.RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    calib = CB.load("h2")
    teps, _ = MP.nap_cao()
    ctx = MP.tao_ctx()
    ngoai = MP.quan_the_cao(teps, lencal)
    tc = MP.tap_con(teps, False)
    R = []                                                   # (t, quan the, che do, cong, req2, req4)
    for t in T_QUET:
        ns = ngan_sach(t)
        ctx.dat_ngoai(None, "tn")
        HC._RECS.clear()
        for cg in (None,) + CONG:
            m = HC.he_thong_tn(ctx, None if cg is None else G[cg], ns)
            for lg in ("vi", "en"):
                R.append((t, f"tự nhiên {lg}", "OOF", cg or "không cổng", m[lg][0], m[lg][1]))
        T = {}
        for kieu in ("tn", "max"):
            ctx.dat_ngoai(None if kieu == "tn" else ngoai, kieu)
            T[kieu] = MP.nguong_bang(ctx, ns)
        for cd in CHE_DO:
            kieu, luat = cd.split("_")
            if luat == "diem" or kieu == "tn":
                T_of = lambda tp, n, A=T[kieu]: A[(tp.lang, tp.fold)]                                               # noqa: E731
            else:
                T_of = lambda tp, n, A=T["tn"], B=T[kieu]: {**A[(tp.lang, tp.fold)], **{k: B[(tp.lang, tp.fold)][k] for k in MP.NG.DOAN}}  # noqa: E731
            nh = MP.cham_het(teps, T_of, luat == "hc", lencal, calib)
            for cg in (None,) + CONG:
                nh2 = HC.ap_cong_nhan(nh, None if cg is None else G[cg])
                for bo, ts in tc.items():
                    m = MP.chi_tieu(ts, nh2)["m"]
                    (k2, n2), (k4, n4) = m["req2"], m["req4"]
                    R.append((t, bo, cd, cg or "không cổng", k2 / max(n2, 1), k4 / max(n4, 1)))
        print("t =", t, "xong", flush=True)
    with open(OUT_PKL, "wb") as fh:
        pickle.dump(R, fh)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lap_bao_cao(R)) + "\n")
    print("->", OUT_MD)


def lap_bao_cao(R: list) -> list[str]:
    L = ["# Quét ngân sách có / không cổng 01 — THỬ NGHIỆM (GPU fp32, OOF / dev)", "",
         "Sinh bởi `lanes/P2/cong01/quet.py`. Ngân sách đi theo đường hình học qua ngân sách 3 (t = 0) và điểm F (t = 1): "
         "ns(t) = ns3^(1−t) · F^t, từng kênh; t ∈ " + ", ".join(f"{t:g}" for t in T_QUET) + ".",
         "Cổng: luật P0 câu 8 (phân vị 90 % tệp thật tự nhiên, fold khác). Ngoài đời: nhóm không giữ riêng.", "",
         "## 1. Bắt sửa (Req 2) ở cùng mức vu oan (Req 4)", "",
         "Mỗi ô: Req 2 lớn nhất đạt được khi Req 4 ≤ mức, trên đường quét (nội suy tuyến tính giữa hai điểm kề). «—»: không điểm nào đủ thấp.", "",
         "| Quần thể | ngưỡng kênh | Cổng | " + " | ".join(f"Req 4 ≤ {100 * m:g} %" for m in MUC_VU_OAN) + " |",
         "|---|---|---|" + "---|" * len(MUC_VU_OAN)]
    keys = sorted({(q, cd) for _, q, cd, _, _, _ in R}, key=lambda x: (not x[0].startswith("tự nhiên"), x[0], x[1]))
    for q, cd in keys:
        for cg in ("không cổng",) + CONG:
            d = [(r4, r2) for _, q_, cd_, cg_, r2, r4 in R if (q_, cd_, cg_) == (q, cd, cg)]
            o = [noi_suy(d, m) for m in MUC_VU_OAN]
            L.append(f"| {q} | {cd} | {cg} | " + " | ".join("—" if np.isnan(x) else f"{100 * x:.1f} %" for x in o) + " |")
    L += ["", "## 2. Toàn bộ điểm quét (Req 4 vu oan · Req 2 bắt sửa)", "", "| Quần thể | ngưỡng kênh | Cổng | " +
          " | ".join(f"t={t:g}" for t in T_QUET) + " |", "|---|---|---|" + "---|" * len(T_QUET)]
    for q, cd in keys:
        for cg in ("không cổng",) + CONG:
            v = {t: (r4, r2) for t, q_, cd_, cg_, r2, r4 in R if (q_, cd_, cg_) == (q, cd, cg)}
            L.append(f"| {q} | {cd} | {cg} | " + " | ".join(f"{100 * v[t][0]:.1f} · {100 * v[t][1]:.0f}" for t in T_QUET) + " |")
    return L


def selftest() -> None:
    assert ngan_sach(0.0) == HC.NS["ns3"] and all(abs(ngan_sach(1.0)[k] - HC.NS["F"][k]) < 1e-12 for k in HC.NS["F"])
    d = [(0.01, 0.2), (0.04, 0.5), (0.08, 0.6)]
    assert abs(noi_suy(d, 0.03) - 0.4) < 1e-9 and np.isnan(noi_suy(d, 0.005)) and noi_suy(d, 0.2) == 0.6
    assert abs(noi_suy([(0.01, 0.5), (0.03, 0.3)], 0.02) - 0.5) < 1e-9        # bao trai: khong giam khi duong di xuong
    print("quet selftest dat")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        chay()
