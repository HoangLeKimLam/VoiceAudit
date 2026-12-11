# -*- coding: utf-8 -*-
"""Hàng 13 lượt 3: S7 (hồi quy SNR theo cửa sổ XLS-R, gộp ra cả tệp) và S8 (X4 HOẶC S7). Huấn chọn 07/12; NHAT_KY_P1 2.157.

LUẬT CHỐT TRƯỚC (viết trước khi có số). Dữ liệu, thước, đếm, khả thi, khoá chọn, cổng dev, cảnh báo GIỐNG HỆT hang13_0712.py (2.153).
  * Đầu vào có sẵn từ 2.116 (không trích lại): vector XLS-R từng cửa sổ 2 s bước 1 s (.tmp_v6/x4cs13/vec_*.npz, do13_cuaso_cham.doc_vec)
    và nhãn SNR_w tham chiếu lọc A từng cửa sổ (nhan.jsonl).
  * Học (OOF 3 fold theo base như X4; tệp thật: học cả tập): cửa sổ của tệp học v4 + v4b fold ≠ k, bỏ tệp ca_bien và tệp nhãn lệch
    > 0,3 dB; MỌI cửa sổ đều dự tuyển (không lọc lời, không bỏ gần 10 dB), tối đa 4 cửa sổ / tệp (seed 113).
    y = clip(SNR_w, −10, 40). Mô hình = thu_h1_xlsr.mo_hinh(u): chuẩn hoá → PCA 64 → u ∈ {X2 = RidgeCV, X1 = HGB hồi quy}.
  * Gộp cửa sổ → điểm tệp (dB, nhỏ = ồn), siêu tham số:
      'nl'  — E_w = năng lượng lọc A (dung_bo_v3.A) của tệp trong cửa sổ; n_w = 1 / (1 + 10^(ŷ_w / 10));
              điểm = 10·log10(Σ E_w·(1 − n_w) / Σ E_w·n_w)  (khớp định nghĩa SNR cả tệp);
      'min' — điểm = min_w ŷ_w.
    S7 chặn khi điểm < t, t ∈ {−6; −5,5; …; 14} dB.
  * S8: chặn khi điểm X4 > tx HOẶC điểm S7 < ts; tx ∈ lưới quantile như thu_h1b_snr.moc, ts như S7.
  * Thứ tự hoà: S7 < S8; trong mỗi họ X2 < X1, 'nl' < 'min'. Khoá chọn, cổng, cảnh báo như 2.153. Không nới.
    Qua cổng → hỏi Huấn dựng bộ test ồn mới chưa mở.
Lệnh: dt (năng lượng cửa sổ → OUT/ecs13_{v4,that}.npz) · chon (→ OUT/CHON_HANG13_S7.md, không ghi đè).
"""
from __future__ import annotations

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hang13_0712 as H13  # noqa: E402  (BLAS 1 luồng, sys.path)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from cham_dieu_kien import fold  # noqa: E402

M, W = H13.M, H13.W
T_S7 = [round(x, 1) for x in np.arange(-6, 14.01, 0.5)]
UV, GOP = ("X2", "X1"), ("nl", "min")
TOI_DA, TEN_OUT = 4, "CHON_HANG13_S7.md"          # 2.157: tối đa 4 cửa sổ / tệp; 13-A (2.165) đổi qua hang13_s7b_1112


def t_cs(bo: str) -> dict:
    """file → mốc đầu cửa sổ (đúng thứ tự vector) — chỉ đọc khoá 'files' / 'idx' / 't' của npz."""
    z = np.load(os.path.join(W.KHO, f"vec_{bo}.npz"))
    idx, t = z["idx"], z["t"]
    cut = np.searchsorted(idx, np.arange(len(z["files"]) + 1))
    return {f: t[cut[i]:cut[i + 1]] for i, f in enumerate(map(str, z["files"]))}


def dt() -> None:
    import dung_bo_v3 as B3
    os.makedirs(H13.OUT, exist_ok=True)
    _, _, _, ev, acc, _, _ = H13.tap()
    for ten, bo, L in (("v4", H13.H.V4, ev), ("that", W.NAT, acc)):
        p = os.path.join(H13.OUT, f"ecs13_{ten}.npz")
        if os.path.exists(p):
            print("đã có", p)
            continue
        T, E = t_cs(bo), []
        for f in L:
            y, sr = sf.read(os.path.join(W.V6, bo, f), dtype="float64", always_2d=True)
            assert sr == W.SR, (f, sr)
            E.append(W.nang_luong_cs(B3.A(y.mean(1)), list(T[f])))
        np.savez(p, tep=np.array(L), cut=np.cumsum([0] + [len(e) for e in E]), E=np.concatenate(E))
        print(ten, len(L), flush=True)


def nap_e(ten: str) -> dict:
    D = np.load(os.path.join(H13.OUT, f"ecs13_{ten}.npz"))
    c = D["cut"]
    return {f: D["E"][c[i]:c[i + 1]] for i, f in enumerate(map(str, D["tep"]))}


def hoc_cs(files: list, NH: dict, Z: dict, da: dict, seed: int = 113) -> tuple:
    rng, Xs, ys = random.Random(seed), [], []
    for f in sorted(files):
        r = NH[f]
        if da[f]["bien"] or (r["lech"] is not None and abs(r["lech"]) > 0.3):
            continue
        assert np.allclose(r["t"], Z[f][2]), f
        for j in rng.sample(range(len(r["snr_w"])), min(TOI_DA, len(r["snr_w"]))):
            Xs.append(Z[f][0][j])
            ys.append(float(np.clip(r["snr_w"][j], -10, 40)))
    return np.stack(Xs).astype(np.float32), np.array(ys)


def du_doan(m, files: list, Z: dict) -> dict:
    return {f: np.clip(m.predict(Z[f][0].astype(np.float32)), -10, 40) for f in files}


def oof(u: str, tr: list, ev: list, da: dict, NH: dict, Z: dict) -> dict:
    p = {}
    for k in (0, 1, 2):
        m = H13.X.mo_hinh(u).fit(*hoc_cs([f for f in tr if fold(da[f]["base"]) != k], NH, Z, da))
        p.update(du_doan(m, [f for f in ev if fold(da[f]["base"]) == k], Z))
        print(u, "fold", k, flush=True)
    return p


def gop(yh: np.ndarray, E: np.ndarray, cach: str) -> float:
    if cach == "min":
        return float(yh.min())
    assert len(yh) == len(E), (len(yh), len(E))
    n = 1 / (1 + 10 ** (yh / 10))
    return float(10 * np.log10(max((E * (1 - n)).sum(), 1e-30) / max((E * n).sum(), 1e-30)))


def ung_vien(p4, s4t, S7) -> list:
    """S7: [(u, cách, điểm ev, điểm thật)] → các hàng ứng viên theo thứ tự hoà của luật."""
    U = [("S7", f"{u}/{c}", [(t, s < t, st < t) for t in T_S7], (-s, -st)) for u, c, s, st in S7]
    gx = np.unique(np.quantile(p4, np.linspace(0.4, 1.0, 121)))
    for u, c, s, st in S7:
        U.append(("S8", f"{u}/{c}", [((round(float(tx), 4), t), (p4 > tx) | (s < t), (s4t > tx) | (st < t)) for tx in gx for t in T_S7],
                  (-s, -st)))
    return U


def diem_s7(tr, ev, acc, da) -> list:
    NH, Z = {r["file"]: r for r in M.jl(os.path.join(W.KHO, "nhan.jsonl"))}, M.doc_vec()
    Ee, Et = nap_e("v4"), nap_e("that")
    out = []
    for u in UV:
        pe = oof(u, tr, ev, da, NH, Z)
        pt = du_doan(H13.X.mo_hinh(u).fit(*hoc_cs(tr, NH, Z, da)), acc, Z)
        for c in GOP:
            out.append((u, c, np.array([gop(pe[f], Ee[f], c) for f in ev]), np.array([gop(pt[f], Et[f], c) for f in acc])))
    return out


def chon() -> None:
    p_out = os.path.join(H13.OUT, TEN_OUT)
    if os.path.exists(p_out):
        raise SystemExit(f"Đã có {p_out}; không ghi đè")
    da, Vp, tr, ev, acc, share, bh = H13.tap()
    p4, s4t, T4, _ = H13.x4(tr, ev, da, Vp, acc, share)
    if abs(T4 - H13.T4_DO13) > 5e-4:
        raise SystemExit(f"DỪNG: mốc X4 {T4:.4f} ≠ DO13 {H13.T4_DO13}")
    G = H13.chuan_bi(ev, da, share, acc, bh)
    S7 = diem_s7(tr, ev, acc, da)
    loai = sorted(set(G["loai"][G["ro"]["i"]]))
    L = ["# Hàng 13 · lượt 3 (S7 hồi quy SNR theo cửa sổ, S8 X4 HOẶC S7) · v4 dev OOF + tệp thật dev 656", "",
         f"- BLAS 1 luồng. Mốc X4 T4 = {T4:.4f}.", "",
         "| ứng viên | siêu tham số | ngưỡng | (a*) | " + " | ".join(loai) + " | bắt rõ gộp | oan P1 vi · en | chặn (nhóm) vi · en | khả thi |",
         "|---|---|---|---|" + "---|" * len(loai) + "---|---|---|---|"]
    U, best = ung_vien(p4, s4t, S7), None
    for o, (ten, hp, rows, _) in enumerate(U):
        tot = None
        for t, q, qt in rows:
            d = H13.danh_gia(q, qt, G)
            k = H13.khoa(d, o)
            if tot is None or k > tot[0]:
                tot = (k, t, d)
            if best is None or k > best[0]:
                best = (k, ten, hp, t, d, q, qt, o)
        L.append(H13.dong(ten, hp, tot[1], tot[2]))
    _, ten, hp, t, d, q, qt, o = best
    ok = H13.qua_cong(d)
    L += ["", f"**Chọn: {ten} ({hp}), ngưỡng {t}** · khả thi {H13.kha_thi(d)} · **cổng dev: {'QUA' if ok else 'TRƯỢT'}**", ""]
    L += H13.chi_tiet(ten, q, qt, G, d)
    if ok:
        L += H13.cb_dong("S4" if ten == "S8" else "S1", t, U[o][3], q, qt, G)
    open(p_out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"dt": dt, "chon": chon}[sys.argv[1]]()
