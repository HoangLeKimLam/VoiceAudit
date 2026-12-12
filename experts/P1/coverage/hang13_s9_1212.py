# -*- coding: utf-8 -*-
"""Hàng 13 · 13-B: ghép đặc trưng EfficientAT (đã có trong sản phẩm cho hàng 16 / 17) với S8 để bắt ồn ngắt quãng. Huấn duyệt 12/12;
NHAT_KY_P1 2.172.

LUẬT CHỐT TRƯỚC (viết trước khi có số). Dữ liệu, thước, đếm, khả thi, khoá chọn, cổng dev, cảnh báo GIỐNG HỆT hang13_0712.py (2.153).
  * Đặc trưng EfficientAT: vaudit.efat.dac_trung nguyên văn (cửa sổ 10 s, ≤ 6 cửa sổ, embedding 960) → [trung bình; max] theo cửa sổ (1 920).
  * Điểm có sẵn: X4 OOF (hang13_0712.x4) và S7 X1/'nl' học mọi cửa sổ (hang13_s7_0712.diem_s7 với TOI_DA = không giới hạn, như 13-A).
  * S9: LogisticRegression trên [điểm X4, điểm S7, PCA 64 của 1 920 chiều EfficientAT]; chuẩn hoá + PCA khớp trên fold học;
    C ∈ {0,01; 0,1; 1}; nhãn SNR < 10 (bỏ ca_bien); OOF 3 fold theo base trên v4 dev; tệp thật: học cả v4 dev.
    Chặn khi xác suất > t, t ∈ np.unique(quantile(xác suất ev, linspace(0,4; 1; 121))).
  * S10: S8 đã chọn ở 13-A (X4 > 0,7777 HOẶC S7 X1/nl < 8,5 dB) HOẶC S9 > t (cùng lưới).
  * Thứ tự hoà: S9 < S10; C nhỏ trước. Qua cổng → hỏi Huấn dựng bộ test ồn mới chưa mở. Trượt → dừng, không nới.
Lệnh: dt (→ OUT/efat13_{v4,that}.npz) · chon (→ OUT/CHON_HANG13_S9.md, không ghi đè).
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hang13_s7_0712 as S7  # noqa: E402  (BLAS 1 luồng qua hang13_0712)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from cham_dieu_kien import fold  # noqa: E402

H13 = S7.H13
TX, TS = 0.7777, 8.5                      # S8 đã chọn ở 13-A (2.167)


def dt() -> None:
    from vaudit import efat
    _, _, _, ev, acc, _, _ = H13.tap()
    for ten, bo, L in (("v4", H13.H.V4, ev), ("that", H13.W.NAT, acc)):
        p = os.path.join(H13.OUT, f"efat13_{ten}.npz")
        if os.path.exists(p):
            print("đã có", p)
            continue
        F = []
        for f in L:
            y, sr = sf.read(os.path.join(H13.W.V6, bo, f), dtype="float32", always_2d=True)
            assert sr == 16000, (f, sr)
            e = efat.dac_trung(y.mean(1))
            F.append(np.r_[e.mean(0), e.max(0)])
        np.savez(p, tep=np.array(L), F=np.array(F, np.float32))
        print(ten, len(L), flush=True)


def nap(ten: str, L: list) -> np.ndarray:
    D = np.load(os.path.join(H13.OUT, f"efat13_{ten}.npz"))
    assert list(map(str, D["tep"])) == list(L), ten
    return D["F"]


def s9(p4, s7, s4t, s7t, F, Ft, ev, da) -> list:
    """[(C, xác suất OOF ev, xác suất thật)]."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    y = np.array([da[f]["snr"] < 10 for f in ev])
    ok = ~np.array([da[f]["bien"] for f in ev])
    k = np.array([fold(da[f]["base"]) for f in ev])

    def khop(m, C):
        mu, sd = F[m].mean(0), F[m].std(0) + 1e-6
        pca = PCA(64, random_state=0).fit((F[m] - mu) / sd)
        Z = lambda Fx, a, b: np.hstack([a[:, None], b[:, None], pca.transform((Fx - mu) / sd)])  # noqa: E731
        Ztr = Z(F[m], p4[m], s7[m])
        m2, s2 = Ztr.mean(0), Ztr.std(0) + 1e-6
        lr = LogisticRegression(C=C, max_iter=5000).fit((Ztr - m2) / s2, y[m])
        return lambda Fx, a, b: lr.predict_proba((Z(Fx, a, b) - m2) / s2)[:, 1]
    out = []
    for C in (0.01, 0.1, 1):
        p = np.zeros(len(ev))
        for j in (0, 1, 2):
            f = khop((k != j) & ok, C)
            p[k == j] = f(F[k == j], p4[k == j], s7[k == j])
        out.append((C, p, khop(ok, C)(Ft, s4t, s7t)))
    return out


def chon() -> None:
    p_out = os.path.join(H13.OUT, "CHON_HANG13_S9.md")
    if os.path.exists(p_out):
        raise SystemExit(f"Đã có {p_out}; không ghi đè")
    da, Vp, tr, ev, acc, share, bh = H13.tap()
    p4, s4t, T4, _ = H13.x4(tr, ev, da, Vp, acc, share)
    if abs(T4 - H13.T4_DO13) > 5e-4:
        raise SystemExit(f"DỪNG: mốc X4 {T4:.4f} ≠ DO13 {H13.T4_DO13}")
    S7.TOI_DA = 10 ** 9
    s7, s7t = next((s, st) for u, c, s, st in S7.diem_s7(tr, ev, acc, da) if u == "X1" and c == "nl")
    G = H13.chuan_bi(ev, da, share, acc, bh)
    F, Ft = nap("v4", ev), nap("that", acc)
    q8, q8t = (p4 > TX) | (s7 < TS), (s4t > TX) | (s7t < TS)
    U = []
    for C, p, pt in s9(p4, s7, s4t, s7t, F, Ft, ev, da):
        g = np.unique(np.quantile(p, np.linspace(0.4, 1.0, 121)))
        U.append(("S9", C, [(float(t), p > t, pt > t) for t in g], (p, pt)))
        U.append(("S10", C, [(float(t), q8 | (p > t), q8t | (pt > t)) for t in g], (p, pt)))
    U.sort(key=lambda u: (u[0] != "S9", u[1]))
    d8 = H13.danh_gia(q8, q8t, G)
    loai = sorted(set(G["loai"][G["ro"]["i"]]))
    L = ["# Hàng 13 · 13-B (S9 ghép EfficientAT + X4 + S7; S10 = S8 HOẶC S9) · v4 dev OOF + tệp thật dev 656", "",
         f"- BLAS 1 luồng. Mốc X4 T4 = {T4:.4f}. Mốc S8 (13-A, tái lập): ngắt quãng {d8['loai']['snr_ngat_quang'][0]}/{d8['loai']['snr_ngat_quang'][1]}, "
         f"gộp {d8['gop'][0]}/{d8['gop'][1]}, (a*) {100 * d8['a_star']:.2f} %.", "",
         "| ứng viên | siêu tham số | ngưỡng | (a*) | " + " | ".join(loai) + " | bắt rõ gộp | oan P1 vi · en | chặn (nhóm) vi · en | khả thi |",
         "|---|---|---|---|" + "---|" * len(loai) + "---|---|---|---|"]
    best = None
    for o, (ten, hp, rows, _) in enumerate(U):
        tot = None
        for t, q, qt in rows:
            d = H13.danh_gia(q, qt, G)
            k = H13.khoa(d, o)
            if tot is None or k > tot[0]:
                tot = (k, t, d)
            if best is None or k > best[0]:
                best = (k, ten, hp, t, d, q, qt, o)
        L.append(H13.dong(ten, hp, round(tot[1], 4), tot[2]))
    _, ten, hp, t, d, q, qt, o = best
    ok = H13.qua_cong(d)
    L += ["", f"**Chọn: {ten} (C {hp}), ngưỡng {t:.4f}** · khả thi {H13.kha_thi(d)} · **cổng dev: {'QUA' if ok else 'TRƯỢT'}**", ""]
    L += H13.chi_tiet(ten, q, qt, G, d)
    if ok:
        L += H13.cb_dong("S2", t, U[o][3], q, qt, G)
    open(p_out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"dt": dt, "chon": chon}[sys.argv[1]]()
