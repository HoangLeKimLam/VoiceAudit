# -*- coding: utf-8 -*-
"""Hàng 13 lượt 2: S5 (SNR theo VAD pyannote segmentation 3.0) và S6 (X4 HOẶC S5). Huấn chọn 07/12; NHAT_KY_P1 2.155.

LUẬT CHỐT TRƯỚC (viết trước khi có số). Dữ liệu, thước, đếm, khả thi, khoá chọn, cổng dev và cảnh báo GIỐNG HỆT hang13_0712.py (2.153).
  * S5 (không học): pyannote segmentation 3.0 (onnx sherpa, MIT; phiên `vaudit.k1x._seg()`, 2 luồng như sản phẩm), cửa sổ 10 s
    không chồng, 589 khung / cửa sổ, khung «lời» khi lớp powerset > 0 (như k1x.overlap_share). Gán mỗi mẫu vào khung của nó.
    Tín hiệu lọc A (do_tram.LOC['a']); p = mẫu²; nền ước = trung bình p trên mẫu KHÔNG lời × số mẫu (gồm cả tiếng động rời rạc);
    SNR_seg = 10·log10((Σp − nền) / nền), nền kẹp trong [1e-12; Σp·(1 − 1e-6)].
    Mẫu không lời < 0,5 s → S5 không kết luận (không chặn; SNR_seg = +∞).
    Chặn khi SNR_seg < t, t ∈ {4; 4,5; …; 14} dB.
  * S6: chặn khi điểm X4 > tx HOẶC SNR_seg < ts; tx ∈ lưới quantile như thu_h1b_snr.moc, ts như S5.
  * Chọn giữa S5 < S6 theo khoá của 2.153. Cổng dev, cảnh báo: như 2.153. Không nới. Qua cổng → hỏi Huấn dựng bộ test ồn mới chưa mở.
Lệnh: dt (→ OUT/seg13_{v4,that}.npz) · chon (→ OUT/CHON_HANG13_S5.md, không ghi đè).
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hang13_0712 as H13  # noqa: E402  (BLAS 1 luồng, sys.path)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

KHUNG = 589


def snr_seg(y: np.ndarray) -> tuple:
    """(SNR_seg dB hoặc +∞, tỉ lệ mẫu không lời) của tín hiệu 16 kHz."""
    from do_tram import LOC
    from vaudit import k1x
    sess, W, n = k1x._seg(), 10 * k1x.SR, len(y)
    x = np.pad(y.astype(np.float32), (0, (-n) % W)).reshape(-1, 1, W)
    out = [sess.run(None, {sess.get_inputs()[0].name: x[i:i + 4]})[0] for i in range(0, len(x), 4)]
    assert all(o.shape[1] == KHUNG for o in out), [o.shape for o in out]
    cls = np.concatenate([o.argmax(-1).ravel() for o in out])
    s = np.arange(n)
    loi = cls[(s // W) * KHUNG + (s % W) * KHUNG // W] > 0
    if (~loi).sum() < 0.5 * k1x.SR:
        return np.inf, float((~loi).mean())
    p = LOC["a"](np.asarray(y, np.float64)) ** 2
    tong = p.sum()
    nen = min(max(p[~loi].mean() * n, 1e-12), tong * (1 - 1e-6))
    return float(10 * np.log10((tong - nen) / nen)), float((~loi).mean())


def dt() -> None:
    os.makedirs(H13.OUT, exist_ok=True)
    _, _, _, ev, acc, _, _ = H13.tap()
    for ten, bo, L in (("v4", H13.H.V4, ev), ("that", H13.W.NAT, acc)):
        p = os.path.join(H13.OUT, f"seg13_{ten}.npz")
        if os.path.exists(p):
            print("đã có", p)
            continue
        R = []
        for f in L:
            y, sr = sf.read(os.path.join(H13.W.V6, bo, f), dtype="float32", always_2d=True)
            assert sr == 16000, (f, sr)
            R.append(snr_seg(y.mean(1)))
        np.savez(p, tep=np.array(L), snr=np.array([r[0] for r in R]), khong_loi=np.array([r[1] for r in R]))
        print(ten, len(L), flush=True)


def nap(ten: str, L: list) -> np.ndarray:
    D = np.load(os.path.join(H13.OUT, f"seg13_{ten}.npz"))
    i = {t: k for k, t in enumerate(map(str, D["tep"]))}
    return D["snr"][[i[f] for f in L]]


def ung_vien(p4, s4t, S, St) -> list:
    U = [("S5", "seg", [(t, S < t, St < t) for t in H13.T_DB], (-S, -St))]
    gx = np.unique(np.quantile(p4, np.linspace(0.4, 1.0, 121)))
    U.append(("S6", "seg", [((round(float(tx), 4), t), (p4 > tx) | (S < t), (s4t > tx) | (St < t)) for tx in gx for t in H13.T_DB],
              (-S, -St)))
    return U


def chon() -> None:
    p_out = os.path.join(H13.OUT, "CHON_HANG13_S5.md")
    if os.path.exists(p_out):
        raise SystemExit(f"Đã có {p_out}; không ghi đè")
    da, Vp, tr, ev, acc, share, bh = H13.tap()
    p4, s4t, T4, _ = H13.x4(tr, ev, da, Vp, acc, share)
    if abs(T4 - H13.T4_DO13) > 5e-4:
        raise SystemExit(f"DỪNG: mốc X4 {T4:.4f} ≠ DO13 {H13.T4_DO13}")
    G = H13.chuan_bi(ev, da, share, acc, bh)
    S, St = nap("v4", ev), nap("that", acc)
    loai = sorted(set(G["loai"][G["ro"]["i"]]))
    L = ["# Hàng 13 · lượt 2 (S5 SNR theo VAD pyannote, S6 X4 HOẶC S5) · v4 dev OOF + tệp thật dev 656", "",
         f"- BLAS 1 luồng. Mốc X4 T4 = {T4:.4f}. S5 không kết luận (không lời < 0,5 s): v4 {int(np.isinf(S).sum())}/{len(S)}, "
         f"thật {int(np.isinf(St).sum())}/{len(St)}.", "",
         "| ứng viên | siêu tham số | ngưỡng | (a*) | " + " | ".join(loai) + " | bắt rõ gộp | oan P1 vi · en | chặn (nhóm) vi · en | khả thi |",
         "|---|---|---|---|" + "---|" * len(loai) + "---|---|---|---|"]
    U, best = ung_vien(p4, s4t, S, St), None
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
    L += ["", f"**Chọn: {ten}, ngưỡng {t}** · khả thi {H13.kha_thi(d)} · **cổng dev: {'QUA' if ok else 'TRƯỢT'}**", ""]
    L += H13.chi_tiet(ten, q, qt, G, d)
    if ok:
        L += H13.cb_dong("S4" if ten == "S6" else "S1", t, U[o][3], q, qt, G)
    open(p_out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"dt": dt, "chon": chon}[sys.argv[1]]()
