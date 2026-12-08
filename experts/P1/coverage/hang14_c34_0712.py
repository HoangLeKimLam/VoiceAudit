# -*- coding: utf-8 -*-
"""Hàng 14, lượt dev thứ hai: C3 (đo vật lý, không học) và C4 (EfficientAT + thống kê năng lượng). Huấn duyệt 07/12; NHAT_KY_P1 2.151.

LUẬT CHỐT TRƯỚC (viết trước khi có số; dữ liệu, chia fold, ca biên, cổng khả thi giống hệt hang14_0712.py):
  * Tín hiệu lọc A (do_tram.LOC['a']); khung 30 ms (vaudit.k1.frame_db); bỏ khung số 0 (≤ −100 dB); VAD = vaudit.k1.speech_mask
    (VAD năng lượng của K1, không dùng mặt nạ ASR).
  * C3 (không học), ước nền% = 100 · min(1, P_nen · số khung / tổng công suất khung), P_nen theo 3 cách (siêu tham số):
      'nghi' = công suất trung bình khung không lời (cần ≥ 17 khung ≈ 0,5 s, thiếu thì dùng 'p10'); 'p10' / 'p20' = phân vị 10 / 20 % công suất khung.
    Ngưỡng t ∈ {5 … 20 bước 1} %.
  * C4 = [960 EfficientAT trung bình] + [phân vị khung dB 5/10/25/50/75/90 trừ p95] + [logit 3 ước C3] + [tỉ lệ khung không lời];
    chuẩn hoá theo train; LogisticRegression (C ∈ {0,01; 0,1; 1}, nhãn p > 11, ngưỡng 0,05 … 0,95) và Ridge trên logit nền
    (α ∈ {1; 10; 100}, ngưỡng 5 … 20 %), như C1 / C2.
  * Khả thi: chặn oan v4 fold 2 (p < 9) ≤ 2 % VÀ chặn oan tệp thật dev ≤ 2 % mỗi ngôn ngữ (cách đếm nhóm; HTDemucs không dùng được, 2.150).
    Chọn: bắt fold 2 (p > 11) cao nhất; hoà → tổng chặn oan thấp hơn → C3 trước C4 → siêu tham số nhỏ hơn → t lớn hơn.
    C3 không học nhưng vẫn chọn trên fold 2 (fold 0–1 chỉ báo). Không khả thi → dừng, không nới. p1_nen_v1 chỉ mở khi Huấn duyệt.
Lệnh: dt (thống kê năng lượng → OUT/nl_{v4,that}.npz) · chon.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hang14_0712 as H  # noqa: E402
import hang14_chon_0712 as HC  # noqa: E402

CACH = ("nghi", "p10", "p20")


def nang_luong(y: np.ndarray) -> tuple:
    """(3 ước nền% C3, 6 phân vị dB tương đối, tỉ lệ khung không lời) của tín hiệu 16 kHz."""
    from do_tram import LOC
    from vaudit.k1 import frame_db, speech_mask
    db = frame_db(LOC["a"](np.asarray(y, np.float64)))
    ok = db > -100.0
    if ok.sum() < 10:
        return np.full(3, 100.0), np.zeros(6), 1.0
    sp, _ = speech_mask(db)
    p = 10 ** (db[ok] / 10)
    nghi = ~sp[ok]
    tong = p.sum()
    pn = {"p10": np.percentile(p, 10), "p20": np.percentile(p, 20)}
    pn["nghi"] = p[nghi].mean() if nghi.sum() >= 17 else pn["p10"]
    est = np.array([100 * min(1.0, pn[c] * len(p) / tong) for c in CACH])
    q = np.percentile(db[ok], [5, 10, 25, 50, 75, 90]) - np.percentile(db[ok], 95)
    return est, q, float(nghi.mean())


def dt() -> None:
    v4, th = H.du_lieu()
    for ten, L in (("v4", v4), ("that", th)):
        p = os.path.join(H.OUT, f"nl_{ten}.npz")
        if os.path.exists(p):
            print("đã có", p)
            continue
        E, Q, R = [], [], []
        for r in L:
            y, sr = sf.read(r["tep"], dtype="float32", always_2d=True)
            assert sr == 16000, (r["tep"], sr)
            e, q, f = nang_luong(y.mean(1))
            E.append(e)
            Q.append(q)
            R.append(f)
        np.savez(p, tep=np.array([r["tep"] for r in L]), est=np.array(E), q=np.array(Q), nghi=np.array(R))
        print(ten, len(L))


def _logit(e: np.ndarray) -> np.ndarray:
    q = np.clip(e / 100, 0.005, 0.995)
    return np.log(q / (1 - q))


def nap() -> tuple:
    v4, X, th, Xt = HC.nap()
    A, B = (np.load(os.path.join(H.OUT, f"nl_{t}.npz")) for t in ("v4", "that"))
    ia, ib = {t: i for i, t in enumerate(A["tep"])}, {t: i for i, t in enumerate(B["tep"])}
    ja, jb = [ia[r["tep"]] for r in v4], [ib[r["tep"]] for r in th]
    nl = lambda D, j: np.hstack([D["q"][j], _logit(D["est"][j]), D["nghi"][j][:, None]])      # noqa: E731
    return v4, X, A["est"][ja], nl(A, ja), th, Xt, B["est"][jb], nl(B, jb)


def chon() -> None:
    from sklearn.linear_model import LogisticRegression, Ridge
    v4, X, E, NL, th, Xt, Et, NLt = nap()
    p, k = np.array([r["p"] for r in v4]), np.array([r["fold"] for r in v4])
    tr, se = k <= 1, k == 2
    v4se = [r for r, s in zip(v4, se) if s]
    W, Wt = np.hstack([X, NL]), np.hstack([Xt, NLt])
    mu, sd = W[tr].mean(0), W[tr].std(0) + 1e-6
    Z, Zt = (W - mu) / sd, (Wt - mu) / sd
    ung = [("C3", i, E[se, i], Et[:, i], list(range(5, 21)), None) for i in range(3)]
    for C in (0.01, 0.1, 1):
        m = LogisticRegression(C=C, max_iter=5000).fit(Z[tr], p[tr] > 11)
        ung.append(("C4lr", C, m.predict_proba(Z[se])[:, 1], m.predict_proba(Zt)[:, 1], [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)], m))
    for a in (1, 10, 100):
        m = Ridge(alpha=a).fit(Z[tr], _logit(p[tr]))
        pct = lambda Q: 100 / (1 + np.exp(-m.predict(Q)))                 # noqa: E731
        ung.append(("C4rd", a, pct(Z[se]), pct(Zt), list(range(5, 21)), m))
    L = ["# Hàng 14 · lượt 2 (C3 đo vật lý, C4 ghép) · v4 fold 2 + tệp thật dev 657", "",
         "| ứng viên | siêu tham số | t | bắt (p > 11) | chặn oan v4 (p < 9) | oan thật vi | oan thật en | khả thi |", "|---|---|---|---|---|---|---|---|"]
    best = None
    for ten, hp, s_se, s_t, grid, m in ung:
        tot = None
        for t in grid:
            d = HC.danh_gia(s_se, s_t, t, v4se, th, {})
            kt = HC.kha_thi(d)
            khoa = (kt, d["bat"][0], -(d["oan_v4"][0] + d["oan_vi"][0] + d["oan_en"][0]), ten == "C3", -hp, t)
            if tot is None or khoa > tot[0]:
                tot = (khoa, t, d, kt)
            if kt and (best is None or khoa > best[0]):
                best = (khoa, ten, hp, t, d)
        _, t, d, kt = tot
        hp_s = CACH[hp] if ten == "C3" else hp
        L.append(f"| {ten} | {hp_s} | {t} | {H._wilson(*d['bat'])} | {H._wilson(*d['oan_v4'])} | {H._wilson(*d['oan_vi'])} | "
                 f"{H._wilson(*d['oan_en'])} | {'có' if kt else 'không'} |")
    if best is None:
        L += ["", "**Không ứng viên nào khả thi → DỪNG theo luật, không nới.**"]
    else:
        _, ten, hp, t, d = best
        L += ["", f"**Chọn: {ten} ({CACH[hp] if ten == 'C3' else hp}), t = {t}** · bắt {H._wilson(*d['bat'])} · chặn oan v4 {H._wilson(*d['oan_v4'])} · "
                  f"thật vi {H._wilson(*d['oan_vi'])} · en {H._wilson(*d['oan_en'])}"]
    open(os.path.join(H.OUT, "CHON_HANG14_C34.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"dt": dt, "chon": chon}[sys.argv[1]]()
