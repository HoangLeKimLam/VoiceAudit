"""M1/M2 (đề xuất 27/11 #4; NHAT_KY 2.44): mất tín hiệu ở tệp NÉN. Thiết kế trên T1.x CỦA P1 (k1axes/p1_v1), chọn trên chấm chung.
Tham số đặt trước (không dò): khung 5 ms · trong ≤ −60 dBFS dài > 0,1 s · mép đầu: trong 40 ms trước, có khung rơi ≥ 18 dB so khung liền trước
và khung trước ≥ −45 dBFS (mốc đầu = khung rơi) · mép cuối: trong ≤ 15 ms sau chuỗi thấp có khung ≥ −45 dBFS (mốc cuối = hết chuỗi thấp).
Điều kiện lời nói hai bên như k1.dropouts (mặt nạ sp) và cách đầu / cuối > 0,3 s.

  .venv/Scripts/python.exe experts/P1/coverage/thu_matth.py p1set      (đo trên T1.x của P1: ca dương mất tín hiệu nén + ca âm tệp nén)
  .venv/Scripts/python.exe experts/P1/coverage/thu_matth.py selftest
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SR, H = 16000, 80                                   # khung 5 ms
TRONG, NEN_LOI, ROI, TRUOC, SAU = -60.0, -45.0, 18.0, 8, 3     # 8 khung = 40 ms · 3 khung = 15 ms


def muc(y: np.ndarray) -> np.ndarray:
    k = len(y) // H
    return 10 * np.log10(np.mean(np.asarray(y[:k * H], np.float64).reshape(k, H) ** 2, 1) + 1e-14)


def chay(y: np.ndarray, sp=None, win: float = 0.03) -> list:
    L = muc(y)
    lo = L <= TRONG
    d = np.diff(np.r_[0, lo.astype(np.int8), 0])
    out = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if (b - a) * H < 0.1 * SR:
            continue
        roi = [f for f in range(max(1, a - TRUOC), a + 1) if L[f - 1] >= NEN_LOI and L[f - 1] - L[f] >= ROI]
        if not roi or not any(L[b:b + SAU] >= NEN_LOI):
            continue
        s, e = roi[0] * H, b * H
        if not (0.3 * SR < s and e < len(y) - 0.3 * SR):
            continue
        if sp is not None:
            fn = int(win * SR)
            if not (np.asarray(sp)[:s // fn].any() and np.asarray(sp)[e // fn + 1:].any()):
                continue
        out.append((round(s / SR, 2), round(e / SR, 2)))
    return out


def chay2(y: np.ndarray, sp=None, win: float = 0.03) -> list:
    """Bản 2 (sửa trên bộ THIẾT KẾ sau khi xem bản 1 sót: lời nhỏ −45…−60 dBFS; opus ngân giảm dần trong đoạn mất). Mốc so với mức lời
    NGAY TRƯỚC, không dùng ngưỡng tuyệt đối: ref = phân vị 90 của L trong 0,5 s trước; rơi: L[f−1] ≥ ref − 10 và L[f−1] − min(L[f], L[f+1]) ≥ 15;
    trong: mọi khung [f+2, g−2) ≤ L[f−1] − 15, dài ≥ 0,1 s; cuối: g = khung đầu tiên (từ f+20) có L ≥ L[f−1] − 15 và L[g] − L[g−2] ≥ 15."""
    L = muc(y)
    n, out, f = len(L), [], 101
    while f < n - 22:
        p = L[f - 1]
        ref = np.percentile(L[f - 101:f - 1], 90)
        if not (p >= ref - 10 and p - min(L[f], L[f + 1]) >= 15):
            f += 1
            continue
        top = p - 15
        g = f + 2
        while g < n and L[g] < top:
            g += 1
        if g - f < 20 or g >= n or L[g] - L[g - 2] < 15:
            f += 1
            continue
        s, e = f * H, g * H
        ok = 0.3 * SR < s and e < len(y) - 0.3 * SR
        if ok and sp is not None:
            fn = int(win * SR)
            ok = np.asarray(sp)[:s // fn].any() and np.asarray(sp)[e // fn + 1:].any()
        if ok:
            out.append((round(s / SR, 2), round(e / SR, 2)))
        f = g + 1
    return out


def p1set() -> None:
    sys.path.insert(0, ROOT)
    from vaudit import k1
    rows = json.load(open(os.path.join(ROOT, ".tmp_v6", "results", "k1_axes_p1_v1_c4.json"), encoding="utf-8"))
    d = os.path.join(ROOT, "data_labels", "v6", "k1axes", "p1_v1")
    nen = (".mp3", ".m4a", ".ogg", ".opus", ".aac", ".amr", ".wma")
    pos = [r for r in rows if r["ca"].startswith("tinhieu.matTH") and r["file"].endswith(nen)]
    neg = [r for r in rows if not r["ca"].startswith("tinhieu.matTH") and r["file"].endswith(nen)
           and "có đoạn mất tín hiệu" in r["exp"]["must_not"]]
    tp = {}
    lech = []
    for r in pos:
        t0, t1, tol = r["exp"]["drop"]
        ru = FN(k1.decode(os.path.join(d, r["file"]), 1)[:, 0])
        ok = [x for x in ru if abs(x[0] - t0) <= tol and abs(x[1] - t1) <= tol]
        tp.setdefault(r["ca"], []).append(bool(ok) and len(ru) == 1)
        if ru:
            lech.append((round(ru[0][0] - t0, 3), round(ru[0][1] - t1, 3)))
    fp = {}
    for r in neg:
        y = k1.decode(os.path.join(d, r["file"]), 1)
        if y is not None:                              # ca định dạng hỏng cố ý: không giải mã được, bỏ qua
            fp.setdefault(r["ca"].split(".")[0], []).append(bool(FN(y[:, 0])))
    print("ca dương (đúng 1 đoạn, hai mốc trong dung sai):", {k: f"{sum(v)}/{len(v)}" for k, v in tp.items()})
    print("lệch mốc (đầu, cuối) — trung vị:", np.median(np.array(lech), 0).round(3).tolist() if lech else None)
    print("ca âm có báo (cảnh báo thừa):", {k: f"{sum(v)}/{len(v)}" for k, v in fp.items()})
    print("K1 hiện tại trên cùng ca dương (đúng):", {ca: f"{sum(1 for r in pos if r['ca'] == ca and r['ok'])}/{sum(1 for r in pos if r['ca'] == ca)}"
                                                    for ca in sorted({r['ca'] for r in pos})})


def selftest() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(8 * SR) / SR
    y = 0.1 * np.sin(2 * np.pi * 200 * t) * (1 + 0.3 * rng.standard_normal(len(t)))
    g = y.copy()
    a, b = int(3.0 * SR), int(3.3 * SR)
    g[a:b] = 1e-5 * rng.standard_normal(b - a) * np.exp(-np.arange(b - a) / 400)       # rơi đột ngột + đuôi ngân nhỏ
    r = chay(g)
    assert len(r) == 1 and abs(r[0][0] - 3.0) <= 0.01 and abs(r[0][1] - 3.3) <= 0.01, r
    f = y.copy()
    f[a:b] = y[a:b] * np.exp(-np.arange(b - a) / (0.06 * SR))                         # suy giảm dần (quãng nghỉ tự nhiên)
    assert chay(f) == [], chay(f)
    print("thu_matth selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    FN = globals()[sys.argv[2] if len(sys.argv) > 2 else "chay"]
    {"p1set": p1set, "selftest": selftest}[sys.argv[1]]()
