# -*- coding: utf-8 -*-
"""h03 tham do: dac trung duoi vang / nhat quan decay tai mot diem t (giay). Ham thuan tren x 16 kHz."""
import numpy as np
from scipy.signal import stft

SR, HOP, WIN = 16000, 80, 256          # 5 ms hop, 16 ms cua so
BANDS = [(125, 500), (500, 1500), (1500, 4000), (4000, 7900)]
NAMES = ["jump", "dip_loc", "dip_floor", "lvl_above_floor", "fast_drop", "shape_jump", "decay_after_up", "slopeL", "slopeR"]


def env(x):
    f, t, Z = stft(x, SR, nperseg=WIN, noverlap=WIN - HOP, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    E = np.stack([10 * np.log10(P[(f >= a) & (f < b)].mean(0) + 1e-12) for a, b in BANDS])   # (4, K)
    bb = 10 * np.log10(P[(f >= 125)].mean(0) + 1e-12)
    tc = (np.arange(E.shape[1]) * HOP + WIN / 2) / SR          # tam khung (s)
    return E, bb, tc


def file_stats(E, bb):
    fl = np.percentile(E, 5, axis=1)
    flb = np.percentile(bb, 5)
    pk = np.percentile(bb, 95)
    d = np.diff(bb)
    return dict(fl=fl, flb=flb, pk=pk, d=d)


def _line(y):
    n = len(y); xx = np.arange(n) - (n - 1) / 2
    s = (xx * (y - y.mean())).sum() / (xx ** 2).sum()
    return y.mean(), s, (n - 1) / 2


def point_feats(E, bb, tc, st, t):
    K = E.shape[1]
    k0 = int(np.clip(np.searchsorted(tc, t), 13, K - 14))
    # 1 jump: hai duong thang trai [k0-12,k0-2], phai [k0+2,k0+12], ngoai suy toi k0 -> |hieu| max theo dai
    J = []
    for b in range(E.shape[0]):
        mL, sL, hL = _line(E[b, k0 - 12:k0 - 1]); mR, sR, hR = _line(E[b, k0 + 2:k0 + 13])
        J.append((mR - sR * (hR + 2)) - (mL + sL * (hL + 1)))
    J = np.array(J)
    jump = float(np.max(np.abs(J)))
    # 2 dip cuc bo: min bb +-10 ms so voi median hai ben 20-60 ms
    m0 = bb[k0 - 2:k0 + 3].min()
    side = min(np.median(bb[k0 - 12:k0 - 4]), np.median(bb[k0 + 4:k0 + 12]))
    dip_loc = float(m0 - side)
    dip_floor = float(m0 - st["flb"])                 # am = khoet duoi san ca tep
    lvl = float(np.median(bb[k0 - 2:k0 + 3]) - st["flb"])   # muc diem cat tren san (che do duoi vang)
    # 5 toc do tut nhanh nhat +-15 ms / phan vi 1 % ca tep (bo +-50 ms)
    d = st["d"]
    near = d[max(0, k0 - 3):k0 + 3].min()
    mask = np.ones(len(d), bool); mask[max(0, k0 - 10):k0 + 10] = False
    ref = np.percentile(d[mask], 1) if mask.sum() > 50 else -10.0
    fast = float(near / (ref - 1e-6))                 # > 1: tut nhanh hon moi cho khac trong tep
    # 6 doi mau pho vung nang luong thap: profile dai tru trung binh
    pl = E[:, k0 - 6:k0 - 1].mean(1); pr = E[:, k0 + 2:k0 + 7].mean(1)
    shape = float(np.linalg.norm((pl - pl.mean()) - (pr - pr.mean())))
    # 7 tang roi giam (duoi khong nguon): buoc len o k0 roi doc am ben phai
    _, sR, _ = _line(bb[k0 + 1:k0 + 9]); _, sL, _ = _line(bb[k0 - 8:k0])
    up = bb[k0 + 1:k0 + 4].mean() - bb[k0 - 3:k0].mean()
    dau = float(up * (sR < 0))
    return [jump, dip_loc, dip_floor, lvl, fast, shape, dau, float(sL / 0.005), float(sR / 0.005)]


def gaps(bb, tc, min_len=8):
    """khoang lang tren bb: duoi floor + 0,3 (p95 - floor), dai >= 40 ms -> list (t0, t1, t_min)."""
    fl, pk = np.percentile(bb, 5), np.percentile(bb, 95)
    thr = fl + 0.3 * (pk - fl)
    low = bb < thr
    out, k = [], 0
    while k < len(low):
        if low[k]:
            j = k
            while j < len(low) and low[j]:
                j += 1
            if j - k >= min_len:
                kk = k + int(np.argmin(bb[k:j]))
                out.append((tc[k], tc[j - 1], tc[kk]))
            k = j
        else:
            k += 1
    return out
