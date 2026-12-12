# -*- coding: utf-8 -*-
"""P5 · 07/12: DIEM NO VUNG - dua cach giai ma "hai nguong" vao chinh kenh diem de thuoc (cat MOT nguong, dong 0,4-8 s) cho ra mep rong hon.
Ly do: thuoc cat dong = khung lien tuc co diem lam muot 25 khung (0,5 s) >= nguong. Trung binh 0,5 s lam mep doan tut dan -> dong bi co vao
~0,2-0,3 s moi mep (va gay doi o cho lom), doan dai (1,8-4,5 s) chi 43-54 % dung mep +-0,5 s tren bo P5 (p5_may_dai), natvi 48 %.
Cach lam (don dieu theo nguong, KHONG doi diem cao nhat cua tep -> nguong FA cua thuoc giu nguyen):
  q = TB truot 25 khung (nhu cu) · r = TB truot k2 khung (ngan, mep sac hon)
  voi moi vung lien tuc C co r >= L (muc thap co dinh): moi khung trong C nhan diem = max(q) trong C
  s' = max(q, diem vung)   ->  {s' >= nguong} = {q >= nguong} hop voi moi vung C co dinh >= nguong  (= giai ma hai nguong o MOI nguong)
Chon k2, L tren bo P5 (phan_tich/no_vung_thu.py), natvi chi bao cao."""
import numpy as np


def mav(p, k):
    return np.convolve(p, np.ones(k) / k, mode="same") if k > 1 and len(p) >= k else p


def no_vung(p, k2: int = 5, L: float = 0.3, q=None, n_min: int = 0) -> np.ndarray:
    """p (T,) diem tho; tra s' (T,) float32. q = diem lam muot 25 khung co san (neu da tinh).
    n_min = 0: vung nhan diem DINH cua q (dinh ngan < 0,4 s cung thanh dong -> them dong moi, ca dong bao nham).
    n_min = 20: vung nhan muc cao nhat ma q con giu duoc LIEN TUC n_min khung (= dung dieu kien 'dong >= 0,4 s' cua thuoc) -> KHONG sinh dong moi,
    chi noi mep cua dong da co."""
    p = np.asarray(p, np.float32); q = mav(p, 25) if q is None else np.asarray(q, np.float32); r = mav(p, k2)
    out = q.astype(np.float32).copy()
    if n_min > 1:
        if len(q) < n_min:
            return out
        from numpy.lib.stride_tricks import sliding_window_view
        w = sliding_window_view(q, n_min).min(1)                 # w[j] = min q[j : j + n_min]
        lv = np.zeros(len(q), np.float32)                         # lv[t] = muc cao nhat cua mot cua so n_min khung CHUA khung t
        for d in range(n_min):
            lv[d:d + len(w)] = np.maximum(lv[d:d + len(w)], w)
    else:
        lv = q
    e = np.diff(np.r_[0, (r >= L).astype(np.int8), 0])
    for a, b in zip(np.where(e == 1)[0], np.where(e == -1)[0]):
        m = lv[a:b].max()
        if m > L:                                                 # vung khong co dinh nao vuot muc thap -> de nguyen
            out[a:b] = np.maximum(out[a:b], m)
    return out
