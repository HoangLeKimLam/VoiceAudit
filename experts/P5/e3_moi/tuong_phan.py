# -*- coding: utf-8 -*-
"""P5 · 07/12: diem TUONG PHAN cho dau giong may MOT DOAN = logit(diem lam muot) - lam * NEN cua chinh tep (phan vi qq cua logit).
Ly do (phan_tich tren OOF 07/12): tep that bi bao nham o FA 0,25 % thuong co diem cao DAN DEU (nen 0,1-0,3, dinh 0,7-0,9), con doan may chen
vao tep that thi cao CUC BO tren nen ~0 nhung dinh chi 0,3-0,5 (duoi nguong 0,55) -> xep theo do NHO LEN SO VOI NEN CUA TEP tach tot hon.
Tru nen trong mien xac suat khong co tac dung; phai tru trong mien logit. Chi dung cho kenh DOAN (ttsr); dau CA TEP (heads) giu diem goc
(tep may ca tep co nen cao -> tuong phan ~0 -> khong ra dong doan, dong ca tep do dau ca tep lo).
SAN TUYET DOI ta: khung co diem lam muot < ta -> 0. Ly do: tren nen sach, doan nho len ma dinh qua thap thuong la sua KHONG phai may
(ghep giong that, nhieu cuc bo) - natvi 8a tut 0,95 -> 0,80 khi khong co san (07/12).
Tra diem trong [0, 1] (chia cho khoang logit toi da) de thuoc (fusion.decode_regions) cat nguong nhu cu.
Chon tham so: experts/P5/phan_tich/chon_tuong_phan.py (chi tren bo P5)."""
from __future__ import annotations

import numpy as np

EPS, QQ, LAM, TA = 1e-3, 0.25, 1.0, 0.0          # mac dinh; chon tren bo P5 (experts/P5/phan_tich/chon_tuong_phan.py)


def logit(q, eps=EPS):
    q = np.clip(np.asarray(q, np.float64), eps, 1 - eps)
    return np.log(q / (1 - q))


def tuong_phan(q, eps=EPS, qq=QQ, lam=LAM, ta=TA):
    """q: (T,) diem da lam muot trong [0, 1] -> (T,) diem tuong phan trong [0, 1]."""
    q = np.asarray(q, np.float64)
    if len(q) == 0:
        return np.zeros(0, np.float32)
    z = logit(q, eps); c = z - lam * np.quantile(z, qq) - (1 - lam) * logit(eps, eps)
    c = np.clip(c / (2 * logit(1 - eps, eps)), 0.0, 1.0)
    if ta > 0:
        c = np.where(q >= ta, c, 0.0)
    return c.astype(np.float32)


def tu_chuoi(s: str):
    """'eps,qq,lam[,ta]' -> ham bien doi; '' / '1' -> mac dinh."""
    if s in ("", "1"):
        return tuong_phan
    p = [float(x) for x in s.split(",")]
    return lambda x: tuong_phan(x, *p)
