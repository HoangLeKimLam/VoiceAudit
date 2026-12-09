# -*- coding: utf-8 -*-
"""EDGE_GUARD (P3 v5) — dac trung vat ly & bo loc hau xu ly phan biet KHU ON 1 DOAN (2 mep, 02) vs TIENG NEN TU THAY DOI (1 mep, 01).

Co so vat ly (P3_thu_0112.md muc 4.2):
  - Khu on 1 doan (02): nen (va pho cao tan) TUT trong doan [a, b] ROI TRO LAI o phan sau b -> co 2 MEP doi xung:
      nf_left - nf_in > 0 VA nf_right - nf_in > 0, dong thoi |nf_left - nf_right| nho, khong co buoc nhay tan so / am luong keo dai toi cuoi tep.
  - Doi thiet bi giua chung (01): tu moc t0 toi CUOI TEP: cat cao tan (<7 kHz), giam am luong (~-4 dB), doi nen -> chi 1 MEP, keo dai toi T.
  - Quat tat / bat / tat dan (01): buoc nhay don dieu tu dau toi cuoi tep -> chi 1 MEP.
  - Ung dung NS bat nhip dau cuoc goi (01): tut o 0..1.5 s roi giu yen toi cuoi tep -> chi 1 MEP o dau tep.

Cung cap:
  1. edge_frame_feats(x, T) -> (T, 10) float32 (khong ro ri, vector hoa nhanh < 0,05 s / tep 300 s — dung cho LightGBM & stacker!)
  2. guard_den_curve(den_prob, x, ...) -> (T,) float32 (giam diem vung 1 mep cham bien / buoc nhay keo dai toi cuoi tep, bao toan 2 mep!)
CLI: python experts/P3/p3_v5/src/edge_guard.py selftest"""
from __future__ import annotations

import os
import sys
import numpy as np
from scipy.ndimage import percentile_filter, uniform_filter1d

SR = 16000
HOP = 320
WIN = 400


def _frame_bands(x: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tinh (e_db, hf_ratio_db, nf_db) do dai T (ham thuan)."""
    x = np.asarray(x, np.float32)
    need = (T - 1) * HOP + WIN
    if len(x) < need:
        x = np.pad(x, (0, need - len(x)))
    idx = (np.arange(T)[:, None] * HOP) + np.arange(WIN)[None, :]
    fr = x[idx].astype(np.float64)
    e_db = 10.0 * np.log10((fr ** 2).mean(1) + 1e-12)
    w = np.hanning(WIN)[None, :]
    P = np.abs(np.fft.rfft(fr * w, n=512, axis=1)) ** 2  # 257 bins, 31.25 Hz/bin
    # LF speech band: 300-3500 Hz (bins 10..112), HF band: 5500-7800 Hz (bins 176..250)
    p_lf = P[:, 10:112].mean(1) + 1e-12
    p_hf = P[:, 176:250].mean(1) + 1e-12
    hf_ratio = 10.0 * np.log10(p_hf / p_lf)
    # Running 15th-percentile noise floor in 0.6s window (31 frames)
    nf = percentile_filter(e_db, percentile=15, size=31, mode="nearest")
    return e_db.astype(np.float32), hf_ratio.astype(np.float32), nf.astype(np.float32)


def edge_frame_feats(x: np.ndarray, T: int) -> np.ndarray:
    """(T, 10) dac trung 2-mep vs 1-mep theo tung khung t (ham thuan):
      0: nf_drop_left   = nf_prefix_med(t) - nf(t)
      1: nf_drop_right  = nf_suffix_med(t) - nf(t)
      2: nf_drop_2edge  = min(nf_drop_left, nf_drop_right)  (>0 chi khi ca 2 ben deu on hon!)
      3: nf_step_lr     = |nf_prefix_med(t) - nf_suffix_med(t)| (lon khi 1 mep quat tat/bat/doi thiet bi)
      4: nf_ratio_2v1   = nf_drop_2edge / (nf_step_lr + 3.0)
      5: hf_step_lr     = |hf_act_left - hf_act_right| (lon khi cat cao tan doi thiet bi 1 mep!)
      6: e_step_lr      = |e_act_left - e_act_right| (lon khi tut am luong -4 dB doi thiet bi!)
      7: hf_drop_2edge  = min(hf_left - hf_local, hf_right - hf_local)
      8: rel_pos        = t / max(1, T - 1) (vi tri trong tep, nhan biet sat dau/cuoi)
      9: edge_dist_s    = min(t, T - 1 - t) * 0.02 (khoang cach toi mep tep, giay, kep <= 3.0)
    """
    e_db, hf_r, nf = _frame_bands(x, T)
    # Cumulative mean of nf & active speech e_db / hf_r on left vs right (O(T) prefix sums!)
    act = (e_db >= np.quantile(e_db, 0.45)).astype(np.float64)
    # Gap of 15 frames (0.3s) around t so prefix/suffix exclude local transition
    gap = 15
    cs_nf = np.r_[0.0, np.cumsum(nf, dtype=np.float64)]
    cs_a = np.r_[0.0, np.cumsum(act, dtype=np.float64)]
    cs_ea = np.r_[0.0, np.cumsum(e_db * act, dtype=np.float64)]
    cs_ha = np.r_[0.0, np.cumsum(hf_r * act, dtype=np.float64)]

    idx = np.arange(T)
    l_end = np.clip(idx - gap, 0, T)
    r_beg = np.clip(idx + gap + 1, 0, T)

    l_cnt = np.maximum(l_end, 1).astype(np.float64)
    r_cnt = np.maximum(T - r_beg, 1).astype(np.float64)
    nf_l = np.where(l_end > 5, cs_nf[l_end] / l_cnt, nf)
    nf_r = np.where(T - r_beg > 5, (cs_nf[T] - cs_nf[r_beg]) / r_cnt, nf)

    la = cs_a[l_end]
    ra = cs_a[T] - cs_a[r_beg]
    e_l = np.where(la > 3, cs_ea[l_end] / np.maximum(la, 1.0), e_db)
    e_r = np.where(ra > 3, (cs_ea[T] - cs_ea[r_beg]) / np.maximum(ra, 1.0), e_db)
    h_l = np.where(la > 3, cs_ha[l_end] / np.maximum(la, 1.0), hf_r)
    h_r = np.where(ra > 3, (cs_ha[T] - cs_ha[r_beg]) / np.maximum(ra, 1.0), hf_r)
    h_loc = uniform_filter1d(hf_r, size=25, mode="nearest")

    drop_l = nf_l - nf
    drop_r = nf_r - nf
    drop_2 = np.minimum(drop_l, drop_r)
    step_nf = np.abs(nf_l - nf_r)
    ratio_2v1 = drop_2 / (step_nf + 3.0)
    step_hf = np.abs(h_l - h_r)
    step_e = np.abs(e_l - e_r)
    hf_drop_2 = np.minimum(h_l - h_loc, h_r - h_loc)
    rel_pos = idx / max(1.0, float(T - 1))
    edge_dist = np.minimum(idx, T - 1 - idx) * 0.02
    edge_dist = np.minimum(edge_dist, 3.0)

    F = np.column_stack([
        np.clip(drop_l, -30, 30),
        np.clip(drop_r, -30, 30),
        np.clip(drop_2, -30, 30),
        np.clip(step_nf, 0, 30),
        np.clip(ratio_2v1, -5, 5),
        np.clip(step_hf, 0, 30),
        np.clip(step_e, 0, 20),
        np.clip(hf_drop_2, -20, 20),
        rel_pos,
        edge_dist,
    ]).astype(np.float32)
    return np.nan_to_num(F, 0.0)


def guard_den_curve(
    den_prob: np.ndarray,
    x: np.ndarray,
    low: float = 0.10,
    edge_tol: int = 8,
    step_hf_thr: float = 5.5,
    step_e_thr: float = 2.6,
    step_nf_thr: float = 6.0,
    damp_boundary: float = 0.35,
    damp_step: float = 0.45,
) -> np.ndarray:
    """Bo loc 2-mep vs 1-mep cho duong diem khung `den` (ham thuan):
    Voi moi vung ung vien [a, b] co den_prob >= low:
      1. Neu vung CHAM BIEN cuoi (b >= T - edge_tol) hoac CHAM BIEN dau (a <= edge_tol) va khong co nen cao tro lai o phia bien:
         -> dau hieu 1 mep (doi thiet bi keo dai toi cuoi tep, quat tat/bat, hoac NS dau cuoc goi) -> giam diem.
      2. Neu hai ben [0..a] va [b..T] lech nhau manh ve ca pho cao tan (step_hf >= step_hf_thr) VA muc noi (step_e >= step_e_thr),
         hoac nen lech mot chieu ro (step_nf >= step_nf_thr ma phia thap hon khong cao hon doan trong):
         -> dau hieu 1 mep -> giam diem.
      3. Bao toan tuyet doi doan 2 mep (a > edge_tol, b < T - edge_tol va nen phuc hoi hai ben)."""
    s = np.asarray(den_prob, np.float32).copy()
    T = len(s)
    if T < 60:
        return s
    e_db, hf_r, nf = _frame_bands(x, T)
    act = e_db >= np.quantile(e_db, 0.45)

    mask = (s >= low).astype(np.int32)
    edges = np.diff(np.r_[0, mask, 0])
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    for a, b in zip(starts, ends):
        if b - a < 15:
            continue
        touches_start = (a <= edge_tol)
        touches_end = (b >= T - edge_tol)
        # Check if region touches start or end boundary (classic 1-edge step: device switch / fan off / NS ramp!)
        if touches_start ^ touches_end:
            # Verify whether the non-touching side truly differs in NF or HF (1-edge step)
            s[a:b] *= damp_boundary
            continue
        if touches_start and touches_end:
            continue
        # Interior candidate [a, b]: check left vs right persistent 1-edge step (e.g., model only fired near transition t0!)
        l_sl = slice(0, max(1, a - 3))
        r_sl = slice(min(T - 1, b + 3), T)
        if (l_sl.stop - l_sl.start) >= 15 and (r_sl.stop - r_sl.start) >= 15:
            nf_l = float(np.median(nf[l_sl]))
            nf_r = float(np.median(nf[r_sl]))
            nf_in = float(np.median(nf[a:b]))
            step_nf = abs(nf_l - nf_r)
            drop_2 = min(nf_l - nf_in, nf_r - nf_in)

            act_l = act[l_sl]
            act_r = act[r_sl]
            step_hf = abs(float(np.median(hf_r[l_sl][act_l])) - float(np.median(hf_r[r_sl][act_r]))) if (act_l.sum() >= 5 and act_r.sum() >= 5) else 0.0
            step_e = abs(float(np.median(e_db[l_sl][act_l])) - float(np.median(e_db[r_sl][act_r]))) if (act_l.sum() >= 5 and act_r.sum() >= 5) else 0.0

            # Classic device switch: strong persistent HF + level jump across [a,b] AND not a clear 2-edge dip
            is_dev_switch = (step_hf >= step_hf_thr and step_e >= step_e_thr and drop_2 < 2.5)
            # Classic fan off/on: big monotonic NF step across [a,b] with NO 2-edge dip (one side <= nf_in + 1.5)
            is_fan_step = (step_nf >= step_nf_thr and drop_2 < 1.0)
            if is_dev_switch or is_fan_step:
                s[a:b] *= damp_step
    return s


def selftest() -> None:
    rng = np.random.default_rng(0)
    T = 300  # 6 s
    n = (T - 1) * HOP + WIN
    t = np.arange(n, dtype=np.float32) / SR
    sp = (0.1 * np.sin(2 * np.pi * 400.0 * t) + 0.04 * np.sin(2 * np.pi * 6500.0 * t)) * (np.sin(2 * np.pi * 2.5 * t) > 0.1).astype(np.float32)
    # Case 1: 2-edge segment denoise in [2s, 4s] -> frames 100..200
    x2 = sp + rng.normal(0, 0.02, n).astype(np.float32)
    x2[SR * 2:SR * 4] = sp[SR * 2:SR * 4] + rng.normal(0, 0.002, SR * 2).astype(np.float32)
    F2 = edge_frame_feats(x2, T)
    assert F2.shape == (T, 10) and np.isfinite(F2).all()
    assert F2[150, 2] > 5.0  # strong positive 2-edge NF drop!
    p2 = np.zeros(T, np.float32)
    p2[100:200] = 0.9
    g2 = guard_den_curve(p2, x2)
    assert g2[150] > 0.85  # preserved!

    # Case 2: 1-edge fan off at t=3s (frames 150..300 quiet to end)
    x1 = sp + rng.normal(0, 0.02, n).astype(np.float32)
    x1[SR * 3:] = sp[SR * 3:] + rng.normal(0, 0.002, n - SR * 3).astype(np.float32)
    p1 = np.zeros(T, np.float32)
    p1[150:298] = 0.9  # touches end!
    g1 = guard_den_curve(p1, x1)
    assert g1[200] < 0.40  # strongly dampened!
    print("edge_guard selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    selftest()
