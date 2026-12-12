# -*- coding: utf-8 -*-
"""11/12 luong R, R3 (lanes/P4/moi_0612/BAO_R.md): q[o, t] CUNG dinh nghia luoi.ma_tran (cua so sin, fp64) bang DFT chu nhat truot THEO KHUNG, numba.
G_m(s) = sum_{i<2N} x[s+i] e^{j pi m i / N}  ->  G_m(s+1) = e^{-j pi m / N} (G_m(s) + x[s+2N] - x[s]);  X(s, k) = Im(a_k G_{k+1}(s) - b_k G_k(s)),
a_k = c e^{j phi+_k}, b_k = c e^{-j phi-_k} (= P, Q cua luoi_cd khi bo pha theo s). Neo G truc tiep dau moi khuc C mau (khuc doc lap -> song song prange).
Khong dung bo dem dia cua numba (cache=False).
  tu_kiem : q so luoi.ma_tran (fp64 goc) va luoi_cd tren tin hieu gia + 1 tep that"""
from __future__ import annotations

import os
import sys

import numba as nb
import numpy as np

C_KHUC = 1 << 16


def he_so(rate: int, N: int, f0: float = 3000.0, f1: float = 7500.0):
    k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N); k = np.arange(k0, k1)
    g = np.pi * (((N + 1) * (2 * k + 1)) % (8 * N)) / (4 * N); pp, pm = np.pi / (4 * N) + g, np.pi / (4 * N) - g; c = 1.0 / np.sqrt(2 * N)
    a, b = c * np.exp(1j * pp), c * np.exp(-1j * pm); m = np.arange(k0, k1 + 1); r = np.exp(-1j * np.pi * m / N)
    W = np.exp(1j * np.pi / N * np.arange(2 * N))                              # can bac 2N cua don vi: e^{j pi m i / N} = W[(m i) mod 2N]
    return k0, k1, a.real.copy(), a.imag.copy(), b.real.copy(), b.imag.copy(), r.real.copy(), r.imag.copy(), W.real.copy(), W.imag.copy()


@nb.njit(parallel=True, cache=False)
def _dem(x, N, S, k0, K, ar, ai, br, bi, rr, ri, Wr, Wi, th, C):
    cnt = np.empty(S, np.int16); M2 = 2 * N; nk = (S + C - 1) // C
    for kh in nb.prange(nk):
        s0 = kh * C; s1 = min(s0 + C, S)
        Gr = np.zeros(K + 1); Gi = np.zeros(K + 1)
        for j in range(K + 1):                                                   # neo truc tiep
            m = k0 + j; sr = 0.0; si = 0.0; idx = 0
            for i in range(M2):
                v = x[s0 + i]; sr += v * Wr[idx]; si += v * Wi[idx]; idx += m
                if idx >= M2:
                    idx %= M2
            Gr[j] = sr; Gi[j] = si
        for s in range(s0, s1):
            c = 0
            for j in range(K):                                                   # X_k = Im(a_k G_{k+1}) - Im(b_k G_k)
                X = (Gr[j + 1] * ai[j] + Gi[j + 1] * ar[j]) - (Gr[j] * bi[j] + Gi[j] * br[j])
                c += abs(X) < th
            cnt[s] = c
            d = x[s + M2] - x[s]
            for j in range(K + 1):
                gr = Gr[j] + d; gi = Gi[j]
                Gr[j] = gr * rr[j] - gi * ri[j]; Gi[j] = gr * ri[j] + gi * rr[j]
    return cnt


def ma_tran_nb(x: np.ndarray, rate: int, N: int, f0: float = 3000.0, f1: float = 7500.0, nguong: float = -4.0) -> np.ndarray:
    """= luoi.ma_tran(x, rate, N): q (N, n) float32, C-contiguous."""
    k0, k1, ar, ai, br, bi, rr, ri, Wr, Wi = he_so(rate, N, f0, f1); K = k1 - k0
    n = (len(x) - 3 * N) // N
    if n < 1:
        return np.zeros((N, max(n, 0)), np.float32)
    cnt = _dem(np.ascontiguousarray(x, np.float64), N, N * n, k0, K, ar, ai, br, bi, rr, ri, Wr, Wi, 10.0 ** nguong, C_KHUC)
    return np.ascontiguousarray((cnt / K).astype(np.float32).reshape(n, N).T)


if __name__ == "__main__":
    KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1205/luoi_codec")); sys.path.insert(0, os.path.join(KHO, "experts/P4/n1206/a1f"))
    import time
    import luoi as L
    import luoi_cd as CD
    rng = np.random.default_rng(0)
    for rate, N in ((48000, 576), (44100, 576), (44100, 1024), (48000, 1024)):
        x = rng.standard_normal(N * 40) * 0.05; x[N * 5:N * 9] *= 1e-6; x[N * 20:N * 22] *= 3e-5
        q0 = L.ma_tran(x, rate, N); q1 = ma_tran_nb(x, rate, N)
        print(rate, N, "lech luoi.ma_tran", int((q0 != q1).sum()), "/", q0.size, "q>0", int((q0 > 0).sum()), flush=True)
        assert (q0 == q1).all()
    import soundfile as sf
    x, _ = sf.read(os.path.join(KHO, "data/scrape/cao_dd_vi/wav/yt_Ndzg_k4nRVQ_l00.wav"), dtype="float64"); x = x[: 16000 * int(os.environ.get("GIAY", 30))]
    for rate, N in ((48000, 576), (44100, 1024)):
        xu = L.len_tan(x, rate); t0 = time.process_time(); q1 = ma_tran_nb(xu, rate, N); t1 = time.process_time(); q2 = CD.ma_tran_cd(xu, rate, N); t2 = time.process_time()
        z1, z2 = L.z_cat(q1)["z"], L.z_cat(np.ascontiguousarray(q2))["z"]
        print(rate, N, f"nb CPU {t1 - t0:.2f} s, cd {t2 - t1:.2f} s / {len(x) / 16000:.0f} s am; o q lech {int((q1 != q2).sum())} / {q1.size}; max|dz| {float(np.abs(z1 - z2).max()):.2e}", flush=True)
    print("tu_kiem OK")


# ---------------------------------------------------------------- KBD (LEN7V / LEN2): khong co dang cong don ngan => tuong quan qua FFT (overlap-save), fp64
_FB = {}


def ma_tran_fft(x: np.ndarray, rate: int, N: int, loai: str = "kbd", f0: float = 3000.0, f1: float = 7500.0, nguong: float = -4.0, L: int = 0) -> np.ndarray:
    """= aac.ma_tran(x, rate, N, loai) (fp64): X[s, k] = sum_i x[s+i] B[i, k] cho MOI s, B = sqrt(2/N) w cos(...) — tuong quan theo khoi FFT kich thuoc L."""
    import scipy.fft as F
    sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1206/a3k")
    import aac as A
    k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N); K = k1 - k0; M2 = 2 * N; L = L or 8 * N; Lb = L - M2 + 1
    n = (len(x) - 3 * N) // N
    if n < 1:
        return np.zeros((N, max(n, 0)), np.float32)
    key = (rate, N, loai, f0, f1, L)
    if key not in _FB:
        nn_ = np.arange(M2)[:, None]; k = np.arange(k0, k1)[None]
        B = np.sqrt(2 / N) * A.cua_so(loai, N)[:, None] * np.cos(np.pi / N * (nn_ + 0.5 + N / 2) * (k + 0.5))
        _FB[key] = np.conj(F.rfft(B, n=L, axis=0))
    FB = _FB[key]; S = N * n; th = 10.0 ** nguong; cnt = np.empty(S, np.int16); x = np.asarray(x, np.float64)
    for s0 in range(0, S, Lb):
        seg = x[s0:s0 + L]; m = min(Lb, S - s0)
        Y = F.irfft(F.rfft(seg, n=L)[:, None] * FB, n=L, axis=0)[:m]
        cnt[s0:s0 + m] = np.count_nonzero(np.abs(Y) < th, axis=1)
    return np.ascontiguousarray((cnt / K).astype(np.float32).reshape(n, N).T)
