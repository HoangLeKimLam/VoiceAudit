# -*- coding: utf-8 -*-
"""05/12 brainstorm: DAU VET LUOI KHUNG CODEC NGUON (phap y kinh dien: Yang / Qu / Huang 2008 «frame offsets»; Fraunhofer IDMT «framing grid analysis»).
Tep goc cua natvi lay tu YouTube / TikTok (AAC / MP3 / Opus) roi giai nen ve wav 16 kHz. Bo ma hoa bien doi (MDCT, buoc khung F) luong tu hoa nhieu he so
ve 0; neu phan tich lai DUNG luoi (do lech o) thi so he so ~0 tang vot. Cat / ghep SAU giai nen lam luoi nhay o cho sua; cat cua nguoi lam video TRUOC
khi tai len thi khong (YouTube nen lai ca tep). Day CHI la buoc do: tep that co mang luoi khong, voi gia thuyet (tan so, F) nao.
  quet(x16, rate, N) -> S (N,) = TB log10|MDCT| (dai 3-7,5 kHz) theo do lech o; luoi dung = day nhon sau."""
from __future__ import annotations

import numpy as np
from scipy.fft import dct
from scipy.signal import resample_poly


def mdct_khung(fr: np.ndarray) -> np.ndarray:
    """fr (B, 2N) DA nhan cua so -> (B, N) MDCT qua gap + DCT-IV (ham thuan)."""
    N = fr.shape[1] // 2; h = N // 2
    a, b, c, d = fr[:, :h], fr[:, h:N], fr[:, N:N + h], fr[:, N + h:]
    u = np.concatenate([-c[:, ::-1] - d, a - b[:, ::-1]], 1)
    return dct(u, type=4, axis=1, norm="ortho")


def len_tan(x16: np.ndarray, rate: int) -> np.ndarray:
    if rate == 16000:
        return x16.astype(np.float64)
    g = np.gcd(rate, 16000)
    return resample_poly(x16.astype(np.float64), rate // g, 16000 // g)


def quet(x: np.ndarray, rate: int, N: int, f0: float = 3000.0, f1: float = 7500.0, buoc: int = 1) -> np.ndarray:
    """x o tan so `rate`. S[o] cho o = 0, buoc, ... < N."""
    w = np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N)); k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N)
    S = np.full(N // buoc, np.nan)
    for j, o in enumerate(range(0, N, buoc)):
        n = (len(x) - o - 2 * N) // N
        if n < 4:
            continue
        idx = o + N * np.arange(n)[:, None] + np.arange(2 * N)[None]
        X = mdct_khung(x[idx] * w)[:, k0:k1]
        S[j] = np.mean(np.log10(np.abs(X) + 1e-12))
    return S


def day(S: np.ndarray) -> tuple:
    """(do lech o cua day, do sau z = (trung vi - min) / (1,4826 MAD))."""
    m = np.nanmedian(S); mad = 1.4826 * np.nanmedian(np.abs(S - m)) + 1e-12; o = int(np.nanargmin(S))
    return o, float((m - S[o]) / mad)


if __name__ == "__main__":
    # tu kiem MDCT: so voi cong thuc truc tiep
    rng = np.random.default_rng(0); N = 16; fr = rng.standard_normal((2, 2 * N))
    n = np.arange(2 * N)[None]; k = np.arange(N)[:, None]
    ref = (fr[:, None, :] * np.cos(np.pi / N * (n + 0.5 + N / 2) * (k + 0.5))[None]).sum(2) * np.sqrt(2 / N)
    print("mdct khop cong thuc:", float(np.abs(np.abs(mdct_khung(fr)) - np.abs(ref)).max()))


# ================================================================ do luoi theo thoi gian (05/12)
def ma_tran(x: np.ndarray, rate: int, N: int, f0: float = 3000.0, f1: float = 7500.0, nguong: float = -4.0) -> np.ndarray:
    """q (N, n) float32: voi moi do lech o va khung t (bat dau o + N t), ti le he so MDCT dai f0-f1 co log10|X| < nguong (he so «bi luong tu ve 0»).
    x o tan so `rate` (bien do thang [-1, 1])."""
    w = np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N)); k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N)
    n = (len(x) - 3 * N) // N; q = np.zeros((N, max(n, 0)), np.float32)
    if n < 1:
        return q
    base = N * np.arange(n)[:, None] + np.arange(2 * N)[None]
    for o in range(N):
        q[o] = (np.abs(mdct_khung(x[base + o] * w)[:, k0:k1]) < 10.0 ** nguong).mean(1)
    return q


def z_lech(v: np.ndarray) -> tuple:
    """v (N,) TB ti le theo do lech -> (o tot nhat, z = (max - trung vi) / (1,4826 MAD))."""
    m = np.median(v); mad = 1.4826 * np.median(np.abs(v - m)) + 1e-9; o = int(np.argmax(v))
    return o, float((v[o] - m) / mad)


def vong(a: int, b: int, N: int) -> int:
    d = abs(a - b) % N
    return min(d, N - d)


def bang_chung(q: np.ndarray, rate: int, N: int, D: float = 1.0, buoc: float = 0.1, dung: int = 8) -> list:
    """Quet moc tau (s): cua so TRAI = cac khung nam tron trong [tau - D, tau), PHAI = [tau, tau + D). Tra [(tau, oL, zL, oR, zR, lech)]
    voi lech = khoang cach vong (mau) giua hai luoi; lech > dung va ca hai z cao = luoi NHAY tai tau (cat / ghep SAU giai nen)."""
    n = q.shape[1]; W = int(D * rate / N) - 2; out = []
    if n < 2 * W + 2 or W < 8:
        return out
    c = np.concatenate([np.zeros((N, 1), np.float64), np.cumsum(q, 1, dtype=np.float64)], 1)
    tb = lambda a, b: (c[:, b] - c[:, a]) / max(b - a, 1)  # noqa: E731
    t = W + 2
    while t + W <= n:
        (oL, zL), (oR, zR) = z_lech(tb(t - W - 2, t - 2)), z_lech(tb(t, t + W))
        out.append((t * N / rate, oL, zL, oR, zR, vong(oL, oR, N))); t += max(1, int(buoc * rate / N))
    return out


def z_cat(q: np.ndarray, m: int = 25, canh: int = 2) -> dict:
    """Phep thu «luoi doi pha tai khung tau» tren ca tep (khong tham so khop tren nhan). u = q chuan hoa THEO KHUNG qua cac do lech (trung vi / MAD).
    Voi moi tau: S_T[o] = tong u khung < tau - canh, S_P[o] = tong u khung > tau + canh; oT, oP = do lech tot nhat moi phia;
    z = min((S_T[oT] - S_T[oP]) / sqrt(2 nT), (S_P[oP] - S_P[oT]) / sqrt(2 nP)): ca hai phia deu «khang dinh luoi cua minh, bac luoi phia kia».
    Tep mot luoi: oT == oP -> z = 0. Tep khong co luoi: z ~ 2-3 (cuc tri nhieu). Tra {"z": (n,), "oT": (n,), "oP": (n,), "o": o ca tep, "zg": z ca tep}."""
    N, n = q.shape; out = {"z": np.zeros(n, np.float32), "oT": np.zeros(n, np.int16), "oP": np.zeros(n, np.int16), "o": 0, "zg": 0.0}
    if n < 2 * m + 2 * canh + 2:
        return out
    med = np.median(q, 0); mad = 1.4826 * np.median(np.abs(q - med), 0); u = np.where(mad > 1e-6, (q - med) / (mad + 1e-6), 0.0)
    C = np.concatenate([np.zeros((N, 1)), np.cumsum(u, 1, dtype=np.float64)], 1); tot = C[:, n]
    out["o"] = int(np.argmax(tot)); out["zg"] = float(tot.max() / np.sqrt(n))
    ts = np.arange(m + canh, n - m - canh); ST = C[:, ts - canh]; SP = tot[:, None] - C[:, ts + canh + 1]; nT = ts - canh; nP = n - ts - canh - 1
    oT, oP = ST.argmax(0), SP.argmax(0); j = np.arange(len(ts))
    z1 = (ST[oT, j] - ST[oP, j]) / np.sqrt(2 * nT); z2 = (SP[oP, j] - SP[oT, j]) / np.sqrt(2 * nP)
    out["z"][ts] = np.minimum(z1, z2); out["oT"][ts] = oT; out["oP"][ts] = oP
    return out
