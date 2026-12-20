"""h05 tham do: luoi khung MDCT cu (AAC / Opus-CELT) con thay duoc trong wav 16 kHz khong, va co lech tai moi noi khong.
Do thua (sparsity) MDCT o MOI pha phi (loc bang FFT-conv, 1 lan cho moi bin): khop luoi -> he so luong tu ve 0 -> log-thua sau hon."""
import os, subprocess, sys, tempfile
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

FF = "/data/work/longvnm/local/VoiceAudit_dl/ffmpeg_static/ffmpeg-7.0.2-amd64-static/ffmpeg"
SCR = os.path.dirname(os.path.abspath(__file__))

# gia thuyet: ten -> (ti le up/down tu 16k, N, cua so)
HYP = {"16k_1024": (1, 1, 1024, "sine"), "44k_1024": (441, 160, 1024, "sine"),
       "48k_1024": (3, 1, 1024, "sine"), "48k_960c": (3, 1, 960, "celt")}


def window(N, kind):
    n = np.arange(2 * N)
    if kind == "sine":
        return np.sin(np.pi * (n + 0.5) / (2 * N))
    if kind == "kbd":                          # AAC KBD alpha 4
        k = np.kaiser(N + 1, np.pi * 4); c = np.cumsum(k[:N]) / k.sum()
        h = np.sqrt(c); return np.concatenate([h, h[::-1]])
    ov = 120                                   # CELT: 0 | ramp 120 | 1 | ramp | 0, do dai khac 0 = N + ov
    a = (N - ov) // 2
    w = np.zeros(2 * N)
    r = np.sin(np.pi / 2 * np.sin(np.pi * (np.arange(ov) + 0.5) / (2 * ov)) ** 2)
    w[a:a + ov] = r; w[a + ov:2 * N - a - ov] = 1; w[2 * N - a - ov:2 * N - a] = r[::-1]
    return w


def curve(x, fs, N, kind, f_lo=200., f_hi=3000.):
    """S(phi), phi = 0..N-1 (pha tuyet doi theo mau ke tu dau x): trung binh khung [mean log|X| - log mean|X|] tren bang."""
    k = np.arange(int(f_lo / fs * 2 * N), int(f_hi / fs * 2 * N))
    n = np.arange(2 * N)
    H = window(N, kind)[None] * np.cos(np.pi / N * (n[None] + 0.5 + N / 2) * (k[:, None] + 0.5))
    Y = np.abs(fftconvolve(x[None].astype(np.float32), H[:, ::-1].astype(np.float32), mode="valid", axes=1))  # Y[:, t] = MDCT khung bat dau t
    M = Y.shape[1] // N
    Y = Y[:, :M * N].reshape(len(k), M, N) + 1e-7
    s = np.log(Y).mean(0) - np.log(Y.mean(0))   # (M, N)
    return s.mean(0)


def peak(S):
    med = np.median(S); mad = 1.4826 * np.median(np.abs(S - med)) + 1e-9
    return int(np.argmin(S)), float((med - S.min()) / mad)


def up(x, h):
    u, d, N, kind = HYP[h]
    return (resample_poly(x, u, d) if u != d else x), 16000 * u // d, N, kind


def analyse(x, h):
    y, fs, N, kind = up(x, h)
    return peak(curve(y, fs, N, kind))


def halves(x, h):
    """pha toi uu nua dau / nua sau (pha tuyet doi trong mien up) -> (phiA, zA, phiB, zB, khop)."""
    y, fs, N, kind = up(x, h)
    m = len(y) // 2 // N * N                    # nua sau bat dau o boi so N -> pha tuyet doi giu nguyen
    pa, za = peak(curve(y[:m], fs, N, kind)); pb, zb = peak(curve(y[m:], fs, N, kind))
    d = abs(pa - pb) % N; d = min(d, N - d)
    return pa, za, pb, zb, d


def codec(x, args, rate, ext):
    """16k -> (rate) -> codec -> giai ma -> 16k, qua ffmpeg (resampler mac dinh swr)."""
    with tempfile.TemporaryDirectory(dir=SCR) as t:
        a, b, c = (os.path.join(t, f) for f in ("a.wav", "b." + ext, "c.wav"))
        sf.write(a, x, 16000, subtype="PCM_16")
        subprocess.run([FF, "-v", "error", "-y", "-i", a, "-ar", str(rate), *args, b], check=True)
        subprocess.run([FF, "-v", "error", "-y", "-i", b, "-ar", "16000", "-ac", "1", c], check=True)
        return sf.read(c, dtype="float32")[0]


if __name__ == "__main__":
    print(analyse(np.random.default_rng(0).normal(size=48000).astype(np.float32), "16k_1024"))
