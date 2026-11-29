# -*- coding: utf-8 -*-
"""P4 - dac trung THEM cho kiem chung vien H1 (arm_verify --extra), khong dong vao 44 dac trung cu.
extra_feats(x, sr, z, t, chan, dt=DT) -> (NF2,) float32, hai phia quanh moc khung t (dt = 20 ms):
  [0:9]   jitter / shimmer / HNR trai, phai (praat-parselmouth) + hieu HNR + co huu thanh L, R (1 = co xung pitch, jitter tinh duoc)  - cua so 300 ms
  [9:15]  F0 WORLD (pyworld): trung vi 100 ms trai / phai sat moc, nhay (nua cung), |nhay|, ti le huu thanh L / R
  [15:21] luoi khung nen MDCT: dinh / trung binh nang luong theo pha 576 va 1152 mau moi phia, lech pha L-R (0..0,5,
          pha tinh theo mau TUYET DOI nen luoi lien tuc -> 0)                                                        - 1 s moi phia
  [21:27] ENF tho: ti le nang luong 50 Hz, 100 Hz (bandpass + Hilbert) moi phia + log ti le L / R                   - 1 s moi phia
  [27:32] khoang lang: dai khoang lang lien ke moc ben trai, phai, tong (s, nguong -40 dBFS, khung 10 ms, cat tai bien that
          cua tep), ti le lang L / R
  [32:35] giong trai / phai: cosine trung binh khung XLS-R 1 s L vs 1 s R, Mahalanobis (phuong sai cheo cua tep), cosine 0,5 s
Thu vien ngoai (parselmouth, pyworld) import tre; thieu -> phan do = 0 (co [7:9] = 0, khong phan biet duoc voi 'vo thanh').
Gioi han: MDCT / ENF dem 0 cho du 1 s moi phia nen moc sat dau / cuoi tep bi ha nang luong (giong 44 dac trung cu).
  python -m experts.P4.dac_trung_them selftest
  python -m experts.P4.dac_trung_them smoke [--n 5]      -> chay tren <= n tep co wav trong cache verify_feats.pkl"""
from __future__ import annotations

import sys

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from experts.P4.common import DT                                        # = v6.boundary.detect.DT (0,02 s)

NF2 = 35
HALF, WIDE = 0.30, 1.0


def _side(x: np.ndarray, c: int, sr: int, w: float, pad: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(trai, phai) moi ben w giay quanh mau c, dem 0 cho du (pad=False: cat tai bien that)."""
    n = int(w * sr)
    L, R = x[max(0, c - n):c], x[c:c + n]
    return (np.pad(L, (n - len(L), 0)), np.pad(R, (0, n - len(R)))) if pad else (L, R)


def _praat(s: np.ndarray, sr: int) -> tuple[float, float, float]:
    import parselmouth as pm
    from parselmouth.praat import call
    snd = pm.Sound(s.astype(np.float64), sr)
    pp = call(snd, "To PointProcess (periodic, cc)", 75, 500)
    j = call(pp, "Get jitter (local)", 0, 0, 1e-4, 0.02, 1.3)
    sh = call([snd, pp], "Get shimmer (local)", 0, 0, 1e-4, 0.02, 1.3, 1.6)
    h = call(call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0), "Get mean", 0, 0)
    return j, sh, h


def voice_quality(L: np.ndarray, R: np.ndarray, sr: int) -> np.ndarray:
    try:
        jl, sl, hl = _praat(L, sr); jr, sr_, hr = _praat(R, sr)
        v = np.nan_to_num(np.array([jl, jr, sl, sr_, hl, hr, hl - hr, np.isfinite(jl), np.isfinite(jr)], np.float64), nan=0.0)
    except Exception:
        v = np.zeros(9)
    return v


def f0_world(L: np.ndarray, R: np.ndarray, sr: int) -> np.ndarray:
    try:
        import pyworld as pw
    except Exception:
        return np.zeros(6)
    out = []
    for s, pick in ((L, slice(-20, None)), (R, slice(0, 20))):          # 20 khung x 5 ms = 100 ms sat moc
        f0, tt = pw.dio(s.astype(np.float64), sr, f0_floor=70, f0_ceil=400, frame_period=5.0)
        f0 = pw.stonemask(s.astype(np.float64), f0, tt, sr)[pick]
        vo = f0 > 0
        out.append((float(np.median(f0[vo])) if vo.any() else 0.0, float(vo.mean())))
    (fl, vl), (fr, vr) = out
    jump = 12 * np.log2((fl + 1) / (fr + 1)) if fl > 0 and fr > 0 else 0.0
    return np.array([fl, fr, jump, abs(jump), vl, vr])


def _phase_energy(s: np.ndarray, N: int) -> np.ndarray:
    d = np.diff(s) ** 2
    d = d[:len(d) // N * N]
    return d.reshape(-1, N).sum(0)


def mdct_grid(L: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Nang luong vi phan theo pha khung 576 / 1152: dinh/trung binh moi phia + lech pha dinh L-R (0..0,5).
    L ket thuc tai moc, R bat dau tai moc -> pha tuyet doi cua L = (argmax_L - len(L)) mod N, cua R = argmax_R."""
    v = []
    for N in (576, 1152):
        el, er = _phase_energy(L, N), _phase_energy(R, N)
        pk = lambda e: float(e.max() / (e.mean() + 1e-12))                # noqa: E731
        dph = (int(er.argmax()) - int(el.argmax()) + len(L)) % N
        v += [pk(el), pk(er), min(dph, N - dph) / N]
    return np.array(v)


def enf(L: np.ndarray, R: np.ndarray, sr: int) -> np.ndarray:
    v = []
    for f in (50.0, 100.0):
        sos = butter(4, [f - 1, f + 1], btype="band", fs=sr, output="sos")
        e = [float(np.mean(np.abs(hilbert(sosfiltfilt(sos, s))) ** 2) / (np.mean(s ** 2) + 1e-10)) for s in (L, R)]
        v += e + [float(np.log((e[0] + 1e-9) / (e[1] + 1e-9)))]
    return np.array(v)


def silence(L: np.ndarray, R: np.ndarray, sr: int, th_db: float = -40.0, hop: float = 0.01) -> np.ndarray:
    n = int(hop * sr)
    db = lambda s: 10 * np.log10(np.mean(s[:len(s) // n * n].reshape(-1, n) ** 2, 1) + 1e-10)   # noqa: E731
    ql, qr = db(L) < th_db, db(R) < th_db
    run = lambda q: int(np.argmin(q)) if not q.all() else len(q)        # noqa: E731  so khung lang lien tiep tu dau (rong -> 0)
    frac = lambda q: float(q.mean()) if len(q) else 0.0                 # noqa: E731
    pl, pr = run(ql[::-1]), run(qr)
    return np.array([pl * hop, pr * hop, (pl + pr) * hop, frac(ql), frac(qr)])


def speaker_sim(z: np.ndarray, t: int, dt: float = DT) -> np.ndarray:
    k = int(WIDE / dt)
    zl, zr = z[max(0, t - k):t], z[t + 1:t + 1 + k]
    zl = zl if len(zl) else z[:1]; zr = zr if len(zr) else z[-1:]
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))             # noqa: E731
    ml, mr = zl.mean(0), zr.mean(0)
    var = z.var(0) + 1e-6
    maha = float(np.sqrt(((ml - mr) ** 2 / var).sum()))
    return np.array([cos(ml, mr), maha, cos(zl[-k // 2:].mean(0), zr[:k // 2].mean(0))])


def extra_feats(x: np.ndarray, sr: int, z: np.ndarray, t: int, chan: int, dt: float = DT) -> np.ndarray:
    """Vector (NF2,) tai khung t (dt s) cua tep x (mono float, sr Hz), z khung XLS-R (T, 64) buoc dt. chan khong dung (da co trong 44 cu)."""
    c = int((t + 0.5) * dt * sr)
    L3, R3 = _side(x, c, sr, HALF)
    L1, R1 = _side(x, c, sr, WIDE)
    v = np.concatenate([voice_quality(L3, R3, sr), f0_world(L3, R3, sr), mdct_grid(L1, R1), enf(L1, R1, sr),
                        silence(*_side(x, c, sr, WIDE, pad=False), sr), speaker_sim(z, t, dt)]).astype(np.float32)
    assert v.shape == (NF2,)
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


def selftest() -> None:
    sr = 16000
    rng = np.random.default_rng(0)
    n = np.arange(sr)
    left = 0.3 * np.sin(2 * np.pi * 150 * n / sr) * (1 + 0.3 * np.sin(2 * np.pi * 5 * n / sr)) + 0.05 * np.sin(2 * np.pi * 50 * n / sr)
    right = 0.3 * np.sin(2 * np.pi * 250 * n / sr) * (1 + 0.3 * np.sin(2 * np.pi * 5 * n / sr))
    gap = np.zeros(int(0.1 * sr))
    x = np.concatenate([left, gap, right]).astype(np.float32) + rng.normal(scale=1e-4, size=2 * sr + len(gap)).astype(np.float32)
    t = int(round((sr + len(gap) / 2) / sr / 0.02))                     # moc giua khoang lang
    z = rng.normal(size=(105, 64)).astype(np.float32); z[:52] += 1.0; z[53:] -= 1.0
    v = extra_feats(x, sr, z, t, 0)
    assert v.shape == (NF2,) and np.isfinite(v).all()
    if v[7] == 1:                                                       # parselmouth co: HNR am thanh tuan hoan cao
        assert v[8] == 1 and v[4] > 10 and v[5] > 10, v[:9]
    if v[9] > 0:                                                        # pyworld co: F0 150 -> 250 Hz nhay ~ -8,8 nua cung
        assert 140 < v[9] < 160 and 240 < v[10] < 260 and -10 < v[11] < -7.5, v[9:15]
    assert v[21] > 5 * v[22] and v[23] > 0, v[21:27]                     # hum 50 Hz chi ben trai
    assert abs(v[27] - 0.05) <= 0.011 and abs(v[28] - 0.05) <= 0.011 and 0.08 <= v[29] <= 0.12, v[27:32]
    assert v[32] < -0.5 and v[34] < -0.5 and v[33] > 5, v[32:35]         # giong trai / phai nguoc nhau
    # luoi lien tuc (xung moi 576 mau, cat tai diem khong ghep) -> lech pha 0; dich R di 200 mau -> != 0
    g = np.zeros(4 * sr, np.float32); g[7::576] = 1.0
    assert mdct_grid(*_side(g, 2 * sr + 100, sr, WIDE))[2] == 0.0
    assert mdct_grid(g[2 * sr + 100 - sr:2 * sr + 100], g[2 * sr + 300:2 * sr + 300 + sr])[2] > 0.3
    v0 = extra_feats(np.zeros(sr, np.float32), sr, z, 2, 1)             # tep im / moc sat dau: khong NaN
    assert v0.shape == (NF2,) and np.isfinite(v0).all() and v0[7] == 0 and v0[27] <= 0.05   # im -> co huu thanh 0; lang cat tai bien that
    print(f"dac_trung_them selftest dat (NF2={NF2}, praat={int(v[7])}, world={int(v[9] > 0)})")


def smoke(n: int = 5) -> None:
    import os, pickle, time  # noqa: E401
    import soundfile as sf
    from experts.P4 import common as C
    from experts.P4.arm_verify import CACHE
    items = C.items_nat()
    F = pickle.load(open(CACHE, "rb"))
    ids = [i for i in sorted(F) if items.get(i, {}).get("wav") and len(F[i]["t"])][:n]
    for i in ids:
        x, sr = sf.read(items[i]["wav"], dtype="float32")
        x = x.mean(1) if x.ndim > 1 else x
        z = C.frames(i)
        t0 = time.time()
        E = np.stack([extra_feats(x, sr, z, int(t), int(c)) for t, c in zip(F[i]["t"], F[i]["c"])])
        print(f"{i}: {E.shape} {time.time() - t0:.2f}s y={F[i]['y'].tolist()} voicedLR={E[:, 7:9].astype(int).tolist()} cos={np.round(E[:, 32], 3).tolist()} "
              f"f0jump={np.round(E[:, 11], 2).tolist()} dph576={np.round(E[:, 17], 3).tolist()} lang={np.round(E[:, 29], 2).tolist()}", flush=True)
        assert np.isfinite(E).all()
    print(f"smoke dat ({len(ids)} tep)")


if __name__ == "__main__":
    if sys.argv[1:2] == ["smoke"]:
        smoke(int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 5)
    else:
        selftest()
