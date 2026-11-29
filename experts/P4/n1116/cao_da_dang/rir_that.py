# -*- coding: utf-8 -*-
"""cao_da_dang 16/11 - ngan hang RIR THAT (do trong phong that, khong mo phong) cho bo «sua roi moi qua vang that»:
  - OpenSLR 28 `RIRS_NOISES/real_rirs_isotropic_noises/*.wav` (Apache 2.0; goc RWCP, REVERB challenge, Aachen AIR), kenh 0;
  (VOiCES room-response/impulse da thu va bo: khong phai RIR sach, xem main()).
Moi RIR: ve 16 kHz, cat tai duong truc tiep (mau dau >= 0,2 max, nhu rir_day.py -> moc khong lech), cat duoi khi duong bao
roi xuong nen on (+3 dB) hoac 1,5 s, chuan hoa nang luong 1. RT60 uoc theo Schroeder T20 (chi de ghi, khong loc).
  .venv/bin/python -X utf8 -B -m experts.P4.n1116.cao_da_dang.rir_that   -> experts/P4/cache/n1116_cao_da_dang/rir_that.npz"""
from __future__ import annotations

import glob
import os

import numpy as np
import soundfile as sf

from experts.P4 import common as C

SR = 16000
OUT = os.path.join(C.P4, "cache", "n1116_cao_da_dang", "rir_that.npz")
SLR = os.path.join(C.BASE, "data", "rir_openslr28", "RIRS_NOISES", "real_rirs_isotropic_noises")
VOI = os.path.join(C.BASE, "data", "voices_devkit", "VOiCES_devkit", "distant-16k", "room-response")
BUT = os.path.join(C.BASE, "data", "rir_but_reverbdb")   # BUT ReverbDB rel 19_06 RIR-only (CC BY 4.0), RIR do bang sweep ESS


def cat_rir(h: np.ndarray, sr: int = SR, max_s: float = 1.5) -> np.ndarray | None:
    """cat tai duong truc tiep + cat duoi o nen on, chuan hoa nang luong (ham thuan)."""
    h = np.asarray(h, np.float64)
    if not np.isfinite(h).all() or np.abs(h).max() <= 0:
        return None
    i0 = int(np.argmax(np.abs(h) >= 0.2 * np.abs(h).max()))
    h = h[i0:i0 + int(max_s * sr)]
    n = int(0.01 * sr)
    env = 10 * np.log10(np.convolve(h ** 2, np.ones(n) / n, "same") + 1e-20)
    floor = np.median(env[-max(n, len(env) // 5):])
    above = np.flatnonzero(env > floor + 3.0)
    end = max(int(0.05 * sr), int(above[-1]) + 1 if len(above) else len(h))
    h = h[:end]
    if len(h) < int(0.05 * sr):
        return None
    return (h / np.sqrt((h ** 2).sum())).astype(np.float32)


def rt60(h: np.ndarray, sr: int = SR) -> float | None:
    """Schroeder T20 x 3 (ham thuan); None neu duoi qua ngan."""
    e = np.cumsum((h.astype(np.float64) ** 2)[::-1])[::-1]
    d = 10 * np.log10(e / e[0] + 1e-20)
    i5, i25 = np.flatnonzero(d <= -5), np.flatnonzero(d <= -25)
    if not len(i5) or not len(i25):
        return None
    return round(3 * (i25[0] - i5[0]) / sr, 3)


def phong_slr(b: str) -> str:
    """khoa phong tu ten tep SLR28: bo cac token so o cuoi (vi tri / goc) (ham thuan)."""
    t = b.split("_")
    while t and t[-1].lstrip("-").replace(".", "").isdigit():
        t.pop()
    return "_".join(t)


def doc(p: str) -> np.ndarray:
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    x = x[:, 0]
    if sr != SR:
        from scipy.signal import resample_poly
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def main() -> None:
    hs, meta = [], []
    for p in sorted(glob.glob(os.path.join(SLR, "*.wav"))):
        b = os.path.basename(p)[:-4]
        if "noise" in b:                                                    # thu muc con chua ca on dang huong -> bo
            continue
        h = cat_rir(doc(p))
        if h is not None:
            hs.append(h)
            meta.append(("openslr28", phong_slr(b), b, "Apache-2.0"))
    # VOiCES room-response/impulse: DA THU 16/11 va BO - khong phai RIR sach (EDC chi tut 8-15 dB, DRR -24..-30 dB: kich thich khong phai mot xung);
    # phong that cua VOiCES duoc dung qua ban ghi loi noi distant-16k (bo p4_dd_voices), khong qua RIR.
    for p in sorted(glob.glob(os.path.join(BUT, "VUT_FIT_*", "MicID*", "*", "*", "RIR", "*.wav"))):
        h = cat_rir(doc(p))
        if h is not None:
            r = os.path.relpath(p, BUT).split(os.sep)
            hs.append(h)
            meta.append(("but_reverbdb", r[0], "/".join(r[:4]), "CC-BY-4.0"))
    rts = [rt60(h) for h in hs]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, h=np.array(hs, dtype=object), nguon=np.array([m[0] for m in meta]), phong=np.array([m[1] for m in meta]),
             ten=np.array([m[2] for m in meta]), giay_phep=np.array([m[3] for m in meta]), rt60=np.array([r if r is not None else np.nan for r in rts]))
    import collections
    print(len(hs), "RIR that;", dict(collections.Counter(m[0] for m in meta)), "phong", len({(m[0], m[1]) for m in meta}),
          "RT60 trung vi", np.nanmedian([r for r in rts if r is not None]), "->", OUT)


def selftest() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(int(0.8 * SR)) / SR
    h = np.concatenate([np.zeros(300), rng.standard_normal(len(t)) * np.exp(-6.9 * t / 0.5)])    # RT60 0,5 s, tre 300 mau
    h[300] = 8.0
    c = cat_rir(h + rng.standard_normal(len(h)) * 1e-6)
    assert c is not None and abs(float(c[0])) == float(np.abs(c).max()), "phai bat dau o duong truc tiep"
    assert abs(np.sum(c.astype(np.float64) ** 2) - 1) < 1e-4
    r = rt60(c)
    assert r is not None and 0.3 < r < 0.7, r
    assert phong_slr("air_type1_air_binaural_aula_carolina_1_3_135_3") == "air_type1_air_binaural_aula_carolina"
    print("rir_that selftest dat", r)


if __name__ == "__main__":
    import sys
    selftest() if sys.argv[1:2] == ["selftest"] else main()
