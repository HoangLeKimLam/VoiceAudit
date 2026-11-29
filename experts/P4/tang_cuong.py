# -*- coding: utf-8 -*-
"""P4 - TANG CUONG ap SAU KHI SUA ngay trong bo nap (H1 arm_verify --aug, H2 arm_lora --aug): vang (RIR pyroomacoustics RT60 0,3 / 0,6 / 1,0,
cat tai duong truc tiep -> KHONG lech moc) + on MUSAN (SNR 5-30 dB). Khong co codec (ffmpeg cham; cfg app da phu nen).
Ngan hang RIR / on nap mot lan moi tien trinh (lazy). aug(x, rng): p 0,6 vang, p 0,6 on (doc lap) -> it nhat 1/0,84 co bien doi.
  python -m experts.P4.tang_cuong selftest"""
from __future__ import annotations

import glob
import os

import numpy as np
import soundfile as sf

from experts.P4 import common as C

RT60S = (0.3, 0.6, 1.0)
MUSAN = os.path.join(C.BASE, "data", "musan_noise", "noise")
_BANK = {}


def _rirs() -> list:
    if "rir" not in _BANK:
        from experts.P4.sinh_dieu_kien import rir
        _BANK["rir"] = [rir(r) for r in RT60S]
    return _BANK["rir"]


def _noises() -> list:
    if "nz" not in _BANK:
        out = []
        for p in sorted(glob.glob(os.path.join(MUSAN, "**", "*.wav"), recursive=True))[:60]:
            x, sr = sf.read(p, dtype="float32")
            if x.ndim > 1:
                x = x.mean(1)
            if sr == 16000 and len(x) > 16000:
                out.append(x)
        _BANK["nz"] = out
    return _BANK["nz"]


def aug(x: np.ndarray, rng: np.random.Generator, p_vang: float = 0.6, p_on: float = 0.6) -> np.ndarray:
    """x 16 kHz -> ban tang cuong cung do dai (ham thuan theo rng)."""
    from experts.P4.sinh_dieu_kien import on_hong, them_on, vang
    y = x.astype(np.float32)
    if rng.random() < p_vang:
        y = vang(y, _rirs()[rng.integers(len(RT60S))])
    if rng.random() < p_on:
        nz = _noises()
        if nz:
            n = nz[rng.integers(len(nz))]
            s = rng.integers(0, max(len(n) - len(y), 1))
            n = n[s:s + len(y)]
            n = np.tile(n, len(y) // max(len(n), 1) + 1)[:len(y)]
        else:
            n = on_hong(len(y), rng)
        y = them_on(y, n, float(rng.uniform(5, 30)))
    return y.astype(np.float32)


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(scale=0.1, size=16000 * 2).astype(np.float32)
    y = aug(x, np.random.default_rng(1))
    assert y.shape == x.shape and np.isfinite(y).all() and not np.allclose(x, y)
    z = aug(x, rng, p_vang=0.0, p_on=0.0)
    assert np.allclose(x, z)
    h = _rirs()[0]
    assert abs(h[0]) >= 0.2 * np.abs(h).max()                    # duong truc tiep o mau 0 -> khong lech moc
    print(f"tang_cuong selftest dat (rir {len(h)} mau, musan {len(_noises())} tep)")


if __name__ == "__main__":
    selftest()
