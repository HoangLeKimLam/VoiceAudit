# -*- coding: utf-8 -*-
"""P4 09/11 - ngan hang RIR DU DUOI cho FT-4v (h06 I1): pyroomacoustics lai ISM bac 3 + ray tracing (khong chan max_order 18 nhu rir_bank),
RT60 0,15-1,2 s, khoang cach nguon-mic 0,5-4 m; LOAI phong cua bo cham (6x5x3 m +-0,5). -> experts/P4/cache/rir_bank_day.npz
  .venv/bin/python experts/P4/rir_day.py [--n 2000 --jobs 16]"""
import argparse
import os

import numpy as np

SR = 16000
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "rir_bank_day.npz")


def mot(seed: int):
    import pyroomacoustics as pra
    rng = np.random.default_rng(seed)
    for _ in range(50):
        dims = [rng.uniform(3, 12), rng.uniform(3, 9), rng.uniform(2.4, 4.5)]
        if all(abs(d - c) <= 0.5 for d, c in zip(dims, (6, 5, 3))):
            continue
        rt = rng.uniform(0.15, 1.2)
        try:
            e, _ = pra.inverse_sabine(rt, dims)
        except ValueError:
            continue
        s = np.array([rng.uniform(0.5, d - 0.5) for d in dims[:2]] + [rng.uniform(1.0, min(2.0, dims[2] - 0.3))])
        v = rng.standard_normal(3); v[2] *= 0.2; v /= np.linalg.norm(v)
        m = s + v * rng.uniform(0.5, 4.0)
        if not all(0.3 < m[i] < dims[i] - 0.3 for i in range(3)):
            continue
        room = pra.ShoeBox(dims, fs=SR, materials=pra.Material(e), max_order=3, ray_tracing=True, air_absorption=True)
        room.set_ray_tracing(receiver_radius=0.5, n_rays=5000)
        room.add_source(s.tolist()).add_microphone(m.tolist())
        room.compute_rir()
        h = np.asarray(room.rir[0][0], np.float32)
        h = h[int(np.argmax(np.abs(h) >= 0.2 * np.abs(h).max())):][: int(SR * 1.5)]
        if not np.isfinite(h).all() or len(h) < 800:
            continue
        return h / np.sqrt((h ** 2).sum()), rt
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=2000); ap.add_argument("--jobs", type=int, default=16); a = ap.parse_args()
    from joblib import Parallel, delayed
    out = [r for r in Parallel(n_jobs=a.jobs)(delayed(mot)(50000 + k) for k in range(a.n)) if r is not None]
    np.savez(OUT, h=np.array([r[0] for r in out], dtype=object), rt=np.array([r[1] for r in out]))
    L = np.array([len(r[0]) / SR for r in out])
    print(f"{len(out)} RIR, RT60 {min(r[1] for r in out):.2f}-{max(r[1] for r in out):.2f} s, do dai trung vi {np.median(L):.2f} s, max {L.max():.2f} s -> {OUT}")
