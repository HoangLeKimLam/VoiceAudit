# -*- coding: utf-8 -*-
"""k02_vang - ngan hang RIR "PHONG NHO, MIC XA, VONG SOM MANH": ISM THUAN bac day du (inverse_sabine, nhu bo cham sinh_dieu_kien.rir),
khong ray tracing. Ly do (k02_vang.md §1): rir_bank_day (ISM bac 3 + ray tracing, phong 3-12 m) co nang luong vong 10-50 ms trung vi 0,26-0,36,
DRR trung vi -0,4 dB o RT 0,15-0,45; bo cham co 0,58 va -8,6 dB -> FT-4v chua tung thay loai vang giet chinh (h06 §3: vong 10-50 ms).
LOAI phong bo cham (6x5x3 m +-0,5 moi chieu) va khong dung toa do nguon / mic cua no.
RIR cat tai tap dau >= 0,2 max (duong truc tiep, KHONG argmax — vong som co the lon hon), nang luong 1.
  .venv/bin/python experts/P4/n1011/k02_vang/rir_k02.py [--n 600] -> experts/P4/cache/n1011_k02_vang/rir_k02.npz
  .venv/bin/python experts/P4/n1011/k02_vang/rir_k02.py selftest"""
import argparse
import os
import sys
import time

import numpy as np

SR = 16000
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
OUT = os.path.join(KHO, "experts", "P4", "cache", "n1011_k02_vang", "rir_k02.npz")


def mot(seed: int):
    import pyroomacoustics as pra
    rng = np.random.default_rng(seed)
    for _ in range(50):
        dims = [rng.uniform(3.5, 9), rng.uniform(3, 7), rng.uniform(2.4, 3.6)]
        if all(abs(d - c) <= 0.5 for d, c in zip(dims, (6, 5, 3))):
            continue
        rt = rng.uniform(0.2, 1.1)
        try:
            e, order = pra.inverse_sabine(rt, dims)
        except ValueError:
            continue
        s = np.array([rng.uniform(0.5, d - 0.5) for d in dims[:2]] + [rng.uniform(1.1, 1.8)])
        m = np.array([rng.uniform(0.5, d - 0.5) for d in dims[:2]] + [rng.uniform(0.8, 1.6)])
        dist = float(np.linalg.norm(s - m))
        if not 1.5 <= dist <= 4.5:
            continue
        room = pra.ShoeBox(dims, fs=SR, materials=pra.Material(e), max_order=min(order, 40))
        room.add_source(s.tolist()).add_microphone(m.tolist())
        room.compute_rir()
        h = np.asarray(room.rir[0][0], np.float32)
        h = h[int(np.argmax(np.abs(h) >= 0.2 * np.abs(h).max())):][: int(SR * 1.5)]
        if not np.isfinite(h).all() or len(h) < 800:
            continue
        return h / np.sqrt((h ** 2).sum()), rt, dist
    return None


def stats(h: np.ndarray) -> tuple:
    """(DRR dB 2,5 ms dau, C50 dB, ti le nang luong 10-50 ms) — ham thuan."""
    e = np.asarray(h, np.float64) ** 2
    d, c = int(0.0025 * SR), int(0.05 * SR)
    return (10 * np.log10(e[:d].sum() / (e[d:].sum() + 1e-12)), 10 * np.log10(e[:c].sum() / (e[c:].sum() + 1e-12)),
            e[int(0.01 * SR):c].sum() / e.sum())


def selftest() -> None:
    t0 = time.time()
    out = [r for r in (mot(k) for k in range(6)) if r is not None]
    assert len(out) >= 4
    for h, rt, dist in out:
        assert abs(float((h ** 2).sum()) - 1) < 1e-3 and np.abs(h[:3]).max() >= 0.2 * np.abs(h).max() - 1e-6
    S = np.array([stats(h) for h, _, _ in out])
    print(f"rir_k02 selftest dat: {len(out)} RIR {time.time() - t0:.1f} s; DRR {S[:, 0].round(1)} C50 {S[:, 1].round(1)} E10-50 {S[:, 2].round(2)} "
          f"RT {[round(r, 2) for _, r, _ in out]} d {[round(x, 1) for _, _, x in out]}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest(); sys.exit()
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=600); a = ap.parse_args()
    t0, out = time.time(), []
    for k in range(a.n):                                               # n_jobs = 1 (luat hang doi)
        r = mot(70000 + k)
        if r is not None:
            out.append(r)
        if k % 100 == 99:
            print(f"  {k + 1}/{a.n} ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, h=np.array([r[0] for r in out], dtype=object), rt=np.array([r[1] for r in out]), d=np.array([r[2] for r in out]))
    S = np.array([stats(r[0]) for r in out]); rt = np.array([r[1] for r in out])
    for lo, hi in ((0.2, 0.45), (0.45, 0.8), (0.8, 1.1)):
        m = (rt >= lo) & (rt < hi)
        print(f"RT {lo}-{hi}: n {m.sum()} DRR p10/50/90 {np.quantile(S[m, 0], [.1, .5, .9]).round(1)} C50 {np.quantile(S[m, 1], [.1, .5, .9]).round(1)} "
              f"E10-50 p50 {np.median(S[m, 2]):.2f}")
    print(f"{len(out)} RIR -> {OUT} ({time.time() - t0:.0f} s)")
