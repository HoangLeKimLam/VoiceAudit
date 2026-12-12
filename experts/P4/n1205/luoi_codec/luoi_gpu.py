# -*- coding: utf-8 -*-
"""05/12 (CONTEXT #451: luoi cuc bo chan o RTF ~0,15): ma_tran cua luoi.py tren GPU, CA TEP (thong ke z_cat GIU NGUYEN nhu ban da dinh gia).
q[o, t] = ti le he so MDCT dai f0-f1 co |X| < 1e-4 cua khung bat dau o + N t  ==  khung TRUOT buoc 1 mau bat dau s = o + N t.
MDCT chi o cac bin can = nhan ma tran: X[s, k] = sum_n x[s + n] B[n, k], B[n, k] = sqrt(2 / N) w[n] cos(pi / N (n + 0,5 + N / 2)(k + 0,5)) (luoi.py tu kiem
|mdct_khung| == cong thuc nay). fp32 tren GPU, theo lo khung truot (unfold).
  kiem --n K : K tep moi nguon (natvi goc khong VSS, ds() cua luoi_moi): so q / z voi luoi.ma_tran + z_cat (CPU, fp64) va do RTF GPU (gom len_tan)
  trich_mu [--en] : KHONG biet codec nguon (san pham khong co nhan nguon): z_cat cho CA 4 gia thuyet H, cuc_bo --mu lay max theo H
                    -> cache/n1205_luoimu{,_en}/all.pkl {id: [(rate, N, hop, z f16), ...]}"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import luoi as L  # noqa: E402


def ma_tran_gpu(x: np.ndarray, rate: int, N: int, f0: float = 3000.0, f1: float = 7500.0, nguong: float = -4.0, lo: int = 65536, dev: str = "cuda") -> np.ndarray:
    import torch
    k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N)
    n = (len(x) - 3 * N) // N
    if n < 1:
        return np.zeros((N, max(n, 0)), np.float32)
    nn = np.arange(2 * N)[:, None]; k = np.arange(k0, k1)[None]
    w = np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N))[:, None]
    B = torch.from_numpy((np.sqrt(2 / N) * w * np.cos(np.pi / N * (nn + 0.5 + N / 2) * (k + 0.5))).astype(np.float32)).to(dev)
    xt = torch.from_numpy(x.astype(np.float32)).to(dev); S = N * n                  # moi khung bat dau s = o + N t, o < N, t < n  <=>  s < N n
    qf = torch.empty(S, device=dev); th = 10.0 ** nguong
    for a in range(0, S, lo):
        b = min(a + lo, S); F = xt[a:b + 2 * N - 1].unfold(0, 2 * N, 1)            # (b - a, 2N) khung truot
        qf[a:b] = ((F @ B).abs() < th).float().mean(1)
    return qf.view(n, N).t().contiguous().cpu().numpy()                             # q[o, t] = qf[N t + o]


def kiem(a) -> None:
    import soundfile as sf
    import torch
    import luoi_moi as LM
    D = LM.ds(); by = {}
    for i, w, s, kind in D:
        by.setdefault(s, []).append((i, w))
    print("| nguon | tep | am s | max|Δq| | max|Δz| | z>=3 khop (CPU/GPU) | CPU s | GPU s | RTF GPU |\n|---|---|---|---|---|---|---|---|---|")
    tong_am = tong_g = 0.0
    for s, L_ in by.items():
        rate, N = LM.GT[s]
        for i, w in L_[:a.n]:
            x, sr = sf.read(w, dtype="float64"); assert sr == 16000; am = len(x) / sr
            t0 = time.time(); xu = L.len_tan(x, rate); q0 = L.ma_tran(xu, rate, N); z0 = L.z_cat(q0)["z"]; tc = time.time() - t0
            torch.cuda.synchronize(); t0 = time.time(); xu = L.len_tan(x, rate); q1 = ma_tran_gpu(xu, rate, N); z1 = L.z_cat(q1)["z"]; torch.cuda.synchronize(); tg = time.time() - t0
            dq = float(np.abs(q0 - q1).max()) if q0.size else 0.0; dz = float(np.abs(z0 - z1).max()) if z0.size else 0.0
            k0_, k1_ = int((z0 >= 3).sum()), int((z1 >= 3).sum()); tong_am += am; tong_g += tg
            print(f"| {s} | {i} | {am:.1f} | {dq:.4f} | {dz:.3f} | {k0_} / {k1_} | {tc:.1f} | {tg:.2f} | {tg / am:.4f} |", flush=True)
    print(f"\nRTF GPU tong (gom len_tan CPU + z_cat CPU): {tong_g / tong_am:.4f}; VRAM dinh {torch.cuda.max_memory_allocated() >> 20} MiB")


H = ((48000, 576), (44100, 576), (44100, 1024), (48000, 1024))       # MP3 48k / 44,1k, AAC 44,1k / 48k: DAT TRUOC, khong chon tren nhan


def trich_mu(a) -> None:
    import pickle
    import soundfile as sf
    import luoi_moi as LM
    cd = LM.CD.replace("n1205_luoi", "n1205_luoimu"); os.makedirs(cd, exist_ok=True); out, t0, giay = {}, time.time(), 0.0
    D = LM.ds()
    for k, (i, w, s, _) in enumerate(D):
        x, sr = sf.read(w, dtype="float64"); assert sr == 16000; giay += len(x) / sr; out[i] = []
        for rate, N in H:
            z = L.z_cat(ma_tran_gpu(L.len_tan(x, rate), rate, N))["z"]
            out[i].append((rate, N, N / rate, z.astype(np.float16)))
        if k % 200 == 0:
            print(f"  {k}/{len(D)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s", flush=True)
    p = os.path.join(cd, "all.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich_mu: {len(D)} tep, {giay:.0f} s am, {time.time() - t0:.0f} s (RTF {(time.time() - t0) / giay:.4f}, 4 gia thuyet) -> {p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["kiem", "trich_mu"]); ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--en", action="store_true")
    a = ap.parse_args(); {"kiem": kiem, "trich_mu": trich_mu}[a.cmd](a)
