# -*- coding: utf-8 -*-
"""Hàng 19, ứng viên SPKsc: cùng nhúng cửa sổ trượt của SPKsw (thu19_cuaso_3011, tệp .pkl đã lưu) nhưng gom cụm bằng
Spectral NME-SC (Park et al. 2020, «Auto-tuning spectral clustering for speaker diarization using normalized maximum eigengap»):
số cụm = eigengap lớn nhất của Laplacian trên ma trận cosine đã nhị phân hoá top-p, p tự chọn theo tỉ lệ p / eigengap chuẩn hoá.
Luật chốt TRƯỚC khi xem số (NHAT_KY 2.56): kmax = 8; p ∈ 2..max(2, N // 4); không có ngưỡng t để chỉnh. Cận dưới chồng > 10 % → ≥ 2.
Ít hơn 4 cửa sổ → 1 người (không đủ để tách cụm). Chỉ chọn giữa (emb, W) trên p1_nguoi_v1; hoà → W lớn hơn.
  python thu19_sc_3011.py <wes|ecapa> <W>
"""
from __future__ import annotations

import collections
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uv_3011 as V  # noqa: E402

KMAX = 8


def nme_sc(E: np.ndarray) -> int:
    N = len(E)
    if N < 4:
        return 1
    X = E / np.linalg.norm(E, axis=1, keepdims=True)
    A = X @ X.T
    best = None
    for p in range(2, max(2, N // 4) + 1):
        B = np.zeros_like(A)
        np.put_along_axis(B, np.argsort(-A, axis=1)[:, :p], 1.0, axis=1)
        B = (B + B.T) / 2
        lam = np.sort(np.linalg.eigvalsh(np.diag(B.sum(1)) - B))
        g = np.diff(lam[:min(KMAX, N - 1) + 1])
        r = p / (g.max() / (lam[-1] + 1e-10) + 1e-10)
        if best is None or r < best[0]:
            best = (r, int(np.argmax(g)) + 1)
    return best[1]


def dem(E: np.ndarray, ov: float) -> int:
    return max(1, nme_sc(E) if len(E) else 1, 2 if ov > V.SPK_OV_LB else 1)


def quet(emb: str, W: float) -> dict:
    rows = pickle.load(open(os.path.join(V.RES, f"q3011_sw19_{emb}_{W}.pkl"), "rb"))
    dung, phan_bo = collections.Counter(), collections.defaultdict(collections.Counter)
    for r in rows:
        if r["khac"] or not r["goi"]:
            continue
        n = max(dem(E, ov) for E, ov in r["goi"])
        phan_bo[r["so_nguoi"]][n] += 1
        dung[r["ca"]] += {"accept": n == 1, "canh_bao": 2 <= n <= 4, "04": n > 4}[r["mong_doi"]]
    out = {"emb": emb, "W": W, "cach": "NME-SC", "dung": sum(dung.values()), "n": len(rows), "theo_ca": dict(dung),
           "dem_theo_so_that": {k: dict(sorted(v.items())) for k, v in sorted(phan_bo.items())}}
    json.dump(out, open(os.path.join(V.RES, f"q3011_sc19_{emb}_{W}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


def selftest() -> None:
    rng = np.random.default_rng(0)
    C = rng.normal(size=(3, 64))
    E = np.concatenate([c + 0.05 * rng.normal(size=(8, 64)) for c in C])
    assert nme_sc(E) == 3, nme_sc(E)
    assert nme_sc(E[:16]) == 2, nme_sc(E[:16])
    # ponytail: eigengap không tách tin cậy «1 người» (đồ thị top-p của các vector gần nhau vỡ ngẫu nhiên) — xem số ca 1 người trên dev
    print("thu19_sc selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "selftest":
        selftest()
    else:
        print(json.dumps(quet(sys.argv[1], float(sys.argv[2])), ensure_ascii=False))
