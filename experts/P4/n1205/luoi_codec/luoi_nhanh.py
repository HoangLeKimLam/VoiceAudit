# -*- coding: utf-8 -*-
"""05/12 toi (reopen dieu kien 2 cua #474: RTF luoi << 0,01): ma_tran (q[o, t]) CUNG dinh nghia voi luoi.ma_tran / luoi_gpu.ma_tran_gpu, chay CPU 1 luong.
Khung bat dau o + N t dai 2N = hai khoi N lien tiep -> x[o : o + N (n + 1)].reshape(n + 1, N): gap TDAC (luoi.mdct_khung) tinh thang tren khoi, khong chep 2N.
  cach "dct": DCT-IV ca N bin (scipy, float32) roi lay dai k0..k1;  cach "mm": nhan ma tran chi dai k0..k1 (float32 BLAS) — cung cong thuc luoi_gpu.
  kiem --n K --dai D : so z (luoi.z_cat tren q nhanh) voi cache n1205_luoimu (z cua luoi_gpu) tren K tep natvi + D tep dai bo thuc te; RTF tung buoc
  do --wav W [--giay G] : RTF tung buoc x 4 gia thuyet tren mot tep (cat G giay dau neu G > 0)
  truoc --wav W --giay G [--fp64] : TRUOC (luoi.ma_tran fp64, luoi_gpu.ma_tran_gpu chay CPU) vs SAU, tung gia thuyet"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import luoi as L  # noqa: E402

H = ((48000, 576), (44100, 576), (44100, 1024), (48000, 1024))       # = luoi_gpu.H


def coso(rate: int, N: int, f0: float = 3000.0, f1: float = 7500.0):
    k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N)
    w = np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N))
    nn = np.arange(N)[:, None]; k = np.arange(k0, k1)[None]
    Bk = (np.sqrt(2 / N) * np.cos(np.pi / N * (nn + 0.5) * (k + 0.5))).astype(np.float32)   # DCT-IV ortho, chi cot k0..k1
    return k0, k1, w.astype(np.float32), Bk


def ma_tran_nhanh(x: np.ndarray, rate: int, N: int, cach: str = "mm", nguong: float = -4.0) -> np.ndarray:
    from scipy.fft import dct
    k0, k1, w, Bk = coso(rate, N); n = (len(x) - 3 * N) // N; h = N // 2; th = np.float32(10.0 ** nguong)
    if n < 1:
        return np.zeros((N, max(n, 0)), np.float32)
    x = x.astype(np.float32); q = np.empty((N, n), np.float32)
    wa, wb, wc, wd = w[:h], w[h:N][::-1], w[N:N + h], w[N + h:]
    for o in range(N):
        b_ = x[o:o + N * (n + 1)].reshape(n + 1, N)
        u = np.empty((n, N), np.float32)                                        # = luoi.mdct_khung: [-c_r - d, a - b_r] tren khung da nhan cua so
        u[:, :h] = -(b_[1:, :h] * wc)[:, ::-1] - b_[1:, h:] * wd
        u[:, h:] = b_[:-1, :h] * wa - b_[:-1, h:][:, ::-1] * wb
        X = u @ Bk if cach == "mm" else dct(u, type=4, axis=1, norm="ortho", workers=1)[:, k0:k1]
        q[o] = (np.abs(X) < th).mean(1)
    return q


def buoc(x16: np.ndarray, cach: str) -> tuple:
    """-> ([(rate, N, z)], {buoc: giay}) cho 4 gia thuyet."""
    t = {"len_tan": 0.0, "ma_tran": 0.0, "z_cat": 0.0}; out = []
    for rate, N in H:
        t0 = time.perf_counter(); xu = L.len_tan(x16, rate); t1 = time.perf_counter(); q = ma_tran_nhanh(xu, rate, N, cach); t2 = time.perf_counter()
        z = L.z_cat(q)["z"]; t3 = time.perf_counter()
        t["len_tan"] += t1 - t0; t["ma_tran"] += t2 - t1; t["z_cat"] += t3 - t2; t[f"{rate}/{N}"] = t3 - t0; out.append((rate, N, z))
    return out, t


def do(a) -> None:
    import soundfile as sf
    x, sr = sf.read(a.wav, dtype="float64"); assert sr == 16000
    if a.giay > 0:
        x = x[: int(a.giay * sr)]
    am = len(x) / sr; _, t = buoc(x, a.cach)
    print(f"{os.path.basename(a.wav)} {am:.1f} s, cach {a.cach}: " + ", ".join(f"{k} {v:.2f} s (RTF {v / am:.4f})" for k, v in t.items())
          + f"; TONG RTF {(t['len_tan'] + t['ma_tran'] + t['z_cat']) / am:.4f}", flush=True)


def truoc(a) -> None:
    """TRUOC vs SAU tren G giay dau cua mot tep, 1 luong, tung gia thuyet: luoi.ma_tran (CPU fp64, ma dinh gia goc), luoi_gpu.ma_tran_gpu tren CPU
    (= ma san pham hien tai, torch fp32), ma_tran_nhanh; max|Δz| cua nhanh so ma_tran_gpu."""
    import soundfile as sf
    import torch
    import luoi_gpu as LG
    torch.set_num_threads(1)
    x, sr = sf.read(a.wav, dtype="float64"); x = x[: int(a.giay * sr)] if a.giay > 0 else x; am = len(x) / sr
    print(f"{os.path.basename(a.wav)} {am:.1f} s (1 luong)\n\n| gia thuyet | len_tan | luoi.ma_tran fp64 | ma_tran_gpu (CPU) | ma_tran_nhanh | z_cat | max|Δz| nhanh vs gpu-ma |\n|---|---|---|---|---|---|---|")
    for rate, N in H:
        t0 = time.perf_counter(); xu = L.len_tan(x, rate); t1 = time.perf_counter()
        q0 = L.ma_tran(xu, rate, N) if a.fp64 else None; t2 = time.perf_counter()
        q1 = LG.ma_tran_gpu(xu, rate, N, dev="cpu"); t3 = time.perf_counter(); q2 = ma_tran_nhanh(xu, rate, N, a.cach); t4 = time.perf_counter()
        z1 = L.z_cat(q1)["z"]; t5 = time.perf_counter(); z2 = L.z_cat(q2)["z"]
        r = lambda v: f"{v / am:.4f}"  # noqa: E731
        print(f"| {rate}/{N} | {r(t1 - t0)} | {r(t2 - t1) if a.fp64 else '-'} | {r(t3 - t2)} | {r(t4 - t3)} | {r(t5 - t4)} | {float(np.abs(z1 - z2).max()) if len(z1) else 0.0:.4f} |", flush=True)


def kiem(a) -> None:
    """z nhanh vs z cache (luoi_gpu fp32): max|Δz| ca tep, va so khung z >= 3 / >= 4,25."""
    import pickle
    import soundfile as sf
    KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
    sys.path.insert(0, KHO)
    import luoi_moi as LM
    ref = pickle.load(open(os.path.join(KHO, "experts", "P4", "cache", "n1205_luoimu", "all.pkl"), "rb"))
    D = [x for x in LM.ds() if x[0] in ref]; by = {}
    for i, w, s, _ in D:
        by.setdefault(s, []).append((i, w))
    tep = [x for s in sorted(by) for x in by[s][:: max(1, len(by[s]) // max(a.n, 1))][: a.n]]      # trai deu theo id (moi loai thao tac + tep that)
    import cuc_bo as CB                                                         # muc quyet dinh: zloc (max 4 gia thuyet, +-0,5 s) tai ung vien H6 so Z0 theo fold
    U = CB.ung(); Z = CB.z0_fold({i: [{"hop": h, "z": z} for _, _, h, z in v] for i, v in ref.items()}, U, 0.99)
    UNG = {i: (sorted(set(U[i])), CB.FOLD[i]) for i, _ in tep if i in U}
    if a.dai:                                                                   # tep dai: bo thuc te p4_tepdai_dev_vi (z cache n1205_luoimu_tt)
        import luoi_tt as LT
        import score as S
        R = LT.nap("p4_tepdai_dev_vi"); V = LT.vi_bo("p4_tepdai_dev_vi")
        dai = sorted((i for i in R if i in V), key=lambda i: -len(R[i][0]["z"]) * R[i][0]["hop"])[: a.dai]
        tep += [(i, ("tt", V[i][0], [np.asarray(r["z"], np.float32) for r in R[i]])) for i in dai]
        import tt
        RT = tt.gop_bo("p4_tepdai_dev_vi"); UNG.update({i: (sorted(set(int(x) for x in RT[i]["h6"]["D"])), V[i][2]) for i in dai if RT.get(i, {}).get("h6") is not None})
    print(f"Z0 theo fold: {Z}\n\n| tep | am s | max|Δz| (4 gia thuyet) | khung z≥3 cache/nhanh | khung z≥4,25 cache/nhanh | ung vien: cong cache/nhanh, lech, max|Δ cong| | RTF nhanh |\n|---|---|---|---|---|---|---|", flush=True)
    tong_am = tong_t = dmax = 0.0; lech3 = lech4 = 0; T = {}; QD = np.zeros(4)
    for i, w in tep:
        if isinstance(w, tuple):
            x = S.doc_wav(w[1]).astype(np.float64); zr = w[2]
        else:
            x, sr = sf.read(w, dtype="float64"); assert sr == 16000; zr = [np.asarray(z, np.float32) for _, _, _, z in ref[i]]
        out, t = buoc(x, a.cach); am = len(x) / 16000; tt_ = t["len_tan"] + t["ma_tran"] + t["z_cat"]; tong_am += am; tong_t += tt_
        for k, v in t.items():
            T[k] = T.get(k, 0.0) + v
        d = max(float(np.abs(z.astype(np.float16).astype(np.float32) - r).max()) if len(r) else 0.0 for (_, _, z), r in zip(out, zr))
        c3 = (sum(int((r >= 3).sum()) for r in zr), sum(int((z >= 3).sum()) for _, _, z in out))
        c4 = (sum(int((r >= 4.25).sum()) for r in zr), sum(int((z >= 4.25).sum()) for _, _, z in out))
        dmax = max(dmax, d); lech3 += c3[0] != c3[1]; lech4 += c4[0] != c4[1]
        ts, f = UNG.get(i, ([], 0)); qd = np.zeros(4)
        for t_ in ts:                                                           # = cuc_bo.zloc tren cua so +-0,5 s quanh ung vien
            za = CB.zloc([{"hop": N / r_, "z": r} for (r_, N), r in zip(H, zr)], t_ * 0.02 - 0.5, t_ * 0.02 + 0.5)
            zb = CB.zloc([{"hop": N / r_, "z": z} for r_, N, z in out], t_ * 0.02 - 0.5, t_ * 0.02 + 0.5)
            ca, cb = max(0.0, za - Z[f]), max(0.0, zb - Z[f]); qd += [ca > 0, cb > 0, (ca > 0) != (cb > 0), 0]; qd[3] = max(qd[3], abs(ca - cb))
        QD[:3] += qd[:3]; QD[3] = max(QD[3], qd[3])
        print(f"| {i} | {am:.1f} | {d:.4f} | {c3[0]}/{c3[1]} | {c4[0]}/{c4[1]} | {len(ts)}: {qd[0]:.0f}/{qd[1]:.0f}, {qd[2]:.0f}, {qd[3]:.2f} | {tt_ / am:.4f} |", flush=True)
    print(f"\n{len(tep)} tep, {tong_am:.0f} s am: max|Δz| {dmax:.4f}; tep lech so khung z≥3: {lech3}, z≥4,25: {lech4}; ung vien cong cache/nhanh {QD[0]:.0f}/{QD[1]:.0f}, lech {QD[2]:.0f}, max|Δ cong| {QD[3]:.2f}; RTF nhanh TB {tong_t / tong_am:.4f} ("
          + ", ".join(f"{k} {v / tong_am:.4f}" for k, v in T.items()) + ")", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["kiem", "do", "truoc"]); ap.add_argument("--fp64", action="store_true"); ap.add_argument("--n", type=int, default=12); ap.add_argument("--dai", type=int, default=0)
    ap.add_argument("--wav"); ap.add_argument("--giay", type=float, default=0.0); ap.add_argument("--cach", default="mm", choices=["mm", "dct"])
    a = ap.parse_args(); {"kiem": kiem, "do": do, "truoc": truoc}[a.cmd](a)
