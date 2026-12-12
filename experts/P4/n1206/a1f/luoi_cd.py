# -*- coding: utf-8 -*-
"""06/12 A1F (lanes/P4/moi_0612/BAO_A1F.md): q[o, t] CUNG dinh nghia luoi.ma_tran (fp64) bang MDCT TRUOT qua cong don, CPU 1 luong, chi numpy.
Cua so sin x cos MDCT = tong 2 sin => X(s, k) = Im(P_k(s) D_{k+1}(s) - Q_k(s) D_k(s)) / sqrt(2N), D_m(s) = sum_{i=s}^{s+2N-1} x[i] e^{j pi m i / N}
(DFT chu nhat truot, chi m = k0..k1). D_m(s+1) = D_m(s) + (x[s+2N] - x[s]) e^{j pi m s / N}: cumsum cua tin hieu da qua comb (bi chan, khong troi).
P, Q tuan hoan 2N theo s. Chi phi O(so mau x (K+1)), khong nhan voi so do lech. z = luoi.z_cat NGUYEN BAN (ca tep).
  tu_kiem                      : |X| so luoi.mdct_khung, q so luoi.ma_tran tren tin hieu gia
  chinh_xac --n K              : K tep natvi / nguon: q, z so luoi.ma_tran + z_cat (fp64, ma dinh gia goc)
  kiem --n K --dai D           : = luoi_nhanh.kiem (79 ung vien) + chay lai luoi_nhanh tren cung tep: quyet dinh cd / nhanh / cache, max|dz|
  do --wav W                   : RTF ca tep va ban cua so (do lech gia), CPU (process_time) + tuong, theo khau"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
LC = os.path.join(KHO, "experts", "P4", "n1205", "luoi_codec")
sys.path.insert(0, LC)
import luoi as L  # noqa: E402

H = ((48000, 576), (44100, 576), (44100, 1024), (48000, 1024))       # = luoi_gpu.H
_BANG = {}


def bang(rate: int, N: int, f0: float = 3000.0, f1: float = 7500.0):
    """-> k0, k1, E (2N, K+1) = e^{j pi m v / N}, P, Q (2N, K) da nhan 1 / sqrt(2N). Pha giam bang so nguyen (mod 2N / 8N)."""
    key = (rate, N, f0, f1)
    if key not in _BANG:
        k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N); M2 = 2 * N
        v = np.arange(M2)[:, None]; m = np.arange(k0, k1 + 1)[None]; k = np.arange(k0, k1)[None]
        E = np.exp(1j * np.pi / N * ((v * m) % M2))
        g = np.pi * (((N + 1) * (2 * k + 1)) % (8 * N)) / (4 * N)                     # pi (1/2 + N/2)(k + 1/2) / N  (mod 2 pi)
        pp, pm = np.pi / (4 * N) + g, np.pi / (4 * N) - g                              # phi+, phi-
        c = 1.0 / np.sqrt(M2)
        P = c * np.exp(1j * (pp - np.pi / N * ((v * (k + 1)) % M2)))
        Q = c * np.exp(-1j * (pm + np.pi / N * ((v * k) % M2)))
        _BANG[key] = (k0, k1, E, P, Q)
    return _BANG[key]


def ma_tran_cd(x: np.ndarray, rate: int, N: int, f0: float = 3000.0, f1: float = 7500.0, nguong: float = -4.0, B: int = 0, t: dict | None = None) -> np.ndarray:
    """= luoi.ma_tran(x, rate, N): q (N, n) float32 (view chuyen vi cua (n, N)). t: cong don thoi gian CPU {'cong_don', 'x_nguong'}."""
    k0, k1, E, P, Q = bang(rate, N, f0, f1); K = k1 - k0; M2 = 2 * N
    n = (len(x) - 3 * N) // N
    if n < 1:
        return np.zeros((N, max(n, 0)), np.float32)
    S = N * n; x = np.asarray(x, np.float64); dd = x[M2:M2 + S] - x[:S]               # comb: x[s + 2N] - x[s]
    B = B or (N // 4); assert N % B == 0
    th = 10.0 ** nguong; cnt = np.empty(S, np.int32); car = x[:M2] @ E                # D(0) truc tiep
    Y = np.empty((B, K + 1), np.complex128); Z = np.empty((B, K), np.complex128); W = np.empty((B, K), np.complex128)
    pc = time.process_time; ta = tb = 0.0
    for s0 in range(0, S, B):
        c0 = pc(); v0 = s0 % M2
        Y[0] = car
        np.multiply(dd[s0:s0 + B - 1, None], E[v0:v0 + B - 1], out=Y[1:])
        np.cumsum(Y, axis=0, out=Y)                                                    # Y[p] = D(s0 + p)
        car = Y[B - 1] + dd[s0 + B - 1] * E[v0 + B - 1]
        c1 = pc()
        np.multiply(P[v0:v0 + B], Y[:, 1:], out=Z); np.multiply(Q[v0:v0 + B], Y[:, :-1], out=W); np.subtract(Z, W, out=Z)
        cnt[s0:s0 + B] = np.count_nonzero(np.abs(Z.imag) < th, axis=1)
        tb += pc() - c1; ta += c1 - c0
    if t is not None:
        t["cong_don"] = t.get("cong_don", 0.0) + ta; t["x_nguong"] = t.get("x_nguong", 0.0) + tb
    return (cnt / K).astype(np.float32).reshape(n, N).T                               # q[o, t] = q_s[N t + o]


def buoc(x16: np.ndarray, B: int = 0) -> tuple:
    """-> ([(rate, N, z)], {khau: giay CPU}) cho 4 gia thuyet. Khau: len_tan, cong_don, x_nguong, z_cat (+ tuong)."""
    t = {"len_tan": 0.0, "cong_don": 0.0, "x_nguong": 0.0, "z_cat": 0.0}; out = []; pc = time.process_time; w0 = time.perf_counter()
    for rate, N in H:
        c0 = pc(); xu = L.len_tan(x16, rate); c1 = pc(); q = ma_tran_cd(xu, rate, N, B=B, t=t); c2 = pc(); z = L.z_cat(q)["z"]; c3 = pc()
        t["len_tan"] += c1 - c0; t["z_cat"] += c3 - c2; t[f"{rate}/{N}"] = c3 - c0; out.append((rate, N, z))
    t["tuong"] = time.perf_counter() - w0
    return out, t


def tu_kiem() -> None:
    rng = np.random.default_rng(0)
    for rate, N in H:
        x = rng.standard_normal(N * 12) * 0.05; x[N * 5:N * 7] *= 1e-6                 # co doan gan 0 de q khac 0
        k0, k1 = int(3000 / (rate / 2) * N), int(7500 / (rate / 2) * N); w = np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N))
        s = np.array([0, 1, 7, N - 1, N, 3 * N + 5, 5 * N + 3]); ref = L.mdct_khung(x[s[:, None] + np.arange(2 * N)] * w)[:, k0:k1]
        q0 = L.ma_tran(x, rate, N); q1 = ma_tran_cd(x, rate, N, B=N // 4); q2 = ma_tran_cd(x, rate, N, B=N)
        _, _, E, P, Q = bang(rate, N)                                                    # cong thuc tich -> tong, D tinh truc tiep (khong cumsum)
        D = np.stack([x[si:si + 2 * N] @ E[np.arange(si, si + 2 * N) % (2 * N)] for si in s])
        X = (P[s % (2 * N)] * D[:, 1:] - Q[s % (2 * N)] * D[:, :-1]).imag
        print(f"{rate}/{N}: max||X| - |mdct_khung|| {np.abs(np.abs(X) - np.abs(ref)).max():.2e} (|X| max {np.abs(ref).max():.2f}); "
              f"q lech luoi.ma_tran: B=N/4 {int((q0 != q1).sum())}, B=N {int((q0 != q2).sum())} / {q0.size}, q>0 {int((q0 > 0).sum())}", flush=True)
        assert np.abs(np.abs(X) - np.abs(ref)).max() < 1e-10 and (q0 == q1).all() and (q0 == q2).all()
    print("tu_kiem OK")


MAT = 0.1598      # ung vien H6 khac nhau / giay am (cache/n1113_h6i8/ung.pkl tren 1 932 tep luoi natvi, 17 369 s; do 06/12 19:45 truoc khi do RTF)
CTX = 25 + 2 + 1  # khung ngu canh z_cat (m + canh + 1) moi phia ngoai +-0,5 s


def cua_so(x16: np.ndarray, tam: list, t: dict | None = None) -> list:
    """BAN CUA SO (thong ke KHAC — z_cat cuc bo, chi do nhay / gia): voi moi gia thuyet, hop cac doan [c - 0,5 - CTX hop, c + 0,5 + CTX hop] quanh
    tam c (giay); tren moi doan: len_tan + ma_tran_cd + z_cat rieng. -> [(rate, N, [(giay dau doan, z)])]."""
    out = []; pc = time.process_time; dur = len(x16) / 16000
    for rate, N in H:
        hop = N / rate; e = 0.5 + CTX * hop; seg = []
        for c in sorted(tam):
            a, b = max(c - e, 0.0), min(c + e, dur)
            if seg and a <= seg[-1][1]:
                seg[-1][1] = max(seg[-1][1], b)
            else:
                seg.append([a, b])
        zs = []
        for a, b in seg:
            c0 = pc(); xu = L.len_tan(x16[int(a * 16000):int(np.ceil(b * 16000))], rate); c1 = pc()
            q = ma_tran_cd(xu, rate, N, t=t); c2 = pc(); zs.append((a, L.z_cat(q)["z"])); c3 = pc()
            if t is not None:
                t["len_tan"] = t.get("len_tan", 0.0) + c1 - c0; t["z_cat"] = t.get("z_cat", 0.0) + c3 - c2
        out.append((rate, N, zs))
    return out


def zloc_cs(cs: list, t0: float, t1: float) -> float:
    best = 0.0
    for rate, N, zs in cs:
        hop = N / rate
        for a, z in zs:
            i0, i1 = max(int((t0 - a) / hop), 0), int((t1 - a) / hop) + 1; w = z[i0:max(i1, i0)]     # = cuc_bo.zloc, goc o dau doan
            best = max(best, float(w.max()) if len(w) else 0.0)
    return best


def chinh_xac(a) -> None:
    """K1: q, z ban cd so luoi.ma_tran + luoi.z_cat (fp64, ma dinh gia goc) tren a.n tep / nguon (dau danh sach), cat a.giay giay dau neu > 0."""
    import soundfile as sf
    sys.path.insert(0, KHO)
    import luoi_moi as LM
    by = {}
    for i, w, s, _ in LM.ds():
        by.setdefault(s, []).append((i, w))
    print("| nguon | tep | am s | gia thuyet | o lech q / tong | max|dq| | max|dz| | z>=3 goc/cd |\n|---|---|---|---|---|---|---|---|", flush=True)
    DQ = DZ = 0.0; NL = 0
    for s in sorted(by):
        for i, w in by[s][:: max(1, len(by[s]) // max(a.n, 1))][: a.n]:
            x, sr = sf.read(w, dtype="float64"); assert sr == 16000; x = x[: int(a.giay * sr)] if a.giay > 0 else x
            for rate, N in H:
                xu = L.len_tan(x, rate); q0 = L.ma_tran(xu, rate, N); q1 = ma_tran_cd(xu, rate, N); z0 = L.z_cat(q0)["z"]; z1 = L.z_cat(q1)["z"]
                nl = int((q0 != q1).sum()); dq = float(np.abs(q0 - q1).max()) if q0.size else 0.0; dz = float(np.abs(z0 - z1).max()) if z0.size else 0.0
                NL += nl; DQ = max(DQ, dq); DZ = max(DZ, dz)
                print(f"| {s} | {i} | {len(x) / sr:.1f} | {rate}/{N} | {nl} / {q0.size} | {dq:.4f} | {dz:.4f} | {int((z0 >= 3).sum())}/{int((z1 >= 3).sum())} |", flush=True)
    print(f"\nTONG: o q lech {NL}, max|dq| {DQ:.4f}, max|dz| {DZ:.4f}", flush=True)


def kiem(a) -> None:
    """= luoi_nhanh.kiem (cung tep, cung ung vien, cung Z0 theo fold) + chay lai luoi_nhanh.buoc tren tung tep: quyet dinh cong cd / nhanh / cache,
    max|dz| cd vs nhanh va vs cache; do nhay ban cua so (thong ke khac, KHONG duoc chon)."""
    import pickle
    import soundfile as sf
    sys.path.insert(0, KHO)
    import cuc_bo as CB
    import luoi_moi as LM
    import luoi_nhanh as LN
    ref = pickle.load(open(os.path.join(KHO, "experts", "P4", "cache", "n1205_luoimu", "all.pkl"), "rb"))
    D = [x for x in LM.ds() if x[0] in ref]; by = {}
    for i, w, s, _ in D:
        by.setdefault(s, []).append((i, w))
    tep = [x for s in sorted(by) for x in by[s][:: max(1, len(by[s]) // max(a.n, 1))][: a.n]]
    U = CB.ung(); Z = CB.z0_fold({i: [{"hop": h, "z": z} for _, _, h, z in v] for i, v in ref.items()}, U, 0.99)
    UNG = {i: (sorted(set(U[i])), CB.FOLD[i]) for i, _ in tep if i in U}
    if a.dai:
        import luoi_tt as LT
        import score as S
        R = LT.nap("p4_tepdai_dev_vi"); V = LT.vi_bo("p4_tepdai_dev_vi")
        dai = sorted((i for i in R if i in V), key=lambda i: -len(R[i][0]["z"]) * R[i][0]["hop"])[: a.dai]
        tep += [(i, ("tt", V[i][0], [np.asarray(r["z"], np.float32) for r in R[i]])) for i in dai]
        import tt
        RT = tt.gop_bo("p4_tepdai_dev_vi"); UNG.update({i: (sorted(set(int(x) for x in RT[i]["h6"]["D"])), V[i][2]) for i in dai if RT.get(i, {}).get("h6") is not None})
    print(f"Z0 theo fold: {Z}\n\n| tep | am s | max|dz| cd-nhanh | max|dz| cd-cache | ung vien | cong cache/nhanh/cd/cua so | lat cd-nhanh, cd-cache, cuaso-nhanh | max|d cong| cd-nhanh | RTF CPU cd / nhanh |\n|---|---|---|---|---|---|---|---|---|", flush=True)
    am_t = cd_t = nh_t = dzn = dzc = 0.0; NU = 0; NC = np.zeros(4, int); LAT = np.zeros(3, int); DC = 0.0; T = {}
    for i, w in tep:
        if isinstance(w, tuple):
            x = S.doc_wav(w[1]).astype(np.float64); zr = w[2]
        else:
            x, sr = sf.read(w, dtype="float64"); assert sr == 16000; zr = [np.asarray(z, np.float32) for _, _, _, z in ref[i]]
        am = len(x) / 16000; am_t += am
        out, t = buoc(x); c0 = time.process_time(); onh, _ = LN.buoc(x, "mm"); cn = time.process_time() - c0
        ct = t["len_tan"] + t["cong_don"] + t["x_nguong"] + t["z_cat"]; cd_t += ct; nh_t += cn
        for k, v in t.items():
            T[k] = T.get(k, 0.0) + v
        d1 = max((float(np.abs(z - zn).max()) if len(z) else 0.0) for (_, _, z), (_, _, zn) in zip(out, onh))
        d2 = max((float(np.abs(z.astype(np.float16).astype(np.float32) - r).max()) if len(r) else 0.0) for (_, _, z), r in zip(out, zr))
        dzn = max(dzn, d1); dzc = max(dzc, d2)
        ts, f = UNG.get(i, ([], 0)); cs = cua_so(x, [t_ * 0.02 for t_ in ts]) if ts else []; nc = np.zeros(4, int); lat = np.zeros(3, int); dc = 0.0
        for t_ in ts:
            t0, t1 = t_ * 0.02 - 0.5, t_ * 0.02 + 0.5
            za = CB.zloc([{"hop": N / r_, "z": r} for (r_, N), r in zip(H, zr)], t0, t1)
            zb = CB.zloc([{"hop": N / r_, "z": z} for r_, N, z in onh], t0, t1)
            zc = CB.zloc([{"hop": N / r_, "z": z} for r_, N, z in out], t0, t1)
            zw = zloc_cs(cs, t0, t1)
            ca, cb, cc, cw = (max(0.0, v - Z[f]) for v in (za, zb, zc, zw))
            nc += [ca > 0, cb > 0, cc > 0, cw > 0]; lat += [(cc > 0) != (cb > 0), (cc > 0) != (ca > 0), (cw > 0) != (cb > 0)]; dc = max(dc, abs(cc - cb))
        NU += len(ts); NC += nc; LAT += lat; DC = max(DC, dc)
        print(f"| {i} | {am:.1f} | {d1:.4f} | {d2:.4f} | {len(ts)} | {'/'.join(map(str, nc))} | {', '.join(map(str, lat))} | {dc:.4f} | {ct / am:.4f} / {cn / am:.4f} |", flush=True)
    print(f"\n{len(tep)} tep, {am_t:.0f} s am, {NU} ung vien: cong cache/nhanh/cd/cua so {'/'.join(map(str, NC))}; LAT cd-nhanh {LAT[0]}, cd-cache {LAT[1]}, "
          f"cua so-nhanh {LAT[2]} (do nhay); max|dz| cd-nhanh {dzn:.4f}, cd-cache {dzc:.4f}; max|d cong| cd-nhanh {DC:.4f}; "
          f"RTF CPU cd {cd_t / am_t:.4f} (" + ", ".join(f"{k} {v / am_t:.4f}" for k, v in T.items()) + f"), nhanh {nh_t / am_t:.4f}", flush=True)


def do(a) -> None:
    """RTF tren mot tep (CPU process_time = so chinh, kem tuong): ban CA TEP (= dau ra giao) va ban CUA SO (gia, ung vien gia deu mat do MAT)."""
    import soundfile as sf
    x, sr = sf.read(a.wav, dtype="float64"); assert sr == 16000
    x = x[: int(a.giay * sr)] if a.giay > 0 else x; am = len(x) / sr
    f = lambda t: ", ".join(f"{k} {v / am:.4f}" for k, v in t.items())  # noqa: E731
    _, t = buoc(x, B=a.B); tong = t["len_tan"] + t["cong_don"] + t["x_nguong"] + t["z_cat"]
    print(f"{os.path.basename(a.wav)} {am:.1f} s, B {a.B or 'N/4'}\nCA TEP: RTF CPU {tong / am:.4f} | tuong {t['tuong'] / am:.4f} | {f(t)}", flush=True)
    tam = list((np.arange(int(am * MAT)) + 0.5) / MAT); tc = {}; c0 = time.process_time(); w0 = time.perf_counter(); cs = cua_so(x, tam, tc)
    c1 = time.process_time() - c0; w1 = time.perf_counter() - w0; phu = {f"{r}/{N}": sum(len(z) for _, z in zs) * N / r / am for r, N, zs in cs}
    print(f"CUA SO ({len(tam)} ung vien gia, mat do {MAT}/s, +-(0,5 s + {CTX} khung)): RTF CPU {c1 / am:.4f} | tuong {w1 / am:.4f} | {f(tc)} | phu z theo gia thuyet "
          + ", ".join(f"{k} {v:.3f}" for k, v in phu.items()), flush=True)
    if a.so_nhanh > 0:                                                                # cung job, cung luc: luoi_nhanh vs cd tren G giay dau
        sys.path.insert(0, KHO)
        import luoi_nhanh as LN
        x2 = x[: int(a.so_nhanh * sr)]; am2 = len(x2) / sr; c0 = time.process_time(); onh, _ = LN.buoc(x2, "mm"); cn = time.process_time() - c0
        out, t2 = buoc(x2, B=a.B); cc = t2["len_tan"] + t2["cong_don"] + t2["x_nguong"] + t2["z_cat"]
        dz = max((float(np.abs(z - zn).max()) if len(z) else 0.0) for (_, _, z), (_, _, zn) in zip(out, onh))
        print(f"{am2:.0f} s dau: RTF CPU luoi_nhanh {cn / am2:.4f}, cd {cc / am2:.4f} (x{cn / cc:.1f}); max|dz| cd-nhanh {dz:.4f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["tu_kiem", "chinh_xac", "kiem", "do"])
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--dai", type=int, default=0); ap.add_argument("--wav"); ap.add_argument("--giay", type=float, default=0.0)
    ap.add_argument("--B", type=int, default=0); ap.add_argument("--so_nhanh", type=float, default=0.0)
    a = ap.parse_args()
    if a.cmd == "tu_kiem":
        tu_kiem()
    else:
        globals()[a.cmd](a)
