# -*- coding: utf-8 -*-
"""p4_ghep_xoa_v1 1.2.0 — LUOI KHUNG CODEC (khong mo hinh, chi CPU): MULCQG (vi, cot xoa) + LEN (vi LEN7V-R1 / en LEN2, dong sau giai ma).
Ma CHEP NGUYEN tu nguon da do (khong doi thong ke):
  ma_tran_nb / ma_tran_fft  = experts/P4/n1211/r/mdct_nb.py (R3: q trung luoi.ma_tran fp64 tung o; KBD qua tuong quan FFT fp64)
  len_tan / z_cat           = experts/P4/n1205/luoi_codec/luoi.py
  zloc / cong / tang        = experts/P4/n1205/luoi_codec/{cuc_bo.py, luoi_tt.py} (MULCQG: --mu --z0q 0.99 --bo_ghep --lam 1)
  chuan / vit / giu / su_kien = experts/P4/n1209/len2/len2.py (en) + n1209/len4/len4.py (vi: troi D 12, MU 3) + len5/len7 (gia thuyet vi)
  len_dong                  = experts/P4/n1210/chac/tt_cur.py a2x_rows (them dong LEN vao dong A2X; vi R1)
Hang so theo fold (0-4 OOF, 5 ban cuoi): weights/luoi_hang_so.json (Z0, tg_ghep_vi, theta_len; nguon ghi trong tep).
  python luoi.py selftest"""
from __future__ import annotations

import json
import os

import numba as nb
import numpy as np
from scipy.signal import resample_poly

HS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "luoi_hang_so.json"), encoding="utf-8"))
DT = 0.02
H = ((48000, 576), (44100, 576), (44100, 1024), (48000, 1024))          # MULCQG: 4 gia thuyet (luoi_gpu.H), cua so sin
LEN_VI = ((48000, 576, "sin"), (44100, 576, "sin"), (44100, 1024, "sk"))  # LEN7V (len7.py): tep lay zg lon nhat
LEN_EN = (16000, 512, "kbd", 128)                                         # LEN2 (len2.HS["en"] = "16000/512/kbd@128")
G0, BMAX, D_TROI, MU = 10.0, 5.0, 12, 3.0                                 # len2.G0 / BMAX, len4.D / MU
W_R1 = 0.25                                                                # tt_cur.W
C_KHUC = 1 << 16


# ================================================================ q = ti le he so MDCT ~0 theo do lech (R3)
def len_tan(x16: np.ndarray, rate: int) -> np.ndarray:
    if rate == 16000:
        return x16.astype(np.float64)
    g = np.gcd(rate, 16000)
    return resample_poly(x16.astype(np.float64), rate // g, 16000 // g)


def he_so(rate: int, N: int, f0: float = 3000.0, f1: float = 7500.0):
    k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N); k = np.arange(k0, k1)
    g = np.pi * (((N + 1) * (2 * k + 1)) % (8 * N)) / (4 * N); pp, pm = np.pi / (4 * N) + g, np.pi / (4 * N) - g; c = 1.0 / np.sqrt(2 * N)
    a, b = c * np.exp(1j * pp), c * np.exp(-1j * pm); m = np.arange(k0, k1 + 1); r = np.exp(-1j * np.pi * m / N)
    W = np.exp(1j * np.pi / N * np.arange(2 * N))
    return k0, k1, a.real.copy(), a.imag.copy(), b.real.copy(), b.imag.copy(), r.real.copy(), r.imag.copy(), W.real.copy(), W.imag.copy()


@nb.njit(parallel=True, cache=False)
def _dem(x, N, S, k0, K, ar, ai, br, bi, rr, ri, Wr, Wi, th, C):
    cnt = np.empty(S, np.int16); M2 = 2 * N; nk = (S + C - 1) // C
    for kh in nb.prange(nk):
        s0 = kh * C; s1 = min(s0 + C, S)
        Gr = np.zeros(K + 1); Gi = np.zeros(K + 1)
        for j in range(K + 1):
            m = k0 + j; sr = 0.0; si = 0.0; idx = 0
            for i in range(M2):
                v = x[s0 + i]; sr += v * Wr[idx]; si += v * Wi[idx]; idx += m
                if idx >= M2:
                    idx %= M2
            Gr[j] = sr; Gi[j] = si
        for s in range(s0, s1):
            c = 0
            for j in range(K):
                X = (Gr[j + 1] * ai[j] + Gi[j + 1] * ar[j]) - (Gr[j] * bi[j] + Gi[j] * br[j])
                c += abs(X) < th
            cnt[s] = c
            d = x[s + M2] - x[s]
            for j in range(K + 1):
                gr = Gr[j] + d; gi = Gi[j]
                Gr[j] = gr * rr[j] - gi * ri[j]; Gi[j] = gr * ri[j] + gi * rr[j]
    return cnt


def ma_tran_nb(x: np.ndarray, rate: int, N: int, f0: float = 3000.0, f1: float = 7500.0, nguong: float = -4.0) -> np.ndarray:
    """= luoi.ma_tran(x, rate, N) (cua so sin): q (N, n) float32."""
    k0, k1, ar, ai, br, bi, rr, ri, Wr, Wi = he_so(rate, N, f0, f1); K = k1 - k0
    n = (len(x) - 3 * N) // N
    if n < 1:
        return np.zeros((N, max(n, 0)), np.float32)
    cnt = _dem(np.ascontiguousarray(x, np.float64), N, N * n, k0, K, ar, ai, br, bi, rr, ri, Wr, Wi, 10.0 ** nguong, C_KHUC)
    return np.ascontiguousarray((cnt / K).astype(np.float32).reshape(n, N).T)


_FB = {}


def ma_tran_fft(x: np.ndarray, rate: int, N: int, f0: float = 3000.0, f1: float = 7500.0, nguong: float = -4.0) -> np.ndarray:
    """= aac.ma_tran(x, rate, N, "kbd") fp64 (KBD alpha 4) qua tuong quan FFT overlap-save khoi 8N."""
    import scipy.fft as F
    from scipy.signal.windows import kaiser_bessel_derived
    k0, k1 = int(f0 / (rate / 2) * N), int(f1 / (rate / 2) * N); K = k1 - k0; M2 = 2 * N; L = 8 * N; Lb = L - M2 + 1
    n = (len(x) - 3 * N) // N
    if n < 1:
        return np.zeros((N, max(n, 0)), np.float32)
    key = (rate, N, f0, f1)
    if key not in _FB:
        nn_ = np.arange(M2)[:, None]; k = np.arange(k0, k1)[None]
        B = np.sqrt(2 / N) * kaiser_bessel_derived(2 * N, np.pi * 4.0)[:, None] * np.cos(np.pi / N * (nn_ + 0.5 + N / 2) * (k + 0.5))
        _FB[key] = np.conj(F.rfft(B, n=L, axis=0))
    FB = _FB[key]; S = N * n; th = 10.0 ** nguong; cnt = np.empty(S, np.int16); x = np.asarray(x, np.float64)
    for s0 in range(0, S, Lb):
        seg = x[s0:s0 + L]; m = min(Lb, S - s0)
        Y = F.irfft(F.rfft(seg, n=L)[:, None] * FB, n=L, axis=0)[:m]
        cnt[s0:s0 + m] = np.count_nonzero(np.abs(Y) < th, axis=1)
    return np.ascontiguousarray((cnt / K).astype(np.float32).reshape(n, N).T)


# ================================================================ MULCQG: z doi pha (luoi.z_cat) + cong tai dinh xoa (cuc_bo / luoi_tt)
def z_cat(q: np.ndarray, m: int = 25, canh: int = 2) -> np.ndarray:
    """= luoi.z_cat(q)["z"]."""
    N, n = q.shape; z = np.zeros(n, np.float32)
    if n < 2 * m + 2 * canh + 2:
        return z
    med = np.median(q, 0); mad = 1.4826 * np.median(np.abs(q - med), 0); u = np.where(mad > 1e-6, (q - med) / (mad + 1e-6), 0.0)
    C = np.concatenate([np.zeros((N, 1)), np.cumsum(u, 1, dtype=np.float64)], 1); tot = C[:, n]
    ts = np.arange(m + canh, n - m - canh); ST = C[:, ts - canh]; SP = tot[:, None] - C[:, ts + canh + 1]; nT = ts - canh; nP = n - ts - canh - 1
    oT, oP = ST.argmax(0), SP.argmax(0); j = np.arange(len(ts))
    z1 = (ST[oT, j] - ST[oP, j]) / np.sqrt(2 * nT); z2 = (SP[oP, j] - SP[oT, j]) / np.sqrt(2 * nP)
    z[ts] = np.minimum(z1, z2)
    return z


def zloc(rs, t0, t1):
    """= cuc_bo.zloc: max z trong [t0, t1] (s) qua cac gia thuyet rs [{"hop", "z"}]."""
    best = 0.0
    for r in rs:
        a_, b_ = max(int(t0 / r["hop"]), 0), int(t1 / r["hop"]) + 1; w = np.asarray(r["z"], np.float32)[a_:b_]
        best = max(best, float(w.max()) if len(w) else 0.0)
    return best


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cong(c0, c, d, add) -> bool:
    """= cuc_bo.cong: logit c0[d] + add; 2 khung ke nhan ty le. Ghi vao c."""
    if add <= 0 or c0[d] <= 0:
        return False
    p = float(1 / (1 + np.exp(-(lg(c0[d]) + add))))
    if p > c[d]:
        c[d] = p
        for e in (-1, 1):
            if 0 <= d + e < len(c):
                c[d + e] = max(c[d + e], min(c0[d + e] * p / c0[d], p))
    return True


def tang(c0: np.ndarray, D, rs: list, z0: float, pg: np.ndarray | None, tg: float, n: dict | None = None) -> np.ndarray:
    """= luoi_tt.tang (vong trong cuc_bo.dung, lam 1, --bo_ghep): tai moi dinh t cua D: d = argmax c0 trong t +-2 khung;
    bo neu pg (cot ghep) trong d +-0,5 s >= tg; nguoc lai logit c0[d] + max(0, zloc(d +-0,5 s) - z0). c0 KHONG bi ghi."""
    c = np.asarray(c0, np.float32).copy(); c0 = c.copy(); T = len(c); n = {} if n is None else n
    for t in sorted(set(int(x) for x in D)):
        lo, hi = max(t - 2, 0), min(t + 3, T)
        if lo >= hi:
            continue
        d = lo + int(np.argmax(c0[lo:hi])); add = max(0.0, zloc(rs, d * DT - 0.5, d * DT + 0.5) - z0); n["ung"] = n.get("ung", 0) + 1
        if pg is not None and pg[max(d - int(0.5 / DT), 0): d + int(0.5 / DT) + 1].max() >= tg:
            n["bo_ghep"] = n.get("bo_ghep", 0) + 1; continue
        n["cong"] = n.get("cong", 0) + cong(c0, c, d, add)
    return c


# ================================================================ LEN: Viterbi tren do lech luoi (len2 / len4)
def chuan(q):
    med = np.median(q, 0); mad = 1.4826 * np.median(np.abs(q - med), 0)
    u = np.where(mad > 1e-6, (q - med) / (mad + 1e-6), 0.0)
    return u, float(u.sum(1).max() / np.sqrt(max(int((mad > 1e-6).sum()), 1)))


def vit_en(u, lam):
    """= len2.vit: duong trang thai toi da sum u[o_t, t] - lam * so lan doi."""
    N, n = u.shape; V = u[:, 0].astype(np.float64); stay = np.ones((n, N), bool); bp = np.zeros(n, np.int64)
    for t in range(1, n):
        b = int(np.argmax(V)); sw = V[b] - lam; st = V >= sw
        stay[t] = st; bp[t] = b; V = np.where(st, V, sw) + u[:, t]
    o = int(np.argmax(V)); path = np.empty(n, np.int64)
    for t in range(n - 1, -1, -1):
        path[t] = o
        if not stay[t, o]:
            o = int(bp[t])
    return path


def giu_en(u, path):
    """= len2.giu voi KAPPA None."""
    cp = np.flatnonzero(np.diff(path) != 0) + 1; seg = np.split(np.arange(len(path)), cp); o = [int(path[s[0]]) for s in seg]
    return seg, o, [False] + [True] * (len(seg) - 1)


def _cd(a, b, N):
    d = np.abs(a - b) % N
    return np.minimum(d, N - d)


def vit_vi(u, lam):
    """= len4.vit: troi |d| <= D_TROI mau / khung gia MU; nhay > D_TROI gia lam."""
    from scipy.ndimage import maximum_filter1d
    N, n = u.shape; V = u[:, 0].astype(np.float64); Hh = np.empty((n, N)); code = np.zeros((n, N), np.int8); bp = np.zeros(n, np.int64)
    for t in range(1, n):
        Hh[t - 1] = V; M = maximum_filter1d(V, 2 * D_TROI + 1, mode="wrap") - MU; b = int(np.argmax(V)); J = V[b] - lam
        c = np.where(V >= M, 0, 1); W = np.maximum(V, M); c = np.where(W >= J, c, 2); W = np.maximum(W, J)
        code[t] = c; bp[t] = b; V = W + u[:, t]
    o = int(np.argmax(V)); path = np.empty(n, np.int64); ks = np.arange(-D_TROI, D_TROI + 1)
    for t in range(n - 1, -1, -1):
        path[t] = o
        if t == 0:
            break
        if code[t, o] == 1:
            o = int((o + ks[np.argmax(Hh[t - 1][(o + ks) % N])]) % N)
        elif code[t, o] == 2:
            o = int(bp[t])
    return path


def giu_vi(u, path):
    """= len4.giu."""
    N = u.shape[0]; cp = np.flatnonzero(_cd(path[1:], path[:-1], N) > D_TROI) + 1; seg = np.split(np.arange(len(path)), cp)
    return seg, [int(path[s[0]]) for s in seg], [False] + [True] * (len(seg) - 1)


def su_kien(seg, o, keep, hop):
    """= len2.su_kien -> [("ghep", t1, t2) | ("xoa", t, t)] (giay)."""
    ev, j = [], 1
    while j < len(seg):
        if not keep[j]:
            j += 1; continue
        if j + 1 < len(seg) and keep[j + 1] and len(seg[j]) * hop <= BMAX and o[j - 1] != o[j] != o[j + 1]:
            ev.append(("ghep", seg[j][0] * hop, (seg[j][-1] + 1) * hop)); j += 2
        else:
            ev.append(("xoa", seg[j][0] * hop, seg[j][0] * hop)); j += 1
    return ev


# ================================================================ chay ca tep (TRUOC khi nap mo hinh)
def truoc(x16: np.ndarray, lang: str, fold: int = 5) -> dict:
    """{"z": [{"hop", "z" f16}] x 4 (MULCQG, chi vi), "len": [(typ, t1, t2)], "zg": zg LEN} — khong can mo hinh; mang q / u giai phong khi xong.
    vi: q sin cua 3 gia thuyet MULCQG dung lai cho LEN7V (44,1k/1024 «sk» = max(sin, KBD))."""
    lang = str(lang or "")[:2]; out = {"z": [], "len": [], "zg": 0.0}
    if lang == "vi":
        best = None
        for rate, N in H:
            xu = len_tan(x16, rate); q = ma_tran_nb(xu, rate, N)
            out["z"].append({"hop": N / rate, "z": z_cat(q).astype(np.float16)})
            loai = next((w for r_, n_, w in LEN_VI if (r_, n_) == (rate, N)), None)
            if loai is not None:
                if loai == "sk":
                    q = np.maximum(q, ma_tran_fft(xu, rate, N))
                u, zg = chuan(q)
                if best is None or zg > best[0]:
                    best = (zg, u, N / rate)
            del q, xu
        vit, giu = vit_vi, giu_vi
    elif lang == "en":
        rate, N, _, F = LEN_EN; q = ma_tran_fft(len_tan(x16, rate), rate, N); q = q.reshape(N // F, F, q.shape[1]).max(0)
        u, zg = chuan(q); best = (zg, u, N / rate); del q
        vit, giu = vit_en, giu_en
    else:
        return out
    zg, u, hop = best; out["zg"] = zg
    if zg >= G0:
        out["len"] = [(t, float(a), float(b)) for t, a, b in su_kien(*giu(u, vit(u, HS["theta_len"][lang][str(fold)])), hop)]
    return out


def mulcqg(c1: np.ndarray, D, L: dict, c_ghep: np.ndarray, fold: int = 5, n: dict | None = None) -> np.ndarray:
    """cot xoa vi sau MULCQG (che do san pham = harness bo thuc te: bo_ghep theo cot ghep P4 truoc MEPD + nguong ghep vi tg_ghep_vi[fold])."""
    if not L["z"]:
        return np.asarray(c1, np.float32)
    return tang(c1, D, L["z"], HS["Z0"][str(fold)], np.asarray(c_ghep, np.float32), HS["tg_ghep_vi"][str(fold)], n)


# ================================================================ LEN sau giai ma (P0 goi)
GH = {"level2": "03_ghep_giong_that", "kind": "segment", "p": 1.0, "via": "ranh_gioi_ghep"}
XO = {"level2": "03_ghep_giong_that", "kind": "segment", "p": 1.0, "via": "ranh_gioi_xoa"}


def len_dong(rows: list, ev: list, P: np.ndarray, tg: float, tx: float, lang: str) -> tuple:
    """= tt_cur.a2x_rows (phan them LEN) cho MOT tep. rows: dong A2X (+ A1R) cua tep; ev: truoc(...)["len"];
    P (T, >= 2): cot bien fuse9 (0 ghep, 1 xoa) cua P0; tg / tx: nguong kenh ghep / xoa cua P0 (lang, fold) — chi dung cho R1 (vi).
    vi R1: su kien «xoa» ma max(P[:, 0] - tg) >= max(P[:, 1] - tx) trong t +- 0,25 s -> bo. Su kien ghep: bo neu da co dong ghep doan chong +-0,5 s;
    su kien xoa: dong [t - 0,25; t + 0,25], bo neu da co dong xoa cach <= 0,5 s (req_check.joint_dist).
    -> (rows moi da sap theo start, so dong them). Tep co dong them ma ket luan 01 / 02 -> P0 doi thanh 03 (nhu chac.cham)."""
    from v6.natural import req_check as RC
    rows = list(rows or []); k = 0; P = np.asarray(P, np.float32)
    for typ, t1, t2 in ev:
        if lang == "vi" and typ == "xoa":
            a_, b_ = max(int((t1 - W_R1) / DT), 0), min(int((t1 + W_R1) / DT) + 1, len(P))
            if b_ > a_ and float((P[a_:b_, 0] - tg).max()) >= float((P[a_:b_, 1] - tx).max()):
                continue
        if typ == "ghep":
            if any(RC.row_type(x) == "ghep" and RC.is_segment(x) and float(x["start"]) <= t2 + 0.5 and float(x["end"]) >= t1 - 0.5 for x in rows):
                continue
            rows.append({**GH, "start": t1, "end": t2})
        else:
            if any(RC.row_type(x) == "xoa" and RC.is_segment(x) and RC.joint_dist(t1, x) <= 0.5 for x in rows):
                continue
            rows.append({**XO, "start": max(0.0, t1 - 0.25), "end": t1 + 0.25})
        k += 1
    return (sorted(rows, key=lambda x: float(x["start"]) if x.get("start") is not None else -1) if k else rows), k


# ================================================================ MK1 sau LEN (P0 goi; tep vi)
TOL_MK, KC_MK = 0.5, 15                                                    # n1211/w/w.py TOL, find_peaks distance


def mk1(rows: list, g6, lang: str, fold: int = 5, n: dict | None = None) -> list:
    """= n1211/wg/tt_wg.py mk1 (W45): tep vi, moi dong ranh_gioi_ghep (doan) doi TOI DA mot mep toi dinh G6 manh hon:
    dinh g6 (find_peaks distance 15) cach mep 0,5 < |t - E| <= W, nam trong dong (cach mep kia > 0,2 s), loi = g6[dinh] - max g6 quanh mep +-0,1 s >= m;
    chon mep / dinh loi lon nhat. (W, m) = HS["mk1"][fold]. g6: score_file(...)["g6"] (logit day). en / thieu g6 -> giu nguyen."""
    from scipy.signal import find_peaks
    from v6.natural import req_check as RC
    if lang != "vi" or g6 is None or not rows:
        return list(rows or [])
    W, m = HS["mk1"][str(fold)]; g = np.asarray(g6, np.float64)
    pk, _ = find_peaks(np.r_[-np.inf, g, -np.inf], distance=KC_MK); pk = pk - 1; tp = (pk + 0.5) * DT; out = []
    for x in rows:
        if not (x.get("via") == "ranh_gioi_ghep" and RC.is_segment(x)):
            out.append(x); continue
        a0, a1 = float(x["start"]), float(x["end"]); best = None
        for E, ok in ((a0, tp < a1 - 0.2), (a1, tp > a0 + 0.2)):
            sE = float(g[max(0, int((E - 0.1) / DT)):int((E + 0.1) / DT) + 1].max(initial=-np.inf))
            c = ok & (np.abs(tp - E) > TOL_MK) & (np.abs(tp - E) <= W)
            if c.any():
                k = int(np.argmax(np.where(c, g[pk], -np.inf))); gain = float(g[pk[k]]) - sE
                if gain >= m and (best is None or gain > best[0]):
                    best = (gain, E == a0, float(tp[k]))
        if n is not None:
            n["ghep"] = n.get("ghep", 0) + 1; n["doi"] = n.get("doi", 0) + (best is not None)
        out.append(x if best is None else {**x, ("start" if best[1] else "end"): best[2]})
    return out


def selftest() -> None:
    rng = np.random.default_rng(0)
    for rate, N in ((48000, 576), (44100, 1024)):                          # q nb == MDCT truc tiep (cua so sin) tung o
        x = rng.standard_normal(N * 12) * 0.05; x[N * 3:N * 5] *= 1e-6; q = ma_tran_nb(x, rate, N); n = q.shape[1]
        w = np.sin(np.pi * (np.arange(2 * N) + 0.5) / (2 * N)); k0, k1 = int(3000 / (rate / 2) * N), int(7500 / (rate / 2) * N)
        nn_ = np.arange(2 * N)[:, None]; B = np.sqrt(2 / N) * w[:, None] * np.cos(np.pi / N * (nn_ + 0.5 + N / 2) * (np.arange(k0, k1)[None] + 0.5))
        ref = np.array([[np.mean(np.abs(x[o + N * t:o + N * t + 2 * N] @ B) < 1e-4) for t in range(n)] for o in range(N)], np.float32)
        assert (q == ref).all() and q.max() > 0, (rate, N)
    c0 = np.zeros(200, np.float32); c0[100] = 0.5; c0[99] = c0[101] = 0.25; rs = [{"hop": 0.02, "z": np.zeros(200, np.float32)}]; rs[0]["z"][110] = 6.0
    c = tang(c0, [101], rs, 4.0, None, 1.0); p = 1 / (1 + np.exp(-2.0))                 # d = 100, z 6 cach 0,2 s -> logit + 2
    assert abs(c[100] - p) < 1e-6 and abs(c[99] - p / 2) < 1e-6 and c0[100] == 0.5
    pg = np.zeros(200, np.float32); pg[120] = 0.999
    assert (tang(c0, [101], rs, 4.0, pg, 0.99) == c0).all() and (tang(c0, [101], rs, 7.0, None, 1.0) == c0).all()   # bo_ghep / z < Z0
    u = rng.standard_normal((128, 300)); u[5, :100] += 3; u[40, 100:130] += 3; u[77, 130:] += 3                    # = len2 "thu"
    assert su_kien(*giu_en(u, vit_en(u, 20.0)), 0.1) == [("ghep", 10.0, 13.0)]                             # doan giua 3 s <= BMAX
    assert su_kien(*giu_en(u, vit_en(u, 20.0)), 1.0) == [("xoa", 100.0, 100.0), ("xoa", 130.0, 130.0)]          # 30 s > BMAX: hai lan doi
    assert all(str(f) in HS[k] for k in ("Z0", "tg_ghep_vi") for f in range(6)) and all(str(f) in HS["theta_len"][lg_] for lg_ in ("vi", "en") for f in range(6))
    g6 = np.zeros(1000); g6[[300, 470]] = [6.0, 9.0]; r = {**GH, "start": 5.0, "end": 10.0}; n = {}                  # MK1: mep 5,0 -> dinh 470 (9,41 s)?
    assert mk1([r], g6, "en") == [r] and mk1([r], None, "vi") == [r] and HS["mk1"]["5"] == [2.0, 4.0]
    o = mk1([r, {**XO, "start": 1.0, "end": 1.5}], g6, "vi", 5, n)                  # mep dau 5,0: dinh 6,01 s (300) cach 1,01 <= W 2, loi 6 >= 4; mep cuoi 10,0: 9,41 s cach 0,59, loi 9
    assert o[0]["start"] == 5.0 and abs(o[0]["end"] - 9.41) < 1e-9 and o[1]["start"] == 1.0 and n == {"ghep": 1, "doi": 1}, (o, n)
    print("p4_ghep_xoa_v1.luoi selftest dat")


if __name__ == "__main__":
    selftest()
