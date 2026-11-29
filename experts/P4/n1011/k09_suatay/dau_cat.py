# -*- coding: utf-8 -*-
"""k09_suatay (10/11) - BO DO DAU CONG CU CAT trong lang -> kenh rieng co ngan sach, gop vao cot xoa cua verify (vft4v / vft4vs1).
Khac lo_chu_v (h09 C1, max-gop 50/50, chi luat V): (1) do GLR cho mo hinh «nhan doc lap» x = g(t) w(t) (fade tuyen tinh / sin / binh phuong,
L 2-50 ms) thay corr bao; (2) them gai du LPC (cat cung), buoc DC, buoc san nhieu / pho giua hai nua lang (ghep khac ban ghi), chuoi so 0;
(3) HOC (HGB, theo fold nguoi noi) tren ca cat SINH TU TEP THAT (khong dung bo cham nao) vs moi cho ngung tep that; (4) ngan sach nho s
chon tren dev (p4_catlang_A, p4_suatay_mophong) + natvi / naten, khong tren bo bao.
  python -m experts.P4.n1011.k09_suatay.dau_cat selftest | smoke
  ... tinh [--bo B ...] [--nat] [--sinh]      -> cache/n1011_k09_suatay/dt_<nhom>.pkl  {id: (t mau, X)}
  ... hoc                                     -> oof/k09_dc.pkl, oof/k09_dc_<bo>.pkl   {id: (T,) float16 xac suat}
  ... cong                                    -> cache/.../CONG.md + cong.json (chon s, cong proxy)
  ... gop --s S --base vft4v [--bo ...]       -> oof/k09_<base>_dc.pkl (+ _<bo>)       {id: (T, 2)} cot 0 ghep base, cot 1 xoa gop
  ... bao --s S                               -> cache/.../BAO.md (bo dev + bo bao, base vs gop, cung nguong DK)"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import zlib

import numpy as np
import soundfile as sf
from scipy.linalg import solve_toeplitz
from scipy.signal import fftconvolve, lfilter

from experts.P4 import common as C
from experts.P4.e2_sua_thuoc import db10, qua0
from experts.P4.lo_chu_v import fk, jobs_bo, pauses
from v6.boundary import detect as D

SR = 16000
THU = int(os.environ.get("K09_GIOI", "0"))              # > 0: chay thu (smoke) tren THU tep moi nhom, ten tep rieng
KHOA = "k09_suatay" + ("_thu" if THU else "")
CDIR = os.path.join(C.P4, "cache", "n1011_k09_suatay") + ("/thu" if THU else "")
LS = (32, 64, 160, 400, 800)                          # nua do rong fade (mau) 2-50 ms
SHAPES = ("lin", "sin", "sq")
GMIN = 0.03
LSB = 1 / 32768
FN = ["llr", "llr_ps", "log2L", "shape", "depth_db", "refLR_db", "spike_db", "spike_w", "dc_z", "split", "lvl_step", "shp_step",
      "pause_s", "relpos", "pause_lvl", "zero_run", "ctype"]
NFD = len(FN)
BO_DEV = ("p4_catlang_A", "p4_suatay_mophong")
BO_BAO = ("p4_catlang_B", "p4_suatay_claude", "p4_xoakhop_mophong", "p4_vangtruoc", "p4_dieukien", "p4_dieukien_kenh",
          "p4_that_ngoai_icsi", "p4_that_ngoai_yodas2")


def _ker():
    out = []
    for L in LS:
        u = np.abs(np.arange(-L, L + 1)) / L
        for sh in SHAPES:
            g = {"lin": u, "sin": np.sin(np.pi / 2 * u), "sq": u ** 2}[sh]
            g = np.maximum(g, GMIN)
            out.append((L, sh, 1 / g ** 2 - 1, float(-np.log(g).sum())))
    return out


KER = _ker()


def _mean_win(cs: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """trung binh p tren [lo, hi) tu tong tich luy cs (cs[0] = 0) (ham thuan)."""
    lo = np.clip(lo, 0, len(cs) - 1); hi = np.clip(hi, 0, len(cs) - 1)
    n = np.maximum(hi - lo, 1)
    return (cs[hi] - cs[lo]) / n


def _refs(cs: np.ndarray, t: np.ndarray, L: int, R: int, ia: int, ib: int) -> tuple:
    """muc nen trai / phai CHI TRONG cho ngung [ia, ib) ngoai +-L (>= 80 mau moi ben, khong thi NaN); s2 = min cac ben hop le (ham thuan)."""
    lo, hi = np.maximum(t - L - R, ia), t - L
    sl = np.where(hi - lo >= 80, (cs[np.clip(hi, 0, len(cs) - 1)] - cs[np.clip(lo, 0, len(cs) - 1)]) / np.maximum(hi - lo, 1), np.nan)
    lo, hi = t + L + 1, np.minimum(t + L + 1 + R, ib)
    sr = np.where(hi - lo >= 80, (cs[np.clip(hi, 0, len(cs) - 1)] - cs[np.clip(lo, 0, len(cs) - 1)]) / np.maximum(hi - lo, 1), np.nan)
    s2 = np.fmin(sl, sr)
    return sl, sr, np.where(np.isnan(s2), np.nan, np.maximum(s2, LSB ** 2))


def pause_cands(x: np.ndarray, a: int, b: int, lvl95: float) -> list:
    """3 ung vien (mau tuyet doi, vec dac trung NFD) trong cho ngung [a, b): day fade GLR tot nhat, gai LPC co lap nhat, diem tach san nhieu."""
    pad = 2 * LS[-1]
    lo, hi = max(0, a - pad), min(len(x), b + pad)
    xr = x[lo:hi].astype(np.float64); p = xr * xr
    cs = np.concatenate([[0.0], np.cumsum(p)])
    ia, ib = a - lo, b - lo                                            # chi so trong xr
    idx = np.arange(ia, ib)
    n = ib - ia
    # (1) fade GLR: LLR(t) = A - sum p w / (2 s2), s2 = min(nen trai, nen phai) ngoai +-L
    best = np.full(n, -np.inf); bL = np.zeros(n, np.int32); bS = np.zeros(n, np.int8)
    for L, sh, w, A in KER:
        R = max(160, 2 * L)
        s2 = _refs(cs, idx, L, R, ia, ib)[2]
        if np.isnan(s2).all():
            continue
        cv = fftconvolve(p, w, "same")[ia:ib]
        llr = np.where(np.isnan(s2), -np.inf, A - cv / (2 * np.nan_to_num(s2, nan=1.0)))
        m = llr > best
        best[m] = llr[m]; bL[m] = L; bS[m] = SHAPES.index(sh)
    # (2) gai du LPC bac 12 (cat cung: buoc dang song -> xung du)
    s = xr[ia:ib]
    iso = np.zeros(n)
    if n >= 400 and np.any(s):
        r = np.correlate(s, s, "full")[n - 1:n + 12]
        if r[0] > 0:
            try:
                ar = solve_toeplitz(r[:12] + 1e-9 * r[0], r[1:13])
                e2 = lfilter(np.r_[1.0, -ar], [1.0], s) ** 2
                ce = np.concatenate([[0.0], np.cumsum(e2)])
                j = np.arange(n)
                loc = (_mean_win(ce, j - 80, j + 81) * 161 - _mean_win(ce, j - 2, j + 3) * 5) / 156
                iso = e2 / np.maximum(loc, 1e-14); iso[:16] = 0
            except np.linalg.LinAlgError:
                pass
    # (3) tach san nhieu: 8 dai log-nang luong khung 10 ms, thong ke Hotelling 2 nua
    nf = n // 160
    split = np.zeros(max(nf, 1)); dvec = np.zeros((max(nf, 1), 8))
    if nf >= 6:
        fr = s[:nf * 160].reshape(nf, 160) * np.hanning(160)
        P = np.abs(np.fft.rfft(fr, axis=1)) ** 2
        ed = np.array([0, 3, 6, 11, 21, 31, 46, 61, 81])               # bin 50 Hz: 0-150-300-550-1050-1550-2300-3050-4000+
        Fb = 10 * np.log10(np.stack([P[:, ed[k]:ed[k + 1]].sum(1) for k in range(8)], 1) + 1e-12)
        for k in range(3, nf - 2):
            d = Fb[:k].mean(0) - Fb[k:].mean(0)
            v = 0.5 * (Fb[:k].var(0).mean() + Fb[k:].var(0).mean()) + 1.0
            split[k] = float(d @ d) * k * (nf - k) / nf / v / 8; dvec[k] = d
    cands = [int(np.argmax(best)), int(np.argmax(iso)) if iso.any() else None, 160 * int(np.argmax(split)) if nf >= 6 else None]
    zero = (xr == 0)
    out = []
    for ct, c in enumerate(cands):
        if c is None:
            continue
        w0, w1 = max(0, c - 32), min(n, c + 33)
        k = int(np.argmax(best[w0:w1])) + w0
        L = int(bL[k]) or LS[0]; R = max(160, 2 * L); t = ia + k
        sl, sr_, s2 = (float(v[0]) for v in _refs(cs, np.array([t]), L, R, ia, ib))
        if np.isnan(s2):                                               # cho ngung qua ngan cho moi L: nen = trung vi p trong cho ngung
            s2 = max(float(np.median(p[ia:ib])), LSB ** 2)
        core = p[max(0, t - L // 8):t + L // 8 + 1].mean()
        sw = iso[w0:w1]; sp = float(sw.max()) if len(sw) else 0.0
        cc = ia + c
        mL, mR = xr[max(0, cc - 80):cc], xr[cc:cc + 80]
        sd = np.sqrt(s2)
        dc = abs(mL.mean() - mR.mean()) / sd * np.sqrt(80) if len(mL) and len(mR) else 0.0
        fi = min(max(c // 160, 0), len(split) - 1)
        d = dvec[fi]
        zz = zero[max(0, t - L):t + L + 1]
        zr = 0
        if zz.any():
            ch = np.diff(np.r_[0, zz.astype(np.int8), 0]); zr = int((np.nonzero(ch == -1)[0] - np.nonzero(ch == 1)[0]).max())
        bk = best[k] if np.isfinite(best[k]) else np.nan
        out.append((lo + cc, np.array([bk, bk / (2 * L + 1), np.log2(max(L, 1)), bS[k], 10 * np.log10(s2 / max(core, LSB ** 2 / 4)),
                                        abs(10 * np.log10(max(sl, LSB ** 2) / max(sr_, LSB ** 2))) if sl == sl and sr_ == sr_ else np.nan, 10 * np.log10(max(sp, 1e-6)),
                                        float((sw > 0.25 * sp).sum()) if sp > 0 else 0.0, dc, split[fi], abs(d.mean()), float(np.linalg.norm(d - d.mean())),
                                        n / SR, c / max(n, 1), 10 * np.log10(np.mean(s * s) + 1e-12) - lvl95, zr / max(L, 1), ct], np.float32)))
    return out


def file_cands(x: np.ndarray, only: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """moi ung vien trong moi cho ngung (hoac chi cac cho ngung `only` = [(a, b)]) -> (t mau (N,), X (N, NFD))."""
    e = db10(x); lvl95 = float(np.percentile(e, 95)) if len(e) else 0.0
    ts, Xs = [], []
    for a, b in (only if only is not None else pauses(x)):
        for t, f in pause_cands(x, a, b, lvl95):
            ts.append(t); Xs.append(f)
    return np.array(ts, np.int64), np.array(Xs, np.float32).reshape(-1, NFD)


# ---------------- sinh cat tu tep that (tap HOC, khong dung bo cham) ----------------
def _fade(y: np.ndarray, n: int, sh: str, vao: bool) -> np.ndarray:
    y = y.copy(); n = min(n, len(y) // 2)
    if n <= 0:
        return y
    u = np.linspace(0, 1, n)
    g = {"lin": u, "sin": np.sin(np.pi / 2 * u), "sq": u ** 2}[sh]
    if vao:
        y[:n] *= g
    else:
        y[-n:] *= g[::-1]
    return y


def _join(parts: list, rng) -> tuple[np.ndarray, list]:
    """noi doan theo mot kieu ngau nhien: cung / fade lin / sin / sq (n log-deu 32-800 mau, hai mep doc lap 50 %); luong tu 16 bit."""
    kieu = rng.choice(["cung", "lin", "sin", "sq"], p=[0.25, 0.45, 0.15, 0.15])
    n0 = int(np.exp(rng.uniform(np.log(32), np.log(800))))
    ps = []
    for k, q in enumerate(parts):
        q = q.astype(np.float64)
        if kieu != "cung":
            n1 = n0 if rng.random() < 0.5 else int(np.exp(rng.uniform(np.log(32), np.log(800))))
            if k > 0:
                q = _fade(q, n1, kieu, True)
            if k < len(parts) - 1:
                q = _fade(q, n0, kieu, False)
        ps.append(q)
    js = [int(j) for j in np.cumsum([len(q) for q in ps[:-1]])]
    y = np.clip(np.round(np.concatenate(ps) / LSB), -32768, 32767) * LSB
    return y.astype(np.float32), js


def _cut(x: np.ndarray, ab: tuple, rng) -> int:
    a, b = ab
    k = rng.integers(3)
    if k == 0:
        i = (a + b) // 2
    elif k == 1:
        e = db10(x[a:b]); i = a + (int(np.argmin(e)) * 160 + 80 if len(e) else (b - a) // 2)
    else:
        i = int(rng.integers(a + (b - a) // 10, b - (b - a) // 10 + 1))
    return qua0(x, i) if rng.random() < 0.5 else i


def sinh_mot(x: np.ndarray, donor: np.ndarray | None, rng):
    """-> (y, [moc mau]) hoac None. xoa (60 %): x[:ci] + x[cj:]; ghep (40 %, co donor cung nguoi): x[:ci] + d[c1:c2] (+-2 dB) + x[ci hoac cj:]."""
    P = pauses(x)
    if len(P) < 2:
        return None
    if donor is not None and rng.random() < 0.4:
        Q = pauses(donor)
        pr = [(i, j) for i in range(len(Q)) for j in range(i + 1, len(Q)) if 0.3 <= (Q[j][0] - Q[i][1]) / SR <= 3.0]
        if pr:
            i, j = pr[rng.integers(len(pr))]
            seg = donor[_cut(donor, Q[i], rng):_cut(donor, Q[j], rng)] * 10 ** (rng.uniform(-2, 2) / 20)
            ki = rng.integers(len(P)); ci = _cut(x, P[ki], rng)
            nx = [k for k in range(ki + 1, len(P)) if (P[k][0] - P[ki][1]) / SR <= 3.0]
            cj = _cut(x, P[nx[rng.integers(len(nx))]], rng) if nx and rng.random() < 0.5 else ci
            return _join([x[:ci], seg, x[cj:]], rng)
    pr = [(i, j) for i in range(len(P)) for j in range(i + 1, len(P)) if 0.15 <= (P[j][0] - P[i][1]) / SR <= 3.0]
    if not pr:
        return None
    i, j = pr[rng.integers(len(pr))]
    return _join([x[:_cut(x, P[i], rng)], x[_cut(x, P[j], rng):]], rng)


def sinh_dt(x: np.ndarray, donor, rng) -> list:
    """dac trung ung vien DUONG (trong cho ngung chua moc, cach moc <= 20 ms) cua mot ban sinh."""
    r = sinh_mot(x, donor, rng)
    if r is None:
        return []
    y, js = r
    P = pauses(y); out = []
    for j in js:
        ab = [q for q in P if q[0] <= j < q[1]]
        if ab:
            t, X = file_cands(y, ab)
            out += [X[k] for k in range(len(t)) if abs(int(t[k]) - j) <= 320]
    return out


# ---------------- tinh dac trung ----------------
def _doc(w: str) -> np.ndarray:
    x = sf.read(w, dtype="float32")[0]
    return x.mean(1) if x.ndim > 1 else x


def _T(i: str, x: np.ndarray) -> int:
    fp = os.path.join(D.FR, i + ".npy")
    return int(np.load(fp, mmap_mode="r").shape[0]) if os.path.exists(fp) else int(len(x) / SR / 0.02)


def _luu(o, ten: str) -> None:
    p = os.path.join(CDIR, ten); pickle.dump(o, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)


def tinh(a) -> None:
    os.makedirs(CDIR, exist_ok=True)
    it = C.items_nat()
    goc = {i: v for i, v in it.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v.get("wav")}
    if THU:
        goc = dict(list(goc.items())[:THU] + [(i, v) for i, v in goc.items() if v["real"]][:THU])
    if a.nat and not os.path.exists(os.path.join(CDIR, "dt_nat.pkl")):
        o, t0 = {}, time.time()
        for k, (i, v) in enumerate(goc.items()):
            x = _doc(v["wav"]); t, X = file_cands(x); o[i] = (t, X, _T(i, x))
            if k % 500 == 0:
                print(f"nat {k}/{len(goc)} {time.time() - t0:.0f} s", flush=True)
        _luu(o, "dt_nat.pkl"); print("nat", len(o), f"{time.time() - t0:.0f} s", flush=True)
    if a.sinh and not os.path.exists(os.path.join(CDIR, "dt_sinh.pkl")):
        real = {i: v for i, v in goc.items() if v["real"]}
        per = {}
        for i, v in real.items():
            per.setdefault(str(v["meta"].get("person") or v["meta"].get("speaker")), []).append(i)
        o, t0 = {}, time.time()
        for k, (i, v) in enumerate(real.items()):
            x = _doc(v["wav"]); pp = [j for j in per[str(v["meta"].get("person") or v["meta"].get("speaker"))] if j != i]
            rows = []
            for s in range(a.n_sinh):
                rng = np.random.default_rng([zlib.crc32(i.encode()), s])
                d = _doc(real[pp[rng.integers(len(pp))]]["wav"]) if pp else None
                rows += sinh_dt(x, d, rng)
            o[i] = (v["fold"], v["meta"]["lang"], np.array(rows, np.float32).reshape(-1, NFD))
            if k % 300 == 0:
                print(f"sinh {k}/{len(real)} {time.time() - t0:.0f} s", flush=True)
        _luu(o, "dt_sinh.pkl"); print("sinh", len(o), sum(len(r[2]) for r in o.values()), "duong", flush=True)
    for bo in a.bo:
        if os.path.exists(os.path.join(CDIR, f"dt_{bo}.pkl")):
            print("co roi", bo); continue
        o, t0 = {}, time.time()
        for i, w in (jobs_bo(bo)[:THU] if THU else jobs_bo(bo)):
            x = _doc(w); t, X = file_cands(x); o[i] = (t, X, _T(i, x))
        _luu(o, f"dt_{bo}.pkl"); print(bo, len(o), f"{time.time() - t0:.0f} s", flush=True)


# ---------------- hoc theo fold -> diem khung ----------------
def ra_khung(t: np.ndarray, p: np.ndarray, T: int) -> np.ndarray:
    s = np.zeros(T, np.float32)
    for tt, pp in zip(t, p):
        k = fk(int(tt)); lo, hi = max(0, k - 1), min(T, k + 2)
        if lo < hi:
            s[lo:hi] = np.maximum(s[lo:hi], pp)
    return s


def _fold_bo(bo: str) -> dict:
    return {r["id"]: D.person_fold(r["meta"]) for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))}


def hoc(a) -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier
    it = C.items_nat()
    nat = pickle.load(open(os.path.join(CDIR, "dt_nat.pkl"), "rb"))
    sinh = pickle.load(open(os.path.join(CDIR, "dt_sinh.pkl"), "rb"))
    real = [i for i in nat if it[i]["real"]]
    bos = {b: pickle.load(open(os.path.join(CDIR, f"dt_{b}.pkl"), "rb")) for b in BO_DEV + BO_BAO if os.path.exists(os.path.join(CDIR, f"dt_{b}.pkl"))}
    fb = {b: _fold_bo(b) for b in bos}
    out = {"": {}} | {b: {} for b in bos}
    for f in range(5):
        Xn = np.vstack([nat[i][1] for i in real if it[i]["fold"] != f])
        Xp = np.vstack([r[2] for r in sinh.values() if r[0] != f and len(r[2])])
        X = np.vstack([Xn, Xp]); y = np.r_[np.zeros(len(Xn)), np.ones(len(Xp))]
        w = np.where(y == 1, len(Xn) / max(len(Xp), 1) * 0.2, 1.0)        # duong ~ 17 % trong so (khong can lop, giu xac suat co nghia)
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(X, y, sample_weight=w)
        for i, (t, Xi, T) in nat.items():
            if it[i]["fold"] == f:
                out[""][i] = ra_khung(t, m.predict_proba(Xi)[:, 1] if len(t) else [], T).astype(np.float16)
        for b, d in bos.items():
            for i, (t, Xi, T) in d.items():
                if fb[b].get(i) == f:
                    out[b][i] = ra_khung(t, m.predict_proba(Xi)[:, 1] if len(t) else [], T).astype(np.float16)
        print(f"fold {f}: am {len(Xn)} duong {len(Xp)}", flush=True)
    for b, o in out.items():
        p = os.path.join(C.OOF_DIR, f"{KHOA}_dc{'_' + b if b else ''}.pkl")
        pickle.dump(o, open(p, "wb")); print("->", p, len(o))


# ---------------- gop voi base + cham proxy (cung cach MOPHONG / do_dieu_kien) ----------------
def _lg(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def real_nat(it: dict, vss: bool = False) -> dict:
    """tep that natvi / naten goc; mac dinh KHONG VSS (nhu dong (b)); vss=True: moi tep that (quy uoc MOPHONG / T4.7)."""
    return {i: (v["meta"]["lang"], v["fold"]) for i, v in it.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v["real"]
            and (vss or str(v["meta"].get("source")) != "vss")}


def map_nguong(base: dict, dc: dict, real: dict, s: float, f03: float = 0.004) -> dict:
    """{(lang, fold): (logit tB, logit tD)}: tB = phan vi 1-f03 max xoa base, tD = phan vi 1-s max dc, tren tep that fold KHAC."""
    mb = {i: float(np.asarray(base[i], np.float32)[:, 1].max()) for i in real if i in base}
    md = {i: float(np.asarray(dc[i], np.float32).max()) if len(dc[i]) else 0.0 for i in real if i in dc}
    out = {}
    for lg in {v[0] for v in real.values()}:
        for f in range(5):
            ib = [i for i, (l, fo) in real.items() if l == lg and fo != f and i in mb]
            idd = [i for i in ib if i in md]
            tB = float(_lg(np.quantile([mb[i] for i in ib], 1 - f03))) if ib else 0.0
            out[(lg, f)] = (tB, float(_lg(np.quantile([md[i] for i in idd], 1 - s))) if idd else 99.0)   # khong co diem dc -> dc khong bao gio vuot
    return out


def gop1(P: np.ndarray, d: np.ndarray | None, tt: tuple) -> np.ndarray:
    """cot xoa = max(base, sigmoid(logit tB + logit dc - logit tD)) (ham thuan)."""
    Q = np.asarray(P, np.float32).copy()
    if d is not None and len(d):
        n = min(len(Q), len(d))
        z = 1 / (1 + np.exp(-(tt[0] + _lg(np.asarray(d[:n], np.float32)) - tt[1])))
        Q[:n, 1] = np.maximum(Q[:n, 1], z * (np.asarray(d[:n], np.float32) > 0))
    return Q


def _nap(ten: str) -> dict:
    return pickle.load(open(os.path.join(C.OOF_DIR, ten + ".pkl"), "rb"))


def _bat(scores: dict, recs: dict, th: dict) -> dict:
    """recs: {id: (lang, fold, kind, meta, nhom)} -> {(nhom, lang, op): [bat]}; op 'that' = vu oan."""
    from experts.P4 import do_dieu_kien as DK
    agg = {}
    for i, (lg, f, kind, meta, nhom) in recs.items():
        if i not in scores:
            continue
        bat, bao = DK.cham_tep(scores[i], th[(lg, f)], meta)
        op = DK.op_of(kind)
        agg.setdefault((nhom, lg, op), []).append(bool(bao) if op == "that" else bool(bat))
    return agg


def recs_nat(it: dict) -> dict:
    return {i: (v["meta"]["lang"], v["fold"], v["kind"], v["meta"], "nat" + ("_vss" if str(v["meta"].get("source")) == "vss" else ""))
            for i, v in it.items() if v["set"] in C.NAT and v["cfg"] == "goc"}


def recs_bo(bo: str) -> dict:
    out = {}
    for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")):
        if r["meta"].get("lockbox"):
            continue
        lg = r["meta"].get("lang") if r["meta"].get("lang") in ("vi", "en") else "en"
        out[r["id"]] = (lg, D.person_fold(r["meta"]), r["kind"], r["meta"], bo + (("_" + r["meta"]["bien_the"]) if r["meta"].get("bien_the") else ""))
    return out


def danh(base_nat: dict, dc_nat: dict, sets: list, s: float, it: dict, q: float = 0.004, vss: bool = False) -> dict:
    """sets: [(ten bo, base_bo, dc_bo)]; -> {(nhom, lang, op): (n, bat base, bat gop)} voi nguong DK (fold khac, phan vi 1-q) rieng moi ban."""
    from experts.P4 import do_dieu_kien as DK
    real = real_nat(it)                                                # anh xa dc: LUON tep that khong VSS (cau hinh khoa)
    mp = map_nguong(base_nat, dc_nat, real, s, q)
    real = real_nat(it, vss)                                           # nguong cham DK
    g = lambda B, Dd, rc: {i: gop1(B[i], Dd.get(i), mp[(rc[i][0], rc[i][1])]) for i in B if i in rc}   # noqa: E731
    rn = recs_nat(it)
    nat_g = g(base_nat, dc_nat, rn)
    th0, th1 = DK.nguong(base_nat, real, q), DK.nguong(nat_g, real, q)
    res = {}
    for B, G, rc in [(base_nat, nat_g, rn)] + [(B, g(B, Dd, recs_bo(b)), recs_bo(b)) for b, B, Dd in sets]:
        a0, a1 = _bat(B, rc, th0), _bat(G, rc, th1)
        for k in a0:
            res[k] = (len(a0[k]), sum(a0[k]), sum(a1.get(k, [])))
    return res


def _bang(res: dict, nhom_loc=None) -> list:
    L = ["| nhóm | ngôn ngữ | thao tác | n | base | gộp | Δ điểm |", "|---|---|---|---|---|---|---|"]
    for (nh, lg, op), (n, b0, b1) in sorted(res.items()):
        if nhom_loc and not nhom_loc(nh):
            continue
        L.append(f"| {nh} | {lg} | {op} | {n} | {b0 / n:.1%} | {b1 / n:.1%} | {100 * (b1 - b0) / n:+.1f} |")
    return L


def _gom(res: dict, nhom, ops, lg=None) -> tuple:
    ks = [k for k in res if (nhom(k[0]) if callable(nhom) else k[0] == nhom) and k[2] in ops and (lg is None or k[1] == lg)]
    n = sum(res[k][0] for k in ks)
    return n, (sum(res[k][1] for k in ks) / n if n else 0.0), (sum(res[k][2] for k in ks) / n if n else 0.0)


S_GRID = (0.0005, 0.001, 0.002)


def cong(a) -> None:
    """CONG proxy (khoa truoc): chon s tren dev; dieu kien: (1) dev xoa (catlang_A + suatay_mophong, gop vi + en) TB Δ >= +5 diem;
    (2) natvi / naten ghep va xoa moi ngon ngu Δ >= -0,5 diem o CA HAI seed nen (vft4v, vft4vs1); (3) vu oan tep that nat moi ngon ngu
    Δ <= +0,2 diem; (4) rut_lang catlang_A vu oan Δ <= +10 diem. Chon s lon nhat-diem-dev trong cac s dat."""
    it = C.items_nat()
    dc = _nap(f"{KHOA}_dc")
    dcb = {b: _nap(f"{KHOA}_dc_{b}") for b in BO_DEV}
    L = ["# k09_suatay — CỔNG proxy dấu công cụ cắt (tự ghi bởi job)", "",
         "Ngưỡng DK: phân vị 99,6 % max-cả-tệp trên tệp thật natvi / naten goc KHÔNG VSS fold khác, mỗi cột (như dòng (b)); gộp = max(base xoá, dc ánh xạ "
         "sao cho dc một mình dùng s trên tệp thật). catlang_A so với fcombo (không có vft4v ở bộ này); suatay_mophong so với vft4v / vft4vs1.", ""]
    kq = {}
    for s in S_GRID:
        r = {}
        for base in ("vft4v", "vft4vs1"):
            r[base] = danh(_nap(base), dc, [("p4_suatay_mophong", _nap(f"{base}_p4_suatay_mophong"), dcb["p4_suatay_mophong"])], s, it)
        r["fcombo"] = danh(_nap("fcombo_v_vbal"), dc, [("p4_catlang_A", _nap("fcombo_p4_catlang_A"), dcb["p4_catlang_A"])], s, it)
        dev = []
        for b, nh in (("fcombo", lambda x: x.startswith("p4_catlang_A") and "rut_lang" not in x), ("vft4v", "p4_suatay_mophong")):
            n, b0, b1 = _gom(r[b], nh, ("xoa",)); dev.append(100 * (b1 - b0))
        nat_ok, worst = True, 99.0
        for b in ("vft4v", "vft4vs1"):
            for lg in ("vi", "en"):
                for ops in (("xoa",), ("thay", "chen")):
                    n, b0, b1 = _gom(r[b], "nat", ops, lg); d = 100 * (b1 - b0) if n else 0.0; worst = min(worst, d)
                    nat_ok &= d >= -0.5
                n, b0, b1 = _gom(r[b], "nat", ("that",), lg)
                nat_ok &= 100 * (b1 - b0) <= 0.2
        n, b0, b1 = _gom(r["fcombo"], lambda x: "rut_lang" in x, ("that",))
        rut = 100 * (b1 - b0)
        ok = nat_ok and np.mean(dev) >= 5 and rut <= 10
        kq[s] = {"dev": dev, "nat_worst": worst, "nat_ok": bool(nat_ok), "rut": rut, "ok": bool(ok)}
        L += [f"## s = {s:.2%} → {'ĐẠT' if ok else 'TRƯỢT'} (dev xoá Δ {dev[0]:+.1f} / {dev[1]:+.1f} điểm; nat Δ xấu nhất {worst:+.1f}; rut_lang vu oan Δ {rut:+.1f})", ""]
        for b in r:
            L += [f"### nền {b}", ""] + _bang(r[b]) + [""]
    dat = [s for s in S_GRID if kq[s]["ok"]]
    chon = max(dat, key=lambda s: np.mean(kq[s]["dev"])) if dat else None
    L += [f"**Chọn s = {chon}**" if chon else "**TRƯỢT mọi s — dừng chuỗi, không xếp job chấm.**"]
    open(os.path.join(CDIR, "CONG.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"chon": chon, "kq": {str(k): v for k, v in kq.items()}}, open(os.path.join(CDIR, "cong.json"), "w"))
    print("\n".join(L))


def gop(a) -> None:
    it = C.items_nat(); real = real_nat(it)
    base = _nap(a.base); dc = _nap(f"{KHOA}_dc")
    mp = map_nguong(base, dc, real, a.s)
    rn = recs_nat(it)
    o = {i: gop1(P, dc.get(i), mp[(rn[i][0], rn[i][1])]).astype(np.float16) for i, P in base.items() if i in rn}
    pickle.dump(o, open(os.path.join(C.OOF_DIR, f"{KHOA}_{a.base}_dc.pkl"), "wb")); print("nat", len(o))
    for b in a.bo:
        pb = os.path.join(C.OOF_DIR, f"{a.base}_{b}.pkl"); pd = os.path.join(C.OOF_DIR, f"{KHOA}_dc_{b}.pkl")
        if not (os.path.exists(pb) and os.path.exists(pd)):
            print("bo qua", b); continue
        B, Dd, rc = _nap(f"{a.base}_{b}"), _nap(f"{KHOA}_dc_{b}"), recs_bo(b)
        pickle.dump({i: gop1(P, Dd.get(i), mp[(rc[i][0], rc[i][1])]).astype(np.float16) for i, P in B.items() if i in rc},
                    open(os.path.join(C.OOF_DIR, f"{KHOA}_{a.base}_dc_{b}.pkl"), "wb")); print(b, len(B))


def bao(a) -> None:
    """bang bao (bo dev + bo bao; suatay_claude CHI BAO, cau hinh da khoa o cong) -> cache/.../BAO_<base>.md"""
    it = C.items_nat()
    dc = _nap(f"{KHOA}_dc")
    for base in a.base:
        sets = [(b, _nap(f"{base}_{b}"), _nap(f"{KHOA}_dc_{b}")) for b in BO_DEV[1:] + BO_BAO
                if os.path.exists(os.path.join(C.OOF_DIR, f"{base}_{b}.pkl")) and os.path.exists(os.path.join(C.OOF_DIR, f"{KHOA}_dc_{b}.pkl"))]
        r = danh(_nap(base), dc, sets, a.s, it, vss=True)
        L = [f"# k09 — bảng báo nền {base} vs gộp dấu công cụ cắt s = {a.s:.2%} (DK, ngưỡng = mọi tệp thật natvi / naten fold khác kể cả VSS, "
             "0,4 %/cột — cùng quy ước MOPHONG / T4.7)", "",
             "Gộp mọi thao tác sửa theo bộ (T4.7 = dòng p4_suatay_claude, CHỈ BÁO):", "", "| bộ | ngôn ngữ | n | base | gộp |", "|---|---|---|---|---|"]
        for nh in sorted({k[0].split("_S")[0].split("_rut")[0] for k in r}):
            for lg in ("vi", "en"):
                n, b0, b1 = _gom(r, lambda x: x.split("_S")[0].split("_rut")[0] == nh, ("thay", "chen", "xoa"), lg)
                if n:
                    L.append(f"| {nh} | {lg} | {n} | {b0:.1%} | {b1:.1%} |")
        L += ["", "Chi tiết:", ""] + _bang(r)
        open(os.path.join(CDIR, f"BAO_{base}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


# ---------------- cong chinh thuc (ghep_thu -> bao_3_dong (b) / bao_3_dong_en (b1)) ----------------
def doc_dong(p: str) -> dict:
    """tep chua dong «| (b) ...» (vi) va «| (b1) ...» (en) -> {vi: (vu oan, 7a, 7b), en: (tho, da xu ly, 7a, 7b)} (ham thuan tren van ban)."""
    import re
    out = {}
    for l in open(p, encoding="utf-8"):
        f = [x.strip() for x in l.strip().strip("|").split("|")]
        if l.startswith("| (b) "):
            out["vi"] = (int(f[1].split("/")[0]), float(f[-2]), float(f[-1]))
        elif l.startswith("| (b1)"):
            k = [int(v) for v in re.findall(r"(\d+)/\d+", f[1])]
            out["en"] = (k[0], k[1], float(f[-2]), float(f[-1]))
    return out


def chinh(a) -> None:
    """CONG CHINH THUC (khoa truoc): moi seed nen (vft4v, vft4vs1) co tep dong base / gop; dat khi 7a, 7b vi (b) va en (b1) TB 2 seed
    Δ >= -0,005 va moi seed >= -0,010; vu oan vi (b) <= base + 1, en tho <= base, en da xu ly <= base + 1 (moi seed). Ghi CHINH.md, exit 0 / 3."""
    L = ["# k09 — cổng chính thức `ghep_thu` @ 0,4 % (tự ghi)", "", "| nền | dòng | vu oan base → gộp | 7a base → gộp | 7b base → gộp |", "|---|---|---|---|---|"]
    d7, ok = {"vi": [[], []], "en": [[], []]}, True
    cap = [c.split(":") for c in a.cap] if a.cap else [(b, f"{KHOA}_{b}_dc") for b in ("vft4v", "vft4vs1")]
    for b, g in cap:
        B, G = doc_dong(os.path.join(CDIR, f"dong_{b}.txt")), doc_dong(os.path.join(CDIR, f"dong_{g}.txt"))
        for lg in ("vi", "en"):
            x, y = B[lg], G[lg]
            d7[lg][0].append(y[-2] - x[-2]); d7[lg][1].append(y[-1] - x[-1])
            if lg == "vi":
                ok &= y[0] <= x[0] + 1; vo = f"{x[0]} → {y[0]}"
            else:
                ok &= y[0] <= x[0] and y[1] <= x[1] + 1; vo = f"thô {x[0]} → {y[0]} · xử lý {x[1]} → {y[1]}"
            L.append(f"| {b} | {lg} | {vo} | {x[-2]:.3f} → {y[-2]:.3f} | {x[-1]:.3f} → {y[-1]:.3f} |")
    for lg in d7:
        for v in d7[lg]:
            ok &= np.mean(v) >= -0.005 and min(v) >= -0.010
    L += ["", f"Δ TB 2 seed: vi 7a {np.mean(d7['vi'][0]):+.4f} / 7b {np.mean(d7['vi'][1]):+.4f}; en 7a {np.mean(d7['en'][0]):+.4f} / 7b {np.mean(d7['en'][1]):+.4f}",
          "", f"**{'ĐẠT' if ok else 'TRƯỢT'} cổng chính thức**"]
    open(os.path.join(CDIR, f"CHINH{a.ra}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    sys.exit(0 if ok else 3)


# ---------------- kiem ----------------
def selftest() -> None:
    rng = np.random.default_rng(0)
    sp = lambda n: rng.normal(0, .2, n) * (1 + np.sin(np.arange(n) / 300))   # noqa: E731  «loi»
    nz = lambda n: lfilter([1], [1, -1.8, 0.81], rng.normal(0, .0005, n))   # noqa: E731  nen mau (tan thap, cuc kep 0,9)
    x = np.concatenate([sp(24000), nz(8000), sp(24000)]).astype(np.float64)
    a, b = 24000, 32000
    y = x.copy(); c = 28000
    y[c - 160:c] *= np.linspace(1, 0, 160); y[c:c + 160] *= np.linspace(0, 1, 160)   # fade 10 ms hai mep
    y = np.round(y / LSB) * LSB
    z = x.copy(); z[c:] = np.concatenate([nz(4000), sp(24000)])[:len(z) - c]         # cat cung: buoc dang song
    lv = 0.0
    f0 = {int(k[1][-1]): k for k in pause_cands(x, a, b, lv)}
    f1 = {int(k[1][-1]): k for k in pause_cands(y, a, b, lv)}
    f2 = {int(k[1][-1]): k for k in pause_cands(z, a, b, lv)}
    assert abs(f1[0][0] - c) < 40, f1[0][0]
    assert f1[0][1][0] > f0[0][1][0] + 50, (f0[0][1][0], f1[0][1][0])
    assert f2[1][1][6] > f0[1][1][6] + 3 and abs(f2[1][0] - c) < 40, (f0[1][1][6], f2[1][1][6], f2[1][0])
    r = sinh_mot(x.astype(np.float32), None, np.random.default_rng(1))
    assert r is None or (len(r[1]) >= 1 and np.all(np.abs(r[0]) <= 1))
    P = np.zeros((50, 2), np.float32); P[:, 1] = 0.1; d = np.zeros(50, np.float32); d[10] = 0.9
    Q = gop1(P, d, (_lg(0.5), _lg(0.9)))
    assert abs(Q[10, 1] - 0.5) < 1e-3 and Q[11, 1] == np.float32(0.1)
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write("| (b) không VSS | 6/570 = 1.1 % | 3 | 3 | 0.547 | 0.462 | 0.974 | 0.054 | 0.698 | 0.347 |\n"
                 "| (b1) giữ ngưỡng (a), tách vu oan | thô 0/53 = 0.0 % · đã xử lý 8/607 = 1.3 % | 0.651 | 0.593 | 0.988 | 0.032 | 0.853 | 0.368 |\n")
    assert doc_dong(tf.name) == {"vi": (6, 0.698, 0.347), "en": (0, 8, 0.853, 0.368)}, doc_dong(tf.name); os.remove(tf.name)
    assert np.allclose(ra_khung(np.array([16000]), np.array([0.7]), 100)[fk(16000) - 1:fk(16000) + 2], 0.7)
    print("dau_cat selftest dat", [round(float(f0[0][1][0]), 1), round(float(f1[0][1][0]), 1)], [round(float(f0[1][1][6]), 1), round(float(f2[1][1][6]), 1)])


def smoke(a) -> None:
    """20 tep that natvi / naten + 10 tep catlang_A: toc do (RTF), so ung vien, 5 ban sinh; khong ghi gi."""
    it = C.items_nat()
    real = [i for i, v in it.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v["real"] and v.get("wav")][:20]
    t0, dur, nc = time.time(), 0.0, 0
    for i in real:
        x = _doc(it[i]["wav"]); t, X = file_cands(x); dur += len(x) / SR; nc += len(t)
        assert X.shape[1] == NFD and not np.isinf(X).any(), i
    rtf = (time.time() - t0) / dur
    pos = []
    for k, i in enumerate(real[:5]):
        pos += sinh_dt(_doc(it[i]["wav"]), None, np.random.default_rng(k))
    ca = jobs_bo("p4_catlang_A")[:10]
    for i, w in ca:
        file_cands(_doc(w))
    print(f"smoke dat: {len(real)} tep that, {dur:.0f} s am thanh, RTF {rtf:.4f}, {nc} ung vien; 5 ban sinh -> {len(pos)} ung vien duong; catlang_A {len(ca)} tep ok")
    assert rtf < 0.06, rtf


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["selftest", "smoke", "tinh", "hoc", "cong", "gop", "bao", "chinh"])
    ap.add_argument("--bo", nargs="*", default=[])
    ap.add_argument("--nat", action="store_true")
    ap.add_argument("--sinh", action="store_true")
    ap.add_argument("--n-sinh", dest="n_sinh", type=int, default=2)
    ap.add_argument("--s", type=float, default=0.001)
    ap.add_argument("--base", nargs="*", default=["vft4v"])
    ap.add_argument("--cap", nargs="*", default=[], help="chinh: cap <dong nen>:<dong moi> (mac dinh vft4v / vft4vs1 vs gop dc)")
    ap.add_argument("--ra", default="", help="chinh: hau to tep CHINH<ra>.md")
    a = ap.parse_args()
    if a.buoc == "gop":
        bs = a.base
        for b in bs:
            a.base = b; gop(a)
    else:
        {"selftest": lambda: selftest(), "smoke": lambda: smoke(a), "tinh": lambda: tinh(a), "hoc": lambda: hoc(a),
         "cong": lambda: cong(a), "bao": lambda: bao(a), "chinh": lambda: chinh(a)}[a.buoc]()
