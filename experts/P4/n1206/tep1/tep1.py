# -*- coding: utf-8 -*-
"""06/12 TEP1 (lanes/P4/moi_0612/BAO_TEP1.md): giai phau KHONG NGHE cac tep THAT dang dat nguong o nen DU.
  nhom -> cache/n1206_tep1/nhom.pkl : nhom top 10 (DU cot 0/1, MULCQG_DU cot 1), hang / dinh / nguong / o ghim, tap sua + diem moc (cho duong tran)
  do   -> cache/n1206_tep1/do.pkl   : phep do a1..g tai dinh + nen ngau nhien (2 vi tri / tep that) + moc that (mau)
  bao  -> experts/P4/dem/N1206_TEP1.md (phan tu sinh)
Chi doc bound / cache co san. Khong hoc, khong thuoc cuoi."""
from __future__ import annotations

import collections
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, KHO)
C4 = os.path.join(KHO, "experts", "P4", "cache")
CD = os.path.join(C4, "n1206_tep1")
VA = "/data/work/longvnm/local/VA_i8du/.tmp_v6/cache/boundary_oof_{}.pkl"
S3 = ("vft4v", "vft4vs1", "vft4vs2")
NEN = {"du": "gt_p4_w6b2m3_{}_ns005", "mulcqg": "gt_p4_w6b2m3mulcqg_{}_ns005"}
SR, DT, TOP = 16000, 0.02, 10


def th(sc, real, fold, lang, lg, k):
    v = [sc[i] for i in real if fold[i] != k and lang[i] == lg]
    return float(np.quantile(v, 0.995, method="higher"))


def nhom(_=None):
    from experts.P4 import common as C
    G = json.load(open(os.path.join(C4, "n1206_b1e", "gia_du.json")))["vft4v"]
    fold, lang = G["fold"], G["lang"]; real = sorted(fold)
    it = C.items_nat(); src = {i: str(it[i]["meta"].get("source")) for i in it}
    sua = [i for i, v in it.items() if v["set"] in ("v6natvi", "v6naten") and v["cfg"] == "goc" and not v["real"] and src[i] != "vss"]
    out = {"real": real, "fold": fold, "lang": lang, "src": {i: src[i] for i in real}, "wav": {i: it[i]["wav"] for i in real + sua},
           "sua": {}, "nhom": {}, "info": {}, "moc": {}}
    for i in sua:
        g, x = C.joints2(it[i]["meta"])
        out["sua"][i] = {"lg": "vi" if it[i]["set"] == "v6natvi" else "en", "fold": int(it[i]["fold"]), "g": g, "x": x}
    for nen, pat in NEN.items():
        for s in S3:
            ob = pickle.load(open(VA.format(pat.format(s)), "rb"))
            for c in ((0, 1) if nen == "du" else (1,)):
                key = (nen, s, c); col = {i: ob[i][:, c].astype(np.float32) for i in real}
                sc = {i: float(col[i].max()) for i in real}
                T = {(lg, k): th(sc, real, fold, lang, lg, k) for lg in ("vi", "en") for k in range(5)}
                for lg in ("vi", "en"):
                    if nen == "du" and s == "vft4v":                    # kiem: nguong khop B1E (gia_du.json)
                        for k in range(5):
                            assert abs(T[(lg, k)] - G["nhom"][f"{lg}|{c}|{k}"]["th"]) < 1e-6, (lg, c, k)
                    rk = sorted((i for i in real if lang[i] == lg), key=lambda i: -sc[i])
                    for r, i in enumerate(rk[:TOP]):
                        out["nhom"].setdefault((nen, c, lg), set()).add(i)
                    for r, i in enumerate(rk):
                        ghim = sum(1 for k in range(5) if fold[i] != k and
                                   sorted((j for j in rk if fold[j] != k), key=lambda j: -sc[j]).index(i) < 3) if r < 30 else 0
                        out["info"][(nen, s, c, i)] = {"hang": r + 1, "diem": sc[i], "t": (int(col[i].argmax()) + 0.5) * DT,
                                                      "du": sc[i] - T[(lg, fold[i])], "ghim": ghim}
                out["info"][(nen, s, c, "TH")] = T
                for i, m in out["sua"].items():                       # diem moc (max cot trong +-0.5 s) cho duong tran
                    p = ob[i][:, c].astype(np.float32); n = len(p)
                    out["moc"][(nen, s, c, i)] = [float(p[max(int((t - .5) / DT), 0):min(int((t + .5) / DT) + 1, n)].max()) if n else 0.0
                                                 for t in (m["g"] if c == 0 else m["x"])]
                out["diem"] = out.get("diem", {}); out["diem"][key] = sc
            del ob
            print(nen, s, flush=True)
    os.makedirs(CD, exist_ok=True); pickle.dump(out, open(os.path.join(CD, "nhom.pkl"), "wb"))
    print({k: len(v) for k, v in out["nhom"].items()}, "sua", len(out["sua"]))


# ---------------- phep do ----------------
def _db(p):
    return 10 * np.log10(np.asarray(p, np.float64) + 1.0)


def _lv(x, w):
    n = len(x) // w * w
    return _db((x[:n].reshape(-1, w) ** 2).mean(1))


_MEL = None


def _mel():
    global _MEL
    if _MEL is None:
        import librosa
        from scipy.fft import dct
        _MEL = (librosa.filters.mel(sr=SR, n_fft=512, n_mels=40, fmin=20, fmax=8000), dct)
    return _MEL


def dac_trung(x):
    """dac trung ca tep: STFT 25 ms / 10 ms -> log-mel, muc khung, dai 20-150 Hz, MFCC; muc 5 / 10 / 2 ms."""
    M, dct = _mel(); n = (len(x) - 400) // 160 + 1
    fr = np.lib.stride_tricks.sliding_window_view(x, 400)[::160][:n] * np.hanning(400)
    P = np.abs(np.fft.rfft(fr, 512)) ** 2
    lm = 10 * np.log10(P @ M.T + 1.0); lv = 10 * np.log10(P.sum(1) + 1.0); lo = 10 * np.log10(P[:, 1:5].sum(1) + 1.0)  # bin 31,25 Hz: 1..4 = 31-125 Hz (~20-150)
    return {"lm": lm, "lv": lv, "lo": lo, "mf": dct(lm, type=2, norm="ortho", axis=1)[:, 1:20], "e5": _lv(x, 80), "e10": _lv(x, 160), "e2": _lv(x, 32),
            "p10": float(np.percentile(lv, 10)), "p10t": float(np.percentile(_lv(x, 160), 10)), "p50": float(np.percentile(lv, 50)), "dur": len(x) / SR}


def _acf(x, t0, t1, floor):
    """khung 40 ms buoc 10 ms trong [t0, t1]: (thoi diem, huu thanh, F0, hai cao do, co nang luong)."""
    cs = [c for c in np.arange(t0, t1 + 1e-9, 0.01) if int(c * SR) - 320 >= 0 and int(c * SR) + 320 <= len(x)]
    if not cs:
        return []
    f = np.stack([x[int(c * SR) - 320:int(c * SR) + 320] for c in cs]); f = f - f.mean(1, keepdims=True)
    e = _db((f ** 2).mean(1)); en = e >= floor + 15
    r = np.fft.irfft(np.abs(np.fft.rfft(f * _HW, 1280)) ** 2)[:, :641]
    r = r / np.maximum(r[:, :1], 1e-9) / _RW                                 # chuan hoa theo tu tuong quan cua cua so (Boersma)
    seg = r[:, 40:268]; j = seg.argmax(1); vmax = seg.max(1)
    pk = (seg[:, 1:-1] >= .3) & (seg[:, 1:-1] >= seg[:, :-2]) & (seg[:, 1:-1] > seg[:, 2:])
    out = []
    for n, c in enumerate(cs):
        hai = False; k = np.where(pk[n])[0] + 1
        if en[n] and len(k) >= 2:
            k = k[np.argsort(-seg[n, k])[:2]]; q = (k[1] + 40) / (k[0] + 40)
            hai = not any(abs(q / z - 1) <= (0.15 if z == 1 else 0.06) for z in (1 / 3, 1 / 2, 2 / 3, 1, 3 / 2, 2, 3))
        out.append((c, bool(en[n] and vmax[n] >= .5), SR / (j[n] + 40), hai, bool(en[n])))
    return out


_HW = np.hanning(640)
_RW = np.fft.irfft(np.abs(np.fft.rfft(_HW, 1280)) ** 2)[:641]; _RW = np.maximum(_RW / _RW[0], 1e-3)


def do(x, F, t, z=None):
    """phep do a1..g tai thoi diem t (s). F = dac_trung(x). z = [(hop, z)] luoi hoac None."""
    d, nan = {}, float("nan"); dur = F["dur"]
    L0, R1 = max(t - 1, 0.0), min(t + 1, dur); hai = (t - L0 >= 0.3) and (R1 - t >= 0.3)
    e5 = np.maximum(F["e5"], np.percentile(F["e5"], 5)); a, b = int((t - .1) / .005), int((t + .1) / .005)
    d["a1"] = float(np.abs(np.diff(e5[max(a, 0):min(b + 1, len(e5))])).max()) if b - a > 2 else nan
    e10 = F["e10"]; ix = lambda u: int(np.clip(u / .01, 0, len(e10)))  # noqa: E731
    pw = lambda u, v: _db(np.mean(10 ** (e10[ix(u):ix(v)] / 10) - 1)) if ix(v) > ix(u) else nan  # noqa: E731
    mid = e10[ix(t - .05):ix(t + .05)]
    d["a2"] = float(min(pw(t - .15, t - .05), pw(t + .05, t + .15)) - mid.min()) if len(mid) and t > .15 and dur - t > .15 else nan
    d["a3"] = float(abs(pw(L0, t) - pw(t, R1))) if hai else nan
    lv, lm, mf = F["lv"], F["lm"], F["mf"]; fi = lambda u: int(np.clip(round((u - .0125) / .01), 0, len(lv)))  # noqa: E731
    Ls, Rs = slice(fi(L0), fi(t)), slice(fi(t), fi(R1))
    if hai:
        d["b1"] = float(abs(np.percentile(lv[Ls], 10) - np.percentile(lv[Rs], 10)))
        def nen(s):
            v = lv[s]; k = v <= np.percentile(v, 25); m = lm[s][k].mean(0); return m - m.mean()
        d["b2"] = float(np.sqrt(np.mean((nen(Ls) - nen(Rs)) ** 2)))
        d["b3"] = float(abs(_db(np.mean(10 ** (F["lo"][Ls] / 10))) - _db(np.mean(10 ** (F["lo"][Rs] / 10)))))
        aL, aR = lv[Ls] >= F["p50"], lv[Rs] >= F["p50"]
        if aL.sum() >= 10 and aR.sum() >= 10:
            u, v = mf[Ls][aL].mean(0), mf[Rs][aR].mean(0); d["d1"] = float(1 - u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
    A = _acf(x, t - .25, t + .25, F["p10t"])
    vb = [f for c, v, f, _, _ in A if v and c < t]; va = [f for c, v, f, _, _ in A if v and c > t]
    d["c1"] = float(abs(12 * np.log2(np.median(vb) / np.median(va)))) if len(vb) >= 3 and len(va) >= 3 else nan
    en = [h for _, _, _, h, e in A if e]; d["c3"] = float(np.mean(en)) if len(en) >= 5 else nan
    near = [(c, v) for c, v, _, _, _ in A if abs(c - t) <= .1]
    d["c2"] = (float(np.mean([v for c, v in near if c < t] or [0])), float(np.mean([v for c, v in near if c > t] or [0])))
    if z:
        d["e1"] = float(max((zz[max(int((t - .1) / h), 0):int((t + .1) / h) + 1].max() if len(zz[max(int((t - .1) / h), 0):int((t + .1) / h) + 1]) else 0.0)
                            for h, zz in z))
    e2 = F["e2"]; a, b = int((t - .1) / .002), int((t + .1) / .002)
    d["f1"] = float(max(e2[k] - np.median(e2[max(k - 12, 0):k + 13]) for k in range(max(a, 0), min(b + 1, len(e2))))) if b > a else nan
    d["f2"] = float((np.abs(x[max(int((t - .1) * SR), 0):int((t + .1) * SR)]) >= 32000).sum())
    d["g"] = float(t <= .3 or dur - t <= .3)
    return d


def _luoi():
    vi = pickle.load(open(os.path.join(C4, "n1206_luoimuk", "all.pkl"), "rb")); vi0 = pickle.load(open(os.path.join(C4, "n1205_luoimu", "all.pkl"), "rb"))
    en = pickle.load(open(os.path.join(C4, "n1206_luoimuke", "all.pkl"), "rb"))
    def g(i):
        h = vi.get(i) or vi0.get(i) or en.get(i)
        return [(hop, np.asarray(z, np.float32)) for _, _, hop, z in h] if h else None
    return g


def doc(w):
    import soundfile as sf
    x, sr = sf.read(w, dtype="int16"); assert sr == SR, w
    return (x if x.ndim == 1 else x[:, 0]).astype(np.float64)


def chay_do(_=None):
    N = pickle.load(open(os.path.join(CD, "nhom.pkl"), "rb")); Z = _luoi(); rng = np.random.default_rng(0)
    ev = collections.defaultdict(set)                                       # tep -> thoi diem dinh (gop <= 0.2 s)
    for (nen, c, lg), ids in N["nhom"].items():
        for i in ids:
            grp = []
            for u in sorted(N["info"][(nen, s, c, i)]["t"] for s in S3):
                if grp and u - grp[-1][-1] <= .2:
                    grp[-1].append(u)
                else:
                    grp.append([u])
            for gg in grp:
                ev[i].add(round(float(np.median(gg)), 3))
    out = {"dinh": {}, "nen": [], "moc": []}
    for k, i in enumerate(N["real"]):
        x = doc(N["wav"][i]); F = dac_trung(x); z = Z(i); lg = N["lang"][i]
        for t in sorted(ev.get(i, ())):
            out["dinh"][(i, t)] = do(x, F, t, z)
        for t in rng.uniform(.3, F["dur"] - .3, 2):
            out["nen"].append((lg, i, float(t), do(x, F, float(t), z)))
        if k % 200 == 0:
            print(k, flush=True)
    for lg in ("vi", "en"):                                                 # moc that (mau, chi bao kem)
        for typ in ("x", "g"):
            ids = [i for i, m in N["sua"].items() if m["lg"] == lg and m[typ] and N["wav"].get(i)]
            for i in rng.permutation(ids)[:200]:
                x = doc(N["wav"][i]); F = dac_trung(x); m = N["sua"][i]; t = float(m[typ][0])
                if .3 < t < F["dur"] - .3:
                    out["moc"].append((lg, typ, i, t, do(x, F, t, Z(i))))
    pickle.dump(out, open(os.path.join(CD, "do.pkl"), "wb"))
    print("dinh", len(out["dinh"]), "nen", len(out["nen"]), "moc", len(out["moc"]))


if __name__ == "__main__":
    {"nhom": nhom, "do": chay_do}[sys.argv[1]]()
