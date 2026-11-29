# -*- coding: utf-8 -*-
"""r5_vuoan ngat: dac trung «ngat tu nhien» tai DINH XOA (cot q03x0:1) — do lang (RMS 20 ms) chua dinh, nhay muc nang luong truoc / sau.
So 4 nhom (vi, 3 seed, nguong (b) cua phan_ra): FA (b) = tep that khong VSS vuot nguong xoa · GAN = tep that (b) trong top 3 % m1 nhung duoi nguong ·
VSS = tep that VSS vuot nguong (chi bao) · TP = moc xoa that (tep sua natvi khong VSS) co diem cot xoa trong +-5 khung >= nguong.
  python -m experts.P4.n1112.r5_vuoan.ngat   (doc out/tep_<s>.pkl cua phan_ra)  ·  selftest"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
DT = 0.02


def rms_db(x: np.ndarray, sr: int) -> np.ndarray:
    n = int(sr * DT); k = len(x) // n
    f = x[: k * n].reshape(k, n).astype(np.float64)
    return 10 * np.log10((f ** 2).mean(1) + 1e-10)


def dac_trung(db: np.ndarray, t: float) -> dict:
    """lang = do dai doan lang lien tuc gan t (+-60 ms) voi nguong lang = p95 - 30 dB; nhay = |TB dB 200 ms truoc - 200 ms sau|."""
    thr = np.quantile(db, 0.95) - 30.0
    sil = db < thr
    c = int(round(t / DT)); lo, hi = max(0, c - 3), min(len(db), c + 4)
    best = 0
    for j in range(lo, hi):
        if sil[j]:
            a = j
            while a > 0 and sil[a - 1]:
                a -= 1
            b = j
            while b + 1 < len(sil) and sil[b + 1]:
                b += 1
            best = max(best, b - a + 1)
    pre, post = db[max(0, c - 10):c], db[c + 1:c + 11]
    nhay = abs(pre.mean() - post.mean()) if len(pre) and len(post) else np.nan
    return {"lang": best * DT, "nhay": float(nhay), "rel": float(db[min(c, len(db) - 1)] - np.quantile(db, 0.95))}


def main() -> None:
    import soundfile as sf
    rng = np.random.default_rng(0)
    nhom = {"FA": {}, "GAN": {}, "VSS": {}, "TP": {}}
    for s in SEEDS:
        T = pickle.load(open(os.path.join(OUT, f"tep_{s}.pkl"), "rb"))
        vi = {i: o for i, o in T.items() if o["lang"] == "vi" and o["wav"]}
        real = [(i, o) for i, o in vi.items() if o["real"] and o["cfg"] == "goc"]
        rb = [(i, o) for i, o in real if o["src"] != "vss"]
        cut = np.quantile([o["m1"] for _, o in rb], 0.97)
        for i, o in rb:
            if o["m1"] >= o["th1"]:
                nhom["FA"][(i, s)] = (o["wav"], o["t1"])
            elif o["m1"] >= cut:
                nhom["GAN"][(i, s)] = (o["wav"], o["t1"])
        for i, o in real:
            if o["src"] == "vss" and o["m1"] >= o["th1"]:
                nhom["VSS"][(i, s)] = (o["wav"], o["t1"])
        tp = []
        for i, o in vi.items():
            if o["real"] or o["src"] == "vss":
                continue
            x1 = o["x1"].astype(np.float32)
            for t in o["xj"]:
                c = int(round(t / DT)); w = x1[max(0, c - 5):c + 6]
                if len(w) and w.max() >= o["th1"]:
                    tp.append(((i, s, t), (o["wav"], t)))
        for k in rng.permutation(len(tp))[:80]:
            nhom["TP"][tp[k][0]] = tp[k][1]
    res = {}
    cache = {}
    for g, d in nhom.items():
        res[g] = []
        for k, (w, t) in d.items():
            if w not in cache:
                x, sr = sf.read(w, dtype="float32", always_2d=True)
                cache[w] = (rms_db(x.mean(1), sr), len(x) / sr)
            db, dur = cache[w]
            res[g].append(dac_trung(db, t) | {"k": k, "dur": dur, "t": t})
    pickle.dump(res, open(os.path.join(OUT, "ngat.pkl"), "wb"))
    for g, v in res.items():
        if v:
            L = np.array([r["lang"] for r in v]); N = np.array([r["nhay"] for r in v]); D = np.array([r["dur"] for r in v]); R = np.array([r["rel"] for r in v])
            print(f"{g}: n {len(v)} | lang>=0,1s {np.mean(L >= 0.1):.2f} >=0,3s {np.mean(L >= 0.3):.2f} lang TB {L.mean():.2f}s | nhay TB {np.nanmean(N):.1f} dB "
                  f"| muc tai dinh - p95 TB {R.mean():.1f} dB | dur TB {D.mean():.1f}s")


def selftest() -> None:
    db = np.r_[np.zeros(50), np.full(20, -60.0), np.zeros(50)]
    f = dac_trung(db, 60 * DT)
    assert abs(f["lang"] - 20 * DT) < 1e-9 and f["rel"] < -50, f
    print("selftest OK")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
    selftest() if sys.argv[1:] == ["selftest"] else main()
