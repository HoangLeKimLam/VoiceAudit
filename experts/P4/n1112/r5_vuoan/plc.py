# -*- coding: utf-8 -*-
"""r5_vuoan H1 buoc 0: dau vo goi / PLC tai dinh GHEP cua tep that en bi bao (fold 4) vs vi tri ngau nhien trong tep that en khong bi bao.
Dau (cong ghi truoc trong lanes/P4/nghien_cuu_1112/r5_vuoan.md): (i) chuoi |x| < 1e-4 dai >= 5 ms; (ii) max |dx| > 8 x trung vi |dx| ca tep;
(iii) khung 20 ms thap hon ca 2 khung ke >= 20 dB. Cua so +-100 ms quanh vi tri.
  python -m experts.P4.n1112.r5_vuoan.plc   (doc out/tep_<s>.pkl)  ·  selftest"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")


def dau(x: np.ndarray, sr: int, t: float, med_dx: float) -> tuple:
    a, b = max(0, int((t - 0.1) * sr)), min(len(x), int((t + 0.1) * sr))
    w = x[a:b]
    if len(w) < 10:
        return (False, False, False)
    z = np.abs(w) < 1e-4
    run, best = 0, 0
    for v in z:
        run = run + 1 if v else 0
        best = max(best, run)
    i1 = best >= int(0.005 * sr)
    i2 = bool(np.abs(np.diff(w)).max() > 8 * med_dx)
    n = int(0.02 * sr); k = len(w) // n
    e = 10 * np.log10((w[: k * n].reshape(k, n) ** 2).mean(1) + 1e-12) if k >= 3 else np.array([])
    i3 = bool(any(e[j] <= e[j - 1] - 20 and e[j] <= e[j + 1] - 20 for j in range(1, len(e) - 1)))
    return (bool(i1), i2, i3)


def main() -> None:
    import soundfile as sf
    rng = np.random.default_rng(0)
    T = {s: pickle.load(open(os.path.join(OUT, f"tep_{s}.pkl"), "rb")) for s in ("vft4v", "vft4vs1", "vft4vs2")}
    real = {i: o for i, o in T["vft4v"].items() if o["real"] and o["cfg"] == "goc" and o["lang"] == "en" and o["wav"]}
    fa = {s: {i: o["t0"] for i, o in T[s].items() if i in real and o["m0"] >= o["th0"]} for s in T}
    bao = set().union(*fa.values())
    ctl = [i for i in real if i not in bao and real[i]["src"] in ("edacc", "voxp")]
    ctl = list(rng.choice(ctl, size=min(120, len(ctl)), replace=False))
    cache = {}

    def doc(i):
        if i not in cache:
            x, sr = sf.read(real[i]["wav"], dtype="float32", always_2d=True)
            x = x.mean(1); cache[i] = (x, sr, float(np.median(np.abs(np.diff(x)))) + 1e-9)
        return cache[i]
    res = {"fa": {}, "ctl": []}
    for s, d in fa.items():
        for i, t in d.items():
            x, sr, m = doc(i)
            res["fa"][(s, i)] = dau(x, sr, t, m)
    for i in ctl:
        x, sr, m = doc(i)
        for t in rng.uniform(0.2, len(x) / sr - 0.2, size=5):
            res["ctl"].append(dau(x, sr, t, m))
    pickle.dump(res, open(os.path.join(OUT, "plc.pkl"), "wb"))
    C = np.array(res["ctl"])
    print(f"doi chung: {len(C)} vi tri / {len(ctl)} tep | (i) {C[:, 0].mean():.3f} (ii) {C[:, 1].mean():.3f} (iii) {C[:, 2].mean():.3f} | bat ky {C.any(1).mean():.3f}")
    for s in fa:
        v = {i: res["fa"][(s, i)] for i in fa[s]}
        print(f"{s}: {sum(any(x) for x in v.values())}/{len(v)} tep co dau | " + " ".join(f"{i[-4:]}{''.join('x' if b else '.' for b in x)}({real[i]['src']})" for i, x in v.items()))


def selftest() -> None:
    sr = 16000
    x = np.r_[np.random.default_rng(0).normal(0, 0.1, sr), np.zeros(320), np.random.default_rng(1).normal(0, 0.1, sr)].astype(np.float32)
    r = dau(x, sr, 1.0, float(np.median(np.abs(np.diff(x)))))
    assert r[0] and r[2], r
    print("selftest OK")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
    selftest() if sys.argv[1:] == ["selftest"] else main()
