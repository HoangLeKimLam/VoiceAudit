# -*- coding: utf-8 -*-
"""k01_whisper: DAI DUOI FPR 0,2-2 % (proxy h10, nghien_cuu_0911/h10 §giao thuc) tren OOF natvi / naten goc, theo kenh.
Nguong fold f = phan vi (1 - q) cua diem max cot c tren tep that (vi bo VSS) fold != f; tep sua fold f bat duoc neu max cot c trong
+-100 ms quanh moc that cua kenh do > nguong. Dai duoi = TPR trung binh 6 muc q chia log 0,2 %..2 %. Bootstrap cap 300 lan theo nguoi noi.
  python -m experts.P4.n1011.k01_whisper.duoi --ref <oof> --arms <oof> ... [--lang vi] [--json out.json]
  python -m experts.P4.n1011.k01_whisper.duoi selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

from experts.P4 import common as C

QS = np.geomspace(0.002, 0.02, 6)


def bang(items: dict, oof: dict, c: int, lang: str) -> tuple:
    """(diem max tep that, fold, nguoi), (diem tai moc tep sua, fold, nguoi) cho kenh c (ham thuan tren dau vao)."""
    R, E = [], []
    w = int(round(C.TOL / C.DT))
    for i, s in oof.items():
        it = items.get(i)
        if it is None or it["set"] not in C.NAT or it["cfg"] != "goc" or it["meta"].get("lang") != lang:
            continue
        s = np.asarray(s[:, c], np.float32); per = str(it["meta"].get("person"))
        if it["real"]:
            if it["meta"].get("source") != "vss":
                R.append((float(s.max()), it["fold"], per))
            continue
        js = C.joints2(it["meta"])[c]
        if js:
            E.append((max(float(s[max(0, int(j / C.DT) - w):int(j / C.DT) + w + 1].max(initial=0)) for j in js), it["fold"], per))
    return R, E


def duoi(R: list, E: list, keepR=None, keepE=None) -> float:
    r = np.array([x[0] for x in R]); fr = np.array([x[1] for x in R])
    e = np.array([x[0] for x in E]); fe = np.array([x[1] for x in E])
    if keepR is not None:
        r, fr, e, fe = r[keepR], fr[keepR], e[keepE], fe[keepE]
    tp = []
    for q in QS:
        hit = 0
        for f in range(5):
            m = fe == f
            if m.any():
                hit += int((e[m] > np.quantile(r[fr != f], 1 - q)).sum())
        tp.append(hit / max(len(e), 1))
    return float(np.mean(tp))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--lang", default="vi")
    ap.add_argument("--json", default="")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    items = C.items_nat()
    load = lambda n: pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb"))  # noqa: E731
    ref = load(a.ref)
    arms = {n: load(n) for n in a.arms}
    ids = set(ref).intersection(*arms.values()) if arms else set(ref)
    rng = np.random.default_rng(0)
    res = {}
    print(f"| {a.lang} kenh | arm | dai duoi | Δ vs {a.ref} | SE Δ (boot nguoi) | P(Δ>0) |\n|---|---|---|---|---|---|")
    for c, ten in ((0, "ghep"), (1, "xoa")):
        R0, E0 = bang(items, {i: ref[i] for i in ids}, c, a.lang)
        per = sorted({x[2] for x in R0 + E0}); pid = {p: k for k, p in enumerate(per)}
        pr, pe = np.array([pid[x[2]] for x in R0]), np.array([pid[x[2]] for x in E0])
        boots = []
        for _ in range(a.boot):
            cnt = np.bincount(rng.integers(0, len(per), len(per)), minlength=len(per))
            boots.append((np.repeat(np.arange(len(pr)), cnt[pr]), np.repeat(np.arange(len(pe)), cnt[pe])))
        b0 = np.array([duoi(R0, E0, kr, ke) for kr, ke in boots]); d0 = duoi(R0, E0)
        res[(ten, a.ref)] = {"duoi": d0}
        print(f"| {ten} | {a.ref} | {d0:.3f} | | | |")
        for n, o in arms.items():
            R, E = bang(items, {i: o[i] for i in ids}, c, a.lang)
            d = duoi(R, E) - d0
            bd = np.array([duoi(R, E, kr, ke) for kr, ke in boots]) - b0
            res[(ten, n)] = {"duoi": d + d0, "d": d, "se": float(bd.std()), "p": float((bd > 0).mean())}
            print(f"| {ten} | {n} | {d + d0:.3f} | {d:+.3f} | {bd.std():.3f} | {(bd > 0).mean():.2f} |", flush=True)
    if a.json:
        json.dump({f"{k[0]}|{k[1]}": v for k, v in res.items()}, open(a.json, "w"), indent=1)


def selftest() -> None:
    R = [(float(x), f, str(k)) for k, (x, f) in enumerate(zip(np.linspace(0, 1, 500), np.arange(500) % 5))]
    assert duoi(R, [(2.0, 0, "a"), (-1.0, 1, "b")]) == 0.5
    assert abs(duoi(R, [(0.99, 0, "a")]) - 2 / 6) < 1e-9            # 0,99 chi vuot nguong o q = 1,26 % va 2 %
    print("duoi selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
