# -*- coding: utf-8 -*-
"""P4 25/10 (CONTEXT §19.1) — kiem H0 «mo hinh bat VET NOI» (Negroni 2024: noi de lai ro pho < 80 Hz / > 7,9 kHz).
  negroni : KHONG huan luyen. Moi tep natvi / naten goc co wav: STFT Hann 4096 buoc 512, dB; chuoi theo khung = trung binh 16 bin thap nhat
            (0-62 Hz) va 5 bin cao nhat (> 7 980 Hz); diem tep = dynamic range (max - min) va max |buoc nhay khung ke|.
            AUC tep sua (theo loai / muc / fade_ms) vs tep that; % moi noi trung vi tri buoc nhay lon nhat (+-0,25 s).
  fade    : OOF ngansach3 (nguong DK.nguong = phan vi 99,5 % max tep that cung ngon ngu, fold khac): % thao tac 03 bat dung theo
            loai x fade_ms (0 / 5 / 20 / 30 / 50) x muc (thuong / ky / vung) cho fuse1 va verify_v1 (fcombo_v_vbal).
  PYTHONPATH=. python -X utf8 experts/P4/kiem_h0.py negroni [--jobs 32] | fade        -> experts/P4/dem/H0_{NEGRONI,FADE}.md"""
from __future__ import annotations

import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import soundfile as sf

from experts.P4 import common as C

NFFT, HOP = 4096, 512


def chuoi(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(thap, cao) dB trung binh theo khung (ham thuan)."""
    from scipy.signal import stft
    _, _, Z = stft(x, fs=16000, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    d = 20 * np.log10(np.abs(Z) + 1e-7)
    return d[:16].mean(0), d[-5:].mean(0)


def mot(i: str, wav: str) -> dict:
    x, sr = sf.read(wav, dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    lo, hi = chuoi(x)
    t = (np.arange(len(lo)) * HOP + NFFT / 2) / 16000
    out = {"t": t}
    for nm, s in (("lo", lo), ("hi", hi)):
        j = np.abs(np.diff(s))
        out[nm + "_dr"] = float(s.max() - s.min())
        out[nm + "_jmax"] = float(j.max()) if len(j) else 0.0
        out[nm + "_tj"] = float(t[1:][np.argmax(j)]) if len(j) else -1.0
    return out


def auc(pos: list, neg: list) -> float:
    p, n = np.asarray(pos, float), np.asarray(neg, float)
    if not len(p) or not len(n):
        return float("nan")
    return float(((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean()))


def muc(kind: str) -> str:
    return "ky" if kind.endswith("_ky") else "vung" if kind.endswith("_vung") else "thuong"


def negroni(jobs: int) -> None:
    from joblib import Parallel, delayed
    from v6.natural import req_check as RC
    items = C.items_nat()
    its = {i: it for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["wav"]}
    res = dict(zip(its, Parallel(n_jobs=jobs, batch_size=32, verbose=2)(delayed(mot)(i, it["wav"]) for i, it in its.items())))
    real = {lg: [i for i, it in its.items() if it["real"] and it["meta"]["lang"][:2] == lg] for lg in ("vi", "en")}
    grp = defaultdict(list)                                           # (lang, loai, muc, fade) -> ids
    for i, it in its.items():
        e03 = [e for e in it["meta"].get("edits", []) if str(e.get("level2", "")).startswith("03") and RC.is_segment(e)]
        if not e03 or it["real"]:
            continue
        e = e03[0]
        grp[(it["meta"]["lang"][:2], RC.edit_type(e), muc(it["kind"]), e.get("fade_ms"))].append(i)
    L = ["# H0 (a) — phep Negroni KHONG huan luyen tren natvi / naten goc (CONTEXT §19.1)", "",
         "AUC tep sua vs tep that cung ngon ngu. dr = dynamic range chuoi dB khung (max - min); jmax = buoc nhay khung ke lon nhat; "
         "trung = % tep sua co buoc nhay lon nhat trong +-0,25 s quanh mot moi noi. lo = 0-62 Hz, hi = > 7 980 Hz.", "",
         "| lang | loai | muc | fade ms | n | AUC lo_dr | AUC lo_jmax | AUC hi_dr | AUC hi_jmax | trung lo | trung hi |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(grp, key=lambda k: (k[0], k[1], k[2], -1 if k[3] is None else k[3])):
        ids = grp[k]
        if len(ids) < 15:
            continue
        neg = real[k[0]]
        row = [auc([res[i][f] for i in ids], [res[i][f] for i in neg]) for f in ("lo_dr", "lo_jmax", "hi_dr", "hi_jmax")]
        trung = []
        for band in ("lo", "hi"):
            hit = 0
            for i in ids:
                js = [j for j in (C.joints2(items[i]["meta"])[0] + C.joints2(items[i]["meta"])[1])]
                hit += any(abs(res[i][band + "_tj"] - j) <= 0.25 for j in js)
            trung.append(hit / len(ids))
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(ids)} | " + " | ".join(f"{v:.3f}" for v in row) + f" | {trung[0]:.0%} | {trung[1]:.0%} |")
    p = os.path.join(C.DEM, "H0_NEGRONI.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


def fade() -> None:
    from experts.P4 import do_dieu_kien as DK
    from v6.natural import req_check as RC
    items = C.items_nat()
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    arms = {"fuse1": {i: v[:, :2] for i, v in C.fuse1().items()}, "verify_v1": pickle.load(open(os.path.join(C.OOF_DIR, "fcombo_v_vbal.pkl"), "rb"))}
    L = ["# H0 (c) — % thao tac 03 bat dung theo fade_ms x muc, OOF ngansach3 (CONTEXT §19.1)", ""]
    for arm, P in arms.items():
        th = DK.nguong(P, real)
        cnt = defaultdict(lambda: [0, 0])
        for i, it in items.items():
            if it["set"] not in C.NAT or it["cfg"] != "goc" or i not in P or it["real"]:
                continue
            rows = C.D.decode_file(np.asarray(P[i], np.float32), th[(it["meta"]["lang"], it["fold"])], len(P[i]) * C.DT)
            rows = [{**x, "kind": "segment"} for x in rows]
            for e in it["meta"].get("edits", []):
                if not str(e.get("level2", "")).startswith("03") or not RC.is_segment(e):
                    continue
                k = (it["meta"]["lang"][:2], RC.edit_type(e), muc(it["kind"]), e.get("fade_ms"))
                cnt[k][1] += 1
                cnt[k][0] += RC.edit_detected(e, rows)
        L += [f"## {arm}", "", "| lang | loai | muc | fade 0 ms | fade 5 ms | fade 20 ms | fade 30 ms | fade 50 ms |", "|---|---|---|---|---|---|---|---|"]
        for lg in ("vi", "en"):
            for typ in ("ghep", "xoa"):
                for m in ("thuong", "ky", "vung"):
                    cells = []
                    for f in (0.0, 5.0, 20.0, 30.0, 50.0):
                        k, n = cnt.get((lg, typ, m, f), [0, 0])
                        cells.append(f"{k}/{n} = {k / n:.0%}" if n else "-")
                    L.append(f"| {lg} | {typ} | {m} | " + " | ".join(cells) + " |")
        L.append("")
    p = os.path.join(C.DEM, "H0_FADE.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.05, 16000 * 4).astype(np.float32)
    lo0, _ = chuoi(x)
    y = x.copy(); y[32000:] = 0.6 * rng.normal(0, 0.05, 32000) + 0.3        # buoc DC -> ro tan thap tai 2 s
    lo1, _ = chuoi(y)
    assert np.abs(np.diff(lo1)).max() > 3 * np.abs(np.diff(lo0)).max()
    assert abs(auc([2, 3], [0, 1]) - 1) < 1e-9 and abs(auc([1], [1]) - 0.5) < 1e-9
    print("kiem_h0 selftest dat")


if __name__ == "__main__":
    a = sys.argv[1] if sys.argv[1:] else "selftest"
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 24
    {"negroni": lambda: negroni(jobs), "fade": fade, "selftest": selftest}[a]()
