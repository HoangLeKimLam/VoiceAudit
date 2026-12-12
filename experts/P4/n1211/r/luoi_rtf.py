# -*- coding: utf-8 -*-
"""11/12 luong R, R1 (lanes/P4/moi_0612/BAO_R.md): RTF + RAM cua LUOI CODEC nen hien hanh tren CPU, ca tep, KHONG doi thong ke.
MULCQG = 4 gia thuyet sin (luoi_gpu.H) + luoi.z_cat; LEN7V vi them = KBD 44,1k/1024 (sk = max sin, KBD) + chuan 3 gia thuyet + chon zg max + 1 Viterbi troi (len4, D 12);
LEN2 en them = KBD 16k/512 @128 + chuan + 1 Viterbi (len2). lam_sao (tim theta) khong tinh: chi dung luc hoc.
Cach cai (--impl): torch4 = ma_tran_gpu(dev="cpu") fp32 torch 4 luong (cung ma sinh cache); cd1 = sin bang luoi_cd fp64 1 luong, KBD bang torch 1 luong;
nb = sin bang mdct_nb (R3, numba), KBD bang mdct_nb.ma_tran_fft (tuong quan FFT fp64).
  python luoi_rtf.py --impl torch4|cd1|nb [--lap 3] [--ngan 10] -> experts/P4/cache/n1211_r/luoi_<impl>.json"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--impl", default="torch4"); ap.add_argument("--lap", type=int, default=3); ap.add_argument("--ngan", type=int, default=10)
ap.add_argument("--chi", default="vi,en,ngan"); a = ap.parse_args(); sys.argv = sys.argv[:1]
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("", "experts/P4/n1205/rtf", "experts/P4/n1205/luoi_codec", "experts/P4/n1206/a1f", "experts/P4/n1206/a3k", "experts/P4/n1209/len2", "experts/P4/n1209/len4", "experts/P4/n1211/r"):
    sys.path.insert(0, os.path.join(KHO, p))
import torch  # noqa: E402
import soundfile as sf  # noqa: E402
import do_rtf as DR  # noqa: E402  (Ram, DoTai, cho_yen, TEP_VI, tep_dai, ds_ngan — khong sua)
import luoi as L  # noqa: E402
import luoi_gpu as LG  # noqa: E402
import aac as A  # noqa: E402
import len2 as L2  # noqa: E402
VIT2 = L2.vit
import len4 as L4  # noqa: E402  (gan L2.vit = vit troi)
VIT4 = L4.vit; L4.D = 12
OD = os.path.join(KHO, "experts/P4/cache/n1211_r"); os.makedirs(OD, exist_ok=True)
NT = 4 if a.impl == "torch4" else 1
torch.set_num_threads(NT)
LAM = {"vi": 28.0, "en": 100.0}                   # theta xap xi (vi 27,9-28,8 #560; en LEN2 phan vi 0,995) — chi phi Viterbi gan nhu khong phu thuoc
if a.impl == "nb":
    import mdct_nb as NB  # noqa: E402


def q_sin(xu, rate, N):
    if a.impl == "torch4":
        return LG.ma_tran_gpu(xu, rate, N, dev="cpu", lo=8192)
    if a.impl == "cd1":
        import luoi_cd as CD
        return CD.ma_tran_cd(xu, rate, N)
    return NB.ma_tran_nb(xu, rate, N)


def q_kbd(xu, rate, N):
    if a.impl == "nb":
        return NB.ma_tran_fft(xu, rate, N, "kbd")
    return A.ma_tran_gpu(xu, rate, N, "kbd", dev="cpu", lo=8192)


class Do:
    """do theo thanh phan: tuong, CPU (process_time = moi luong), RAM them (RSS dinh - RSS luc vao)."""
    def __init__(s):
        s.T = {}

    def __call__(s, lab, f, *x):
        DR.R_.lab = lab; r0 = DR.R_.rss(); DR.R_.pk[lab] = r0; t0 = time.perf_counter(); c0 = time.process_time()
        try:
            return f(*x)
        finally:
            d = s.T.setdefault(lab, {"s": 0.0, "cpu_s": 0.0, "ram_them_gb": 0.0})
            d["s"] += time.perf_counter() - t0; d["cpu_s"] += time.process_time() - c0
            d["ram_them_gb"] = max(d["ram_them_gb"], (DR.R_.pk.get(lab, r0) - r0) / DR.GB); DR.R_.lab = "khac"


def mot(x, lg, do: Do):
    Q, XU = {}, {}
    for rate, N in LG.H:
        xu = XU[rate] = do("mulcqg_len_tan", L.len_tan, x, rate)
        Q[(rate, N)] = do(f"mulcqg_q_{rate}/{N}", q_sin, xu, rate, N)
        do("mulcqg_z_cat", L.z_cat, Q[(rate, N)])
    if lg == "vi":
        qk = do("len7v_q_kbd_44100/1024", q_kbd, XU[44100], 44100, 1024)
        best = None
        for q in (Q[(48000, 576)], Q[(44100, 576)], None):
            q = do("len7v_chuan_chon", lambda q: np.maximum(Q[(44100, 1024)], qk) if q is None else q, q)
            u, zg = do("len7v_chuan_chon", L2.chuan, q)
            if best is None or zg > best[0]:
                best = (zg, u)
        if best[0] >= L2.G0:
            do("len7v_viterbi", VIT4, best[1], LAM[lg])
    else:
        qk = do("len2_q_kbd_16000/512", q_kbd, x.astype(np.float64), 16000, 512)
        qk = qk.reshape(512 // 128, 128, qk.shape[1]).max(0)
        u, zg = do("len2_chuan", L2.chuan, qk)
        if zg >= L2.G0:
            do("len2_viterbi", VIT2, u, LAM[lg])


def chay(ten, X):
    """X = [(id, lg, x)]; a.lap lan; moi lan cho may yen <= 60 s (RTF_CHO)."""
    cores = sorted(os.sched_getaffinity(0)); out = []
    mot(X[0][2][: 16000 * 10], X[0][1], Do())                                       # khoi dong (JIT numba / torch), khong tinh
    for k in range(a.lap):
        y = DR.cho_yen(cores); dt = DR.DoTai(cores); do = Do(); w0 = time.perf_counter(); c0 = time.process_time()
        for i, lg, x in X:
            mot(x, lg, do)
        am = sum(len(x) for _, _, x in X) / 16000
        r = {"yen": y, "tai": dt.xong(), "am_s": am, "tang": do.T, "tuong_s": time.perf_counter() - w0, "cpu_s": time.process_time() - c0}
        out.append(r)
        print(f"{ten} lap {k}: {am:.0f} s am, tuong {r['tuong_s']:.1f} s (RTF {r['tuong_s'] / am:.4f}), CPU {r['cpu_s']:.1f} s (RTF {r['cpu_s'] / am:.4f}); "
              f"tai {r['tai']}; yen {y}", flush=True)
        for lab, v in do.T.items():
            print(f"   {lab}: tuong {v['s'] / am:.4f} CPU {v['cpu_s'] / am:.4f} RAM+ {v['ram_them_gb']:.3f} GB", flush=True)
    return out


def doc(w):
    x, sr = sf.read(w, dtype="float64"); assert sr == 16000, (w, sr)
    return x.mean(1) if x.ndim > 1 else x


R = {"impl": a.impl, "luong": NT, "nhan": sorted(os.sched_getaffinity(0)), "loadavg0": os.getloadavg()}
chi = a.chi.split(",")
if "vi" in chi:
    R["vi"] = chay("vi", [(DR.TEP_VI[1], "vi", doc(DR.TEP_VI[2]))])
if "en" in chi:
    bo, i, w = DR.tep_dai("en"); R["en_tep"] = i; R["en"] = chay("en", [(i, "en", doc(w))])
if "ngan" in chi and a.ngan:
    D = DR.ds_ngan(a.ngan)
    for lg in ("vi", "en"):
        R[f"ngan_{lg}"] = chay(f"ngan_{lg}", [(i, l, doc(w)) for i, l, w, _ in D if l == lg])
R["ru_maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / DR.GB
TEN = a.impl + os.environ.get("HAU", "")
json.dump(R, open(os.path.join(OD, f"luoi_{TEN}.json"), "w"), indent=1, default=float)
print("ru_maxrss", round(R["ru_maxrss_gb"], 2), "GB ->", os.path.join(OD, f"luoi_{TEN}.json"))
