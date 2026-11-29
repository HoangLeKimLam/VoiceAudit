# -*- coding: utf-8 -*-
"""P4 25/10 (CONTEXT §19.6) — dac trung NGON DIEU / NHIP NOI cho kiem chung vien (moi so voi 44 cu va 35 dac trung da dong):
  [0:3]  F0 reset: duong xu huong F0 (semitone, pyworld harvest) 1,5 s TRAI ngoai suy toi moc vs trung vi 150 ms PHAI; do doc trai, phai
  [3:6]  cuong do: dB 60 ms truoc / sau moc (bo +-10 ms) tru muc loi trung vi cua cua so 4 s; hieu (sau - truoc)
  [6:9]  chuoi noi lien tuc (webrtcvad 30 ms): dai chuoi loi ket thuc tai moc ben trai, bat dau ben phai, tong neu moc nam trong loi (s)
  [9:12] formant F1 / F2 (parselmouth Burg): |dF1|, |dF2| giua 40 ms truoc / sau moc, chia trung vi |dF| buoc 40 ms trong 1 s trai; co huu thanh
  feats : tinh tren dung (t, c) cua cache verify_feats (44 dac trung, verify_v1) -> cache/verify_feats_ngondieu.pkl
  fit   : HOC Y HET cham_bo_moi.hoc_fold / cham (da tai lap fcombo toi 1e-4), X = [44 | 12 moi] -> oof/ndieu.pkl + LEDGER (C.danh_gia)
  PYTHONPATH=. python -X utf8 experts/P4/do_ngon_dieu.py feats [--jobs 32] | fit | selftest"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import soundfile as sf

from experts.P4 import common as C

NF3 = 12
CACHE_N = os.path.join(C.P4, "cache", "verify_feats_ngondieu.pkl")
SR = 16000


def _f0(seg: np.ndarray):
    import pyworld as pw
    x = seg.astype(np.float64)
    f0, t = pw.harvest(x, SR, f0_floor=60, f0_ceil=500, frame_period=10)
    return f0, t


def _st(f):
    return 12 * np.log2(np.maximum(f, 1) / 100.0)


def _vad(x: np.ndarray) -> np.ndarray:
    import webrtcvad
    v = webrtcvad.Vad(2); n = int(SR * 0.03)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    return np.array([v.is_speech(pcm[k:k + n].tobytes(), SR) for k in range(0, len(pcm) - n + 1, n)], bool)


def _formant(seg: np.ndarray):
    try:
        import parselmouth
        snd = parselmouth.Sound(seg.astype(np.float64), SR)
        fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500)
        ts = np.arange(0.025, len(seg) / SR - 0.025, 0.01)
        F = np.array([[fm.get_value_at_time(k, t) or np.nan for k in (1, 2)] for t in ts])
        return ts, F
    except Exception:
        return np.zeros(0), np.zeros((0, 2))


def ngon_dieu(x: np.ndarray, t: int) -> np.ndarray:
    """(NF3,) dac trung quanh moc khung t (20 ms) (ham thuan tren tin hieu)."""
    out = np.zeros(NF3, np.float32)
    c = int((t + 0.5) * C.DT * SR)
    # F0
    L = x[max(0, c - int(1.5 * SR)):c]; R = x[c:c + int(0.15 * SR)]
    if len(L) > SR // 4 and len(R) > SR // 20:
        fl, tl = _f0(L); fr, _ = _f0(R)
        vl, vr = fl > 0, fr > 0
        if vl.sum() >= 10 and vr.sum() >= 3:
            sl = _st(fl[vl]); tt = tl[vl] - tl[-1]
            k, b = np.polyfit(tt, sl, 1)
            pred = b + k * (len(L) / SR - tl[-1])
            out[0] = float(np.median(_st(fr[vr])) - pred); out[1] = float(k)
            fr2, tr2 = _f0(x[c:c + int(1.0 * SR)])
            v2 = fr2 > 0
            out[2] = float(np.polyfit(tr2[v2], _st(fr2[v2]), 1)[0]) if v2.sum() >= 10 else 0.0
    # cuong do
    db = lambda s: 10 * np.log10(np.mean(s ** 2) + 1e-10)            # noqa: E731
    w = x[max(0, c - 2 * SR):c + 2 * SR]
    fr_db = np.array([db(w[k:k + 480]) for k in range(0, max(1, len(w) - 480), 480)])
    lv = np.median(fr_db[fr_db > np.percentile(fr_db, 30)]) if len(fr_db) > 3 else db(w)
    a_ = x[max(0, c - int(0.07 * SR)):max(0, c - int(0.01 * SR))]; b_ = x[c + int(0.01 * SR):c + int(0.07 * SR)]
    if len(a_) > 100 and len(b_) > 100:
        out[3], out[4] = db(a_) - lv, db(b_) - lv
        out[5] = out[4] - out[3]
    # chuoi noi
    v = _vad(x)
    if len(v):
        j = min(len(v) - 1, int(c / (0.03 * SR)))
        l = j
        while l > 0 and v[l - 1]:
            l -= 1
        r = j
        while r < len(v) and v[r]:
            r += 1
        out[6], out[7] = (j - l) * 0.03, (r - j) * 0.03
        out[8] = (r - l) * 0.03 if v[j] else 0.0
    # formant
    seg = x[max(0, c - SR):c + int(0.1 * SR)]
    ts, F = _formant(seg)
    if len(ts) > 20:
        tj = (c - max(0, c - SR)) / SR
        i0, i1 = np.argmin(np.abs(ts - (tj - 0.04))), np.argmin(np.abs(ts - (tj + 0.04)))
        d = np.abs(F[i1] - F[i0])
        ref = np.nanmedian(np.abs(F[4:][ts[4:] < tj - 0.05] - F[:-4][ts[4:] < tj - 0.05]), axis=0) if (ts[4:] < tj - 0.05).sum() > 5 else np.array([np.nan, np.nan])
        out[9:11] = np.nan_to_num(d / (ref + 1e-6), nan=0.0, posinf=0.0)
        out[11] = float(np.isfinite(F[i0]).all() and np.isfinite(F[i1]).all())
    return np.nan_to_num(out.astype(np.float32))


def mot_tep(i: str, wav: str, t: np.ndarray) -> np.ndarray:
    x, sr = sf.read(wav, dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    assert sr == SR
    return np.array([ngon_dieu(x, int(tt)) for tt in t], np.float32).reshape(-1, NF3)


def feats(jobs: int) -> None:
    from joblib import Parallel, delayed
    from experts.P4 import arm_verify as V
    F = pickle.load(open(V.CACHE, "rb")); items = C.items_nat()
    ids = [i for i in F if i in items and items[i]["wav"]]
    out = Parallel(n_jobs=jobs, batch_size=8, verbose=5)(delayed(mot_tep)(i, items[i]["wav"], F[i]["t"]) for i in ids)
    pickle.dump({i: {"E": e, "t": F[i]["t"], "c": F[i]["c"]} for i, e in zip(ids, out)}, open(CACHE_N, "wb"))
    print("->", CACHE_N, len(ids))


def fit() -> None:
    from experts.P4 import arm_verify as V
    from experts.P4 import cham_bo_moi as B
    items = C.items_nat()
    F = pickle.load(open(V.CACHE, "rb")); E = pickle.load(open(CACHE_N, "rb"))
    Fc = {}
    for i, o in F.items():
        if i in E:
            assert np.array_equal(o["t"], E[i]["t"])
            Fc[i] = {**o, "X": np.hstack([o["X"], E[i]["E"]]).astype(np.float32)}
    oof = {}
    for f in range(5):
        mg, mx = B.hoc_fold(Fc, items, f, {})
        for i in [i for i in Fc if items[i]["fold"] == f]:
            oof[i] = B.cham(Fc[i], mg, mx)
        print(f"  fold {f} xong", flush=True)
    C.save_oof("ndieu", oof)
    C.danh_gia("ndieu", f"H1 nhu fcombo + {NF3} dac trung ngon dieu / nhip noi (do_ngon_dieu, 25/10)")
    print("-> oof/ndieu.pkl", len(oof))


def selftest() -> None:
    from scipy.signal import sawtooth
    t = np.arange(SR * 4) / SR
    f = np.where(t < 2.0, 150 * (1 - 0.05 * t), 190.0)               # giong xuong dan roi RESET len 190 Hz tai 2 s
    x = (0.3 * sawtooth(2 * np.pi * np.cumsum(f) / SR) * (1 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)
    v = ngon_dieu(x, int(2.0 / C.DT))
    assert v.shape == (NF3,) and v[0] > 2.0, v                        # F0 reset > 2 semitone so voi xu huong trai
    assert v[8] > 3.0, v                                              # moc nam giua chuoi loi dai
    w = ngon_dieu(x, int(1.0 / C.DT))
    assert abs(w[0]) < 1.0, w                                         # khong co reset -> gan 0
    print("do_ngon_dieu selftest dat", np.round(v, 2))


if __name__ == "__main__":
    a = sys.argv[1] if sys.argv[1:] else "selftest"
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 32
    {"feats": lambda: feats(jobs), "fit": fit, "selftest": selftest}[a]()
