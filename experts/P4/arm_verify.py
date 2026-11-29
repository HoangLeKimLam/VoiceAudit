# -*- coding: utf-8 -*-
"""P4 arm H1 - KIEM CHUNG VIEN tai dinh ung vien (hai tang): fuse1 de cu <= 8 dinh / kenh / tep, mo hinh nho cham lai tung dinh
bang dau hieu HAI PHIA tu am thanh goc + khung XLS-R + do bat ngo (arm_surprise), hoc HGB theo fold nguoi noi.
Diem moi cua kenh = 0 moi noi, tai dinh ung vien = p_kiem_chung (hoac trung binh logit voi fuse1, --mix); tep khong co wav giu fuse1.
  python -m experts.P4.arm_verify feats [--jobs 32]      -> experts/P4/cache/verify_feats.pkl (dac trung moi dinh, song song)
  python -m experts.P4.arm_verify fit --tag verify [--mix] [--seed 0]   -> experts/P4/oof/<tag>.pkl + LEDGER
  python -m experts.P4.arm_verify feats --extra [--jobs 32]  -> cache/verify_feats_extra.pkl ({id: {"E": (n, NF2), "t", "c"}} dac_trung_them,
                                                               cung thu tu ung vien (t, c) voi cache cu; chi tinh them, khong dong cache cu)
  python -m experts.P4.arm_verify fit --extra --tag verify_x  -> noi hai cache (44 + NF2 cot) roi hoc nhu cu; assert (t, c) hai cache khop
  THU TU BAT BUOC: feats -> feats --extra -> fit --extra (sinh lai cache cu thi phai chay lai feats --extra; fit --extra tu bat lech).
  python -m experts.P4.arm_verify selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
import soundfile as sf
import zlib
from scipy.signal import stft

from experts.P4 import common as C

CACHE = os.path.join(C.P4, "cache", "verify_feats.pkl")
CACHE_X = os.path.join(C.P4, "cache", "verify_feats_extra.pkl")
CACHE_B = os.path.join(C.P4, "cache", "verify_feats_benign.pkl")
CACHE_A = os.path.join(C.P4, "cache", "verify_feats_aug.pkl")      # ban tang cuong cua tep hoc (khoa <id>@aug): CHI hoc, khong cham   # bo v6benign: CHI cham (doi chung T4.9), khong hoc
SR, HALF, GAP = 16000, 0.30, 0.01       # cua so moi phia 300 ms, chua 10 ms sat moc
EPS = 1e-4
NF = 44                                 # so dac trung (kiem trong selftest)


def _logit(p):
    p = np.clip(np.asarray(p, np.float32), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _band_floor(x: np.ndarray) -> np.ndarray:
    """phan vi 10 % cua cong suat log theo 8 dai (san nhieu), x >= 0,2 s."""
    f, t, Z = stft(x, SR, nperseg=512, noverlap=352)
    P = np.log(np.abs(Z) ** 2 + 1e-10)
    bands = np.array_split(np.arange(len(f)), 8)
    return np.array([np.quantile(P[b].mean(0), 0.1) for b in bands])


def _mfcc_mean(x: np.ndarray) -> np.ndarray:
    import librosa
    return librosa.feature.mfcc(y=x, sr=SR, n_mfcc=13, n_fft=512, hop_length=160).mean(1)


def _f0(x: np.ndarray) -> tuple[float, float]:
    import librosa
    f0 = librosa.yin(x, fmin=70, fmax=400, sr=SR, frame_length=1024, hop_length=160)
    return float(np.median(f0)), float((f0 < 390).mean())


def _vad(x: np.ndarray) -> np.ndarray:
    """1 / 0 moi 30 ms (webrtcvad muc 2)."""
    import webrtcvad
    v = webrtcvad.Vad(2)
    n = int(SR * 0.03)
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    return np.array([v.is_speech(pcm[k:k + n].tobytes(), SR) for k in range(0, len(pcm) - n + 1, n)], np.float32)


def peak_feats(x: np.ndarray, z: np.ndarray, p6: np.ndarray, surp: np.ndarray | None, t: int, chan: int) -> np.ndarray:
    """Dac trung mot dinh tai khung t (ham thuan; x am thanh 16 kHz, z khung XLS-R, p6 (T, 6) fuse1, surp (T,) hoac None)."""
    T = len(p6)
    c = int((t + 0.5) * C.DT * SR)
    L = x[max(0, c - int((HALF + GAP) * SR)):max(0, c - int(GAP * SR))]
    R = x[min(len(x), c + int(GAP * SR)):min(len(x), c + int((HALF + GAP) * SR))]
    if len(L) < SR // 5 or len(R) < SR // 5:
        pad = int(SR * HALF)
        L = np.pad(L, (max(0, pad - len(L)), 0)) if len(L) < pad else L
        R = np.pad(R, (0, max(0, pad - len(R)))) if len(R) < pad else R
    rms = lambda s: 10 * np.log10(np.mean(s ** 2) + 1e-10)                                        # noqa: E731
    zcr = lambda s: float(np.mean(np.abs(np.diff(np.sign(s))) > 0))                               # noqa: E731
    fl, fr = _band_floor(L), _band_floor(R)
    ml, mr = _mfcc_mean(L), _mfcc_mean(R)
    f0l, vl = _f0(L); f0r, vr = _f0(R)
    # gian doan mau sat moc (±10 ms) so voi ±300 ms
    d = np.abs(np.diff(x[max(0, c - int(0.3 * SR)):c + int(0.3 * SR)]))
    mid = len(d) // 2
    disc = float(d[max(0, mid - 160):mid + 160].max() / (np.median(d) + 1e-8)) if len(d) > 400 else 0.0
    # flux pho tai moc / trung vi flux ca tep (kieu flux_moc)
    w = x[max(0, c - 512):c + 512]
    fx = 0.0
    if len(w) >= 1024:
        a, b = np.abs(np.fft.rfft(w[:512] * np.hanning(512))), np.abs(np.fft.rfft(w[512:1024] * np.hanning(512)))
        fx = float(np.linalg.norm(np.log(b + 1e-6) - np.log(a + 1e-6)))
    # VAD quanh moc (±1 s)
    seg = x[max(0, c - SR):c + SR]
    v = _vad(seg) if len(seg) >= 960 else np.zeros(1, np.float32)
    mv = len(v) // 2
    v_l, v_r = float(v[max(0, mv - 10):mv].mean() if mv else 0), float(v[mv:mv + 10].mean() if mv < len(v) else 0)
    tr = np.flatnonzero(np.diff(v) != 0)
    dist_tr = float(np.min(np.abs(tr - mv)) * 0.03) if len(tr) else 1.0
    # khung XLS-R trai / phai (±10 khung)
    k = 10
    zl, zr = z[max(0, t - k):t], z[t + 1:t + 1 + k]
    zl = zl if len(zl) else z[:1]; zr = zr if len(zr) else z[-1:]
    zd = float(np.linalg.norm(zl.mean(0) - zr.mean(0)))
    zs = float(np.log((zl.std(0).mean() + 1e-6) / (zr.std(0).mean() + 1e-6)))
    # fuse1 quanh dinh
    col = p6[:, chan].astype(np.float32)
    loc = col[max(0, t - 50):t + 50]
    zsc = float((col[t] - loc.mean()) / (loc.std() + 1e-6))
    other = p6[t, :2].astype(np.float32)
    s_at = float(surp[t]) if surp is not None and t < len(surp) else 0.0
    s_loc = float(surp[max(0, t - 25):t + 25].mean()) if surp is not None else 0.0
    return np.array([
        chan, col[t], _logit(col[t]), zsc, float(col.max()), float(col[t] / (col.max() + 1e-6)), other[0], other[1], p6[t, 2], p6[t, 3], p6[t, 4],
        t * C.DT, (T - t) * C.DT, T * C.DT,
        rms(L), rms(R), rms(L) - rms(R), zcr(L), zcr(R),
        float(np.abs(fl - fr).mean()), float((fl - fr).mean()), float(fl.mean()), float(fr.mean()),
        float(np.linalg.norm(ml - mr)), float(np.linalg.norm(ml[1:] - mr[1:])),
        f0l, f0r, 12 * np.log2((f0l + 1) / (f0r + 1)), vl, vr,
        disc, fx, v_l, v_r, v_l - v_r, dist_tr,
        zd, zs, s_at, s_loc, float(np.log1p(len(L))), float(np.log1p(len(R))), float(vl * vr), float(abs(rms(L) - rms(R)) > 6)], np.float32)


def labels_at(meta: dict, t: int, chan: int) -> int:
    g, x = C.joints2(meta)
    tt = (t + 0.5) * C.DT
    return int(any(abs(tt - j) <= C.TOL for j in (g if chan == 0 else x)))


def file_feats(i: str, it: dict, p6: np.ndarray, surp: np.ndarray | None, aug_seed: int | None = None) -> dict:
    x, sr = sf.read(it["wav"], dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    assert sr == SR, (i, sr)
    if aug_seed is not None:                                          # ban tang cuong vang / on (sau khi sua); dinh ung vien + nhan giu tu ban sach
        from experts.P4.tang_cuong import aug
        x = aug(x, np.random.default_rng([aug_seed, zlib.crc32(i.encode())]))
    z = C.frames(i)
    T = min(len(z), len(p6))
    rows, lab, idx, ch = [], [], [], []
    k = 8 * int(np.ceil(T * C.DT / 16)) if T * C.DT > 16 else 8       # tep dai: 8 dinh / 16 s (tep <= 16 s giu 8 nhu luc hoc)
    for chan in (0, 1):
        for t in C.peaks(p6[:T, chan], k=k):
            rows.append(peak_feats(x, z, p6[:T], surp, int(t), chan)); lab.append(labels_at(it["meta"], int(t), chan)); idx.append(int(t)); ch.append(chan)
    return {"X": np.array(rows, np.float32).reshape(-1, NF), "y": np.array(lab, np.int8), "t": np.array(idx, np.int32), "c": np.array(ch, np.int8), "T": T}


def file_extra(i: str, wav: str, t: np.ndarray, c: np.ndarray) -> np.ndarray:
    from experts.P4.dac_trung_them import NF2, extra_feats
    x, sr = sf.read(wav, dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    assert sr == SR, (i, sr)
    z = C.frames(i)
    return np.array([extra_feats(x, sr, z, int(tt), int(cc), C.DT) for tt, cc in zip(t, c)], np.float32).reshape(-1, NF2)


def feats_extra(a) -> None:
    from joblib import Parallel, delayed
    items = C.items_nat()
    F = pickle.load(open(CACHE, "rb"))
    ids = [i for i in sorted(F) if items.get(i, {}).get("wav")]
    print(f"{len(ids)}/{len(F)} tep trong cache cu co wav", flush=True)
    out = Parallel(n_jobs=a.jobs, batch_size=16, verbose=5)(delayed(file_extra)(i, items[i]["wav"], F[i]["t"], F[i]["c"]) for i in ids)
    pickle.dump({i: {"E": e, "t": F[i]["t"], "c": F[i]["c"]} for i, e in zip(ids, out)}, open(CACHE_X, "wb"))
    print(f"ung vien {sum(len(o) for o in out)} x {out[0].shape[1] if out else 0} ->", CACHE_X)


def feats(a) -> None:
    from joblib import Parallel, delayed
    if getattr(a, "benign", False):                                   # dac trung cho bo benign (doi chung T4.9) -> cache rieng
        items = C.items_nat(sets=("v6benign",))
        f1 = C.fuse1()
        ids = sorted(i for i in items if items[i]["wav"] and i in f1)
        out = Parallel(n_jobs=a.jobs, batch_size=16, verbose=5)(delayed(file_feats)(i, items[i], f1[i].astype(np.float32), None) for i in ids)
        pickle.dump(dict(zip(ids, out)), open(CACHE_B, "wb"))
        print(f"benign: {len(ids)} tep -> {CACHE_B}", flush=True)
        return
    items = C.items_nat()
    f1 = C.fuse1()
    sp = os.path.join(C.OOF_DIR, "surprise.pkl")
    surp = pickle.load(open(sp, "rb")) if os.path.exists(sp) else {}
    ids = sorted(i for i in items if items[i]["set"] in C.NAT and items[i]["cfg"] == "goc" and items[i]["wav"] and i in f1)
    if getattr(a, "aug", False):                                       # ban tang cuong: cung dinh / nhan, am thanh qua vang + on
        out = Parallel(n_jobs=a.jobs, batch_size=16, verbose=5)(
            delayed(file_feats)(i, items[i], f1[i].astype(np.float32), (surp[i][:, 0].astype(np.float32) if i in surp else None), a.seed) for i in ids)
        pickle.dump({i + "@aug": o for i, o in zip(ids, out)}, open(CACHE_A, "wb"))
        print(f"aug: {len(ids)} tep -> {CACHE_A}", flush=True)
        return
    print(f"{len(ids)} tep co wav + fuse1; surprise: {len(surp)}", flush=True)
    out = Parallel(n_jobs=a.jobs, batch_size=16, verbose=5)(
        delayed(file_feats)(i, items[i], f1[i].astype(np.float32), (surp[i][:, 0].astype(np.float32) if i in surp else None)) for i in ids)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    pickle.dump(dict(zip(ids, out)), open(CACHE, "wb"))
    y = np.concatenate([o["y"] for o in out]); c = np.concatenate([o["c"] for o in out])
    cov = [sum(labels_at(items[i]["meta"], t, ch) for ch, o in ((0, out[k]), (1, out[k])) for t in o["t"][o["c"] == ch]) for k, i in enumerate(ids)]
    nj = sum(len(C.joints2(items[i]["meta"])[0]) + len(C.joints2(items[i]["meta"])[1]) for i in ids)
    print(f"ung vien {len(y)} (ghep {int((c == 0).sum())}, xoa {int((c == 1).sum())}), duong {int(y.sum())}; moc that duoc de cu {sum(cov)}/{nj} = {sum(cov) / max(nj, 1):.3f}", flush=True)
    print("->", CACHE)


def fit(a) -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier
    items = C.items_nat()
    f1 = C.fuse1()
    F = pickle.load(open(CACHE, "rb"))
    if a.extra:
        E = pickle.load(open(CACHE_X, "rb"))
        miss = sorted(set(F) - set(E))
        if miss:
            print(f"CANH BAO: {len(miss)} tep trong cache cu khong co trong cache extra (bo khoi fit, giu fuse1): {miss[:5]}...", flush=True)
        for i in F.keys() & E.keys():                                 # cache cu sinh lai ma chua chay feats --extra -> dung ngay
            assert np.array_equal(F[i]["t"], E[i]["t"]) and np.array_equal(F[i]["c"], E[i]["c"]), f"(t, c) lech o {i}: chay lai feats --extra"
        F = {i: {**o, "X": np.hstack([o["X"], E[i]["E"]])} for i, o in F.items() if i in E}
    B = {}
    if getattr(a, "benign", False) and os.path.exists(CACHE_B):         # benign: chi cham bang mo hinh fold cua nguoi noi, KHONG hoc
        B = pickle.load(open(CACHE_B, "rb"))
        items.update(C.items_nat(sets=("v6benign",)))
        F = {**F, **B}
    A = {}
    if getattr(a, "aug", False) and os.path.exists(CACHE_A):             # them ban tang cuong vao tap HOC (fold cua tep goc), khong cham
        A = {k: v for k, v in pickle.load(open(CACHE_A, "rb")).items() if k[:-4] in F}
        F = {**F, **A}
    ids = sorted(F)
    fold = np.array([items[i[:-4] if i.endswith("@aug") else i]["fold"] for i in ids])
    oof = {}
    for f in range(5):
        tr = [i for i, fo in zip(ids, fold) if fo != f and i not in B]
        te = [i for i, fo in zip(ids, fold) if fo == f and i not in A]
        models = []
        for chan in (0, 1):
            X = np.vstack([F[i]["X"][F[i]["c"] == chan] for i in tr]); y = np.concatenate([F[i]["y"][F[i]["c"] == chan] for i in tr])
            models.append(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=a.seed, class_weight="balanced" if a.balanced else None).fit(X, y))
        for i in te:
            o, P = F[i], np.zeros((o_T := F[i]["T"], 2), np.float32)
            for chan in (0, 1):
                m = o["c"] == chan
                if not m.any():
                    continue
                pv = models[chan].predict_proba(o["X"][m])[:, 1]
                if a.mix:
                    pv = 1 / (1 + np.exp(-(_logit(pv) + _logit(o["X"][m][:, 1])) / 2))
                for t, p in zip(o["t"][m], pv):
                    P[t, chan] = max(P[t, chan], p)
                    for dt in (-1, 1):
                        if 0 <= t + dt < o_T:
                            P[t + dt, chan] = max(P[t + dt, chan], 0.7 * p)
            oof[i] = P
        print(f"  fold {f} xong ({len(te)} tep)", flush=True)
    # tep goc khong co wav: giu fuse1 (de ghep_thu khong bao thieu, va de so cung tap)
    for i, it in items.items():
        if it["set"] in C.NAT and it["cfg"] == "goc" and i not in oof and i in f1:
            oof[i] = f1[i][:, :2].astype(np.float32)
    C.save_oof(a.tag, oof)
    C.danh_gia(a.tag, f"H1 kiem chung vien tai dinh fuse1 (<=8/kenh), {F[ids[0]]['X'].shape[1]} dac trung hai phia (extra={int(a.extra)}, aug={int(getattr(a, 'aug', False))}), mix={int(a.mix)} bal={int(a.balanced)} seed={a.seed}; tep khong wav giu fuse1")


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(scale=0.05, size=SR * 3).astype(np.float32)
    x[SR * 3 // 2:] *= 4                                       # nua sau to hon 12 dB
    z = rng.normal(size=(150, 64)).astype(np.float32)
    p6 = np.full((150, 6), 0.1, np.float32); p6[75, 0] = 0.9
    v = peak_feats(x, z, p6, None, 75, 0)
    assert v.shape == (NF,) and np.isfinite(v).all()
    assert v[16] < -9 and v[-1] == 1.0                         # rms L - R am ro; co lech > 6 dB
    assert labels_at({"edits": [{"level2": "03_ghep_giong_that", "kind": "segment", "sub": "cat_bo", "joint": 1.51, "start": 1, "end": 2}]}, 75, 1) == 1
    assert labels_at({"edits": []}, 75, 0) == 0
    print("arm_verify selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("step", choices=["feats", "fit"])
        ap.add_argument("--jobs", type=int, default=32)
        ap.add_argument("--tag", default="verify")
        ap.add_argument("--mix", action="store_true")
        ap.add_argument("--balanced", action="store_true")
        ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--aug", action="store_true", help="feats: dac trung ban tang cuong vang/on cua tep hoc -> cache rieng; fit: them vao tap hoc")
        ap.add_argument("--benign", action="store_true", help="feats: dac trung bo v6benign -> cache rieng; fit: cham benign bang mo hinh fold (khong hoc)")
        ap.add_argument("--extra", action="store_true", help="feats: tinh them dac_trung_them vao cache rieng; fit: noi hai cache")
        a = ap.parse_args()
        (feats_extra(a) if a.extra else feats(a)) if a.step == "feats" else fit(a)
