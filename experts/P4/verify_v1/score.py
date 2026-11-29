# -*- coding: utf-8 -*-
"""P4 verify_v1 - chuyen gia kenh `ghep` (cot 0) / `xoa` (cot 1) theo hop dong H3: kiem chung vien HGB tai dinh ung vien (arm_verify).

score_file(wav_path, ctx=None) -> {"ghep": (T,), "xoa": (T,)} float32, khung 20 ms, T = so khung XLS-R = (len(wav) - 400) // 320 + 1.
ctx (tuy chon):
  "p6"  (T, 6) diem khung he thong (fuse1) -> de cu <= 8 dinh / kenh (cach >= 0,3 s) + la dac trung cho kiem chung vien (CACH DA DO OOF).
  "z"   (T, 64) khung XLS-R PCA 64 -> dac trung trai / phai + do bat ngo (Ridge). Thieu z: dung 0 (suy giam, chua do).
  "surp" (T,) do bat ngo da tinh san (mac dinh tu tinh bang weights/surprise_ridge.joblib).
  "x"   song am 16 kHz (bo qua wav_path).
  "lang" "vi" / "en" (tuy chon) -> chon anh xa cot xoa cho tep dai (thieu: anh xa chung).
Tep > 30 s (dai hon moi tep hoc) co p6: cot xoa = p6 cot 1 qua anh xa phan vi fuse1 -> verify_v1 (weights/xoa_dai.json) -> o nguong ngan sach
hanh vi xoa ~ fuse1 (kiem chung vien xoa ngoai phan bo tren am thanh hop micro xa: amilong xoa 25 % -> 4 %); cot ghep giu kiem chung vien.
Khong co p6: de cu bang dinh cua trung binh |diff z| chuan hoa (detect.feats cot j) dua ve 0-1 - DU PHONG NGOAI PHAN BO HOC, chua do.
Diem = 0 moi noi, tai dinh = p kiem chung (ghep: trung binh logit 3 hat giong; xoa: trung binh logit voi p6 cot 1, nhu --mix), khung ke 0,7 p.
  python -m experts.P4.verify_v1.score <wav> [--id <id>]   (co --id: lay p6 tu fuse1 + z tu kho; in dinh)
  python -m experts.P4.verify_v1.score selftest"""
from __future__ import annotations

import functools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)
WEIGHTS = os.path.join(HERE, "weights")
SR, HOP, WIN = 16000, 320, 400
K_SURP, C_SURP = 4, 4.0          # nhu arm_surprise mac dinh
EPS = 1e-4


def n_frames(n_samples: int) -> int:
    """So khung XLS-R cho n mau 16 kHz (ham thuan)."""
    return max(0, (n_samples - WIN) // HOP + 1)


def _logit(p):
    p = np.clip(np.asarray(p, np.float32), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sig(a):
    return 1 / (1 + np.exp(-a))


def nominate_z(z: np.ndarray) -> np.ndarray:
    """p6 gia (T, 6) tu khung XLS-R: cot 0 = cot 1 = trung binh log1p(|diff z| / trung vi) chia max (ham thuan)."""
    z = z.astype(np.float32)
    d = np.abs(np.diff(z, axis=0, prepend=z[:1]))
    j = np.log1p(d / (np.median(d, axis=0, keepdims=True) + 1e-6)).mean(1)
    p6 = np.zeros((len(z), 6), np.float32)
    p6[:, 0] = p6[:, 1] = j / (j.max() + 1e-6)
    return p6


def assemble(T: int, peaks: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """(T,) 0 moi noi; tai dinh = p, hai khung ke = max(., 0,7 p) (ham thuan; nhu arm_verify.fit)."""
    P = np.zeros(T, np.float32)
    for t, p in zip(peaks, probs):
        t = int(t)
        if 0 <= t < T:
            P[t] = max(P[t], p)
            for u in (t - 1, t + 1):
                if 0 <= u < T:
                    P[u] = max(P[u], 0.7 * p)
    return P


@functools.lru_cache(maxsize=None)
def models() -> dict:
    import joblib
    return {k: joblib.load(os.path.join(WEIGHTS, f"{k}.joblib")) for k in ("model_ghep", "model_xoa", "surprise_ridge")}


def load_wav(path: str) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x


def score_file(wav_path: str, ctx: dict | None = None) -> dict:
    from experts.P4 import arm_verify as V
    from experts.P4 import arm_surprise as S
    from experts.P4 import common as C
    ctx = ctx or {}
    x = ctx["x"] if ctx.get("x") is not None else load_wav(wav_path)
    T0 = n_frames(len(x))
    z, p6 = ctx.get("z"), ctx.get("p6")
    T = min([T0] + [len(a) for a in (z, p6) if a is not None])
    z = np.zeros((T, 64), np.float32) if z is None else np.asarray(z[:T], np.float32)
    p6 = nominate_z(z) if p6 is None else np.asarray(p6[:T], np.float32)
    m = models()
    surp = ctx.get("surp")
    if surp is None:
        surp = S.surprise(z, m["surprise_ridge"], K_SURP, C_SURP) if T > K_SURP and np.abs(z).sum() > 0 else np.zeros(T, np.float32)
    out = {}
    for chan, name in ((0, "ghep"), (1, "xoa")):
        pk = C.peaks(p6[:, chan])
        if not len(pk):
            out[name] = np.zeros(T0, np.float32)
            continue
        X = np.stack([V.peak_feats(x, z, p6, surp, int(t), chan) for t in pk])
        if chan == 0:
            pv = _sig(np.mean([_logit(g.predict_proba(X)[:, 1]) for g in m["model_ghep"]], 0))
        else:
            pv = _sig((_logit(m["model_xoa"].predict_proba(X)[:, 1]) + _logit(X[:, 1])) / 2)
        out[name] = assemble(T0, pk, pv)
    if T0 * HOP / SR > DAI and ctx.get("p6") is not None:            # tep dai: xoa = fuse1 anh xa phan vi (tep_dai_du_phong, BAO_CAO_2410 §7)
        xa, xb = xoa_dai().get(str(ctx.get("lang") or "all")[:2], xoa_dai()["all"])[:2]
        out["xoa"] = np.zeros(T0, np.float32)
        out["xoa"][:T] = np.interp(p6[:, 1], xa, xb)
    return out


DAI = 30.0                       # giay; tep hoc natvi / naten dai nhat 28 s


@functools.lru_cache(maxsize=None)
def xoa_dai() -> dict:
    import json
    return json.load(open(os.path.join(WEIGHTS, "xoa_dai.json"), encoding="utf-8"))


def selftest() -> None:
    assert n_frames(158729) == 495 and n_frames(110080) == 343 and n_frames(100) == 0
    rng = np.random.default_rng(0)
    z = rng.normal(size=(200, 64)).astype(np.float32)
    z[120:] += 5.0                                                     # buoc nhay -> dinh de cu tai 120
    p6 = nominate_z(z)
    assert p6.shape == (200, 6) and p6[:, 0].argmax() == 120 and abs(p6[120, 0] - 1) < 1e-4 and (p6[:, 2:] == 0).all()
    P = assemble(10, np.array([0, 5]), np.array([0.8, 0.5]))
    assert P[0] == 0.8 and abs(P[1] - 0.56) < 1e-6 and P[5] == 0.5 and abs(P[4] - 0.35) < 1e-6 and P[9] == 0
    assert abs(_sig(_logit(0.3)) - 0.3) < 1e-5
    print("verify_v1.score selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("wav")
        ap.add_argument("--id", help="id trong kho: lay p6 tu fuse1 va z tu xlsr_frames")
        a = ap.parse_args()
        ctx = {}
        if a.id:
            from experts.P4 import common as C
            ctx = {"p6": C.fuse1()[a.id].astype(np.float32), "z": C.frames(a.id)}
        r = score_file(a.wav, ctx)
        for k, v in r.items():
            pk = np.flatnonzero(v > 0.05)
            print(k, "T", len(v), "max %.3f" % v.max(), "khung >0,05:", [(int(t), round(float(v[t]), 3)) for t in pk if v[t] == v[max(0, t - 1):t + 2].max()][:10])
