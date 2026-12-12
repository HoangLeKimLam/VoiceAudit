# -*- coding: utf-8 -*-
"""P5 · 05/12: bo AM TINH KIEU 02 cua rieng P5 (p5_sua02) - sua MOT DOAN tren loi THAT (VIVOS vi / LibriSpeech en) bang xu ly tin hieu.
Ly do: dau ra TCN (E6T) bao nham 'may' tren tep doi giong / khu on mot doan cua natvi, ma bo cua P5 khong co loai tep nay -> khong
chon duoc cach sua ma khong dom tap cham. Bo nay vua lam mau am kho de hoc vua la thuoc chon (OOF theo nguoi).
  giong_cuc_bo (02_giong_cuc_bo): doi cao do +-1..4 nua cung - V1 librosa pitch_shift · V2 ffmpeg rubberband · V3 WORLD (pyworld)
                                  · V4 PSOLA (parselmouth) · V6 python-stretch (Signalsmith)   [V5 pedalboard: loi nap tren may nay]
  nen_cuc_bo   (02_nen_cuc_bo):   ffmpeg afftdn (nr 12-40, nf -20, tn=1 - cong thuc natvi) · ffmpeg afftdn nhieu trang · noisereduce (dung / khong dung)
Doan 0,5-3 s (natvi 0,4-2,9 s), cach bien >= 0,3 s, mep chinh +-60 ms ve khung nang luong thap; xu ly doan + dem 50 ms hai ben,
lay phan giua, tron cheo 20 ms; do dai giu nguyen. Moi tep goc -> mot ban sua; meta.person giu nguyen (cung fold voi tep goc).
  .venv/bin/python experts/P5/du_lieu/sinh_sua02.py [--n 500] [--seed 0]"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
V6 = os.path.join(BASE, "data_labels", "v6")
OUT = os.path.join(V6, "p5_sua02")
SR = 16000
GIONG = ("V1", "V2", "V3", "V4", "V6")
NEN = ("afftdn", "afftdn_w", "noisereduce", "noisereduce_st")   # anlmdn bo: gan nhu khong doi loi sach (-26..-46 dB)


def ffmpeg(y: np.ndarray, af: str) -> np.ndarray:
    d = tempfile.mkdtemp()
    a, b = os.path.join(d, "i.wav"), os.path.join(d, "o.wav")
    try:
        sf.write(a, y.astype(np.float32), SR, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a, "-af", af, "-ar", str(SR), "-ac", "1", "-c:a", "pcm_f32le", b], check=True)
        z, _ = sf.read(b, dtype="float32")
    finally:
        for p in (a, b):
            if os.path.exists(p):
                os.remove(p)
        os.rmdir(d)
    return np.pad(z, (0, max(0, len(y) - len(z))))[: len(y)]


def doi_giong(y: np.ndarray, fam: str, st: float) -> tuple[np.ndarray, dict]:
    if fam == "V1":
        import librosa
        return librosa.effects.pitch_shift(y, sr=SR, n_steps=st), {"tool": "librosa pitch_shift", "tool_group": "phase_vocoder"}
    if fam == "V2":
        return ffmpeg(y, f"rubberband=pitch={2 ** (st / 12):.5f}"), {"tool": "ffmpeg rubberband", "tool_group": "rubberband"}
    if fam == "V3":
        import pyworld as pw
        x = y.astype(np.float64)
        f0, t = pw.dio(x, SR); f0 = pw.stonemask(x, f0, t, SR)
        sp = pw.cheaptrick(x, f0, t, SR); ap = pw.d4c(x, f0, t, SR)
        z = pw.synthesize(f0 * 2 ** (st / 12), sp, ap, SR)
        return np.pad(z, (0, max(0, len(y) - len(z))))[: len(y)].astype(np.float32), {"tool": "WORLD (pyworld)", "tool_group": "world"}
    if fam == "V4":
        import parselmouth
        from parselmouth.praat import call
        s = parselmouth.Sound(y.astype(np.float64), SR)
        man = call(s, "To Manipulation", 0.01, 60, 500)
        pt = call(man, "Extract pitch tier")
        call(pt, "Multiply frequencies", s.xmin, s.xmax, 2 ** (st / 12))
        call([pt, man], "Replace pitch tier")
        z = call(man, "Get resynthesis (overlap-add)").values[0]
        return np.pad(z, (0, max(0, len(y) - len(z))))[: len(y)].astype(np.float32), {"tool": "PSOLA (parselmouth)", "tool_group": "psola"}
    if fam == "V6":
        import python_stretch as ps
        s = ps.Signalsmith.Stretch(); s.preset(1, SR); s.setTransposeSemitones(st)
        z = np.asarray(s.process(y[None].astype(np.float32)))[0]
        return np.pad(z, (0, max(0, len(y) - len(z))))[: len(y)].astype(np.float32), {"tool": "python-stretch (Signalsmith)", "tool_group": "signalsmith"}
    raise ValueError(fam)


def khu_on(y: np.ndarray, tool: str, rng) -> tuple[np.ndarray, dict]:
    if tool == "afftdn":
        nr = round(float(rng.uniform(12, 40)), 1)
        return ffmpeg(y, f"afftdn=nr={nr}:nf=-20:tn=1"), {"tool": "ffmpeg afftdn", "nr": nr, "nf": -20}
    if tool == "afftdn_w":
        nr, nf = round(float(rng.uniform(20, 50)), 1), round(float(rng.uniform(-40, -25)), 1)
        return ffmpeg(y, f"afftdn=nr={nr}:nf={nf}:nt=w"), {"tool": "ffmpeg afftdn (nhieu trang)", "nr": nr, "nf": nf}
    import noisereduce as nrd
    if tool == "noisereduce_st":
        th = round(float(rng.uniform(1.0, 2.0)), 2)
        return nrd.reduce_noise(y=y, sr=SR, stationary=True, prop_decrease=1.0, n_std_thresh_stationary=th).astype(np.float32), \
            {"tool": "noisereduce (dung)", "n_std_thresh": th}
    pd = round(float(rng.uniform(0.6, 1.0)), 2)
    return nrd.reduce_noise(y=y, sr=SR, stationary=False, prop_decrease=pd).astype(np.float32), {"tool": "noisereduce", "prop_decrease": pd}


def chon_doan(y: np.ndarray, rng) -> tuple[int, int] | None:
    T = len(y) / SR
    if T < 1.4:
        return None
    L = float(rng.uniform(0.5, min(3.0, T - 0.6)))
    a = float(rng.uniform(0.3, T - 0.3 - L))
    hop = int(0.01 * SR)
    e = np.array([np.sqrt(np.mean(y[i:i + 2 * hop] ** 2) + 1e-12) for i in range(0, len(y) - 2 * hop, hop)])

    def snap(t):
        i = int(t * 100); lo, hi = max(0, i - 6), min(len(e), i + 7)
        return (lo + int(np.argmin(e[lo:hi]))) * hop if hi > lo else int(t * SR)
    ia, ib = snap(a), snap(a + L)
    return (ia, ib) if ib - ia >= int(0.4 * SR) else None


def ghep(y: np.ndarray, ia: int, ib: int, f) -> np.ndarray:
    pad, xf = int(0.05 * SR), int(0.02 * SR)
    a0, b0 = max(0, ia - pad), min(len(y), ib + pad)
    z = f(y[a0:b0])[ia - a0: ia - a0 + (ib - ia)]
    out = y.copy()
    w = np.ones(ib - ia, np.float32); r = np.linspace(0, 1, xf, dtype=np.float32)
    w[:xf] = r; w[-xf:] = r[::-1]
    out[ia:ib] = w * z + (1 - w) * y[ia:ib]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    V4 = os.path.join(BASE, "data_labels", "realistic_v4")
    out_man, n_ok = [], collections.Counter()
    for s, pre in (("p5_vivos_that", "p5s2v"), ("p5_libri_that", "p5s2l")):
        M = [e for e in json.load(open(os.path.join(V6, s, "manifest.json"), encoding="utf-8")) if e["cfg"] == "goc" and not e["meta"].get("edits")]
        by = collections.defaultdict(list)
        for e in M:
            by[e["meta"]["person"]].append(e)
        for v in by.values():
            rng.shuffle(v)
        pick, k = [], 0                                          # vong tron qua nguoi -> moi nguoi it tep
        while len(pick) < a.n and any(len(v) > k for v in by.values()):
            for p in sorted(by):
                if len(by[p]) > k and len(pick) < a.n:
                    pick.append(by[p][k])
            k += 1
        for j, e in enumerate(pick):
            y, sr = sf.read(os.path.normpath(os.path.join(V4, e["wav"])), dtype="float32")
            y = y.mean(1) if y.ndim > 1 else y
            assert sr == SR
            d = chon_doan(y, rng)
            if d is None:
                continue
            ia, ib = d
            if j % 2 == 0:
                fam = GIONG[(j // 2) % len(GIONG)]
                st = float(rng.choice([-4, -3, -2, -1, 1, 2, 3, 4]))
                info = {}
                def f(x, fam=fam, st=st):
                    z, i = doi_giong(x, fam, st); info.update(i); return z
                kind, L2, extra = "giong_cuc_bo", "02_giong_cuc_bo", {"tool_family": fam, "n_steps": st}
            else:
                tool = NEN[(j // 2) % len(NEN)]
                info = {}
                def f(x, tool=tool):
                    z, i = khu_on(x, tool, rng); info.update(i); return z
                kind, L2, extra = "nen_cuc_bo", "02_nen_cuc_bo", {"tool_family": "P5_" + tool}
            try:
                z = ghep(y, ia, ib, f)
            except Exception as ex:  # noqa: BLE001
                n_ok["loi_" + kind] += 1; print("LOI", e["id"], kind, repr(ex)[:120], flush=True); continue
            pk = float(np.abs(z).max())
            if pk > 0.999:
                z = z * (0.999 / pk)
            i = f"{pre}_{e['meta']['host_file']}_{kind}"
            rel = f"../v6/p5_sua02/{kind}/{i}.wav"
            os.makedirs(os.path.join(OUT, kind), exist_ok=True)
            sf.write(os.path.join(OUT, kind, i + ".wav"), z, SR, subtype="PCM_16")
            m = {k2: v for k2, v in e["meta"].items() if k2 not in ("level1", "level2", "edits")}
            m.update(level1=["02_ai_hau_ky"], level2=[L2],
                     edits=[{"level2": L2, "kind": "segment", "start": round(ia / SR, 4), "end": round(ib / SR, 4), **extra, **info}],
                     goc_tu=e["id"], sinh="experts/P5/du_lieu/sinh_sua02.py (05/12)")
            out_man.append({"id": i, "kind": kind, "cfg": "goc", "src": i, "wav": rel, "meta": m})
            n_ok[(m["lang"], kind)] += 1
            if len(out_man) % 100 == 0:
                print(len(out_man), dict(n_ok), flush=True)
    json.dump(out_man, open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("XONG", len(out_man), dict(n_ok))


if __name__ == "__main__":
    main()
