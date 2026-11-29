# -*- coding: utf-8 -*-
"""P4 25/10 (CONTEXT §19.3b) — TRACE (Khan+ 2026, training-free): buoc nhay quy dao embedding SSL d_t = ||u_t - u_{t-1}||, u = h / ||h||,
tren XLS-R (Gustking deepfake, cung mo hinh he thong) tang 3..24, so voi khung L12 PCA 64 cua he thong va fuse1.
Tap con: N tep natvi / naten goc (that / xoa_loi / ghep) + ban vang03 (p4_dieukien) + zalo (p4_dieukien_kenh) cua cung nguon.
Do: (i) % moc that la dinh d cao nhat tep (+-100 ms); (ii) AUC giua tep: max d tep sua (theo loai) vs tep that cung cond.
  CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. python -X utf8 experts/P4/do_trace_tang.py [--n 120]   -> experts/P4/dem/TRACE_TANG.md"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import defaultdict

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks

from experts.P4 import common as C

LAYERS = (3, 6, 9, 12, 15, 18, 21, 24)
MODEL = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"


def buoc(h: np.ndarray) -> np.ndarray:
    """d_t (t >= 1), d_0 = 0 (ham thuan)."""
    u = h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-8)
    d = np.zeros(len(u), np.float32)
    d[1:] = np.linalg.norm(np.diff(u, axis=0), axis=1)
    return d


def auc(p, n):
    p, n = np.asarray(p), np.asarray(n)
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean()) if len(p) and len(n) else float("nan")


def main() -> None:
    import torch
    from transformers import Wav2Vec2Model
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=120); a = ap.parse_args()
    os.environ.setdefault("HF_HOME", "/data/work/longvnm/local/VoiceAudit_dl/.cache/hf")
    items = C.items_nat()
    dk = {r["id"]: r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", "p4_dieukien", "manifest.json"), encoding="utf-8"))}
    kn = {r["id"]: r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", "p4_dieukien_kenh", "manifest.json"), encoding="utf-8"))}
    srcs = sorted({r["src"] for r in dk.values()} & set(items))
    rng = np.random.default_rng(0)
    pick = []
    for grp in ("that", "xoa", "ghep"):
        ok = [s for s in srcs if (items[s]["real"] if grp == "that" else (not items[s]["real"] and bool(C.joints2(items[s]["meta"])[0 if grp == "ghep" else 1])))]
        pick += [(grp, s) for s in rng.choice(ok, size=min(a.n, len(ok)), replace=False)]
    job = []
    for grp, s in pick:
        job.append((grp, "goc", s, os.path.normpath(os.path.join(C.D.V4, items[s]["wav"])), items[s]["meta"]))
        for cond, M, pre in (("vang03", dk, "p4dk"), ("zalo", kn, "p4dk")):
            rid = f"{pre}_{'vang03' if cond == 'vang03' else 'app_zalo_tin_nhan'}_{s}"
            if rid in M:
                job.append((grp, cond, rid, os.path.normpath(os.path.join(C.D.V4, M[rid]["wav"])), M[rid]["meta"]))
    print(f"{len(job)} tep", flush=True)
    net = Wav2Vec2Model.from_pretrained(MODEL).cuda().eval()
    f1 = {**C.fuse1()}
    for bo in ("p4_dieukien", "p4_dieukien_kenh"):
        f1.update(pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb")))
    res = defaultdict(lambda: defaultdict(list))                     # (cond, grp) -> feat -> [(max, hit)]
    for k, (grp, cond, i, wav, meta) in enumerate(job):
        x, sr = sf.read(wav, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
        xt = torch.from_numpy((x - x.mean()) / (x.std() + 1e-7))[None].cuda()
        with torch.no_grad():
            hs = net(xt, output_hidden_states=True).hidden_states
        feats = {f"L{l}": buoc(hs[l][0].float().cpu().numpy()) for l in LAYERS}
        if os.path.exists(os.path.join(C.D.FR, i + ".npy")):
            feats["L12pca64"] = buoc(C.frames(i).astype(np.float32))
        if i in f1:
            P = np.asarray(f1[i], np.float32)
            feats["fuse1_ghep"], feats["fuse1_xoa"] = P[:, 0], P[:, 1]
        g, xo = C.joints2(meta)
        js = g if grp == "ghep" else xo if grp == "xoa" else []
        for nm, d in feats.items():
            pk, _ = find_peaks(d, distance=C.D.MAXD)
            top = pk[np.argmax(d[pk])] if len(pk) else int(np.argmax(d))
            res[(cond, grp)][nm].append((float(d.max()), any(abs((top + 0.5) * C.DT - j) <= C.TOL for j in js)))
        if k % 50 == 0:
            print(k, flush=True)
    names = [f"L{l}" for l in LAYERS] + ["L12pca64", "fuse1_ghep", "fuse1_xoa"]
    L = ["# TRACE theo tang (buoc nhay khung ke tren embedding chuan hoa) — CONTEXT §19.3b", "",
         f"Tap con: {a.n} tep / nhom (that, xoa, ghep) natvi / naten goc + ban vang03 / zalo. top1 = % moc that la dinh cao nhat tep; AUC = max tep sua vs tep that cung cond.", ""]
    for cond in ("goc", "vang03", "zalo"):
        L += [f"## {cond}", "", "| dac trung | xoa top1 | xoa AUC | ghep top1 | ghep AUC |", "|---|---|---|---|---|"]
        for nm in names:
            th = [v[0] for v in res[(cond, "that")].get(nm, [])]
            row = []
            for grp in ("xoa", "ghep"):
                v = res[(cond, grp)].get(nm, [])
                row += [f"{np.mean([h for _, h in v]):.0%}" if v else "-", f"{auc([m for m, _ in v], th):.3f}" if v and th else "-"]
            L.append(f"| {nm} | " + " | ".join(row) + " |")
        L.append("")
    p = os.path.join(C.DEM, "TRACE_TANG.md"); open(p, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L)); print("->", p)


if __name__ == "__main__":
    main()
