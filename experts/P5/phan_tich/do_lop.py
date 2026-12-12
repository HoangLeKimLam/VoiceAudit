# -*- coding: utf-8 -*-
"""P5 · do LOP / MO HINH SSL nao tach giong may khoi loi that, bang CAP SONG SINH (p5_ghep_that_doi): moi cap cung host,
cung cho cat, cung muc che giau — chi khac doan chen la MAY hay NGUOI -> khong con duong tat xu ly / kenh.
Moi tep: moi lop hidden_states -> vector vung (trung binh khung trong [start, end]) TRU trung binh khung ngoai vung
(tuong phan voi host, khu kenh). Bo phan loai: hoi quy logistic (chuan hoa), 5 fold theo NGUOI (detect.person_fold).
Chi so: AUC (vung may vs vung that) va ty le cap may > that. Moc: dac trung hien tai (PCA64 lop 12 Gustking).
  trich: HF_HOME=... OMP_NUM_THREADS=4 .venv/bin/python experts/P5/phan_tich/do_lop.py trich <ten_mo_hinh_hf>
  do   : .venv/bin/python experts/P5/phan_tich/do_lop.py do
Ra: experts/P5/phan_tich/do_lop/<mo_hinh>.npz (X: (tep, lop, D) float16) · do_lop.md"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
OUT = os.path.join(HERE, "do_lop")


def pairs() -> list[dict]:
    M = {}
    for s in ("ttsmulti_vi", "ttsmulti_en"):
        for x in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            M[x["id"]] = x
    out = []
    for t in json.load(open(os.path.join(BASE, "data_labels", "v6", "p5_ghep_that_doi", "manifest.json"), encoding="utf-8")):
        m = M[t["meta"]["twin_of"]]
        out.append({"may": m, "that": t, "lang": t["meta"]["lang"], "person": t["meta"]["person"]})
    return out


def files(P: list[dict]) -> list[tuple[str, str, float, float]]:
    F = []
    for p in P:
        for k in ("may", "that"):
            x = p[k]
            e = x["meta"]["edits"][0]
            F.append((x["id"], os.path.normpath(os.path.join(V4, x["wav"])), e["start"], e["end"]))
    return F


def contrast(h: np.ndarray, s: float, e: float) -> np.ndarray:
    """h (L, T, D) -> (L, D): trung binh trong vung - trung binh ngoai vung."""
    t = (np.arange(h.shape[1]) + 0.5) * 0.02
    m = (t >= s) & (t <= e)
    if not m.any():
        m[np.argmin(np.abs(t - (s + e) / 2))] = True
    o = ~m
    return h[:, m].mean(1) - (h[:, o].mean(1) if o.any() else 0)


def trich(name: str) -> None:
    import soundfile as sf
    import torch
    from transformers import AutoFeatureExtractor, AutoModel
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    fe = AutoFeatureExtractor.from_pretrained(name)
    m = AutoModel.from_pretrained(name).eval()
    F = files(pairs())
    os.makedirs(OUT, exist_ok=True)
    X, ids = [], []
    W = np.load(os.path.join(V4, "xlsr_frames", "_pca64.npz"))["W"] if "deepfake" in name else None
    Xp = []
    for k, (i, p, s, e) in enumerate(F):
        y, sr = sf.read(p, dtype="float32")
        y = y.mean(1) if y.ndim > 1 else y
        with torch.inference_mode():
            hs = m(fe(y, sampling_rate=16000, return_tensors="pt").input_values, output_hidden_states=True).hidden_states
        h = torch.stack(hs)[:, 0].numpy()                      # (L, T, D)
        X.append(contrast(h, s, e).astype(np.float16))
        if W is not None:                                       # moc: PCA64 lop 12 (dac trung dang dung)
            Xp.append(contrast((h[12] @ W)[None], s, e)[0].astype(np.float16))
        ids.append(i)
        if (k + 1) % 100 == 0:
            print(k + 1, "/", len(F), flush=True)
    tag = name.split("/")[-1]
    np.savez(os.path.join(OUT, tag + ".npz"), X=np.stack(X), ids=np.array(ids), **({"pca64_l12": np.stack(Xp)} if Xp else {}))
    print("xong", tag, np.stack(X).shape)


def do() -> None:
    import glob
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from v6.boundary import detect as D
    P = pairs()
    n = len(P)
    y = np.tile([1, 0], n)                                       # files(): may, that xen ke
    lang = np.repeat([p["lang"] for p in P], 2)
    fold = np.repeat([D.person_fold({"person": p["person"]}) for p in P], 2)

    def score(X: np.ndarray) -> dict:
        oof = np.zeros(len(y))
        for f in range(5):
            tr, te = fold != f, fold == f
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
            clf.fit(X[tr].astype(np.float32), y[tr])
            oof[te] = clf.predict_proba(X[te].astype(np.float32))[:, 1]
        r = {}
        for lg in ("vi", "en"):
            k = lang == lg
            r[lg] = (roc_auc_score(y[k], oof[k]), float(np.mean(oof[k][y[k] == 1] > oof[k][y[k] == 0])))
        return r

    lines = ["| mo hinh | lop | AUC vi | cap may>that vi | AUC en | cap may>that en |", "|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(os.path.join(OUT, "*.npz"))):
        Z = np.load(f)
        tag = os.path.basename(f)[:-4]
        if "pca64_l12" in Z:
            r = score(Z["pca64_l12"])
            lines.append(f"| {tag} | **PCA64 lop 12 (dang dung)** | {r['vi'][0]:.3f} | {r['vi'][1]:.2f} | {r['en'][0]:.3f} | {r['en'][1]:.2f} |")
        X = Z["X"]
        for L in range(X.shape[1]):
            r = score(X[:, L])
            lines.append(f"| {tag} | {L} | {r['vi'][0]:.3f} | {r['vi'][1]:.2f} | {r['en'][0]:.3f} | {r['en'][1]:.2f} |")
            print(lines[-1], flush=True)
    open(os.path.join(HERE, "do_lop.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def ghep() -> None:
    """05/12: do BO SUNG - AUC cua [Gustking lop 4 + lop L cua mo hinh khac] so voi lop 4 mot minh (cap song sinh, 5 fold theo nguoi)."""
    import glob
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from v6.boundary import detect as D
    P = pairs()
    y = np.tile([1, 0], len(P))
    lang = np.repeat([p["lang"] for p in P], 2)
    fold = np.repeat([D.person_fold({"person": p["person"]}) for p in P], 2)

    def score(X):
        oof = np.zeros(len(y))
        for f in range(5):
            tr, te = fold != f, fold == f
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
            clf.fit(X[tr].astype(np.float32), y[tr]); oof[te] = clf.predict_proba(X[te].astype(np.float32))[:, 1]
        return {lg: roc_auc_score(y[lang == lg], oof[lang == lg]) for lg in ("vi", "en")}

    G = np.load(os.path.join(OUT, "wav2vec2-large-xlsr-deepfake-audio-classification.npz"))
    g4 = G["X"][:, 4].astype(np.float32)
    b = score(g4)
    lines = ["| ghep voi Gustking L4 | lop | AUC vi | +vi | AUC en | +en |", "|---|---|---|---|---|---|",
             f"| (L4 mot minh) | - | {b['vi']:.3f} | | {b['en']:.3f} | |"]
    for f in sorted(glob.glob(os.path.join(OUT, "*.npz"))):
        Z = np.load(f); tag = os.path.basename(f)[:-4]
        assert list(Z["ids"]) == list(G["ids"])
        Ls = [int(x) for x in os.environ.get("LOPS", "").split(",") if x] or range(Z["X"].shape[1])
        for L in Ls:
            if "deepfake-audio" in tag and L == 4:
                continue
            r = score(np.concatenate([g4, Z["X"][:, L].astype(np.float32)], 1))
            lines.append(f"| {tag} | {L} | {r['vi']:.3f} | {100 * (r['vi'] - b['vi']):+.1f} | {r['en']:.3f} | {100 * (r['en'] - b['en']):+.1f} |")
            print(lines[-1], flush=True)
    open(os.path.join(HERE, "do_lop_ghep.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"trich": lambda: trich(sys.argv[2]), "do": do, "ghep": ghep}[sys.argv[1]]()
