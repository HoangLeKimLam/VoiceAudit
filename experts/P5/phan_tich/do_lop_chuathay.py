# -*- coding: utf-8 -*-
"""P5 · do LOI MO HINH (backbone) theo CONG CU CHUA THAY (30/11), tren CAP SONG SINH (p5_ghep_that_doi: cung host, cung cho cat,
cung muc che giau; chi khac doan chen la MAY hay NGUOI).
  - Dac trung: moi lop -> trung binh khung TRONG vung chen tru trung binh NGOAI vung (tuong phan voi host).
  - Do 1 (tuyen tinh, giu lai cong cu): hoi quy logistic hoc tren cap cua cong cu HOC (fold != f, theo nguoi), cham cap cua
    cong cu DE DANH (vieneu / styletts2) fold == f -> AUC 'chua thay'; cung luc AUC 'da hoc' (cap cong cu hoc fold == f).
  - Do 2 (zero-shot, chi AntiDeepfake): dau proj_fc tren trung binh lop cuoi TRONG vung -> diem gia; AUC may vs that.
  trich: python experts/P5/phan_tich/do_lop_chuathay.py trich <mo_hinh>   (gustking | nii-yamagishilab/<...>-anti-deepfake)
  do   : python experts/P5/phan_tich/do_lop_chuathay.py do
Ra: experts/P5/phan_tich/do_lop2/<tag>.npz · do_lop_chuathay.md"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE); sys.path.insert(0, HERE)
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
OUT = os.path.join(HERE, "do_lop2")
HELD = {"vieneu", "styletts2"}
GUST = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"


def pairs() -> list[dict]:
    M = {}
    for s in ("ttsmulti_vi", "ttsmulti_en"):
        for x in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            M[x["id"]] = x
    out = []
    for t in json.load(open(os.path.join(BASE, "data_labels", "v6", "p5_ghep_that_doi", "manifest.json"), encoding="utf-8")):
        m = M[t["meta"]["twin_of"]]
        eng = m["meta"]["edits"][0].get("engine") or m["meta"].get("engine")
        out.append({"may": m, "that": t, "lang": t["meta"]["lang"], "person": t["meta"]["person"], "eng": eng,
                    "tier": t["meta"].get("muc_che_giau")})
    return out


def samples() -> list[dict]:
    """Mau: (x, y, lang, person, held). Cap song sinh -> may (y=1) + that (y=0) cua cong cu HOC; them moi doan may (y=1) cua
    cong cu DE DANH trong ttsmulti (khong co song sinh) -> AUC chua thay = doan may de danh vs doan that song sinh cung fold."""
    S = []
    for p in pairs():
        for side, yy in (("may", 1), ("that", 0)):
            S.append({"x": p[side], "y": yy, "lang": p["lang"], "person": p["person"], "held": False})
    for s in ("ttsmulti_vi", "ttsmulti_en"):
        for x in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            e = (x["meta"].get("edits") or [{}])[0]
            if (e.get("engine") in HELD) and e.get("start") is not None and e.get("kind") != "global" and e.get("op") != "may_ca_file":
                S.append({"x": x, "y": 1, "lang": x["meta"]["lang"], "person": x["meta"].get("person"), "held": True})
    return S


def trich(name: str) -> None:
    import soundfile as sf
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if name == "gustking" or name.startswith("facebook/") or os.path.isdir(name):   # 30/11: loi tu giam sat THUAN (chua hoc gia giong)
        from transformers import Wav2Vec2Model
        nm = GUST if name == "gustking" else name
        m, fc, tag = Wav2Vec2Model.from_pretrained(nm).eval().to(dev), None, os.path.basename(name.rstrip("/")).replace("-st", "")
    else:
        import antideepfake as A
        m, fc = A.load(name, dev); tag = name.split("/")[-1]
    if dev == "cuda":
        m = m.half()
        fc = fc.half() if fc is not None else None
    P = samples()
    X, Z = [], []
    for k, p in enumerate(P):
        for x in (p["x"],):
            e = x["meta"]["edits"][0]
            y, _ = sf.read(os.path.normpath(os.path.join(V4, x["wav"])), dtype="float32")
            y = y.mean(1) if y.ndim > 1 else y
            y = (y - y.mean()) / (y.std() + 1e-7)
            with torch.inference_mode():
                inp = torch.from_numpy(y)[None].to(dev)
                hs = m(inp.half() if dev == "cuda" else inp, output_hidden_states=True).hidden_states
                h = torch.stack(hs)[:, 0].float()                   # (L, T, D)
                t = (torch.arange(h.shape[1], device=h.device) + 0.5) * 0.02
                msk = (t >= e["start"]) & (t <= e["end"])
                if not bool(msk.any()):
                    msk[int(torch.argmin(torch.abs(t - (e["start"] + e["end"]) / 2)))] = True
                inn = h[:, msk].mean(1); outn = h[:, ~msk].mean(1) if bool((~msk).any()) else 0 * inn
                X.append((inn - outn).cpu().numpy().astype(np.float16))
                if fc is not None:
                    z = torch.softmax(fc(inn[-1][None].to(fc.weight.dtype)).float(), -1)[0, 0]
                    Z.append(float(z))
                else:
                    Z.append(float('nan'))
        if (k + 1) % 100 == 0:
            print(k + 1, "/", len(P), flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, tag + ".npz"), X=np.stack(X), Z=np.array(Z if Z else [np.nan] * len(X)))
    print("xong", tag, np.stack(X).shape)


def do() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from v6.boundary import detect as D
    P = samples()
    y = np.array([p["y"] for p in P]); lang = np.array([p["lang"] for p in P]); held = np.array([p["held"] for p in P])
    fold = np.array([D.person_fold({"person": p["person"]}) for p in P])
    print(f"mau {len(P)} · doan may de danh vi {int((held & (lang == 'vi')).sum())}, en {int((held & (lang == 'en')).sum())}")

    def lin(X):
        oof = np.full(len(y), np.nan)
        for f in range(5):
            tr = (fold != f) & ~held; te = fold == f
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
            clf.fit(X[tr].astype(np.float32), y[tr]); oof[te] = clf.predict_proba(X[te].astype(np.float32))[:, 1]
        r = {}
        for lg in ("vi", "en"):
            for nm, k in (("hoc", (lang == lg) & ~held), ("chua", (lang == lg) & (held | (y == 0)))):
                r[(lg, nm)] = roc_auc_score(y[k], oof[k]) if k.sum() and len(set(y[k])) > 1 else float("nan")
        return r

    L = ["| mo hinh | lop | da hoc vi | CHUA THAY vi | da hoc en | CHUA THAY en |", "|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(os.path.join(OUT, "*.npz"))):
        Zf = np.load(f); tag = os.path.basename(f)[:-4]; X = Zf["X"]
        if not np.isnan(Zf["Z"]).all():
            zs = Zf["Z"]
            row = [roc_auc_score(y[k], zs[k]) for k in (((lang == "vi") & ~held), ((lang == "vi") & (held | (y == 0))), ((lang == "en") & ~held), ((lang == "en") & (held | (y == 0))))]
            L.append(f"| {tag} | **zero-shot (dau co san)** | {row[0]:.3f} | {row[1]:.3f} | {row[2]:.3f} | {row[3]:.3f} |")
        nl = X.shape[1]
        best = None
        for l in range(nl):
            r = lin(X[:, l])
            s = (r[("vi", "chua")] + r[("en", "chua")]) / 2
            if best is None or s > best[0]:
                best = (s, l)
            if l % (2 if nl > 30 else 1) == 0 or l == nl - 1:
                L.append(f"| {tag} | {l} | {r[('vi', 'hoc')]:.3f} | {r[('vi', 'chua')]:.3f} | {r[('en', 'hoc')]:.3f} | {r[('en', 'chua')]:.3f} |")
        L.append(f"| {tag} | **tot nhat chua thay: lop {best[1]}** (TB {best[0]:.3f}) | | | | |")
        print(tag, "xong", flush=True)
    open(os.path.join(HERE, "do_lop_chuathay.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"trich": lambda: trich(sys.argv[2]), "do": do}[sys.argv[1]]()
