# -*- coding: utf-8 -*-
"""P5 · 07/12: CHAN DOAN - dac trung hien co co TACH duoc doan MAY khoi doan GIONG THAT ghep cung kieu (song sinh `p5_ghep_that`) khong?
Ly do: o FA 0,25 % moi luot / ban tron goi 17-45 % tep song sinh giong that muc "ky" la may, con doan may muc "ky" chi bat 0,58-0,73.
Hoi: thong tin KHONG co trong dac trung (phai doi dac trung) hay CO nhung dau khung (TCN) khong dung (them tang kiem chung doan)?
Cach do: voi moi CAP (muc may, song sinh giong that - cung tep nen, cung vi tri, cung cach mac ao) gop dac trung TRONG doan sua (biet truoc vi tri):
[TB trong doan, TB trong doan - TB ngoai doan, do lech chuan trong doan] -> hoi quy logistic, 5 fold theo nguoi (cap nam cung fold).
So voi diem cua dau khung (TB diem OOF lam muot trong doan). In AUC va ti le XEP DUNG trong cap (may > that), tach theo muc che giau.
Chi dung cong cu DA HOC (song sinh chi sinh cho cong cu da hoc). Khong dung de chon gi tren natvi.
  .venv/bin/python experts/P5/phan_tich/tach_song_sinh.py <ten luot co _s4, vd g10s4> [thu muc dac trung, ...]"""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__)); E6D = os.path.join(os.path.dirname(HERE), "e6_l4")
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

V4 = os.path.join(BASE, "data_labels", "realistic_v4")
BO_GOC = ("ttsmulti_vi", "ttsmulti_en", "p5tts2_vi", "p5tts2_en", "p5tts3_vi", "p5tts3_en")
TANG = ("ky", "trung_binh", "vung")


def mav(p, k=25):
    return np.convolve(p, np.ones(k) / k, mode="same") if len(p) >= k else p


def gop(z, a, b):
    """z (T, D), doan [a, b] giay (50 khung / s) -> [TB trong, TB trong - TB ngoai, lech chuan trong]; bo 0,1 s o hai mep (vet noi)."""
    T = len(z); i0 = min(T - 1, max(0, int(round((a + 0.1) * 50)))); i1 = max(i0 + 1, min(T, int(round((b - 0.1) * 50))))
    m = np.zeros(T, bool); m[i0:i1] = True
    tr = z[m]; ng = z[~m] if (~m).sum() >= 10 else z
    return np.concatenate([tr.mean(0), tr.mean(0) - ng.mean(0), tr.std(0)])


def main() -> None:
    run = sys.argv[1]; frs = sys.argv[2:] or ["xlsr_l4full_p5", "wbase_l6_p5", "xlsr_l12pca_p5"]
    O = pickle.load(open(os.path.join(E6D, f"oof_e6_{run}.pkl"), "rb")); it = json.load(open(os.path.join(E6D, f"items_e6_{run}.json")))
    may = {}
    for s in BO_GOC:
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            may[e["id"]] = e
    cap = []                                                       # (id may, id that, tang, lang, fold, (a, b) may, (a, b) that)
    for e in json.load(open(os.path.join(BASE, "data_labels", "v6", "p5_ghep_that", "manifest.json"), encoding="utf-8")):
        m = e["meta"]; g = may.get(m["p5_song_sinh_may"])
        if g is None or e["id"] not in O or g["id"] not in O or g["id"] not in it:
            continue
        ge = g["meta"]["edits"][0]; te = m["edits"][0]
        cap.append((g["id"], e["id"], m["muc_che_giau"], m["lang"], int(it[g["id"]]["fold"]), (float(ge["start"]), float(ge["end"])), (float(te["start"]), float(te["end"]))))
    print(f"# {run}: {len(cap)} cap (may, song sinh giong that) · " + ", ".join(f"{t} {sum(c[2] == t for c in cap)}" for t in TANG))
    y = np.r_[np.ones(len(cap)), np.zeros(len(cap))]; fold = np.r_[[c[4] for c in cap], [c[4] for c in cap]]
    tang = np.array([c[2] for c in cap] * 2); n = len(cap)
    diem = {}
    # dau khung: TB diem OOF lam muot trong doan, va dinh trong doan
    q = [mav(np.asarray(O[c[0]], np.float32)[:, 0]) for c in cap] + [mav(np.asarray(O[c[1]], np.float32)[:, 0]) for c in cap]
    ab = [c[5] for c in cap] + [c[6] for c in cap]
    diem["dau khung · TB trong doan"] = np.array([x[max(0, int(a * 50)):max(int(a * 50) + 1, int(b * 50))].mean() for x, (a, b) in zip(q, ab)])
    diem["dau khung · dinh trong doan"] = np.array([x[max(0, int(a * 50)):max(int(a * 50) + 1, int(b * 50))].max() for x, (a, b) in zip(q, ab)])
    ids = [c[0] for c in cap] + [c[1] for c in cap]
    F = {}
    for d in frs:
        X = []
        for i, (a, b) in zip(ids, ab):
            X.append(gop(np.load(os.path.join(V4, d, i + ".npy")).astype(np.float32), a, b))
        F[d] = np.asarray(X, np.float32); print(f"  nap {d}: {F[d].shape}", file=sys.stderr, flush=True)
    to_hop = {d: F[d] for d in frs}
    if len(frs) > 1:
        to_hop["+".join(frs)] = np.concatenate([F[d] for d in frs], 1)
    for ten, X in to_hop.items():
        D = X.shape[1] // 3
        for kieu, cot in (("TB trong", slice(0, D)), ("trong - ngoai", slice(D, 2 * D)), ("ca 3", slice(0, 3 * D))):
            p = np.zeros(len(y))
            for f in sorted(set(fold)):
                tr = fold != f; mu = X[tr][:, cot].mean(0); sd = X[tr][:, cot].std(0) + 1e-6
                lr = LogisticRegression(C=0.05, max_iter=400).fit((X[tr][:, cot] - mu) / sd, y[tr])
                p[~tr] = lr.decision_function((X[~tr][:, cot] - mu) / sd)
            diem[f"hoi quy · {ten} · {kieu}"] = p
    print("\n| diem | " + " | ".join(f"AUC {t} · xep dung cap {t}" for t in TANG) + " | AUC chung |\n|---|" + "---|" * (len(TANG) + 1))
    for ten, p in diem.items():
        o = []
        for t in TANG:
            k = tang == t; kk = np.where(k[:n])[0]
            o.append(f"{roc_auc_score(y[k], p[k]):.3f} · {np.mean(p[kk] > p[kk + n]):.3f}")
        print(f"| {ten} | " + " | ".join(o) + f" | {roc_auc_score(y, p):.3f} |")


if __name__ == "__main__":
    main()
