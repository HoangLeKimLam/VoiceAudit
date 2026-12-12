# -*- coding: utf-8 -*-
"""P5 · 07/12: ghep NHIEU luot hoc (trung binh xac suat khung) - kiem gia thuyet 'dinh bao nham tren tep that la ngau nhien theo luot hoc'
(nguong FA 0,25 % do ~3 tep that / ngon ngu quyet dinh, va cac tep do KHAC nhau giua hai luot cung cau hinh) -> ghep giam phuong sai.
Tep co trong MOI luot (cung so khung) lay trung binh; tep thieu o luot nao do lay trung binh cac luot co. items = hop cac items (luot dau uu tien).
  .venv/bin/python tron_nhieu.py <ten ra> <oof_a.pkl> <oof_b.pkl> [...]      (tep trong experts/P5/e6_l4)"""
import json
import pickle
import sys

import numpy as np

import os

ra, fs = sys.argv[1], sys.argv[2:]
KIEU = os.environ.get("KIEU", "tb")     # 07/12: cach gop theo luot, tung khung: tb (mac dinh) | trungvi | cat<k> (bo k luot cao nhat + k thap nhat) | bo<k> (chi bo k luot CAO nhat) | logit (TB logit)


def gop(xs):
    if KIEU == "tb" or len(xs) < 3:
        return sum(xs) / len(xs)
    a = np.stack(xs, 0)
    if KIEU == "trungvi":
        return np.median(a, 0)
    if KIEU == "logit":
        z = np.clip(a, 1e-4, 1 - 1e-4); m = np.log(z / (1 - z)).mean(0); return 1 / (1 + np.exp(-m))
    k = int(KIEU[3:] if KIEU.startswith("cat") else KIEU[2:]); k = min(k, (len(xs) - 1) // 2)
    a = np.sort(a, 0)
    return (a[k:len(xs) - k] if KIEU.startswith("cat") else a[:len(xs) - k]).mean(0)

Os = [pickle.load(open(f, "rb")) for f in fs]
Is = [json.load(open(f.replace("oof_", "items_").replace(".pkl", ".json"))) for f in fs]
R, it = {}, {}
for i in set().union(*Os):
    xs = [O[i].astype(np.float32) for O in Os if i in O]
    xs = [x for x in xs if x.shape == xs[0].shape]
    R[i] = gop(xs).astype(np.float16)
    it[i] = next(I[i] for I in Is if i in I)
pickle.dump(R, open(f"oof_e6_{ra}.pkl", "wb")); json.dump(it, open(f"items_e6_{ra}.json", "w"))
print(ra, f"[{KIEU}]", len(R), "tep · du", len(fs), "luot:", sum(all(i in O for O in Os) for i in R), flush=True)
