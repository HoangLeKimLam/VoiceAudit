# -*- coding: utf-8 -*-
"""P5 · DAU CA TEP rieng (01/12). Dau cu (ttsf) = phan vi 90 % diem khung E6/E7 -> diem khung tinh tren dac trung DA TRU trung binh
tep, nen mat thong tin toan tep: tep doi giong AI (02, P3) bi goi 'may ca tep' (13 / 255 tep natvi), 8b chi 6 / 7.
Dau moi: hoi quy logistic tren dac trung GOP ca tep (trung binh + do lech chuan theo khung, KHONG tru trung binh tep) cua
1 hoac nhieu loi (Gustking L4, XLS-R-300M L12). OOF 5 fold theo nguoi; chi hoc tep 'train' cua E6 (cong cu de danh / giu lai -> chi cham).
Nhan: 1 = giong may CA tep; 0 = khong co giong may; tep giong may MOT DOAN bo khoi hoc (khong thuoc bai toan dau ca tep).
  gop: python experts/P5/dau_tep/dau_tep.py gop <thu_muc_dac_trung>           -> pool_<thu_muc>.npz
  hoc: python experts/P5/dau_tep/dau_tep.py hoc <ten> <thu_muc1>[,<thu_muc2>]  -> heads_<ten>.pkl {"ids", "P": (N, 3)} cot 0 = xac suat"""
from __future__ import annotations

import importlib.util
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
V4 = os.path.join(BASE, "data_labels", "realistic_v4")


def e6():
    os.environ.setdefault("P5_E6_FR", "xlsr_l4full_p5")
    sp = importlib.util.spec_from_file_location("e6_train", os.path.join(os.path.dirname(HERE), "e6_l4", "train.py"))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


def _pool(a):
    d, i = a
    z = np.load(os.path.join(V4, d, i + ".npy")).astype(np.float32)
    return np.concatenate([z.mean(0), z.std(0)]).astype(np.float16)


def gop(d: str) -> None:
    ids = sorted(json.load(open(os.path.join(os.path.dirname(HERE), "e6_l4", "items_e6_kho4.json"))))
    with Pool(int(os.environ.get("NPROC", "8"))) as p:
        X = np.stack(p.map(_pool, [(d, i) for i in ids], chunksize=64))
    np.savez(os.path.join(HERE, f"pool_{d}.npz"), ids=np.array(ids), X=X)
    print("gop", d, X.shape, flush=True)


def hoc(ten: str, dirs: list[str]) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    M = e6(); it = M.items()
    Xs = []
    for d in dirs:
        Z = np.load(os.path.join(HERE, f"pool_{d}.npz")); ids = list(Z["ids"]); Xs.append(Z["X"].astype(np.float32))
    X = np.concatenate(Xs, 1)
    meta = [it[i]["meta"] for i in ids]
    whole = np.array([bool(M.frame_labels(m, 50).all()) and M._e1.is_tts_file(m) for m in meta])
    seg = np.array([M._e1.is_tts_file(m) for m in meta]) & ~whole
    tr_ok = np.array([it[i]["train"] for i in ids]) & ~seg
    fold = np.array([it[i]["fold"] for i in ids]); y = whole.astype(int)
    P = np.zeros(len(ids), np.float32)
    for f in range(5):
        tr = tr_ok & (fold != f)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=float(os.environ.get("P5_DT_C", "0.01")), class_weight="balanced", max_iter=3000))
        clf.fit(X[tr], y[tr]); P[fold == f] = clf.predict_proba(X[fold == f])[:, 1]
        print(f"fold {f}: hoc {int(tr.sum())} (duong {int(y[tr].sum())})", flush=True)
    pickle.dump({"ids": ids, "P": np.stack([P, P, P], 1)}, open(os.path.join(HERE, f"heads_{ten}.pkl"), "wb"))
    print("xong", ten, len(ids), flush=True)


if __name__ == "__main__":
    {"gop": lambda: gop(sys.argv[2]), "hoc": lambda: hoc(sys.argv[2], sys.argv[3].split(","))}[sys.argv[1]]()
