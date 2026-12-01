# -*- coding: utf-8 -*-
"""P5 · e1m_v1 — dung goi nop tu ket qua E1 (experts/P5/e1_sach/):
  1. weights/frame_hgb.pkl   HGB khung hoc tren MOI tep cua detect.load_items (cung cau hinh E1 hat giong 0) -> dung trien khai (score.py)
  2. oof_e1m.pkl / heads_e1m.pkl   OOF 5 fold (H3) chep tu e1_sach/oof_e1m.pkl, heads_e1m.pkl cot 1 (phan vi 90 %) -> dau 1 cot
  3. weights/real_bank.json  kho phan vi dau hieu tren tep THAT goc natvi / naten (OOF), cho signs.py
  OMP_NUM_THREADS=4 nice -n 15 python experts/P5/e1m_v1/hoc_cuoi.py [--bo-hoc]   (--bo-hoc: chi lam 2-3, khong hoc lai trong so)"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from v6.boundary import detect as D  # noqa: E402

import score as S  # noqa: E402
import signs as G  # noqa: E402

E1 = os.path.join(os.path.dirname(HERE), "e1_sach")
NAT = ("v6natvi", "v6naten")
sys.path.insert(0, E1)
from train import NEG_KEEP, frame_labels  # noqa: E402  (experts/P5/e1_sach/train.py)


def fit_all(items: dict) -> None:
    t0 = time.time()
    rng = np.random.default_rng(0)
    Xs, Ys = [], []
    for i in sorted(items):
        z = np.load(os.path.join(D.FR, i + ".npy"))
        y = frame_labels(items[i]["meta"], len(z))
        keep = (y > 0) | (rng.random(len(y)) < NEG_KEEP)
        Xs.append(D.feats(z)[keep]); Ys.append(y[keep])
    X, Y = np.vstack(Xs), np.concatenate(Ys)
    w = np.where(Y == 1, (Y == 0).sum() / max(1, (Y == 1).sum()) / 4, 1.0)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
    m.fit(X, Y, sample_weight=w)
    os.makedirs(os.path.join(HERE, "weights"), exist_ok=True)
    pickle.dump(m, open(os.path.join(HERE, "weights", "frame_hgb.pkl"), "wb"))
    print(f"frame_hgb: {len(Y)} khung (duong {int(Y.sum())}) {time.time() - t0:.0f}s", flush=True)


def lang_of(it: dict) -> str:
    return str(it["meta"].get("lang") or ("en" if it["set"] == "v6naten" else "vi"))[:2]


def build_package(items: dict) -> None:
    oof = pickle.load(open(os.path.join(E1, "oof_e1m.pkl"), "rb"))
    h = pickle.load(open(os.path.join(E1, "heads_e1m.pkl"), "rb"))
    pickle.dump(oof, open(os.path.join(HERE, "oof_e1m.pkl"), "wb"))
    pickle.dump({"ids": list(h["ids"]), "P": np.asarray(h["P"], np.float32)[:, 1:2]}, open(os.path.join(HERE, "heads_e1m.pkl"), "wb"))
    real = [i for i, it in items.items() if it["real"] and it["set"] in NAT and it["cfg"] == "goc" and i in oof]
    bank = {}
    for lg in sorted({lang_of(items[i]) for i in real}):
        rl = [i for i in real if lang_of(items[i]) == lg]
        ref = float(np.quantile([float(oof[i][:, 0].astype(np.float32).max()) for i in rl], 1 - 0.0025))
        vals = {}
        for i in rl:
            s = oof[i][:, 0].astype(np.float32)
            c = int(np.argmax(s))
            row = {"kind": "segment", "start": max(0, c - 25) * G.DT, "end": min(len(s), c + 25) * G.DT}   # cua so 1 s quanh dinh
            for g, r in (("doan", row), ("ca_tep", {"kind": "global"})):
                for k, v in G.raw_signs(s, r, ref).items():
                    vals.setdefault(f"{g}:{k}", []).append(round(v, 4))
        bank[lg] = {"nguong_tham_chieu": round(ref, 4), "n_tep_that": len(rl), **{k: sorted(v) for k, v in vals.items()}}
        print(f"kho {lg}: {len(rl)} tep that · nguong tham chieu {ref:.3f}", flush=True)
    json.dump(bank, open(os.path.join(HERE, "weights", "real_bank.json"), "w", encoding="utf-8"))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    items = D.load_items()
    os.makedirs(os.path.join(HERE, "weights"), exist_ok=True)
    if "--bo-hoc" not in sys.argv:
        fit_all(items)
    build_package(items)


if __name__ == "__main__":
    main()
