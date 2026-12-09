# -*- coding: utf-8 -*-
"""Trong so CUOI cua phan moi trong P3 v3 (chi de san pham chay score.py; so do la OOF):
  dau B moi (nen, giong): LR (C = 0,005) tren vector gop XLS-R, hoc TOAN BO tep dung duoc (natvi / naten / benign + p3nen / p3giong / p3vc,
           tru giu kin, tru tep chi sua cuc bo), trong so nhu train_heads_v3 -> weights/headsB_v3.npz (mu, sd, w (2, 6144), b (2,)).
           nen = B moi; giong = tron 50/50 logit voi dau giong p3_v2 (score.py).
TCN cuoi: python experts/P3/p3_v2/train_seq.py --final --seed {0,1} --extra-sets p3nen p3giong --train-extra --device cuda
          --weights-dir experts/P3/p3_v3/weights
CLI: python experts/P3/p3_v3/fit_final_v3.py"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "p3_v2"))
import numpy as np  # noqa: E402

from train_heads_v3 import EXTRA, pooled_path  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from train_frames import nhan_cu_mau_thuan
    from v6.boundary import detect as D
    from v6.data.kiem_bo import dung_de_hoc
    items = D.load_items()
    X, y, w = [], [], []
    for s in ("natvi", "naten", "benign") + EXTRA:
        for r in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            i, m = r["id"], r["meta"]
            if s in EXTRA:
                if not dung_de_hoc(r) or m.get("giu_kin") or not os.path.exists(pooled_path(i)):
                    continue
                real, cfg, hard = not m.get("level2"), "goc", not m.get("level2")
            else:
                it = items.get(i)
                if it is None or nhan_cu_mau_thuan(it) or not os.path.exists(pooled_path(i)):
                    continue
                m, real, cfg = it["meta"], it["real"], it["cfg"]
                hard = real and (it["set"] == "v6benign" or bool(m.get("edits_khong_tinh")))
            if any(e.get("kind") == "segment" and str(e.get("level2", "")).startswith("02") for e in m.get("edits", [])):
                continue
            X.append(np.nan_to_num(np.load(pooled_path(i)).astype(np.float32)))
            l2 = m.get("level2") or []
            y.append([int("02_nen_toan_cuc" in l2), int("02_giong_toan_cuc" in l2)])
            w.append((3.0 if real else 1.0) * (3.0 if hard else 1.0) * (1.0 if cfg == "goc" else 0.5))
    X, y, w = np.stack(X), np.array(y), np.array(w)
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    W, b = [], []
    for k in range(2):
        lr = LogisticRegression(C=0.005, max_iter=600).fit(Xs, y[:, k], sample_weight=w)
        W.append(lr.coef_[0])
        b.append(lr.intercept_[0])
    os.makedirs(os.path.join(HERE, "weights"), exist_ok=True)
    np.savez(os.path.join(HERE, "weights", "headsB_v3.npz"), mu=sc.mean_, sd=sc.scale_, w=np.stack(W), b=np.array(b), n=len(y))
    print("-> weights/headsB_v3.npz", len(y), "tep, duong nen / giong", y.sum(0).tolist())


if __name__ == "__main__":
    main()
