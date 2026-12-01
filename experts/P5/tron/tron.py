# -*- coding: utf-8 -*-
"""P5 · tron OOF khung (trung binh cong co trong so) -> experts/P5/e3_moi/oof_e3_<ten>.pkl (roi lam_muot.py _<ten>, ghep_thu).
  .venv/bin/python experts/P5/tron/tron.py <ten> duong1.pkl[:w] duong2.pkl[:w] ...   (id = giao cac tep)"""
import os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); E3 = os.path.join(os.path.dirname(HERE), "e3_moi")
ten, specs = sys.argv[1], sys.argv[2:]
P, W = [], []
for s in specs:
    p, _, w = s.partition(":"); P.append(pickle.load(open(p, "rb"))); W.append(float(w or 1))
ids = set(P[0]).intersection(*P[1:])
W = np.array(W) / sum(W)
out = {i: sum(w * np.asarray(p[i], np.float32).reshape(len(p[i]), -1)[:, :1] for w, p in zip(W, P)).astype(np.float16) for i in ids}
pickle.dump(out, open(os.path.join(E3, f"oof_e3_{ten}.pkl"), "wb"))
print(ten, len(out), "tep, trong so", np.round(W, 3))
