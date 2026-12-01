# -*- coding: utf-8 -*-
"""P5 · E3 hau xu ly (giong E1): trung binh truot 25 khung (0,5 s) tren diem khung E1 -> vung vuot nguong du dai cho decode_regions (0,4-8 s).
Ra: oof_e3m.pkl {id: (T, 1)} · heads_e3m.pkl {"ids", "P": (N, 3)} = top-50 % / phan vi 90 % / trung binh cua diem da lam muot.
  python experts/P5/e3_moi/lam_muot.py [hau_to]"""
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e2_tuongphan"))
import numpy as np  # noqa: E402

from train import mav  # noqa: E402  (experts/P5/e2_tuongphan/train.py)

SUF = sys.argv[1] if len(sys.argv) > 1 else ""
oof = pickle.load(open(os.path.join(HERE, f"oof_e3{SUF}.pkl"), "rb"))
out, H = {}, {}
for i, p in oof.items():
    q = mav(p[:, 0].astype(np.float32), 25)
    out[i] = q[:, None].astype(np.float16)
    s = np.sort(q)[::-1]
    H[i] = (float(s[: max(1, len(s) // 2)].mean()), float(np.quantile(q, 0.9)), float(q.mean()))
pickle.dump(out, open(os.path.join(HERE, f"oof_e3m{SUF}.pkl"), "wb"))
hid = sorted(H)
pickle.dump({"ids": hid, "P": np.array([H[i] for i in hid], np.float32)}, open(os.path.join(HERE, f"heads_e3m{SUF}.pkl"), "wb"))
print(len(out), "tep ->", HERE)
