# -*- coding: utf-8 -*-
"""P5 · 10/12: dau CA TEP "VA" (AND) - giam Req 4 (vu oan tep that khi BAT kenh may phai <= khi TAT).
Ly do: dau ca tep (q90 diem lam muot) va kenh doan (dinh diem lam muot) moi kenh duoc vu oan ~0,25 % nhung vu oan TEP KHAC NHAU -> hop ~0,5 %.
Diem moi cua dau ca tep = min(hang q90, hang dinh khung), hang = ti le tep THAT (natvi / naten, bo vss, cung ngon ngu, FOLD KHAC) co diem thap hon
-> tep chi cao o mot dau bi ha; tep may ca tep cao ca hai nen van qua. Kenh doan giu nguyen.
  .venv/bin/python experts/P5/e3_moi/dau_va.py <ten goc> <ten ra>     (doc oof_e3m_<goc>.pkl + heads_e3m_<goc>.pkl; ghi oof_e3m_<ra>.pkl (chep) + heads_e3m_<ra>.pkl)"""
import json
import os
import pickle
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
goc, ra = sys.argv[1], sys.argv[2]
it = json.load(open(os.path.join(BASE, "experts/P5/e6_l4/items_e6_h2.json")))
O = pickle.load(open(os.path.join(HERE, f"oof_e3m_{goc}.pkl"), "rb")); H = pickle.load(open(os.path.join(HERE, f"heads_e3m_{goc}.pkl"), "rb"))
that = set()
for s in ("natvi", "naten"):
    for e in json.load(open(os.path.join(BASE, "data_labels/v6", s, "manifest.json"), encoding="utf-8")):
        if not e["meta"].get("level2") and str(e["meta"].get("source")) != "vss":
            that.add(e["id"])
ids = list(H["ids"]); P = H["P"].copy(); q = P[:, 1].astype(float)
mx = np.array([float(np.max(O[i])) if i in O else -1.0 for i in ids])
lang = [it[i]["lang"] if i in it else "?" for i in ids]; fold = [it[i]["fold"] if i in it else -1 for i in ids]
ref = {}
for k, i in enumerate(ids):
    if i in that and i in it:
        ref.setdefault((lang[k], fold[k]), []).append(k)
for k in range(len(ids)):
    lk, fk = lang[k], fold[k]
    r = [j for (l2, f2), js in ref.items() if l2 == lk and f2 != fk for j in js]
    if not r:
        continue
    rq, rm = np.sort(q[r]), np.sort(mx[r])
    P[k, 1] = min(np.searchsorted(rq, q[k], "right") / len(rq), np.searchsorted(rm, mx[k], "right") / len(rm))
shutil.copy(os.path.join(HERE, f"oof_e3m_{goc}.pkl"), os.path.join(HERE, f"oof_e3m_{ra}.pkl"))
pickle.dump({"ids": ids, "P": P.astype(np.float32)}, open(os.path.join(HERE, f"heads_e3m_{ra}.pkl"), "wb"))
print("xong", ra, len(ids))
