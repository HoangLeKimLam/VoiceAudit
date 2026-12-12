# -*- coding: utf-8 -*-
"""SC W45: (W, m) MK1 fold 0..5 = luat w5b (n1211/w/w.py) — fold k chon tren fo != k, fold 5 tren MOI fold (msk toan True). Chi doc; in JSON."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1211/w")
import w as Wm  # noqa: E402
from experts.P4 import common as C  # noqa: E402
G6 = Wm.nap("_g6"); it = C.items_nat(); R = {s: Wm.rec("vi", s) for s in Wm.S3}; fo = np.array([it[r["id"]]["fold"] for r in R[Wm.S3[0]]])
P = [None] + [(W, m) for W in Wm.GW for m in Wm.GM]
V = {p: np.stack([Wm.CH.vec([r if p is None else Wm.mk1(r, np.asarray(G6[r["id"]], np.float64), *p) for r in R[s]]) for s in Wm.S3]) for p in P}
ch, sc5 = {}, None
for k in range(6):
    msk = fo != k; sc = {p: np.mean([Wm.CH.chi(V[p][j][msk].sum(0))["10P4"] for j in range(3)]) for p in P}
    ch[k] = max(P, key=lambda p: (round(sc[p], 9), p is None, -1 if p is None else p[1], 0 if p is None else -p[0]))
    if k == 5:
        sc5 = {str(p): round(float(v), 9) for p, v in sc.items()}
print(json.dumps({"mk1": {str(k): list(v) if v else None for k, v in ch.items()}, "sc_f5": sc5}, ensure_ascii=False))
