# -*- coding: utf-8 -*-
"""r2_xoa B6: tran CAU TRUC cua moi thanh vien kieu X0 / X1 (chi cham lai dinh cot 1 >= san cua nen): ty le moc xoa (tep goc, vi bo VSS)
co dinh >= san trong 0,75 s (= chua dong +-0,25 s quanh moi noi), theo san 0,02 / 0,005 / 0,001 / > 0. python phu.py"""
import os, pickle, sys
import numpy as np
sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm")
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.q03_xoa_tvien import x0 as X0  # noqa: E402
it = C.items_nat(sets=C.NAT)
for nen in X0.NENS:
    v = pickle.load(open(os.path.join(C.OOF_DIR, f"m01_nen_vi_{nen}.pkl"), "rb"))
    for lg in ("vi", "en"):
        r = {s: [0, 0] for s in (0.02, 0.005, 0.001, 1e-9)}
        for i, x in it.items():
            m = x["meta"]
            if x["cfg"] != "goc" or m.get("lang") != lg or (lg == "vi" and m.get("source") == "vss") or i not in v:
                continue
            c = np.asarray(v[i], np.float32)[:, 1]
            for j in C.joints2(m)[1]:
                for s in r:
                    pk = X0.dinh(c, s); r[s][1] += 1
                    r[s][0] += bool(len(pk) and np.min(np.abs((pk + 0.5) * C.DT - j)) <= 0.75)
        print(f"| {nen} | {lg} | n {r[0.02][1]} | " + " | ".join(f"sàn {s:g}: {a / b:.3f}" for s, (a, b) in r.items()) + " |", flush=True)
