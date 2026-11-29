# -*- coding: utf-8 -*-
"""LS (lanes/P4/moi_1116/BAO_LS.md): cot xoa = 0 trong [t0 - 0,15, t1 + 0,15] quanh moi doan lang so (lang_so.pkl).
  python ls_cot.py <oof vao> <oof ra>     vd  h6w6b2m3_vft4v h6w6b2m3ls_vft4v"""
import os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; O = os.path.join(KHO, "experts", "P4", "oof"); LE, DT = 0.15, 0.02
Z = pickle.load(open(os.path.join(KHO, "experts", "P4", "cache", "n1124_day_a1", "lang_so.pkl"), "rb"))
D = pickle.load(open(os.path.join(O, sys.argv[1] + ".pkl"), "rb")); assert set(D) <= set(Z); n = k = 0
for i, v in D.items():
    if Z[i]:
        v = np.array(v); a = v[:, 1].copy()
        for t0, t1, _, _ in Z[i]:
            v[max(int((t0 - LE) / DT), 0):int((t1 + LE) / DT) + 1, 1] = 0
        n += 1; k += int((a > 0).sum() - (v[:, 1] > 0).sum()); D[i] = v
p = os.path.join(O, sys.argv[2] + ".pkl"); pickle.dump(D, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
print(f"{sys.argv[1]} -> {sys.argv[2]}: {n} tep co lang so, {k} khung cot xoa > 0 bi dua ve 0")
