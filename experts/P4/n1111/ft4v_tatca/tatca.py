# -*- coding: utf-8 -*-
"""Coordinator 12/11 (Long hoi FT-4v thay FT-2 cho ca he thong): fuse1' = sigmoid(0,5 logit(FT-4v) + 0,5 logit(TCN)) cho CA 6 COT
(cung cong thuc ft3_ghep.ghep, TCN = 2 logit(fuse1) - logit(FT-2)) -> experts/P4/oof/f1p6_ft4v.pkl {id: (T, 6)}. Chi do, khong nop."""
import os
import pickle

import numpy as np

from experts.P4 import common as C
from experts.P4.ft3_ghep import lg, nap_fold

f1 = C.fuse1(); ft2, ft4 = nap_fold("ft2", None), nap_fold("ft4v", None)
out, n = {}, 0
for i, v in f1.items():
    a = np.asarray(v, np.float32)
    if i in ft2 and i in ft4:
        m = min(len(a), len(ft2[i]), len(ft4[i])); z = 2 * lg(a[:m]) - lg(np.asarray(ft2[i][:m], np.float32))
        a = 1 / (1 + np.exp(-(0.5 * lg(np.asarray(ft4[i][:m], np.float32)) + 0.5 * z))); n += 1
    out[i] = a.astype(np.float16)
print(f"f1p6_ft4v: thay {n}/{len(f1)} tep -> {C.save_oof('f1p6_ft4v', out)}")
