# -*- coding: utf-8 -*-
"""P5 · 07/12: tron diem hai dau E6T (xac suat khung): ra = (1 - a) * A + a * B tren tep chung; tep chi co o B giu diem B.
Ly do: t4wTsC (them codec) bat vieneu tot hon nhung bao sai trong tep doi giong AI; t4wTs nguoc lai -> xem duong danh doi.
Hai dau TCN chi ton ~0,005 RTF moi dau nen tron duoc trong san pham. Lam ca ban thuong va ban _s3 (co p5_sua02b).
  .venv/bin/python tron_oof.py t4wTs t4wTsC 0.25 t4wTsM25"""
import pickle
import shutil
import sys

import numpy as np

a_tag, b_tag, al, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
for hau in ("", "_s3"):
    A = pickle.load(open(f"oof_e6_{a_tag}{hau}.pkl", "rb")); B = pickle.load(open(f"oof_e6_{b_tag}{hau}.pkl", "rb"))
    R = {i: (((1 - al) * A[i].astype(np.float32) + al * y.astype(np.float32)).astype(np.float16)
             if i in A and A[i].shape == y.shape else y) for i, y in B.items()}
    pickle.dump(R, open(f"oof_e6_{out}{hau}.pkl", "wb")); shutil.copy(f"items_e6_{b_tag}{hau}.json", f"items_e6_{out}{hau}.json")
    print(out + hau, len(R), "tep · chung", sum(i in A for i in B), flush=True)
