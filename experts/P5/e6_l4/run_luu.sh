#!/bin/bash
# 01/12: hoc lai E6 ban tot nhat (catkho4) CO LUU trong so 5 fold -> weights/e6_catkho4w_f*.pt; so OOF voi ban goc (tai lap)
cd "$(dirname "$(readlink -f "$0")")/../../.."; L=experts/P5/e6_l4/luu.log
echo "== E6 catkho4 luu trong so $(date)" > $L
CUDA_VISIBLE_DEVICES=0 P5_TAG=_catkho4w P5_E6_LUU=1 P5_E6_FR=xlsr_l4full_p5,xlsr300_l12 P5_E6_W_KHO=4 nice -n 10 taskset -c 8-23 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_catkho4w.log 2>&1 || { echo LOI >> $L; exit 1; }
.venv/bin/python - >> $L 2>&1 <<'PY'
import pickle, numpy as np
a = pickle.load(open("experts/P5/e6_l4/oof_e6_catkho4.pkl", "rb")); b = pickle.load(open("experts/P5/e6_l4/oof_e6_catkho4w.pkl", "rb"))
d = [float(np.abs(a[i].astype(np.float32) - b[i].astype(np.float32)).max()) for i in a if i in b]
print("so tep", len(d), "lech max", max(d), "TB", np.mean(d))
PY
ls -la experts/P5/e6_l4/weights >> $L
echo "XONG $(date)" >> $L
