#!/bin/bash
export P5_LOCAL="${P5_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)}"   # thu muc chua kho (mac dinh: cha cua kho)
# 26/11: cho bo xu ly sau sinh xong -> trich lop 4 (GPU1) cho p5_libri_that + p5_xu_ly -> hoc E6 toan kho -> so sanh
cd "$(dirname "$(readlink -f "$0")")/../../.."
until grep -q "^XONG" experts/P5/du_lieu/xu_ly_sau.log 2>/dev/null; do sleep 60; done
V=data_labels/v6
MANS=$PWD/$V/p5_libri_that/manifest.json,$PWD/$V/p5_xu_ly/manifest.json OUTW=$P5_LOCAL/kaggle/out_l4c \
  CUDA_VISIBLE_DEVICES=1 nice -n 15 taskset -c 8-9 .venv_gpu/bin/python -W ignore $P5_LOCAL/kaggle/k_l4b/run_gpu.py > experts/P5/e6_l4/trich_moi.log 2>&1
mv -n $P5_LOCAL/kaggle/out_l4c/feats/*.npy data_labels/realistic_v4/xlsr_l4full_p5/
P5_TAG=_toan OMP_NUM_THREADS=4 nice -n 15 taskset -c 0-3 .venv/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_toan.log 2>&1
echo "EXIT $?" >> experts/P5/e6_l4/train_toan.log
OMP_NUM_THREADS=4 nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/so_sanh.py --e6 oof_e6_toan.pkl > experts/P5/e6_l4/so_sanh_toan.md 2>&1
echo XONG >> experts/P5/e6_l4/train_toan.log
