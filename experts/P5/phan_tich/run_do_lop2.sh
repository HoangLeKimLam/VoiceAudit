#!/bin/bash
export P5_LOCAL="${P5_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)}"   # thu muc chua kho (mac dinh: cha cua kho)
# 30/11: do backbone theo cong cu chua thay (cap song sinh) tren GPU0 (nguoi dung dong y)
cd "$(dirname "$(readlink -f "$0")")/../../.."
export HF_HOME=$P5_LOCAL/hf_cache OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
L=experts/P5/phan_tich/do_lop2.log
for M in gustking nii-yamagishilab/mms-300m-anti-deepfake nii-yamagishilab/xls-r-1b-anti-deepfake nii-yamagishilab/mms-1b-anti-deepfake; do
  echo "== $M $(date)" >> $L
  nice -n 15 taskset -c 4-7 .venv_gpu/bin/python -W ignore experts/P5/phan_tich/do_lop_chuathay.py trich $M >> $L 2>&1
done
nice -n 15 .venv/bin/python -W ignore experts/P5/phan_tich/do_lop_chuathay.py do >> $L 2>&1
echo XONG >> $L
