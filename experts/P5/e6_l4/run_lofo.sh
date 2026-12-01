#!/bin/bash
# 30/11: E6 + Qwen3 (khong AMI) roi danh gia GIU LAI TUNG HO (8 ho hoc) tren GPU0 (nguoi dung dong y 30/11)
cd "$(dirname "$(readlink -f "$0")")/../../.."
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
L=experts/P5/e6_l4/lofo.log; PY=".venv_gpu/bin/python -W ignore"
echo "== goc _q3 $(date)" >> $L
P5_TAG=_q3 nice -n 15 taskset -c 0-3 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_q3.log 2>&1
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/so_sanh.py --e6 oof_e6_vthoc.pkl --them "E6q3=oof_e6_q3.pkl" > experts/P5/e6_l4/so_sanh_q3.md 2>&1
for H in qwen3_codec12hz spark_bicodec cosyvoice xtts f5 zipvoice vits kokoro; do
  echo "== giu lai $H $(date)" >> $L
  P5_TAG=_lofo_$H P5_E6_GIU_HO=$H nice -n 15 taskset -c 0-3 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_lofo_$H.log 2>&1
  tail -1 experts/P5/e6_l4/train_lofo_$H.log >> $L
done
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/lofo_cham.py qwen3_codec12hz spark_bicodec cosyvoice xtts f5 zipvoice vits kokoro > experts/P5/e6_l4/lofo_ket_qua.md 2>&1
echo "XONG $(date)" >> $L
