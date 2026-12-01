#!/bin/bash
# 01/12: E6 (Gustking L4, du lieu q3) + ngu canh 0,5 s / 1,5 s -> so voi E6q3; tron voi E7k va cham
cd "$(dirname "$(readlink -f "$0")")/../../.."; L=experts/P5/e6_l4/nc.log
echo "== E6 nc $(date)" > $L
CUDA_VISIBLE_DEVICES=0 P5_TAG=_nc P5_E6_NGU_CANH=25,75 nice -n 10 taskset -c 16-23 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_nc.log 2>&1 || { echo LOI >> $L; exit 1; }
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/so_sanh.py --e6 oof_e6_q3.pkl --them "nc=oof_e6_nc.pkl" > experts/P5/e6_l4/so_sanh_nc.md 2>&1
cp experts/P5/e6_l4/oof_e6_nc.pkl experts/P5/e3_moi/oof_e3_e6nc.pkl
.venv/bin/python experts/P5/tron/tron.py e6nc_7k experts/P5/e6_l4/oof_e6_nc.pkl experts/P5/e7_ft/oof_e7k.pkl >> $L
for t in e6nc e6nc_7k; do echo "## $t" >> $L; experts/P5/tron/cham.sh $t >> $L 2>&1; done
echo "XONG $(date)" >> $L
