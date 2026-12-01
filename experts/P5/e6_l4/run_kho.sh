#!/bin/bash
# 01/12: E6 (Gustking L4, du lieu q3) + trong so am kho x4 -> so voi E6q3; roi tron voi E7k va cham
cd "$(dirname "$(readlink -f "$0")")/../../.."; L=experts/P5/e6_l4/kho.log
echo "== E6 kho4 $(date)" > $L
CUDA_VISIBLE_DEVICES=0 P5_TAG=_kho4 P5_E6_W_KHO=4 nice -n 10 taskset -c 8-15 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_kho4.log 2>&1 || { echo LOI >> $L; exit 1; }
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/so_sanh.py --e6 oof_e6_q3.pkl --them "kho4=oof_e6_kho4.pkl" > experts/P5/e6_l4/so_sanh_kho4.md 2>&1
cp experts/P5/e6_l4/oof_e6_kho4.pkl experts/P5/e3_moi/oof_e3_e6kho4.pkl
.venv/bin/python experts/P5/tron/tron.py e6kho4_7k experts/P5/e6_l4/oof_e6_kho4.pkl experts/P5/e7_ft/oof_e7k.pkl >> $L
for t in e6kho4 e6kho4_7k; do echo "## $t" >> $L; experts/P5/tron/cham.sh $t >> $L 2>&1; done
echo "XONG $(date)" >> $L
