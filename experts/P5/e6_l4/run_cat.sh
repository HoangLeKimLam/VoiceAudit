#!/bin/bash
# 01/12: E6 noi dac trung hai loi (Gustking L4 + XLS-R-300M L12) + am kho x4 -> tron voi E7k; so voi ban ba thanh phan (kho4_7k_x12kho4)
cd "$(dirname "$(readlink -f "$0")")/../../.."; L=experts/P5/e6_l4/cat.log
echo "== E6 cat $(date)" > $L
CUDA_VISIBLE_DEVICES=0 P5_TAG=_catkho4 P5_E6_FR=xlsr_l4full_p5,xlsr300_l12 P5_E6_W_KHO=4 nice -n 10 taskset -c 8-23 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_catkho4.log 2>&1 || { echo LOI >> $L; exit 1; }
cp experts/P5/e6_l4/oof_e6_catkho4.pkl experts/P5/e3_moi/oof_e3_e6catkho4.pkl
.venv/bin/python experts/P5/tron/tron.py catkho4_7k experts/P5/e6_l4/oof_e6_catkho4.pkl experts/P5/e7_ft/oof_e7k.pkl >> $L
for t in e6catkho4 catkho4_7k; do echo "## $t" >> $L; experts/P5/tron/cham.sh $t >> $L 2>&1; done
echo "XONG $(date)" >> $L
