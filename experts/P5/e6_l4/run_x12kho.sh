#!/bin/bash
# 01/12: cho run_nc.sh xong -> E6 loi XLS-R-300M L12 + am kho x4 (sua diem yeu do chinh xac cua E6x12) -> tron voi E6kho4 + E7k, cham
cd "$(dirname "$(readlink -f "$0")")/../../.."; L=experts/P5/e6_l4/x12kho.log
until grep -qE "XONG|LOI" experts/P5/e6_l4/nc.log 2>/dev/null; do sleep 60; done
echo "== E6 x12kho4 $(date)" > $L
CUDA_VISIBLE_DEVICES=0 P5_TAG=_x12kho4 P5_E6_FR=xlsr300_l12 P5_E6_W_KHO=4 nice -n 10 taskset -c 8-23 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_x12kho4.log 2>&1 || { echo LOI >> $L; exit 1; }
cp experts/P5/e6_l4/oof_e6_x12kho4.pkl experts/P5/e3_moi/oof_e3_e6x12kho4.pkl
.venv/bin/python experts/P5/tron/tron.py kho4_7k_x12kho4 experts/P5/e6_l4/oof_e6_kho4.pkl experts/P5/e7_ft/oof_e7k.pkl experts/P5/e6_l4/oof_e6_x12kho4.pkl >> $L
for t in e6x12kho4 kho4_7k_x12kho4; do echo "## $t" >> $L; experts/P5/tron/cham.sh $t >> $L 2>&1; done
echo "XONG $(date)" >> $L
