#!/bin/bash
# 01/12: THUOC CHON MOI = giau tung ho tren BAN SACH (ghep hai loi, fold v4 sua, Kokoro luon giu lai). Moi luot luu trong so.
#   run_lofo_sach.sh xtts cosyvoice f5
cd "$(dirname "$(readlink -f "$0")")/../../.."; L=experts/P5/e6_l4/lofo_sach.log
echo "== $(date) $*" >> $L
for h in "$@"; do
  CUDA_VISIBLE_DEVICES=0 P5_TAG=_sach_lofo_$h P5_E6_LUU=1 P5_E6_GIU_HO=kokoro,$h P5_E6_FR=xlsr_l4full_p5,xlsr300_l12 P5_E6_W_KHO=4 \
    nice -n 10 taskset -c 8-23 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_sach_lofo_$h.log 2>&1 || { echo "LOI $h" >> $L; continue; }
  echo "xong $h $(date)" >> $L
done
cd experts/P5/e6_l4; nice -n 15 ../../../.venv/bin/python -W ignore lofo_cham.py --goc oof_e6_sach.pkl --items items_e6_sach.json --mau "oof_e6_sach_lofo_{ho}.pkl" "$@" >> lofo_sach.log 2>&1
echo "XONG $(date)" >> lofo_sach.log
