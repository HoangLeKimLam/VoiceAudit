#!/bin/bash
# 01/12: E6 noi hai loi + am kho, GIU LAI ho Qwen3 -> do tut tren cong cu chua thay sach (so voi Gustking 12/28, XLS-R -1/8)
cd "$(dirname "$(readlink -f "$0")")/../../.."; L=experts/P5/e6_l4/cat_lofo.log
echo "== $(date)" > $L
CUDA_VISIBLE_DEVICES=0 P5_TAG=_catkho4_lofo_qwen3_codec12hz P5_E6_FR=xlsr_l4full_p5,xlsr300_l12 P5_E6_W_KHO=4 P5_E6_GIU_HO=qwen3_codec12hz nice -n 10 taskset -c 8-23 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_catkho4_lofo_q3.log 2>&1 || { echo LOI >> $L; exit 1; }
cd experts/P5/e6_l4; nice -n 15 ../../../.venv/bin/python -W ignore lofo_cham.py --goc oof_e6_catkho4.pkl --items items_e6_catkho4.json --mau "oof_e6_catkho4_lofo_{ho}.pkl" qwen3_codec12hz >> cat_lofo.log 2>&1
echo "XONG $(date)" >> cat_lofo.log
