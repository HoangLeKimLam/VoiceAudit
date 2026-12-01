#!/bin/bash
# 01/12 BAN SACH: E6 ghep hai loi (catkho4) + sua fold v4 VIVOS (mac dinh trong train.py) + GIU LAI ho Kokoro (StyleTTS2 thanh chua thay sach)
# + luu trong so. Cho luot luu trong so ban cu (run_luu.sh) xong roi moi chay (GPU0 mot minh).
cd "$(dirname "$(readlink -f "$0")")/../../.."; L=experts/P5/e6_l4/sach.log
while ! grep -q XONG experts/P5/e6_l4/luu.log 2>/dev/null; do sleep 30; done
echo "== E6 sach $(date)" > $L
CUDA_VISIBLE_DEVICES=0 P5_TAG=_sach P5_E6_LUU=1 P5_E6_GIU_HO=kokoro P5_E6_FR=xlsr_l4full_p5,xlsr300_l12 P5_E6_W_KHO=4 nice -n 10 taskset -c 8-23 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_sach.log 2>&1 || { echo LOI >> $L; exit 1; }
cp experts/P5/e6_l4/oof_e6_sach.pkl experts/P5/e3_moi/oof_e3_e6sach.pkl
echo "## e6sach" >> $L; experts/P5/tron/cham.sh e6sach >> $L 2>&1
echo "XONG $(date)" >> $L
