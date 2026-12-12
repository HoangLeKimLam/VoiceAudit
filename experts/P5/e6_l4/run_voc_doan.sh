#!/bin/bash
# 02/12: chi HiFi-GAN khong giu duoc loi (chua thay vi 0,39) ma bao nham van tang -> loi tu codec, bao nham tu cach dung du lieu.
# Nghi: 20 % tep tai tong hop CA TEP + tru trung binh theo tep -> giong tep that sau khi tru TB -> mo hinh hoc dau hieu mong, keu tren tep that.
# Thu: p5_voc_doan = 2376 tep CHI THAY MOT DOAN (bo ca tep), du 3 vocoder.
cd "$(dirname "$(readlink -f "$0")")/../../.."
export CUDA_VISIBLE_DEVICES=0; PY=".venv_gpu/bin/python -W ignore"
P5_TAG=_sach_vocdoan P5_E6_LUU=1 P5_E6_GIU_HO=kokoro P5_E6_FR=xlsr_l4full_p5,xlsr300_l12 P5_E6_W_KHO=4 P5_E6_THEM_BO=p5_voc_doan \
  nice -n 10 taskset -c 8-23 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_sach_vocdoan.log 2>&1
cd experts/P5/e6_l4
nice -n 15 ../../../.venv/bin/python -W ignore so_sanh.py --e6 oof_e6_sach.pkl --them "voc3=oof_e6_sach_voc.pkl,doan=oof_e6_sach_vocdoan.pkl" > so_sanh_vocdoan.md 2>&1
echo "XONG $(date)" >> voc_run.log
