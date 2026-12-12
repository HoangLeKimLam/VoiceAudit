#!/bin/bash
# 02/12: p5_voc lam bao nham giong that tang manh (LibriSpeech 0,1 -> 7,7 %, qua kenh en 1 -> 16,6 %); nghi codec Mimi / SNAC.
# Thu: chi phan HiFi-GAN (p5_voc_hifi = 1000 tep st5_hifigan cua p5_voc, cung dac trung). Mot ban E6 sach + p5_voc_hifi (luu trong so) -> so_sanh.
cd "$(dirname "$(readlink -f "$0")")/../../.."
export CUDA_VISIBLE_DEVICES=0; PY=".venv_gpu/bin/python -W ignore"
P5_TAG=_sach_vochifi P5_E6_LUU=1 P5_E6_GIU_HO=kokoro P5_E6_FR=xlsr_l4full_p5,xlsr300_l12 P5_E6_W_KHO=4 P5_E6_THEM_BO=p5_voc_hifi \
  nice -n 10 taskset -c 8-23 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_sach_vochifi.log 2>&1
cd experts/P5/e6_l4
nice -n 15 ../../../.venv/bin/python -W ignore so_sanh.py --e6 oof_e6_sach.pkl --them "voc3=oof_e6_sach_voc.pkl,hifi=oof_e6_sach_vochifi.pkl" > so_sanh_vochifi.md 2>&1
echo "XONG $(date)" >> voc_run.log
