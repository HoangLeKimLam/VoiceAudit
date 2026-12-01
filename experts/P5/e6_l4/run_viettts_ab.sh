#!/bin/bash
# 27/11: A = VietTTS chi cham (do cong cu moi nhu CHUA THAY) · B = hoc ca VietTTS (them ho moi co giup vieneu / styletts2 khong)
cd "$(dirname "$(readlink -f "$0")")/../../.."
export OMP_NUM_THREADS=4
P5_TAG=_vtcham P5_E6_CHI_CHAM=p5tts2_vi CUDA_VISIBLE_DEVICES=1 nice -n 15 taskset -c 0-3 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_vtcham.log 2>&1
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/so_sanh.py --e6 oof_e6_vtcham.pkl --chua-thay viettts > experts/P5/e6_l4/so_sanh_vtcham.md 2>&1
P5_TAG=_vthoc CUDA_VISIBLE_DEVICES=1 nice -n 15 taskset -c 0-3 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_vthoc.log 2>&1
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/so_sanh.py --e6 oof_e6_vthoc.pkl > experts/P5/e6_l4/so_sanh_vthoc.md 2>&1
echo XONG >> experts/P5/e6_l4/train_vthoc.log
