#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../../.."
P5_TAG=_ep16 P5_E7_EP=16 CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 nice -n 15 taskset -c 0-3 .venv_gpu/bin/python -W ignore experts/P5/e7_ft/train.py > experts/P5/e7_ft/train_ep16.log 2>&1
echo "EXIT $?" >> experts/P5/e7_ft/train_ep16.log
cd experts/P5/e6_l4 && ../../../.venv/bin/python -W ignore so_sanh.py --e6 oof_e6_vthoc.pkl --chi-tep ../e7_ft/items_e7_ep16.json --nguong-chung \
  --them "E7 4ep=../e7_ft/oof_e7.pkl,E7 16ep=../e7_ft/oof_e7_ep16.pkl" > ../e7_ft/so_sanh_e7_ep16.md 2>&1
echo XONG >> ../e7_ft/train_ep16.log
