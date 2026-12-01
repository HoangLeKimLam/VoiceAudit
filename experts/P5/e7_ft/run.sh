#!/bin/bash
# 27/11: cho Spark-TTS sinh xong (giai phong GPU1) -> E7 tinh chinh (1 fold) -> so voi E6 (vthoc) tren cung tep, nguong chung
cd "$(dirname "$(readlink -f "$0")")/../../.."
until grep -q "^== qa" experts/P5/du_lieu/spark.log 2>/dev/null; do sleep 120; done
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 nice -n 15 taskset -c 0-3 .venv_gpu/bin/python -W ignore experts/P5/e7_ft/train.py > experts/P5/e7_ft/train.log 2>&1
echo "EXIT $?" >> experts/P5/e7_ft/train.log
cd experts/P5/e6_l4 && ../../../.venv/bin/python -W ignore so_sanh.py --e6 oof_e6_vthoc.pkl --chi-tep ../e7_ft/items_e7.json --nguong-chung \
  --them "E7 (tinh chinh)=../e7_ft/oof_e7.pkl" > ../e7_ft/so_sanh_e7.md 2>&1
echo XONG >> ../e7_ft/train.log
