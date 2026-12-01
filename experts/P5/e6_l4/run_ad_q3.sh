#!/bin/bash
# 30/11: phep thu SACH cho loi AntiDeepfake: E6 giu lai ho qwen3 (ra sau AntiDeepfake, khong co trong 29 kho) -> do vieneu + qwen3
cd "$(dirname "$(readlink -f "$0")")/../../.."
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
until grep -q "^XONG" experts/P5/e6_l4/ad.log 2>/dev/null; do sleep 120; done
P5_TAG=_ad_lofo_qwen3_codec12hz P5_E6_FR=adf300_l12 P5_E6_GIU_HO=qwen3_codec12hz nice -n 15 taskset -c 8-11 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_ad_lofo_q3.log 2>&1
until grep -q "^XONG" experts/P5/e6_l4/lofo.log 2>/dev/null; do sleep 120; done
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/lofo_cham.py --goc oof_e6_ad.pkl --items items_e6_ad.json --mau "oof_e6_ad_lofo_{ho}.pkl" qwen3_codec12hz > experts/P5/e6_l4/lofo_ad_q3.md 2>&1
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/lofo_cham.py qwen3_codec12hz > experts/P5/e6_l4/lofo_gust_q3.md 2>&1
echo XONG >> experts/P5/e6_l4/lofo_ad_q3.md
