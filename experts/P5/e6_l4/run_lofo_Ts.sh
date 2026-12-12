#!/bin/bash
# 05/12 LOFO cho cau hinh t4bTs (TCN, L4, + p5_voc_doan, p5_sua02): de rieng tung ho (ngoai Kokoro) -> do tut khi ho do CHUA THAY.
# Muc tieu Req: >= 2 ho chua thay tut <= 10. Da biet (t4bT): cosyvoice tut 1, xtts tut 33. Thu them f5 / zipvoice / qwen3_codec12hz.
#   run_lofo_Ts.sh <cores> <ho1> [<ho2> ...]   (GPU0)
cd "$(dirname "$(readlink -f "$0")")/../../.."; cores=$1; shift
for h in "$@"; do
  echo "== lofo $h $(date)" >> experts/P5/e6_l4/lofo_Ts.log
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 P5_T_EP=8 P5_TAG=_t4bTs_lofo_$h P5_E6_LUU=1 P5_E6_GIU_HO=kokoro,$h P5_E6_FR=xlsr_l4full_p5 P5_E6_W_KHO=4 \
    P5_E6_BO_NGUON=vss P5_E6_VC_KEEP=0.5 P5_E6_THEM_BO=p5_voc_doan,p5_sua02 \
    nice -n 10 taskset -c $cores .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train_tcn.py > experts/P5/e6_l4/train_t4bTs_lofo_$h.log 2>&1 \
    || echo "LOI lofo $h" >> experts/P5/e6_l4/lofo_Ts.log
done
echo "XONG chuoi $* $(date)" >> experts/P5/e6_l4/lofo_Ts.log
