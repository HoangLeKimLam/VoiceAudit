#!/bin/bash
export P5_LOCAL="${P5_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)}"   # thu muc chua kho (mac dinh: cha cua kho)
# 30/11: cho run_lofo.sh + nhoe_codec.py xong -> trich lop 4 p5_nhoe (GPU0) -> E6 + nhoe va giu lai tung ho + nhoe -> so voi khong nhoe
cd "$(dirname "$(readlink -f "$0")")/../../.."
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
L=experts/P5/e6_l4/nhoe_run.log; PY=".venv_gpu/bin/python -W ignore"
until grep -q XONG experts/P5/e6_l4/lofo.log 2>/dev/null && grep -q "^xong" experts/P5/du_lieu/nhoe.log 2>/dev/null; do sleep 120; done
echo "== trich $(date)" >> $L
MANS=$PWD/data_labels/v6/p5_nhoe/manifest.json OUTW=$P5_LOCAL/kaggle/out_l4n nice -n 15 taskset -c 0-3 $PY $P5_LOCAL/kaggle/k_l4b/run_gpu.py >> $L 2>&1
mv -n $P5_LOCAL/kaggle/out_l4n/feats/*.npy data_labels/realistic_v4/xlsr_l4full_p5/ 2>> $L
echo "== goc + nhoe $(date)" >> $L
P5_TAG=_q3n P5_E6_THEM_BO=p5_nhoe nice -n 15 taskset -c 0-3 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_q3n.log 2>&1
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/so_sanh.py --e6 oof_e6_q3.pkl --them "E6q3n=oof_e6_q3n.pkl" > experts/P5/e6_l4/so_sanh_q3n.md 2>&1
for H in qwen3_codec12hz spark_bicodec cosyvoice xtts f5 zipvoice vits kokoro; do
  echo "== giu lai $H + nhoe $(date)" >> $L
  P5_TAG=_lofon_$H P5_E6_GIU_HO=$H P5_E6_THEM_BO=p5_nhoe nice -n 15 taskset -c 0-3 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_lofon_$H.log 2>&1
done
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/lofo_cham.py --goc oof_e6_q3n.pkl --items items_e6_q3n.json --mau "oof_e6_lofon_{ho}.pkl" qwen3_codec12hz spark_bicodec cosyvoice xtts f5 zipvoice vits kokoro > experts/P5/e6_l4/lofo_nhoe_ket_qua.md 2>&1
echo "XONG $(date)" >> $L
