#!/bin/bash
export P5_LOCAL="${P5_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)}"   # thu muc chua kho (mac dinh: cha cua kho)
# 02/12: phan sau khi da tai dau ra Kaggle (run_voc.sh dung vi tai cham): dong p5_voc -> trich -> hoc 3 ban E6 song song -> cham.
cd "$(dirname "$(readlink -f "$0")")/../../.."
export HF_HOME=$P5_LOCAL/hf_cache CUDA_VISIBLE_DEVICES=0
L=experts/P5/e6_l4/voc_run.log; K=$P5_LOCAL/kaggle; KG=$P5_LOCAL/.kaggle_venv/bin/kaggle; PY=".venv_gpu/bin/python -W ignore"
[ -f $K/out_voc/out/list_out.json ] || { echo "THIEU list_out.json -> dung" >> $L; exit 1; }
.venv/bin/python -W ignore experts/P5/du_lieu/voc_dong.py --vao $K/out_voc/out >> $L 2>&1 || exit 1
.venv/bin/python -m v6.data.kiem_bo data_labels/v6/p5_voc/manifest.json --moi 2>&1 | tail -4 >> $L
M=$PWD/data_labels/v6/p5_voc/manifest.json; F=data_labels/realistic_v4
echo "== trich $(date)" >> $L
MANS=$M OUTW=$K/out_voc_l4 OMP_NUM_THREADS=4 nice -n 10 taskset -c 8-15 $PY $K/k_l4b/run_gpu.py >> $L 2>&1
ADF=$P5_LOCAL/va_gen/models/wav2vec2-xls-r-300m-st LAYER=12 MANS=$M OUTW=$K/out_voc_x12 OMP_NUM_THREADS=4 nice -n 10 taskset -c 8-15 $PY $K/k_l4b/run_ad.py >> $L 2>&1
cp -n $K/out_voc_l4/feats/*.npy $F/xlsr_l4full_p5/ && cp -n $K/out_voc_x12/feats/*.npy $F/xlsr300_l12/
echo "dac trung L4 $(ls $K/out_voc_l4/feats | wc -l) · X12 $(ls $K/out_voc_x12/feats | wc -l) $(date)" >> $L
C="P5_E6_LUU=1 P5_E6_FR=xlsr_l4full_p5,xlsr300_l12 P5_E6_W_KHO=4 P5_E6_THEM_BO=p5_voc"
env $C P5_TAG=_sach_voc P5_E6_GIU_HO=kokoro nice -n 10 taskset -c 8-23 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_sach_voc.log 2>&1 &
for h in xtts cosyvoice; do
  env $C P5_TAG=_sach_voc_lofo_$h P5_E6_GIU_HO=kokoro,$h nice -n 10 taskset -c 8-23 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_sach_voc_lofo_$h.log 2>&1 &
done
wait; echo "== hoc xong $(date)" >> $L
cd experts/P5/e6_l4
nice -n 15 ../../../.venv/bin/python -W ignore lofo_cham.py --goc oof_e6_sach_voc.pkl --items items_e6_sach_voc.json --mau "oof_e6_sach_voc_lofo_{ho}.pkl" xtts cosyvoice >> voc_run.log 2>&1
nice -n 15 ../../../.venv/bin/python -W ignore so_sanh.py --e6 oof_e6_sach.pkl --them "sach_voc=oof_e6_sach_voc.pkl" > so_sanh_voc.md 2>&1
echo "XONG $(date)" >> voc_run.log
