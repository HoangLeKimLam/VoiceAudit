#!/bin/bash
export P5_LOCAL="${P5_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)}"   # thu muc chua kho (mac dinh: cha cua kho)
# 03/12: giau XTTS -> natvi chi bat 10 % (du lieu P5 cung ho 75-83 %): doan may natvi dai, TTS kem, khong khop do lon / san on.
# Thu p5_nvk (907 tep chen clip TTS tho kieu natvi, CPU, phan_tich/so_natvi_p5.py + du_lieu/natvi_kieu.py): trich -> E6 sach + p5_voc_doan + p5_nvk
# va giau XTTS (song song, luu trong so) -> tron voi sach / sach_lofo_xtts -> lofo_cham + so_sanh (so voi tron1 = sach + vocdoan).
cd "$(dirname "$(readlink -f "$0")")/../../.."
export HF_HOME=$P5_LOCAL/hf_cache CUDA_VISIBLE_DEVICES=0
L=experts/P5/e6_l4/voc_run.log; K=$P5_LOCAL/kaggle; PY=".venv_gpu/bin/python -W ignore"
echo "== nvk $(date)" >> $L
M=$PWD/data_labels/v6/p5_nvk/manifest.json; F=data_labels/realistic_v4
MANS=$M OUTW=$K/out_nvk_l4 OMP_NUM_THREADS=4 nice -n 10 taskset -c 8-15 $PY $K/k_l4b/run_gpu.py >> $L 2>&1
ADF=$P5_LOCAL/va_gen/models/wav2vec2-xls-r-300m-st LAYER=12 MANS=$M OUTW=$K/out_nvk_x12 OMP_NUM_THREADS=4 nice -n 10 taskset -c 8-15 $PY $K/k_l4b/run_ad.py >> $L 2>&1
cp -n $K/out_nvk_l4/feats/*.npy $F/xlsr_l4full_p5/ && cp -n $K/out_nvk_x12/feats/*.npy $F/xlsr300_l12/
C="P5_E6_LUU=1 P5_E6_FR=xlsr_l4full_p5,xlsr300_l12 P5_E6_W_KHO=4 P5_E6_THEM_BO=p5_voc_doan,p5_nvk"
env $C P5_TAG=_sach_vocnvk P5_E6_GIU_HO=kokoro nice -n 10 taskset -c 8-23 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_sach_vocnvk.log 2>&1 &
env $C P5_TAG=_sach_vocnvk_lofo_xtts P5_E6_GIU_HO=kokoro,xtts nice -n 10 taskset -c 8-23 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_sach_vocnvk_lofo_xtts.log 2>&1 &
wait; echo "== nvk hoc xong $(date)" >> $L
cd experts/P5/e6_l4
../../../.venv/bin/python - <<'PY'
import pickle, numpy as np
def tron(a, b, ra):
    A, B = pickle.load(open(a, "rb")), pickle.load(open(b, "rb")); O = {}
    for i, x in A.items():
        if i in B:
            T = min(len(x), len(B[i])); O[i] = ((x[:T].astype(np.float32) + B[i][:T].astype(np.float32)) / 2).astype(np.float16)
    pickle.dump(O, open(ra, "wb"))
tron("oof_e6_sach.pkl", "oof_e6_sach_vocnvk.pkl", "oof_e6_tron_sach_vocnvk.pkl")
tron("oof_e6_sach_lofo_xtts.pkl", "oof_e6_sach_vocnvk_lofo_xtts.pkl", "oof_e6_tron_vocnvk_lofo_xtts.pkl")
PY
nice -n 15 ../../../.venv/bin/python -W ignore lofo_cham.py --goc oof_e6_tron_sach_vocnvk.pkl --items items_e6_sach.json --mau "oof_e6_tron_vocnvk_lofo_{ho}.pkl" xtts > lofo_tron_vocnvk.md 2>&1
nice -n 15 ../../../.venv/bin/python -W ignore so_sanh.py --e6 oof_e6_sach.pkl --them "tron1=oof_e6_tron_sach_vocdoan.pkl,nvk=oof_e6_tron_sach_vocnvk.pkl" > so_sanh_vocnvk.md 2>&1
echo "XONG nvk $(date)" >> voc_run.log
