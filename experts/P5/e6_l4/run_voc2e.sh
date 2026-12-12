#!/bin/bash
export P5_LOCAL="${P5_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)}"   # thu muc chua kho (mac dinh: cha cua kho)
# 02/12 luot 2: tron (sach + vocdoan) giau CosyVoice tut 24 -> 10 (dat), XTTS 41 -> 33 (chua). Them 2 vocoder ho HiFi-GAN con thieu
# (SpeechBrain HiFi-GAN 16 kHz, BigVGAN v2; chi thay doan) -> p5_voc2 -> p5_voc_doan2 = p5_voc_doan + p5_voc2
# -> E6 sach + p5_voc_doan2 va giau XTTS (song song, luu trong so) -> tron voi sach / sach_lofo_xtts -> so_sanh + lofo_cham.
cd "$(dirname "$(readlink -f "$0")")/../../.."
export HF_HOME=$P5_LOCAL/hf_cache CUDA_VISIBLE_DEVICES=0
L=experts/P5/e6_l4/voc_run.log; K=$P5_LOCAL/kaggle; KG=$P5_LOCAL/.kaggle_venv/bin/kaggle; PY=".venv_gpu/bin/python -W ignore"
echo "== luot 2e $(date) tai theo tung vocoder, theo trang (kernel xong 2000 tep 0 loi; tai ca goi bi ngat o ~677)" >> $L
for v in sb_hifigan bigvgan; do
  for r in $(seq 1 12); do
    n=$(ls $K/out_voc2/out/$v 2>/dev/null | wc -l); [ "$n" -ge 1000 ] && break
    $P5_LOCAL/.kaggle_venv/bin/python $PWD/experts/P5/kaggle_ma/tai_dau_ra.py nguyenanhtuana/va-p5-kvoc $K/out_voc2 "$v" >> $L 2>&1
  done
done
echo "tai xong sb $(ls $K/out_voc2/out/sb_hifigan | wc -l) · bigvgan $(ls $K/out_voc2/out/bigvgan | wc -l) $(date)" >> $L
[ "$(ls $K/out_voc2/out/sb_hifigan | wc -l)" -ge 1000 ] && [ "$(ls $K/out_voc2/out/bigvgan | wc -l)" -ge 1000 ] || { echo "THIEU tep (luot 2d) -> dung" >> $L; exit 1; }
[ -f $K/out_voc2/out/list_out.json ] && break; sleep 60; done
echo "tai xong $(find $K/out_voc2/out -name '*.flac' | wc -l) flac $(date)" >> $L
[ -f $K/out_voc2/out/list_out.json ] || { echo "THIEU list_out.json (luot 2) -> dung" >> $L; exit 1; }
.venv/bin/python -W ignore experts/P5/du_lieu/voc_dong.py --vao $K/out_voc2/out --bo p5_voc2 >> $L 2>&1 || exit 1
.venv/bin/python -m v6.data.kiem_bo data_labels/v6/p5_voc2/manifest.json --moi 2>&1 | tail -2 >> $L
M=$PWD/data_labels/v6/p5_voc2/manifest.json; F=data_labels/realistic_v4
MANS=$M OUTW=$K/out_voc2_l4 OMP_NUM_THREADS=4 nice -n 10 taskset -c 8-15 $PY $K/k_l4b/run_gpu.py >> $L 2>&1
ADF=$P5_LOCAL/va_gen/models/wav2vec2-xls-r-300m-st LAYER=12 MANS=$M OUTW=$K/out_voc2_x12 OMP_NUM_THREADS=4 nice -n 10 taskset -c 8-15 $PY $K/k_l4b/run_ad.py >> $L 2>&1
cp -n $K/out_voc2_l4/feats/*.npy $F/xlsr_l4full_p5/ && cp -n $K/out_voc2_x12/feats/*.npy $F/xlsr300_l12/
mkdir -p data_labels/v6/p5_voc_doan2
.venv/bin/python -c "
import json; a=json.load(open('data_labels/v6/p5_voc_doan/manifest.json')); b=json.load(open('data_labels/v6/p5_voc2/manifest.json'))
json.dump(a+b, open('data_labels/v6/p5_voc_doan2/manifest.json','w'), ensure_ascii=False); print('p5_voc_doan2', len(a)+len(b))" >> $L
C="P5_E6_LUU=1 P5_E6_FR=xlsr_l4full_p5,xlsr300_l12 P5_E6_W_KHO=4 P5_E6_THEM_BO=p5_voc_doan2"
env $C P5_TAG=_sach_vocdoan2 P5_E6_GIU_HO=kokoro nice -n 10 taskset -c 8-23 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_sach_vocdoan2.log 2>&1 &
env $C P5_TAG=_sach_vocdoan2_lofo_xtts P5_E6_GIU_HO=kokoro,xtts nice -n 10 taskset -c 8-23 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_sach_vocdoan2_lofo_xtts.log 2>&1 &
wait; echo "== luot 2 hoc xong $(date)" >> $L
cd experts/P5/e6_l4
../../../.venv/bin/python - <<'PY'
import pickle, numpy as np
def tron(a, b, ra):
    A, B = pickle.load(open(a, "rb")), pickle.load(open(b, "rb")); O = {}
    for i, x in A.items():
        if i in B:
            T = min(len(x), len(B[i])); O[i] = ((x[:T].astype(np.float32) + B[i][:T].astype(np.float32)) / 2).astype(np.float16)
    pickle.dump(O, open(ra, "wb"))
tron("oof_e6_sach.pkl", "oof_e6_sach_vocdoan2.pkl", "oof_e6_tron_sach_vocdoan2.pkl")
tron("oof_e6_sach_lofo_xtts.pkl", "oof_e6_sach_vocdoan2_lofo_xtts.pkl", "oof_e6_tron_vocdoan2_lofo_xtts.pkl")
PY
nice -n 15 ../../../.venv/bin/python -W ignore lofo_cham.py --goc oof_e6_tron_sach_vocdoan2.pkl --items items_e6_sach.json --mau "oof_e6_tron_vocdoan2_lofo_{ho}.pkl" xtts > lofo_tron_vocdoan2.md 2>&1
nice -n 15 ../../../.venv/bin/python -W ignore so_sanh.py --e6 oof_e6_sach.pkl --them "tron1=oof_e6_tron_sach_vocdoan.pkl,tron2=oof_e6_tron_sach_vocdoan2.pkl" > so_sanh_vocdoan2.md 2>&1
echo "XONG luot 2 $(date)" >> voc_run.log
