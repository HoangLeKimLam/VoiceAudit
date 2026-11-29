#!/usr/bin/env bash
# k02_vang: mot fold FT-4v HOC TIEP tren ngan hang RIR tron (rir_bank_day 0,5 + rir_k02 0,5), 2 epoch, lr 1e-4 -> eval -> chambo bo can cho cham.
# Dung (trong job hang doi, chay tu goc kho): K02_GPU_OK=1 [FT3_SEED=1 INIT=ft4vs1] bash experts/P4/n1011/k02_vang/run_fold_k02.sh <fold> [tag=k02vr]
# Hoc dung FT_MEM_FRAC 0,45 (~5,1 GB): job PHAI khai "# GPU: 5200". Job cu (gate_f0_tiep.sh tu tao 50_ khai 3500) khong dat K02_GPU_OK=1
# -> script tu xep lai job 50_k02_vang_e5_f<fold> khai 5200 roi thoat 0 (khong hoc tren GPU khai thieu).
set -euo pipefail
f=$1; t=${2:-k02vr}; PY=.venv/bin/python; K=experts/P4/n1011/k02_vang; OD=experts/P4/cache/n1011_k02_vang; mkdir -p $OD
if [ -z "${MAXSTEP:-}" ] && [ "${K02_GPU_OK:-0}" != 1 ]; then
  printf '%s\n' "# ETA: 90" "# GPU: 5200" "K02_GPU_OK=1 ${FT3_SEED:+FT3_SEED=$FT3_SEED }${INIT:+INIT=$INIT }bash $K/run_fold_k02.sh $f $t" \
    > experts/P4/dem/hang/cho/50_k02_vang_e5_${t}_f$f.job
  echo "job khai thieu VRAM -> da xep lai 50_k02_vang_e5_${t}_f$f (GPU 5200)"; exit 0
fi
BO="p4_dieukien p4_dieukien_kenh p4_that_ngoai_icsi amilong"
echo "[$(date '+%d/%m %H:%M')] $t fold $f GPU $G init ${INIT:-ft4v} seed ${FT3_SEED:-0}"
FT_MEM_FRAC=0.45 FT4_KIEU=vang:0.7,vang_on:0.3 FT3_THEM=p4_hoc_ft3 $PY $K/ft4k.py train --fold $f --tag $t --init ${INIT:-ft4v} --thay ft3d --layers 12 --rank 16 \
  --lr 1e-4 --epochs 2 ${MAXSTEP:+--max-steps $MAXSTEP}
[ -n "${MAXSTEP:-}" ] && { echo "smoke: bo qua eval / chambo"; exit 0; }
FT_MEM_FRAC=0.30 $PY experts/P4/ft3.py eval --fold $f --tag $t
FT_MEM_FRAC=0.30 $PY experts/P4/ft3.py chambo --fold $f --tag $t --bo $BO
touch $OD/${t}_f$f.xong; echo "[$(date '+%d/%m %H:%M')] $t fold $f XONG"
