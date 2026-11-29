#!/usr/bin/env bash
# m04_xoa_dulieu 11/11: MOT fold FT-4v (cong thuc y het run_ft4vs_fold.sh) + buoc 0 (lap x3 o yeu) + B (ignore lang chua moi) -> eval -> chambo 4 bo.
# Dung trong job hang doi (CUDA_VISIBLE_DEVICES da dat): bash run_fold.sh <fold> <seed 0|1>
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; K=experts/P4/n1111/m04_xoa_dulieu; C=experts/P4/cache/n1111_m04_xoa_dulieu; f=$1; s=$2
tag=m04ab; [ "$s" = 1 ] && tag=m04abs1
export FT3_SEED=$s HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf FT_MEM_FRAC=0.45 OMP_NUM_THREADS=1
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc"
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $C/tien_do.log; }
if [ ! -f $C/hoc_${tag}_f$f.xong ]; then
  st "$tag f$f hoc bat dau"
  FT4_BANK=rir_bank_day.npz FT4_KIEU=vang:0.7,vang_on:0.3 FT3_THEM=p4_hoc_ft3 M04_LAP=3 M04_IGN=1 \
    $PY $K/ft4m04.py train --fold $f --tag $tag --thay ft3d --layers 12 --rank 16 --lr 2e-4 > $C/train_${tag}_f$f.log 2>&1 || { st "$tag f$f hoc LOI"; exit 1; }
  touch $C/hoc_${tag}_f$f.xong; st "$tag f$f hoc xong"
fi
export FT_MEM_FRAC=0.30
$PY experts/P4/ft3.py eval --fold $f --tag $tag > $C/eval_${tag}_f$f.log 2>&1 || { st "$tag f$f eval LOI"; exit 1; }
$PY experts/P4/ft3.py chambo --fold $f --tag $tag --bo $BO > $C/chambo_${tag}_f$f.log 2>&1 || { st "$tag f$f chambo LOI"; exit 1; }
touch $C/fold_${tag}_f$f.xong; st "$tag f$f eval + chambo XONG"
