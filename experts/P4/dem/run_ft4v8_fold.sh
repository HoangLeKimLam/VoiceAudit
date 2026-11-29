#!/usr/bin/env bash
# P4 10/11: FT-4v 8 TANG (tang 4-11; du phong neu P0 giu (b) va tinh nhanh FT-4v vao tran 0,06 cua P4; Claude 12/11 20:30) mot fold: thay ft3d dong bang nghe ban kho, tro LoRA r16 ca 12 tang nghe ban vang (rir_bank_day) -> eval -> chambo. Dung: run_ft4v_fold.sh <fold> <gpu>
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; LOG=$L/run_ft3_5fold.log; tag=ft4v8; export FT3_SEED=0; f=$1
export HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf FT_MEM_FRAC=0.45 CUDA_VISIBLE_DEVICES=$2
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_dieukien p4_suatay_claude p4_that_ngoai_datahive p4_that_ngoai_yodas2 p4_that_ngoai_icsi p4_that_ngoai_cvvi p4_that_ngoai_cven p4_tepdai_dev_vi p4_tepdai_dev_en amilong p4_dieukien_kenh p4_hoc_am_mien"
st "$tag fold $f GPU='$2'"
FT4_BANK=rir_bank_day.npz FT4_KIEU=vang:0.7,vang_on:0.3 FT3_THEM=p4_hoc_ft3 $PY experts/P4/ft4.py train --fold $f --tag $tag --thay ft3d --layers 8 --rank 16 --lr 2e-4 > $L/ft3_train_${tag}_f$f.log 2>&1 || { st "$tag f$f hoc LOI"; exit 1; }
export FT_MEM_FRAC=0.30
$PY experts/P4/ft3.py eval --fold $f --tag $tag > $L/ft3_eval_${tag}_f$f.log 2>&1 || { st "$tag f$f eval LOI"; exit 1; }
$PY experts/P4/ft3.py chambo --fold $f --tag $tag --bo $BO > $L/ft3_chambo_${tag}_f$f.log 2>&1 || { st "$tag f$f chambo LOI"; exit 1; }
touch $L/ft3_${tag}_f$f.xong; st "$tag fold $f XONG"
