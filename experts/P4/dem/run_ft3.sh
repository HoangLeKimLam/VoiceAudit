#!/usr/bin/env bash
# P4 08/11: FT-3r pilot fold 0 — A = FT-2 (ft2, co san), B = hoc ca tang 7-12 CE (ft3b), D' = B + p4_hoc_ft3 (ft3d). Dung: run_ft3.sh <A|B|D>
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; LOG=$L/run_ft3.log
export HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf FT_MEM_FRAC=0.45
source experts/P4/dem/gpu_chon.sh
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_dieukien p4_suatay_claude p4_that_ngoai_datahive p4_that_ngoai_yodas2 p4_that_ngoai_icsi p4_that_ngoai_cvvi p4_that_ngoai_cven"
arm=$1; case $arm in A) tag=ft2;; B) tag=ft3b;; D) tag=ft3d;; esac
g=$(gpu_chon 5000); export CUDA_VISIBLE_DEVICES=$g; st "$arm ($tag) GPU='$g'"
if [ "$arm" != A ]; then
  [ "$arm" = D ] && export FT3_THEM=p4_hoc_ft3
  $PY experts/P4/ft3.py train --fold 0 --tag $tag --layers 6 --rank 0 --epochs 8 --lr 3e-5 > $L/ft3_train_$tag.log 2>&1 || { st "$arm hoc LOI"; exit 1; }
  unset FT3_THEM
fi
$PY experts/P4/ft3.py eval --fold 0 --tag $tag > $L/ft3_eval_$tag.log 2>&1 || { st "$arm eval LOI"; exit 1; }
$PY experts/P4/ft3.py chambo --fold 0 --tag $tag --bo $BO > $L/ft3_chambo_$tag.log 2>&1 || { st "$arm chambo LOI"; exit 1; }
touch $L/ft3_$tag.xong; st "$arm ($tag) XONG"
