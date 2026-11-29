#!/usr/bin/env bash
# P4 08/11: FT-3r 5 fold — mot (arm, fold): hoc -> eval (natvi / naten fold F) -> chambo (bo P4, nguoi noi fold F). Dung: run_ft3_fold.sh <B|D> <fold> <gpu> [seed]
# seed != 0 -> tag ft3bs<seed> / ft3ds<seed> (FT3_SEED cong vao seed 100 + fold cua ft.py; thanh vien ensemble)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; LOG=$L/run_ft3_5fold.log
export HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf FT_MEM_FRAC=0.30
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_dieukien p4_suatay_claude p4_that_ngoai_datahive p4_that_ngoai_yodas2 p4_that_ngoai_icsi p4_that_ngoai_cvvi p4_that_ngoai_cven p4_tepdai_dev_vi p4_tepdai_dev_en amilong"
arm=$1; f=$2; export CUDA_VISIBLE_DEVICES=$3; case $arm in B) tag=ft3b;; D) tag=ft3d;; esac
export FT3_SEED=${4:-0}; [ "$FT3_SEED" != 0 ] && tag=${tag}s$FT3_SEED
st "$arm ($tag) fold $f GPU='$3'"
[ "$arm" = D ] && export FT3_THEM=p4_hoc_ft3
$PY experts/P4/ft3.py train --fold $f --tag $tag --layers 6 --rank 0 --epochs 8 --lr 3e-5 > $L/ft3_train_${tag}_f$f.log 2>&1 || { st "$arm f$f hoc LOI"; exit 1; }
unset FT3_THEM
$PY experts/P4/ft3.py eval --fold $f --tag $tag > $L/ft3_eval_${tag}_f$f.log 2>&1 || { st "$arm f$f eval LOI"; exit 1; }
$PY experts/P4/ft3.py chambo --fold $f --tag $tag --bo $BO > $L/ft3_chambo_${tag}_f$f.log 2>&1 || { st "$arm f$f chambo LOI"; exit 1; }
touch $L/ft3_${tag}_f$f.xong; st "$arm ($tag) fold $f XONG"
