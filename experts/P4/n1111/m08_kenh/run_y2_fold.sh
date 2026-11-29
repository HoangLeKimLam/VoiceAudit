#!/usr/bin/env bash
# m08_kenh y 2: FT-4v + ngan hang on rong (ft4n.py) mot fold: hoc -> eval -> chambo. Dung: run_y2_fold.sh <fold> <seed 0|1>
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; f=$1; s=$2; tag=m08on; [ "$s" = 1 ] && tag=m08ons1
L=experts/P4/dem/log; CA=experts/P4/cache/n1111_m08_kenh
export FT3_SEED=$s FT_MEM_FRAC=0.45
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_dieukien p4_suatay_claude p4_that_ngoai_datahive p4_that_ngoai_yodas2 p4_that_ngoai_icsi p4_that_ngoai_cvvi p4_that_ngoai_cven p4_tepdai_dev_vi p4_tepdai_dev_en amilong p4_dieukien_kenh p4_hoc_am_mien m08_dieukien2"
[ -f $CA/y2_${tag}_f$f.hoc ] || { FT4_BANK=rir_bank_day.npz FT4_KIEU=vang:0.55,vang_on:0.25,on:0.20 FT3_THEM=p4_hoc_ft3 \
  $PY experts/P4/n1111/m08_kenh/ft4n.py train --fold $f --tag $tag --thay ft3d --layers 12 --rank 16 --lr 2e-4 > $L/m08_train_${tag}_f$f.log 2>&1 \
  && touch $CA/y2_${tag}_f$f.hoc; } || { echo "$tag f$f hoc LOI"; exit 1; }
export FT_MEM_FRAC=0.30
$PY experts/P4/ft3.py eval --fold $f --tag $tag > $L/m08_eval_${tag}_f$f.log 2>&1 || { echo "$tag f$f eval LOI"; exit 1; }
$PY experts/P4/ft3.py chambo --fold $f --tag $tag --bo $BO > $L/m08_chambo_${tag}_f$f.log 2>&1 || { echo "$tag f$f chambo LOI"; exit 1; }
touch $CA/y2_${tag}_f$f.xong; echo "$tag f$f XONG"
