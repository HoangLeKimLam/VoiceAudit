#!/usr/bin/env bash
# P4 08/11: FT-2 (A) eval + chambo fold F — can de tach TCN khoi fuse1 (logit TCN = 2 logit fuse1 - logit FT-2) cho fuse1' = FT-3r (+) TCN. Dung: run_ft2_fold.sh <fold> <gpu>
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; LOG=$L/run_ft3_5fold.log
export HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf FT_MEM_FRAC=0.30 CUDA_VISIBLE_DEVICES=$2
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_dieukien p4_suatay_claude p4_that_ngoai_datahive p4_that_ngoai_yodas2 p4_that_ngoai_icsi p4_that_ngoai_cvvi p4_that_ngoai_cven p4_tepdai_dev_vi p4_tepdai_dev_en amilong"
f=$1; st "A (ft2) fold $f GPU='$2'"
[ "$f" != 0 ] && { $PY experts/P4/ft3.py eval --fold $f --tag ft2 > $L/ft3_eval_ft2_f$f.log 2>&1 || { st "ft2 f$f eval LOI"; exit 1; }; }
$PY experts/P4/ft3.py chambo --fold $f --tag ft2 --bo $BO > $L/ft3_chambo_ft2_f$f.log 2>&1 || { st "ft2 f$f chambo LOI"; exit 1; }
[ "$f" = 0 ] && for t in ft3b ft3d; do $PY experts/P4/ft3.py chambo --fold 0 --tag $t --bo p4_tepdai_dev_vi p4_tepdai_dev_en amilong >> $L/ft3_chambo_${t}_f0.log 2>&1; done
touch $L/ft3_ft2_f$f.xong; st "A (ft2) fold $f XONG"
