#!/usr/bin/env bash
# k04_kenh SEED 2 (tag k04ks1): nhu run_k04_fold.sh nhung FT3_SEED=1 va tro khoi tao tu ft4vs1 (FT-4v seed 1) -> 2 chuoi doc lap.
# Chi chay khi cong fold 0 (seed 0) DAT; cong TRUOT / loi -> thoat 0. Dung trong job: bash run_k04s1_fold.sh <fold>
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; f=$1; tag=k04ks1; C=experts/P4/cache/n1011_k04_kenh; S=$C/s1; mkdir -p $S
grep -q "Cổng: ĐẠT" $C/cong.log 2>/dev/null || { echo "cong seed 0 khong DAT -> bo seed 2 f$f"; exit 0; }
export FT_MEM_FRAC=0.45 FT3_SEED=1
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $C/tien_do.log; }
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_dieukien p4_suatay_claude p4_that_ngoai_datahive p4_that_ngoai_yodas2 p4_that_ngoai_icsi p4_that_ngoai_cvvi p4_that_ngoai_cven p4_tepdai_dev_vi p4_tepdai_dev_en amilong p4_dieukien_kenh p4_hoc_am_mien"
if [ ! -f $S/hoc_f$f.xong ]; then
  st "$tag f$f hoc bat dau"
  FT4_BANK=rir_bank_day.npz FT4_KIEU=vang:0.7,vang_on:0.3 K04_PKENH=0.8 FT3_THEM=p4_hoc_ft3 \
    $PY experts/P4/n1011/k04_kenh/ft4k.py train --fold $f --tag $tag --thay ft3d --init ft4vs1 --layers 12 --rank 16 --epochs 2 --lr 1e-4 --lr-head 3e-4 \
    > $S/train_f$f.log 2>&1 || { st "$tag f$f hoc LOI"; exit 1; }
  touch $S/hoc_f$f.xong; st "$tag f$f hoc xong"
fi
export FT_MEM_FRAC=0.30
$PY experts/P4/ft3.py eval --fold $f --tag $tag > $S/eval_f$f.log 2>&1 || { st "$tag f$f eval LOI"; exit 1; }
$PY experts/P4/ft3.py chambo --fold $f --tag $tag --bo $BO > $S/chambo_f$f.log 2>&1 || { st "$tag f$f chambo LOI"; exit 1; }
touch $S/fold_f$f.xong; st "$tag f$f eval + chambo XONG"
