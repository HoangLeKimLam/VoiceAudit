#!/usr/bin/env bash
# P4 08/11 chuoi P (song song voi ASR / chuoi Q): E2c tach kenh + dung tap hoc am E6, trich khung theo luat GPU (lap day GPU 1 truoc).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; LOG=$L/run_song_song_P.log
source experts/P4/dem/gpu_chon.sh
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
echo $$ > $L/run_song_song_P.pid
mot() {   # mot bo: sinh (lenh) -> kiem -> trich -> co xong
  local b=$1; shift
  st "$b sinh"; "$@" > $L/sinh_$b.log 2>&1 || { st "$b sinh LOI"; return 1; }
  $PY -m v6.data.kiem_bo data_labels/v6/$b/manifest.json --moi 2>&1 | tail -1 | sed "s/^/$b kiem_bo /" | tee -a $LOG
  $PY -m v6.data.lockbox check data_labels/v6/$b/manifest.json 2>&1 | grep -q '"ok": true' && st "$b lockbox ok" || { st "$b LOCKBOX KHONG OK"; return 1; }
  local g; g=$(gpu_chon 2600)
  st "$b trich khung GPU='$g'"
  if [ -n "$g" ]; then CUDA_VISIBLE_DEVICES=$g $PY experts/P4/trich_khung.py chay --bo $b --gpu > $L/trich_$b.log 2>&1
  else CUDA_VISIBLE_DEVICES= $PY experts/P4/trich_khung.py chay --bo $b --threads 8 > $L/trich_$b.log 2>&1; fi || { st "$b trich LOI"; return 1; }
  $PY experts/P4/trich_khung.py gop --bo $b 2>&1 | tail -1 | tee -a $LOG
  touch $L/$b.xong; st "$b XONG"
}
mot p4_tachkenh $PY -m experts.P4.e2_sua_thuoc sinh --phan c &
sleep 90   # cho lan chon GPU dau tien chiem VRAM truoc khi tien trinh thu hai do
mot p4_hoc_am_ngoai $PY -m experts.P4.e4_that_ngoai dung --hoc &
wait
st "HET chuoi P"
