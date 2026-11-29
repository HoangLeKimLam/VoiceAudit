#!/usr/bin/env bash
# P4 09/11 20:40: FT-4v — sinh rir_bank_day (CPU ~2 phut) roi phat 5 fold theo luat lap GPU 1 truoc (~5 GB / job)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
source experts/P4/dem/gpu_chon.sh; export GPU_DOI_PHUT=600; L=experts/P4/dem/log
[ -f experts/P4/cache/rir_bank_day.npz ] || .venv/bin/python experts/P4/rir_day.py --n 2000 --jobs 16 > $L/rir_day.log 2>&1 || { echo "rir_day LOI" >> $L/run_ft3_5fold.log; exit 1; }
for f in 0 1 2 3 4; do
  g=$(gpu_chon 5200)
  [ -z "$g" ] && { echo "[$(date '+%d/%m %H:%M:%S')] LOI het gio doi GPU ft4v f$f" >> $L/run_ft3_5fold.log; continue; }
  setsid nohup bash experts/P4/dem/run_ft4v_fold.sh $f "$g" > $L/run_ft4v_fold_$f.nohup 2>&1 < /dev/null &
  sleep 240
done
