#!/usr/bin/env bash
# P4 09/11: phat 5 job FT-4 (fold 0-4) theo luat lap GPU 1 truoc; ~5 GB / job (2 lan forward)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
source experts/P4/dem/gpu_chon.sh; export GPU_DOI_PHUT=600; L=experts/P4/dem/log
for f in 0 1 2 3 4; do
  g=$(gpu_chon 5200)
  [ -z "$g" ] && { echo "[$(date '+%d/%m %H:%M:%S')] LOI het gio doi GPU ft4 f$f" >> $L/run_ft3_5fold.log; continue; }
  setsid nohup bash experts/P4/dem/run_ft4_fold.sh $f "$g" > $L/run_ft4_fold_$f.nohup 2>&1 < /dev/null &
  sleep 240
done
