#!/usr/bin/env bash
# P4 09/11 20:40: FT-4w (doi chung khong thay cua FT-4v) — 5 fold, lap GPU 1 truoc, ~2,2 GB / job (do thuc te)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
source experts/P4/dem/gpu_chon.sh; export GPU_DOI_PHUT=600; L=experts/P4/dem/log
for f in 0 1 2 3 4; do
  g=$(gpu_chon 2800)
  [ -z "$g" ] && { echo "[$(date '+%d/%m %H:%M:%S')] LOI het gio doi GPU ft4w f$f" >> $L/run_ft3_5fold.log; continue; }
  setsid nohup bash experts/P4/dem/run_ft4w_fold.sh $f "$g" > $L/run_ft4w_fold_$f.nohup 2>&1 < /dev/null &
  sleep 150
done
