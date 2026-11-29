#!/usr/bin/env bash
# P4 08/11 22:45 (09/11: doi so seed S, mac dinh 1): thanh vien ensemble — B, D' seed S x fold 0-4 (10 job) theo luat GPU (lap day GPU 1 truoc). Dau: log/ft3_ft3{b,d}s<S>_f<k>.xong
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
source experts/P4/dem/gpu_chon.sh
L=experts/P4/dem/log; export GPU_DOI_PHUT=300
S=${1:-1}
for f in 1 2 3 4 0; do
  for arm in D B; do
    g=$(gpu_chon 2800)
    [ -z "$g" ] && { echo "[$(date '+%d/%m %H:%M:%S')] LOI het gio doi GPU cho $arm f$f" >> $L/run_ft3_5fold.log; continue; }
    setsid nohup bash experts/P4/dem/run_ft3_fold.sh $arm $f "$g" $S > $L/run_ft3_fold_${arm}s${S}_$f.nohup 2>&1 < /dev/null &
    sleep 150
  done
done
