#!/usr/bin/env bash
# P4 08/11: phat 8 job (B, D' x fold 1-4) theo luat GPU (lap day GPU 1 truoc); fold 0 B / D' da co tu pilot -> chambo bo con thieu cho fold 0.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
source experts/P4/dem/gpu_chon.sh
L=experts/P4/dem/log
for f in 1 2 3 4; do
  for arm in D B; do
    g=$(gpu_chon 2800)
    setsid nohup bash experts/P4/dem/run_ft3_fold.sh $arm $f "$g" > $L/run_ft3_fold_${arm}_$f.nohup 2>&1 < /dev/null &
    sleep 150                                                       # cho job truoc nap mo hinh, chiem VRAM, roi moi chon GPU cho job sau
  done
done
