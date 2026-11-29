#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
source experts/P4/dem/gpu_chon.sh
while pgrep -f "run_ft3_5fold[.]sh" > /dev/null; do sleep 30; done      # doi bo phat 8 job FT-3r chon GPU xong (mau co [.] -> khong tu khop)
for f in 0 1 2 3 4; do
  g=$(gpu_chon 2000)
  setsid nohup bash experts/P4/dem/run_ft2_fold.sh $f "$g" > experts/P4/dem/log/run_ft2_fold_$f.nohup 2>&1 < /dev/null &
  sleep 90
done
