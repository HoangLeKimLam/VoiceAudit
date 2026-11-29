#!/usr/bin/env bash
# P4 10/11 12:10: HANG DOI S3 + S4 (luat <= 400 % CPU: taskset -c 36-39 chung nhom nhan). Be cho chung voi ft4vs1 / soup: dem moi script GPU dang chay, toi da 5,
# va gpu_chon 2800 MiB (lap GPU 1 truoc). (1) S3 run_s3.sh (2) S4 FT-4v2 5 fold (thay FT-4v + FT-4w) + chuoi cham nen.
#   setsid nohup taskset -c 36-39 bash experts/P4/dem/hang_doi_1011c.sh &
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
L=experts/P4/dem/log; Q=$L/hang_doi_1011c.log; CHO=5
source experts/P4/dem/gpu_chon.sh; export GPU_DOI_PHUT=900
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $Q; }
cho() { while [ "$(pgrep -fc 'experts/P4/dem/run_(ft4(v|w|vs|v2)_fold|soup_fold|s3)\.sh')" -ge $CHO ]; do sleep 60; done; }
st "BAT DAU (affinity $(taskset -cp $$ | awk -F': ' '{print $2}'), $CHO cho)"
setsid nohup bash experts/P4/dem/run_ft4v2_cham.sh > $L/run_ft4v2_cham.nohup 2>&1 < /dev/null &
cho; g=$(gpu_chon 2800); st "S3 GPU $g"; setsid nohup bash experts/P4/dem/run_s3.sh "$g" > $L/run_s3.nohup 2>&1 < /dev/null &
sleep 120
for f in 0 1 2 3 4; do
  cho; g=$(gpu_chon 2800); [ -z "$g" ] && { st "LOI GPU ft4v2 f$f"; continue; }
  st "ft4v2 f$f GPU $g"; setsid nohup bash experts/P4/dem/run_ft4v2_fold.sh $f "$g" > $L/run_ft4v2_fold_$f.nohup 2>&1 < /dev/null &
  sleep 120
done
st "da phat het (S3 + FT-4v2); cham chay nen"
