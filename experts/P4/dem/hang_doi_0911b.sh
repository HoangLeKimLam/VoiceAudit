#!/usr/bin/env bash
# P4 09/11 22:05: HANG DOI v2 (thay hang_doi_0911.sh) — nguoi dung nang gioi han len 400 % CPU: chay duoi taskset -c 36-39 (4 nhan, agent h03b nice 19 cung nhan 36 an phan du)
#   setsid nohup taskset -c 36-39 bash experts/P4/dem/hang_doi_0911b.sh &
# Be 4 cho GPU: FT-4v f3 f4 (f0-f2 da chay tu hang doi cu) -> FT-4w f0-f4. Cham FT-4v / FT-4w chay nen, tu doi dau .xong (ft4w_cham doi ca HET cua ft4v_cham).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
L=experts/P4/dem/log; Q=$L/hang_doi_0911.log; CHO=4
source experts/P4/dem/gpu_chon.sh; export GPU_DOI_PHUT=600
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $Q; }
st "v2 BAT DAU (affinity $(taskset -cp $$ | awk -F': ' '{print $2}'), $CHO cho)"
setsid nohup bash experts/P4/dem/run_ft4v_cham.sh > $L/run_ft4v_cham.nohup 2>&1 < /dev/null &
setsid nohup bash experts/P4/dem/run_ft4w_cham.sh > $L/run_ft4w_cham.nohup 2>&1 < /dev/null &
for job in run_ft4v_fold.sh:3 run_ft4v_fold.sh:4 run_ft4w_fold.sh:0 run_ft4w_fold.sh:1 run_ft4w_fold.sh:2 run_ft4w_fold.sh:3 run_ft4w_fold.sh:4; do
  s=${job%%:*}; f=${job#*:}
  while [ "$(pgrep -fc 'experts/P4/dem/run_ft4[vw]_fold\.sh')" -ge $CHO ]; do sleep 60; done
  g=$(gpu_chon 2800); [ -z "$g" ] && { st "LOI het gio doi GPU $s f$f"; continue; }
  st "$s f$f GPU $g"; setsid nohup bash experts/P4/dem/$s $f "$g" > $L/${s%.sh}_$f.nohup 2>&1 < /dev/null &
  sleep 120
done
st "v2 da phat het fold; cham chay nen (log/run_ft4v_cham.log, run_ft4w_cham.log)"
