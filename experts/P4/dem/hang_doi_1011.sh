#!/usr/bin/env bash
# P4 10/11 11:55: HANG DOI (luat nguoi dung: <= 400 % CPU, queue) — chay: setsid nohup taskset -c 36-39 bash experts/P4/dem/hang_doi_1011.sh &
# (A) bo giai ma hoc A1 tren vft4v (CPU) -> (B) FT-4v seed 1, 5 fold, <= 4 cho GPU; cham seed chay nen tu doi dau .xong.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=.venv/bin/python; L=experts/P4/dem/log; Q=$L/hang_doi_1011.log; RS="bash .tmp_v6/wf/run_serial.sh"; CHO=4
source experts/P4/dem/gpu_chon.sh; export GPU_DOI_PHUT=600
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $Q; }
st "BAT DAU (affinity $(taskset -cp $$ | awk -F': ' '{print $2}'))"
b=gt_p4_vft4v_ns004; O=experts/P4/dem/GIAI_MA_HOC_vft4v.md
$RS $PY -X utf8 -m experts.P4.giai_ma_hoc hoc --bound $b --f03 0.004 > $L/gmh_vft4v.log 2>&1 && \
$RS $PY -X utf8 -m experts.P4.giai_ma_hoc bao --bounds $b,gt_p4_fcombo --f03 0.004 --out $O >> $L/gmh_vft4v.log 2>&1 && \
{ echo "A1 trên vft4v (do script tự ghi, Claude chưa đọc lại) — $O:"; grep -E "^\| (v3|hoc (khong_ft|ft) (oof|cheo)|khong_ft|ft) " $O | head -10; } | $PY experts/P4/dem/ghi_context.py "§30 A1 trên vft4v xong (tự ghi)" "bộ giải mã học trên bản nộp được tốt nhất — xem GIAI_MA_HOC_vft4v.md" > /dev/null
st "A A1 vft4v xong"
setsid nohup bash experts/P4/dem/run_ft4vs_cham.sh > $L/run_ft4vs_cham.nohup 2>&1 < /dev/null &
for f in 0 1 2 3 4; do
  while [ "$(pgrep -fc 'experts/P4/dem/run_ft4(v|w|vs)_fold\.sh')" -ge $CHO ]; do sleep 60; done
  g=$(gpu_chon 2800); [ -z "$g" ] && { st "LOI het gio doi GPU ft4vs1 f$f"; continue; }
  st "ft4vs1 f$f GPU $g"; setsid nohup bash experts/P4/dem/run_ft4vs_fold.sh $f "$g" > $L/run_ft4vs_fold_$f.nohup 2>&1 < /dev/null &
  sleep 120
done
st "da phat het fold; cham chay nen (log/run_ft4vs_cham.log)"
