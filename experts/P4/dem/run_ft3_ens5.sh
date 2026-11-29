#!/usr/bin/env bash
# P4 08/11 23:05: doi 10 job seed 1 (ft3bs1 / ft3ds1 x fold 0-4) + chuoi ensemble dau tien -> dung e5 = {ft2, B, D', B s1, D' s1}, e4 = {B, D', B s1, D' s1} -> run_ft3_ens.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log
du() { for t in ft3bs1 ft3ds1; do for f in 0 1 2 3 4; do [ -f $L/ft3_${t}_f$f.xong ] || return 1; done; done; return 0; }
while ! du; do
  sleep 120
  if grep -E "s1\) fold|s1 f|LOI" $L/run_ft3_5fold.log | grep -q LOI; then
    echo "Job seed 1 có LOI trong run_ft3_5fold.log — e5 / e4 không dựng (do script tự ghi, Claude chưa đọc lại)." | $PY experts/P4/dem/ghi_context.py "§25 seed 1 LOI (tự ghi)" "job FT-3r seed 1 lỗi — xem log/run_ft3_5fold.log" > /dev/null; exit 1
  fi
done
while pgrep -f "run_ft3_ens[.]sh" > /dev/null; do sleep 60; done
$PY -m experts.P4.ft3_ens --ten e5 --tags ft2 ft3b ft3d ft3bs1 ft3ds1 > $L/ft3_ens_e5.log 2>&1 || exit 1
$PY -m experts.P4.ft3_ens --ten e4 --tags ft3b ft3d ft3bs1 ft3ds1 > $L/ft3_ens_e4.log 2>&1 || exit 1
$PY -X utf8 -m experts.P4.ft3_so --folds 0 1 2 3 4 --arms ft2 ft3b ft3d ft3bs1 ft3ds1 e3 e5 e4 > $L/ft3_so_5f_e5.log 2>&1
bash experts/P4/dem/run_ft3_ens.sh e5 e4
