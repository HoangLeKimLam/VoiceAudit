#!/usr/bin/env bash
# P4 09/11 08:00: chay lai B seed 1 fold 0 (00:26 tran VRAM GPU 1) tren GPU 0 -> dung e5 / e4 -> run_ft3_ens.sh e5 e4 (thay run_ft3_ens5.sh da dung vi LOI)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log
bash experts/P4/dem/run_ft3_fold.sh B 0 0 1 || { echo "B s1 f0 chạy lại vẫn LOI (do script tự ghi, Claude chưa đọc lại)." | $PY experts/P4/dem/ghi_context.py "§25 B s1 f0 LOI (tự ghi)" "chạy lại B seed 1 fold 0 lỗi" > /dev/null; exit 1; }
$PY -m experts.P4.ft3_ens --ten e5 --tags ft2 ft3b ft3d ft3bs1 ft3ds1 > $L/ft3_ens_e5.log 2>&1 || exit 1
$PY -m experts.P4.ft3_ens --ten e4 --tags ft3b ft3d ft3bs1 ft3ds1 > $L/ft3_ens_e4.log 2>&1 || exit 1
$PY -X utf8 -m experts.P4.ft3_so --folds 0 1 2 3 4 --arms ft2 ft3b ft3d ft3bs1 ft3ds1 e3 e5 e4 > $L/ft3_so_5f_e5.log 2>&1
bash experts/P4/dem/run_ft3_ens.sh e5 e4
