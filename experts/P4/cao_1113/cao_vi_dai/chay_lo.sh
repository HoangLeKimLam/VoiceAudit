#!/usr/bin/env bash
# cao_vi_dai: chay TUAN TU (1 tien trinh nang) cong giay phep -> tai am thanh -> loc ban goc sach -> cat khuc cho mot lo id video.
#   bash experts/P4/cao_1113/cao_vi_dai/chay_lo.sh <tep_id_video> [--ngoai-le]
# KHONG sua tep nay khi dang chay (bash doc theo offset).
set -uo pipefail
cd "$(dirname "$0")"
PY="../../../../.venv/bin/python -X utf8 -B"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
T="taskset -c 33-39 nice -n 10"
$T $PY giay_phep.py "$1" ${2:-}   # $2 = --ngoai-le (ngoai le P0 13/11)
$T $PY tai.py "$1"
$T $PY loc.py
$T $PY cat.py
echo "XONG lo $1 $(date +%T)"
