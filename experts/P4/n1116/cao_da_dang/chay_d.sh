#!/usr/bin/env bash
# cao_da_dang: cong giay phep -> tai (1 tien trinh) -> loc 2 manh song song -> cat khuc. KHONG sua tep nay khi dang chay.
#   CDD_LANG=vi bash experts/P4/n1116/cao_da_dang/chay_d.sh <tep_id_video>
set -uo pipefail
cd "$(dirname "$0")"
PY="../../../../.venv/bin/python -X utf8 -B"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
T="taskset -c 33-39 nice -n 10"
$T $PY giay_phep.py "$1"
$T $PY tai.py "$1"
CDD_SHARD=0/2 $T $PY loc.py & CDD_SHARD=1/2 $T $PY loc.py & wait
$T $PY cat.py
echo "XONG lo $1 $(date +%T)"
