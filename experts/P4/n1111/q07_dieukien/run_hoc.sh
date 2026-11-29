#!/usr/bin/env bash
# q07 Y1: hoc mot fold mot thanh vien tren bang nhan doi (goc + dieu kien). $1 = a1 | zip, $2 = fold. Goi lai a1.hoc / a2z.hoc (khong sua), 2 epoch.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -W ignore"; Q7=experts/P4/cache/n1111_q07_dieukien; tv=$1; f=$2
if [ "$tv" = a1 ]; then
  M01_CD=$Q7/hoc $PY -m experts.P4.n1111.m01_nen_vi.a1 hoc --fold $f --tag q07 --epochs 2 > $Q7/hoc_a1_f$f.log 2>&1
else
  M01_CD=$Q7/hoc M01Z_CD=$Q7/hocz $PY -m experts.P4.n1111.m01_nen_vi.a2z hoc --fold $f --tag q07 --epochs 2 > $Q7/hoc_zip_f$f.log 2>&1
fi
tail -1 $Q7/hoc_${tv}_f$f.log; touch $Q7/${tv}_f$f.xong
