#!/usr/bin/env bash
# r4_suatay CONG NHAN A1-r4 (chi chay khi buoc 0 DAT): ghep_thu 3 seed @ 0,5 % -> bao (so NEN cung seed) -> experts/P4/dem/N1112_R4_SUATAY_NHAN.md
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=".venv/bin/python -X utf8 -B -W ignore"; RS="bash .tmp_v6/wf/run_serial.sh"; O=experts/P4/oof
for s in vft4v vft4vs1 vft4vs2; do
  f=$O/n1112_r4_suatay_a1r4_dev_$s.pkl
  $RS $PY -m v6.product.ghep_thu --name p4_n1112_r4_a1r4_${s}_ns005 --col ghep=$f:0 --col xoa=$f:1 --f03 0.005 --freg 0.005 --fh 0.0025 || { echo "ghep_thu $s LOI"; exit 1; }
done
$RS $PY experts/P4/n1112/r4_suatay/bao.py --out experts/P4/dem/N1112_R4_SUATAY_NHAN.md || exit 1
echo HET
