#!/usr/bin/env bash
# r2_xoa L2: chon lam long theo fold (3 seed song song, 1 luong) -> ghep_thu 3 seed (run_serial) -> bao -> experts/P4/dem/N1112_R2_XOA_L2.md
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -X utf8 -B -W ignore"; RS="bash .tmp_v6/wf/run_serial.sh"; O=experts/P4/oof; H=experts/P4/n1112/r2_xoa
for s in vft4v vft4vs1 vft4vs2; do $PY -u $H/l2.py chon $s > $H/l2_chon_$s.log 2>&1 & done; wait
for s in vft4v vft4vs1 vft4vs2; do grep -q "^->" $H/l2_chon_$s.log || { echo "chon $s LOI"; tail -5 $H/l2_chon_$s.log; exit 1; }; done
$PY -u $H/l2.py rtf > $H/l2_rtf.log 2>&1
for s in vft4v vft4vs1 vft4vs2; do
  $RS $PY -m v6.product.ghep_thu --name p4_r2xoa_l2_${s}_ns005 --col ghep=$O/q02_zwx_$s.pkl:0 --col xoa=$O/n1112_r2_xoa_l2_$s.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 || exit 1
done
$RS $PY $H/l2.py bao experts/P4/dem/N1112_R2_XOA_L2.md || exit 1
echo HET
