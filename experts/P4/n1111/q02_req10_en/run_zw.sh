#!/usr/bin/env bash
# Coordinator 12/11: chong day du ZW + X0 + W + X -> experts/P4/dem/N1111_CHONG_DAYDU.md
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; O=experts/P4/oof
$PY -X utf8 -B -m experts.P4.n1111.q02_req10_en.zw gop || exit 1
for s in vft4v vft4vs1 vft4vs2; do
  $RS $PY -X utf8 -B -m v6.product.ghep_thu --name p4_q02_zwxx0_${s}_ns005 --col ghep=$O/q02_zwx_$s.pkl:0 --col xoa=$O/q03x0_$s.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 || { echo "ghep_thu zwxx0 $s LOI"; exit 1; }
done
$RS $PY -X utf8 -B -m experts.P4.n1111.q02_req10_en.zw bao --out experts/P4/dem/N1111_CHONG_DAYDU.md || exit 1
echo HET
