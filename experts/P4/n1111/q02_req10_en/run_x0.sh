#!/usr/bin/env bash
# q02 + X0 (coordinator 12/11): ghep_thu 6 bound (STACK + X0, X0 + W) -> x0 bao 3 seed @ 0,5 % -> experts/P4/dem/N1111_Q02_WX_X0.md (noi vao N1111_Q02_WX.md o job _noi)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; O=experts/P4/oof
for s in vft4v vft4vs1 vft4vs2; do
  $RS $PY -X utf8 -B -m v6.product.ghep_thu --name p4_q02_x0_${s}_ns005 --col ghep=$O/m01_nen_vi_$s.pkl:0 --col xoa=$O/q03x0_$s.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 || { echo "ghep_thu x0 $s LOI"; exit 1; }
  $RS $PY -X utf8 -B -m v6.product.ghep_thu --name p4_q02_wxx0_${s}_ns005 --col ghep=$O/q02_wx_$s.pkl:0 --col xoa=$O/q03x0_$s.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 || { echo "ghep_thu wxx0 $s LOI"; exit 1; }
done
$RS $PY -X utf8 -B -m experts.P4.n1111.q02_req10_en.x0 --out experts/P4/dem/N1111_Q02_WX_X0.md || exit 1
echo HET
