#!/usr/bin/env bash
# Coordinator 12/11: $1 = out tag (_bag2 | _bag3), $2.. = seed tags. Bagging thanh vien -> gop zipwh -> chong day du -> ghep_thu 3 seed -> bao
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -X utf8 -B"; RS="bash .tmp_v6/wf/run_serial.sh"; O=experts/P4/oof; out=$1; shift
$PY -m experts.P4.n1111.bag.bag pred --tags "$@" --out $out || exit 1
$PY -m experts.P4.n1111.m01_nen_vi.a2z gop --ban zipwh --tag $out --tag1 $out || exit 1
$PY -m experts.P4.n1111.bag.bag chong --out $out || exit 1
for s in vft4v vft4vs1 vft4vs2; do
  $RS $PY -m v6.product.ghep_thu --name p4_q02_zwxx0${out}_${s}_ns005 --col ghep=$O/q02_zwx${out}_$s.pkl:0 --col xoa=$O/q03x0_$s.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 || exit 1
done
$RS $PY -m experts.P4.n1111.bag.bag bao --out $out --md experts/P4/dem/N1112_BAG${out}.md || exit 1
echo HET
