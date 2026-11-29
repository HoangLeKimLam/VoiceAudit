#!/usr/bin/env bash
# P4 q11_distill 12/11: hoc tro _dst (5 fold, ca hai kien truc) -> gop zipwh -> chong day du (bag.chong) -> ghep_thu 3 seed y nhu run_bag.sh -> cong nhan vs bag2
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -X utf8 -B"; RS="bash .tmp_v6/wf/run_serial.sh"; O=experts/P4/oof
$PY -m experts.P4.n1111.m01_nen_vi.a2z gop --ban zipwh --tag _dst --tag1 _dst || exit 1
$PY -m experts.P4.n1111.bag.bag chong --out _dst || exit 1
for s in vft4v vft4vs1 vft4vs2; do
  $RS $PY -m v6.product.ghep_thu --name p4_q02_zwxx0_dst_${s}_ns005 --col ghep=$O/q02_zwx_dst_$s.pkl:0 --col xoa=$O/q03x0_$s.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 || exit 1
done
$RS $PY -m experts.P4.n1111.q11_distill.dst bao --md experts/P4/dem/N1112_DISTILL.md || exit 1
echo HET
