#!/usr/bin/env bash
# q14 (CONTEXT #220): $@ = seed nen. gop (co KIEM tai lap) -> ghep_thu 6 cau hinh @ 0,5 % y run_bag.sh -> do_bound (cache out/bd_*.json)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -X utf8 -B"; RS="bash .tmp_v6/wf/run_serial.sh"; O=experts/P4/oof; Q=experts/P4/n1111/q14_rtf_cong; K=experts.P4.n1111.q14_rtf_cong.q14
$PY -m $K gop --seeds "$@" || exit 1
for s in "$@"; do
  for c in c1 c2 c3 c4 c5 c6; do
    case $c in c1|c2|c3) X=$O/q03x0_$s.pkl;; *) X=$Q/oof/x0g10_$s.pkl;; esac
    $RS $PY -m v6.product.ghep_thu --name p4_q14_${c}_${s}_ns005 --col ghep=$Q/oof/${c}_$s.pkl:0 --col xoa=$X:1 --f03 0.005 --freg 0.005 --fh 0.0025 || exit 1
  done
done
$RS $PY -m $K bao --seeds "$@" || exit 1
echo HET
