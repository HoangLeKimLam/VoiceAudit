#!/usr/bin/env bash
# q02 W + X CHINH THUC (sau 00_q02_wx_smoke): gop W / Wg 3 seed -> ghep_thu @ 0,5 % (6 bound) -> wx bao (Req 10 / 11, dai 0,2-2 %, 3 dong, tep dai) -> N1111_Q02_WX.md + CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; K=experts.P4.n1111.q02_req10_en.wx; OUT=experts/P4/dem/N1111_Q02_WX.md
$PY -X utf8 -B -m $K selftest || exit 1
$PY -X utf8 -B -m $K gop || exit 1
for arm in wx wg; do
  for s in vft4v vft4vs1 vft4vs2; do
    f=experts/P4/oof/q02_${arm}_$s.pkl
    $RS $PY -X utf8 -B -m v6.product.ghep_thu --name p4_q02_${arm}_${s}_ns005 --col ghep=$f:0 --col xoa=$f:1 --f03 0.005 --freg 0.005 --fh 0.0025 || { echo "ghep_thu $arm $s LOI"; exit 1; }
  done
done
$RS $PY -X utf8 -B -m $K bao --out $OUT || exit 1
{ echo "q02 W + X chính thức trên STACK, 3 seed @ 0,5 % (do job tự ghi, Claude chưa đọc lại) — $OUT:"; sed -n '/^## Tổng hợp/,$p' $OUT; } \
  | $PY experts/P4/dem/ghi_context.py "§35 q02 W + X Req 10 en chính thức (tự ghi)" "whisper m01 mở cho en (W / Wg) + cặp đỉnh max(ghép, xoá) chỉ en (X) trên STACK, 3 seed: xem $OUT" > /dev/null
echo HET
