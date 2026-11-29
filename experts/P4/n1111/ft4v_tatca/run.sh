#!/usr/bin/env bash
# Coordinator 12/11: FT-4v thay FT-2 o MOI cot (P3 den/voi, spl, ttsr) — ghep_thu so voi ban chi thay cot P4. -> experts/P4/dem/N1112_FT4V_TATCA.md
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1; PY=".venv/bin/python -X utf8 -B"; RS="bash .tmp_v6/wf/run_serial.sh"; O=experts/P4/oof
$PY -m experts.P4.n1111.ft4v_tatca.tatca || exit 1
B="--f03 0.005 --freg 0.005 --fh 0.0025"
$RS $PY -m v6.product.ghep_thu --name p4_ft4v_tatca_ns005 --col ghep=$O/vft4v.pkl:0 --col xoa=$O/vft4v.pkl:1 --col den=$O/f1p6_ft4v.pkl:2 --col voi=$O/f1p6_ft4v.pkl:3 --col spl=$O/f1p6_ft4v.pkl:4 --col ttsr=$O/f1p6_ft4v.pkl:5 $B || exit 1
{ echo "# FT-4v thay FT-2 ở MỌI cột vs chỉ cột P4 (vft4v), @ ngân sách 0,5 % ($(date '+%d/%m %H:%M'))"; echo "Nền so: ghep_thu_p4_vft4v_ns005 (chỉ ghep/xoa). Mới: + den/voi/spl/ttsr từ fuse1' FT-4v (cột P3 thô, CHƯA qua p3_v2 — p3_v2 xếp chồng trên fuse1 FT-2 nên phải học lại)."; echo;
  for n in p4_vft4v_ns005 p4_ft4v_tatca_ns005; do echo "## $n"; cat .tmp_v6/results/ghep_thu_$n.md; echo; done; } > experts/P4/dem/N1112_FT4V_TATCA.md
echo HET
