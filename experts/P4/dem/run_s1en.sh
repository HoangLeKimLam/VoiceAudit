#!/usr/bin/env bash
# P4 10/11: S1 chi tieng Anh (chon SAU khi thay vi hong -> co thien lech chon; can kiem lai tren seed / ban khac)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1; PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/S1_HIEU_CHUAN.md
for b in vft4v; do n=${b}_s1w10_en
  $PY -X utf8 experts/P4/hieu_chuan_tang.py --ban $b --w 1.0 --chi en > $L/s1_$n.log 2>&1 || exit 1
  $RS $PY -m v6.product.ghep_thu --name p4_$n --col ghep=experts/P4/oof/$n.pkl:0 --col xoa=experts/P4/oof/$n.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025 > $L/gt_$n.log 2>&1
  { echo; echo "## $n @ 0,4 % (chỉ en; chọn sau khi xem vi — thiên lệch chọn)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_$n --f03 0.004 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_p4_$n --f03 0.004 2>/dev/null | grep -E "^\| \(b1\)"; grep "mu tb" $L/s1_$n.log; } >> $OUT
done
echo HET >> $L/run_s1en.log
