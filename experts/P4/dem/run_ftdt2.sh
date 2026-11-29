#!/usr/bin/env bash
# P4 09/11: bien the kenh XOA cho ensemble-as-features (chi natvi / naten): vfdt5m1 = --mix-xoa 1.0 ; vfdt5e5 = de cu + dac trung tu fuse1'' e5 (--p6-tron e5)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/FTDT.md; M=ft2,ft3b,ft3d,ft3bs1,ft3ds1
for v in "vfdt5m1:--mix-xoa 1.0" "vfdt5e5:--p6-tron e5"; do
  t=${v%%:*}; x=${v#*:}
  OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban $t --cham-nat --bo --ft-dt $M $x --jobs 16 > $L/cham_$t.log 2>&1 || { echo "$t LOI" >> $OUT; continue; }
  $RS $PY -m v6.product.ghep_thu --name p4_$t --col ghep=experts/P4/oof/$t.pkl:0 --col xoa=experts/P4/oof/$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/gt_$t.log 2>&1
  $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_$t --out experts/P4/dem/bao_3_dong_p4_${t}_ns3.md > /dev/null 2>&1
  { echo; echo "## $t ($M $x)"; grep -E "^\| v6nat(vi|en) \| MOI|03_ghep_giong_that" .tmp_v6/results/ghep_thu_p4_$t.md; grep -E "^\| \((a|b)\)" experts/P4/dem/bao_3_dong_p4_${t}_ns3.md; } >> $OUT
done
echo HET >> $L/run_ftdt2.log
