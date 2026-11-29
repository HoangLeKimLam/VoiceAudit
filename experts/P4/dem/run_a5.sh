#!/usr/bin/env bash
# P4 09/11 (pha A5, NGHIEN_CUU_0911): ban NOP DUOC — mot chong FT-3r them (B): ghep = vfdt2 (verify + dac trung ft2, ft3b), xoa = tb{fcombo, vft3b} -> t2n
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/A5_NOP_DUOC.md
OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban vfdt2 --cham-nat --bo --ft-dt ft2,ft3b --jobs 16 > $L/cham_vfdt2.log 2>&1 || exit 1
$PY -m experts.P4.ft3_tron --ten t2n --ghep vfdt2 --xoa fcombo vft3b >> $L/run_a5.log 2>&1
echo "# A5 — bản nộp được (1 chồng FT-3r B) ($(date '+%d/%m %H:%M'))" > $OUT
for t in fcombo t5 t2n; do
  f=experts/P4/oof/$t.pkl; [ $t = fcombo ] && f=experts/P4/oof/fcombo_v_vbal.pkl
  for b in 0.004 0.005; do
    n=p4_${t}_ns${b#0.}
    [ -f .tmp_v6/results/ghep_thu_$n.md ] || $RS $PY -m v6.product.ghep_thu --name $n --col ghep=$f:0 --col xoa=$f:1 --f03 $b --freg 0.005 --fh 0.0025 > $L/gt_$n.log 2>&1
    { echo; echo "## $t f03 $b"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$n --f03 $b 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$n --f03 $b 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
  done
done
echo HET >> $L/run_a5.log
