#!/usr/bin/env bash
# P4 09/11 (sua 09:35: chi doi f03 — kenh cua P4; freg / fh giu ngansach3): quet ngan sach chat hon (vu oan kenh 03 <= 1 %) cho fcombo / t4 / t1 -> experts/P4/dem/NGANSACH_CHAT.md
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/NGANSACH_CHAT.md
echo "# Ngân sách chặt — 7a / 7b / vu oan kênh 03 ($(date '+%d/%m %H:%M'))" > $OUT
for b in 0.004 0.003 0.0025; do
  s=${b#0.}
  for t in fcombo t4 t1; do
    f=experts/P4/oof/$t.pkl; [ $t = fcombo ] && f=experts/P4/oof/fcombo_v_vbal.pkl
    n=p4_${t}_ns$s
    $RS $PY -m v6.product.ghep_thu --name $n --col ghep=$f:0 --col xoa=$f:1 --f03 $b --freg 0.005 --fh 0.0025 > $L/gt_$n.log 2>&1
    $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$n --f03 $b --out experts/P4/dem/bao_3_dong_${n}.md > /dev/null 2>&1
    { echo; echo "## $t kênh 03 ngân sách $b/kênh"; grep -E "^\| v6nat(vi|en) \| MOI" .tmp_v6/results/ghep_thu_$n.md; grep -E "03_ghep_giong_that" .tmp_v6/results/ghep_thu_$n.md; grep -E "^\| \((a|b)\)" experts/P4/dem/bao_3_dong_${n}.md; } >> $OUT
  done
done
echo HET >> $L/run_ngansach.log
