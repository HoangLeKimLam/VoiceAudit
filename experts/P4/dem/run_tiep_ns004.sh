#!/usr/bin/env bash
# P4 09/11 16:20: doi run_tiep_0911.sh HET -> cham t6 / t6am o diem van hanh moi (f03 0,4 %), 3 dong vi + en (tho / da xu ly) -> TIEP_0911.md + CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/TIEP_0911.md
until grep -q HET $L/run_tiep_0911.log 2>/dev/null; do sleep 120; done
echo -e "\n# Điểm vận hành f03 0,4 % (thước đã duyệt: vi dòng b, en tệp thô)" >> $OUT
for t in t5 t6 t6am; do
  [ -f experts/P4/oof/$t.pkl ] || continue
  n=p4_${t}_ns004
  [ -f .tmp_v6/results/ghep_thu_$n.md ] || $RS $PY -m v6.product.ghep_thu --name $n --col ghep=experts/P4/oof/$t.pkl:0 --col xoa=experts/P4/oof/$t.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025 > $L/gt_$n.log 2>&1
  { echo "## $t"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$n --f03 0.004 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$n --f03 0.004 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
done
{ echo "Điểm vận hành 0,4 % cho t5 / t6 / t6am (do script tự ghi, Claude chưa đọc lại):"; sed -n '/Điểm vận hành f03 0,4/,$p' $OUT; } | $PY experts/P4/dem/ghi_context.py "§26 t6 @ 0,4 % (tự ghi)" "so t5 / t6 / t6am ở điểm vận hành mới — xem TIEP_0911.md" > /dev/null
