#!/usr/bin/env bash
# m08_kenh y 2 cham (CPU): m08on (seed 0, so vft4v) va m08ons1 (seed 1, so vft4vs1) -> N1111_M08_KENH.md + CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; M=experts/P4/n1111/m08_kenh; OUT=experts/P4/dem/N1111_M08_KENH.md; L=experts/P4/dem/log
BOS="p4_dieukien p4_dieukien_kenh m08_dieukien2"
for t in m08on m08ons1; do
  $PY -m experts.P4.ft3_ghep --tag $t > $L/m08_ft3_ghep_$t.log 2>&1 || exit 1
  $PY $M/ghep_bo.py --bo m08_dieukien2 --tag $t || exit 1
  OMP_NUM_THREADS=1 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban v$t --p6-tron $t --cham-nat --bo $BOS --jobs 1 > $L/m08_cham_v$t.log 2>&1 || exit 1
  for b in $BOS; do $PY -X utf8 -m experts.P4.do_dieu_kien --tag m08_v${t}_$b --bo $b --oof experts/P4/oof/v$t.pkl experts/P4/oof/v${t}_$b.pkl --rescore none > $L/m08_dk_v${t}_$b.log 2>&1; done
done
{ echo; echo "# Ý 2 — FT-4v + ngân hàng ồn rộng (m08on / m08ons1) vs vft4v / vft4vs1 ($(date '+%d/%m %H:%M'), job tự ghi)"; } >> $OUT
for n in vft4v vm08on vft4vs1 vm08ons1; do
  for q in 0.002 0.005 0.01 0.02; do
    g=p4_${n}_q${q#0.}; [ $q = 0.005 ] && [ -f .tmp_v6/results/ghep_thu_p4_${n}_ns005.md ] && g=p4_${n}_ns005
    [ -f .tmp_v6/results/ghep_thu_$g.md ] || $RS $PY -m v6.product.ghep_thu --name $g --col ghep=experts/P4/oof/$n.pkl:0 --col xoa=experts/P4/oof/$n.pkl:1 --f03 $q --freg 0.005 --fh 0.0025 > $L/m08_gt_$g.log 2>&1
    { echo; echo "## $n @ f03 $q"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$g --f03 $q 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$g --f03 $q 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
  done
done
for t in m08on m08ons1; do for b in p4_dieukien p4_dieukien_kenh m08_dieukien2; do { echo; echo "### T4.5 $b — v$t"; grep -E "^\|" experts/P4/dem/DIEU_KIEN_m08_v${t}_$b.md | head -16; } >> $OUT; done; done
$PY -X utf8 $M/tong.py --ban vm08on vm08ons1 --out $OUT > $L/m08_tong_y2.log 2>&1
$PY -X utf8 $M/tong.py --ban vft4v vft4vs1 --out $OUT > $L/m08_tong_y2_nen.log 2>&1
{ echo "m08_kenh ý 2 xong 5 fold × 2 seed (job tự ghi, Claude chưa đọc lại) — $OUT. Cổng B (m08_kenh.md §6) do người / Claude chính đọc:"
  grep -E "^## |\(b\)|\(b1\)|^\| on10bc " $OUT | tail -40; } | $PY experts/P4/dem/ghi_context.py "§34 m08_kenh ý 2 xong (tự ghi)" "FT-4v + ồn rộng 2 seed — xem N1111_M08_KENH.md" > /dev/null
echo "Y2 CHAM XONG"
